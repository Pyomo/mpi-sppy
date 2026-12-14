"""Extension-visible evaluation identity, including startup and elastic solves."""

import unittest
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.extensions.extension import Extension
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel, LShapedMasterModel
from mpisppy.opt.lshaped_driver import MasterValidationCache
from mpisppy.tests.test_lshaped_extensions_mpi import LazyRows, lazy_scenario
from mpisppy.tests.test_lshaped_interior import incomplete_scenario
from mpisppy.utils.lshaped.evaluation import EvaluationContextState
from mpisppy.utils.lshaped.interior import initialize_reference
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.prepare import scenario_metadata, split_recourse
from mpisppy.utils.lshaped.protocol import MasterCandidate
from mpisppy.utils.lshaped.startup import initialize


class ObserveContext(Extension):
    def __init__(self, opt):
        super().__init__(opt)
        self.contexts = []
        self.fail_phase = None

    def solve_subproblem(self, model, solve, **kwargs):
        context = model._mpisppy_data.lshaped_evaluation_context
        assert context.phase == model._mpisppy_data.lshaped_phase
        self.contexts.append((model.name, context))
        if context.phase == self.fail_phase:
            raise RuntimeError('extension failed')
        result = solve()
        assert model._mpisppy_data.lshaped_evaluation_context is context
        return result


class ObserveRefinement(LazyRows):
    def __init__(self, opt):
        super().__init__(opt)
        self.contexts = []

    def solve_subproblem(self, model, solve, **kwargs):
        context = model._mpisppy_data.lshaped_evaluation_context
        def observed():
            assert model._mpisppy_data.lshaped_evaluation_context is context
            self.contexts.append(context)
            return solve()
        return super().solve_subproblem(model, observed, **kwargs)


def initialized_owner(names=('a', 'b'), creator=incomplete_scenario,
                      extension=ObserveContext, comm=MPI.COMM_SELF):
    cache = {name: creator(name) for i, name in enumerate(names)
             if i % comm.size == comm.rank}
    metadata = {name: scenario_metadata(model, len(names)) for name, model in cache.items()}
    context = MasterBuildContext(names, ('ROOT:0',), dict.fromkeys(names), (), True, 0.)
    options = dict(sp_solver='highs')
    owner = LShapedEvaluatorModel(names, context, 'test-context', None,
        options=options, mpicomm=comm, local_scenarios=cache, extensions=extension)
    state, _ = initialize(comm, cache, metadata, context, options,
                          split_recourse, solve_owner=owner)
    owner.startup = state
    owner.prepare()
    return owner


class TestEvaluationScopes(unittest.TestCase):
    def test_rank_local_nested_evaluations_have_distinct_ids(self):
        states = [EvaluationContextState(rank) for rank in (0, 1)]
        ids = []
        for state in states:
            with state.scope('master', 1):
                with state.scope('external', 2) as nested:
                    ids.append(nested.evaluation_id)
        self.assertNotEqual(*ids)

    def test_nested_exception_restores_context_and_outer_sequence(self):
        state = EvaluationContextState(0)
        model = SimpleNamespace(_mpisppy_data=SimpleNamespace())
        sentinel = object()
        model._mpisppy_data.lshaped_evaluation_context = sentinel
        with state.scope('master', 1):
            with state.solve(model, 'recourse') as outer:
                with self.assertRaises(FrozenInstanceError):
                    outer.source = 'rens'
                with self.assertRaisesRegex(RuntimeError, 'nested'):
                    with state.scope('rens', 2):
                        with state.solve(model, 'feasibility') as inner:
                            self.assertNotEqual(inner.evaluation_id, outer.evaluation_id)
                            self.assertIs(model._mpisppy_data.lshaped_evaluation_context, inner)
                            raise RuntimeError('nested')
                self.assertIs(model._mpisppy_data.lshaped_evaluation_context, outer)
                self.assertEqual(model._mpisppy_data.lshaped_phase, 'recourse')
                # A direct oracle evaluation from an extension must not inherit
                # the outer candidate's identity merely because reuse is set.
                with state.scope('external', 3, reuse=True):
                    with state.solve(model, 'feasibility') as nested:
                        self.assertEqual(nested.candidate_id, 3)
                        self.assertNotEqual(nested.evaluation_id, outer.evaluation_id)
                self.assertIs(model._mpisppy_data.lshaped_evaluation_context, outer)
                self.assertEqual(model._mpisppy_data.lshaped_phase, 'recourse')
            self.assertIs(model._mpisppy_data.lshaped_evaluation_context, sentinel)
        # Nesting on only one rank must not change the next batch ID.
        other_rank = EvaluationContextState(1)
        with other_rank.scope('master', 1):
            pass
        with state.scope('master', 1) as next_local, other_rank.scope('master', 1) as next_remote:
            self.assertEqual(next_local.evaluation_id, next_remote.evaluation_id)
            self.assertNotEqual(next_local.evaluation_id, outer.evaluation_id)


class TestEvaluationContext(unittest.TestCase):
    def assert_clean(self, owner):
        for model in owner.local_subproblems.values():
            self.assertFalse(hasattr(model._mpisppy_data, 'lshaped_evaluation_context'))

    def test_startup_and_runtime_with_elastic_fallback_and_repeated_candidate(self):
        owner = initialized_owner()
        observations = owner.extobject.contexts
        ws = [context for _, context in observations if context.source == 'wait_and_see']
        xbar = [context for _, context in observations if context.source == 'startup_xbar']
        self.assertEqual(len(ws), 2)
        self.assertEqual(len({c.evaluation_id for c in ws}), 1)
        self.assertTrue(all(c.candidate_id is None and c.phase == 'wait_and_see' for c in ws))
        self.assertEqual(len({c.evaluation_id for c in xbar}), 1)
        self.assertEqual({c.phase for c in xbar}, {'recourse', 'feasibility'})
        self.assertNotEqual(ws[0].evaluation_id, xbar[0].evaluation_id)
        self.assert_clean(owner)
        observations.clear()
        candidate = MasterCandidate(7, (0.,), (0., 0.), source='stabilized_master')
        owner.evaluate_local(candidate)
        first = [context for _, context in observations]
        self.assertEqual(len({c.evaluation_id for c in first}), 1)
        self.assertEqual({c.phase for c in first}, {'recourse', 'feasibility'})
        self.assertTrue(all(c.source == 'stabilized_master' and c.candidate_id == 7 for c in first))
        self.assertNotIn(first[0].evaluation_id, {ws[0].evaluation_id, xbar[0].evaluation_id})
        observations.clear()
        owner.evaluate_local(replace(candidate, source='master'))
        self.assertTrue(all(c.source == 'master' for _, c in observations))
        self.assertNotEqual(first[0].evaluation_id, observations[0][1].evaluation_id)
        self.assert_clean(owner)

    def test_runtime_sources_describe_point(self):
        owner = initialized_owner()
        for wire_source, source in (('master_evaluation', 'master'), ('rens', 'rens'),
                                    ('rins', 'rins'), ('local_search', 'local_search'),
                                    ('imported-policy-file', 'external')):
            with self.subTest(source=wire_source):
                owner.extobject.contexts.clear()
                owner.evaluate_local(MasterCandidate(9, (3.,), (0., 0.), source=wire_source))
                self.assertTrue(owner.extobject.contexts)
                self.assertEqual({c.source for _, c in owner.extobject.contexts}, {source})

    def test_refinement_and_standalone_oracle(self):
        owner = initialized_owner(('low',), lazy_scenario, ObserveRefinement)
        contexts = owner.extobject.contexts
        self.assertGreater(len(contexts), 2)
        self.assertIs(contexts[0], contexts[1])  # Wait-and-see refinement.
        contexts.clear()
        owner.oracle.evaluate_scenario(0, 1, (0.,))
        self.assertEqual(len(contexts), 2)  # New row discovered during recourse.
        self.assertIs(contexts[0], contexts[1])
        self.assertEqual(contexts[0].source, 'external')
        self.assertEqual(contexts[0].candidate_id, 1)
        self.assert_clean(owner)

    def test_nested_oracle_evaluation_restores_outer_solver_and_context(self):
        class NestedContext(ObserveContext):
            def solve_subproblem(extension, model, solve, **kwargs):
                outer = model._mpisppy_data.lshaped_evaluation_context
                if outer.candidate_id == 7 and model._lshaped_scenario_name == 'a':
                    extension.opt.oracle.evaluate_scenario(1, 99, (3.,))
                    self.assertIs(model._mpisppy_data.lshaped_evaluation_context, outer)
                return super().solve_subproblem(model, solve, **kwargs)
        owner = initialized_owner(extension=NestedContext)
        owner.extobject.contexts.clear()
        owner.evaluate_local(MasterCandidate(7, (3.,), (0., 0.), source='master'))
        contexts = [c for _, c in owner.extobject.contexts]
        self.assertEqual([c.candidate_id for c in contexts], [99, 7, 7])
        self.assertEqual(contexts[0].source, 'external')
        self.assertNotEqual(contexts[0].evaluation_id, contexts[1].evaluation_id)
        self.assertEqual(contexts[1].evaluation_id, contexts[2].evaluation_id)
        self.assert_clean(owner)

    def test_exception_cleanup_recourse_and_elastic(self):
        owner = initialized_owner()
        for phase in ('recourse', 'feasibility'):
            for preexisting in (False, True):
                with self.subTest(phase=phase, preexisting=preexisting):
                    sentinel = object()
                    model = owner.local_subproblems['a']
                    if preexisting:
                        model._mpisppy_data.lshaped_evaluation_context = sentinel
                    owner.extobject.fail_phase = phase
                    with self.assertRaisesRegex(RuntimeError, 'extension failed'):
                        owner.evaluate_local(MasterCandidate(1, (0.,), (0., 0.)))
                    if preexisting:
                        self.assertIs(model._mpisppy_data.lshaped_evaluation_context, sentinel)
                        del model._mpisppy_data.lshaped_evaluation_context
                    self.assert_clean(owner)
                    owner.extobject.fail_phase = None
                    owner.evaluate_local(MasterCandidate(2, (3.,), (0., 0.)))
                    self.assert_clean(owner)

    def test_wait_and_see_exception_cleanup(self):
        seen = []
        def fail(extension, model, solve, **kwargs):
            seen.append((model, model._mpisppy_data.lshaped_evaluation_context))
            raise RuntimeError('startup failed')
        with patch.object(ObserveContext, 'solve_subproblem', fail):
            with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                initialized_owner()
        self.assertEqual(len(seen), 1)
        model, context = seen[0]
        self.assertEqual((context.source, context.phase), ('wait_and_see', 'wait_and_see'))
        self.assertFalse(hasattr(model._mpisppy_data, 'lshaped_evaluation_context'))

    def test_reference_rounds_have_distinct_ids_and_shared_elastic_identity(self):
        owner = initialized_owner()
        def builder(context):
            master = LShapedMasterModel(context.scenario_names, context, 'reference-test',
                scenario_creator=incomplete_scenario, options={'root_solver': 'highs'},
                mpicomm=MPI.COMM_SELF)
            descriptor = master.prepare()
            return dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))
        owner.extobject.contexts.clear()
        proposals = iter(((1.75,), (2.5,)))
        def propose(data, *args):
            data['proposed_snapshot'] = pyo.ComponentMap()
            return next(proposals), dict(status='master_feasible')
        with patch('mpisppy.utils.lshaped.interior.propose_reference', side_effect=propose):
            _, info = initialize_reference(MPI.COMM_SELF, owner.oracle, owner.local_subproblems,
                owner.cut_pools, owner.context, (1.75,),
                dict(stabilization_initial_reference='proximity'), builder, lambda name: None,
                lambda: None)
        self.assertEqual(info['status'], 'accepted')
        contexts = [c for _, c in owner.extobject.contexts]
        self.assertTrue(all(c.source == 'startup_reference' and c.candidate_id == 0 for c in contexts))
        ids = {c.evaluation_id for c in contexts}
        self.assertEqual(len(ids), 2)
        first_id = contexts[0].evaluation_id
        self.assertEqual({c.phase for c in contexts if c.evaluation_id == first_id},
                         {'recourse', 'feasibility'})
        self.assert_clean(owner)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestDistributedEvaluationContext(unittest.TestCase):
    def test_uneven_ownership_and_empty_worker(self):
        # Four scenarios give rank 0 two models; two scenarios leave rank 2 empty.
        for names in (('a', 'b', 'c', 'd'), ('a', 'b')):
            owner = initialized_owner(names, comm=MPI.COMM_WORLD)
            startup = list(owner.extobject.contexts)
            owner.extobject.contexts.clear()
            for source in ('stabilized_master', 'master'):
                owner.evaluate_local(MasterCandidate(7, (0.,), (0.,)*len(names), source=source))
            gathered = MPI.COMM_WORLD.allgather(startup + owner.extobject.contexts)
            expected_sources = {'wait_and_see', 'startup_xbar', 'stabilized_master', 'master'}
            by_source = {}
            for records in gathered:
                for _, context in records:
                    by_source.setdefault(context.source, set()).add(context.evaluation_id)
            self.assertEqual(set(by_source), expected_sources)
            self.assertTrue(all(len(ids) == 1 for ids in by_source.values()))
            self.assertEqual(len(set.union(*by_source.values())), len(expected_sources))
            # Empty workers must advance the batch sequence too.
            with owner._evaluation_context.scope('master', 8) as context:
                ids = MPI.COMM_WORLD.allgather(context.evaluation_id)
                self.assertEqual(len(set(ids)), 1)
            for model in owner.local_subproblems.values():
                self.assertFalse(hasattr(model._mpisppy_data, 'lshaped_evaluation_context'))
