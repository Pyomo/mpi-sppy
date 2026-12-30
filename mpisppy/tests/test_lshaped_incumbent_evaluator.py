"""Run with four or six ranks: two matched evaluator cylinders, two masters."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.cylinders.lshaped_incumbent import LShapedIncumbentSpoke
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.tests.test_lshaped_mpi import NAMES, scenario
from mpisppy.utils.lshaped.incumbent import IncumbentProposal


class TestIncumbentEvaluatorConfiguration(unittest.TestCase):
    def test_generic_flag_is_optional_and_forwarded(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        cfg = configuration()
        self.assertFalse(lshaped_runtime_options(cfg)['incumbent_evaluator'])
        cfg.import_argparse(cfg.create_parser('replica').parse_args(['--lshaped-incumbent-evaluator']))
        self.assertTrue(lshaped_runtime_options(cfg)['incumbent_evaluator'])
        cfg.lshaped_legacy = True
        with self.assertRaisesRegex(ValueError, 'lshaped_legacy'):
            lshaped_runtime_options(cfg)


class TestSpokeCertification(unittest.TestCase):
    def test_certification_requires_complete_results_and_keeps_only_improvements(self):
        from mpisppy.tests.test_lshaped_solution import TestCertifiedCache
        from mpisppy.utils.lshaped.protocol import MasterCandidate, LShapedProtocolError
        from mpisppy.utils.lshaped.data import ScenarioEvaluation, EvaluationStatus
        owner = TestCertifiedCache().owner()
        owner.lshaped_diagnostics['incumbent_evaluator'] = {}
        spoke = SimpleNamespace(opt=owner, cylinder_comm=MPI.COMM_SELF)
        model = owner.local_scenarios['low']
        model.x.set_value(1)
        model.y.set_value(2)
        candidate = MasterCandidate(1, (1.,), (0.,), phase='incumbent', master_cost=3.)
        result = ScenarioEvaluation('low', 1, EvaluationStatus.OPTIMAL, 'optimal', objective=4.)
        with self.assertRaisesRegex(LShapedProtocolError, 'every decomposed scenario'):
            LShapedIncumbentSpoke.certify(spoke, candidate, ())
        for status in (EvaluationStatus.INFEASIBLE, EvaluationStatus.INTERRUPTED):
            self.assertIsNone(LShapedIncumbentSpoke.certify(spoke, candidate,
                (replace(result, status=status, objective=None),)))
        self.assertIsNone(LShapedIncumbentSpoke.certify(spoke,
            replace(candidate, incumbent_eligible=False), (result,)))
        self.assertIsNone(owner.best_solution_obj_val)
        certificate = LShapedIncumbentSpoke.certify(spoke, candidate, (result,))
        self.assertEqual(certificate.objective, 7.)
        model.x.set_value(3)
        model.y.set_value(9)
        self.assertIsNone(LShapedIncumbentSpoke.certify(spoke,
            replace(candidate, candidate_id=2, values=(3.,)),
            (replace(result, candidate_id=2, objective=8.),)))
        self.assertEqual(owner.best_candidate_id, 1)
        self.assertEqual(owner.best_scenario_solutions, {'low': {'x': 1, 'y': 2}})


@unittest.skipUnless(MPI.COMM_WORLD.size in (4, 6, 8), 'requires four, six, or eight ranks')
class TestIncumbentEvaluator(unittest.TestCase):
    def options(self, **extra):
        return dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                    incumbent_evaluator=True, abs_gap=1e-6, rel_gap=0., max_iter=40,
                    **extra)

    def test_configuration_disagreement_and_invalid_allocation(self):
        options = dict(self.options(), incumbent_evaluator=MPI.COMM_WORLD.rank == 0)
        with self.assertRaisesRegex(ValueError, 'agree'):
            solve_lshaped(NAMES, scenario, options)
        options = dict(self.options(), neighborhood_master=False)
        with self.assertRaisesRegex(ValueError, 'equally sized'):
            solve_lshaped(NAMES, scenario, options)
        options = dict(self.options(), sp_solver_options={'presolve': str(MPI.COMM_WORLD.rank)})
        with self.assertRaisesRegex(ValueError, 'agree'):
            solve_lshaped(NAMES, scenario, options)

    def test_matches_shared_evaluator_and_exports_feasible_solutions(self):
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                reference = solve_lshaped(NAMES, scenario,
                    dict(self.options(), incumbent_evaluator=False),
                    scenario_creator_kwargs={'maximizing': maximizing})
                calls = []
                denouements = []
                def denouement(rank, name, model):
                    denouements.append((name, model.x.value))
                evaluate = LShapedEvaluatorModel.evaluate_local

                def record(owner, candidate, *args, **kwargs):
                    replica = owner.options.get('_incumbent_evaluation_replica', False)
                    calls.append((replica, candidate.phase))
                    self.assertEqual(replica, candidate.phase == 'incumbent')
                    return evaluate(owner, candidate, *args, **kwargs)

                with patch.object(LShapedEvaluatorModel, 'evaluate_local', record):
                    result = solve_lshaped(NAMES, scenario, self.options(),
                        scenario_creator_kwargs={'maximizing': maximizing},
                        scenario_denouement=denouement)
                completed = [item for group in MPI.COMM_WORLD.allgather(denouements) for item in group]
                self.assertEqual(sorted(name for name, _ in completed), sorted(NAMES))
                self.assertTrue(all(x == result.first_stage[0] for _, x in completed))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, reference.inner_bound)
                self.assertAlmostEqual(result.outer_bound, reference.outer_bound)
                writer = result.wheel._solution_writer()
                owner = result.wheel.spcomm.opt
                self.assertEqual(writer is owner, owner._owns_final_solution and
                                 isinstance(owner, LShapedEvaluatorModel))
                all_calls = [c for group in MPI.COMM_WORLD.allgather(calls) for c in group]
                self.assertTrue(any(replica for replica, _ in all_calls))
                solutions = {name: values for group in MPI.COMM_WORLD.allgather(
                    result.local_scenario_solutions) for name, values in group.items()}
                self.assertEqual(set(solutions), set(NAMES))
                objective = 0.
                for name, values in solutions.items():
                    model = scenario(name, maximizing=maximizing)
                    for key, value in values.items():
                        model.find_component(key).set_value(value)
                    self.assertAlmostEqual(model.x.value, result.first_stage[0])
                    self.assertAlmostEqual(model.x.value, round(model.x.value))
                    self.assertGreaterEqual(pyo.value(model.row.body), pyo.value(model.row.lower)-1e-6)
                    objective += model._mpisppy_probability*pyo.value(model.cost)
                self.assertAlmostEqual(objective, result.inner_bound)

    def test_zero_budget_and_grouped_incomplete_recourse(self):
        result = solve_lshaped(NAMES, scenario, self.options(time_limit=0.))
        self.assertEqual(result.termination, 'time_limit')
        self.assertIsNone(result.first_stage)
        result = solve_lshaped(NAMES, scenario,
            self.options(cut_group_max_count=1, payload_words=4),
            scenario_creator_kwargs={'incomplete': True})
        self.assertEqual(result.termination, 'optimal')
        self.assertIsNotNone(result.first_stage)

    def test_rens_certifies_and_retains_while_hub_is_solving(self):
        comm = MPI.COMM_WORLD.Dup()
        evaluate = LShapedEvaluatorModel.evaluate_local
        certify = LShapedIncumbentSpoke.certify
        signaled = []

        def retained(spoke, candidate, results):
            if spoke.cylinder_rank == 0 and not signaled:
                deadline = time.monotonic()+10.
                while not comm.Iprobe(source=0, tag=1):
                    if time.monotonic() >= deadline:
                        raise AssertionError('Hub did not enter reference evaluation')
                    time.sleep(.001)
                comm.recv(source=0, tag=1)
            certificate = certify(spoke, candidate, results)
            if certificate is not None and spoke.cylinder_rank == 0 and not signaled:
                self.assertEqual(spoke.opt.best_candidate_id, candidate.candidate_id)
                self.assertTrue(spoke.opt.best_scenario_solutions)
                comm.send(candidate.source, dest=0, tag=0)
                signaled.append(True)
            return certificate

        def overlap(owner, candidate, *args, **kwargs):
            if candidate.phase == 'warmup' and comm.rank == 0 and not signaled:
                comm.send(True, dest=owner.options['_incumbent_evaluation_link'].replica_base, tag=1)
                deadline = time.monotonic()+10.
                while not comm.Iprobe(source=MPI.ANY_SOURCE, tag=0):
                    if time.monotonic() >= deadline:
                        raise AssertionError('Spoke certification waited for the hub')
                    time.sleep(.001)
                self.assertEqual(comm.recv(source=MPI.ANY_SOURCE, tag=0), 'rens')
                signaled.append(True)
            return evaluate(owner, candidate, *args, **kwargs)

        with patch.object(LShapedEvaluatorModel, 'evaluate_local', overlap), \
             patch.object(LShapedIncumbentSpoke, 'certify', retained):
            result = solve_lshaped(NAMES, scenario, self.options())
        self.assertEqual(result.termination, 'optimal')
        if comm.rank == 0:
            self.assertEqual(signaled, [True])
        comm.Free()

    def test_remote_incumbent_survives_worse_evaluation_and_shutdown(self):
        # Force two imported points through the replica, then stop before a
        # normal master solve. The second solve must not replace the first's
        # stored primal, even though it overwrites every live scenario model.
        from mpisppy.opt import lshaped_driver
        proposals = iter((IncumbentProposal((0.,), 'first'), IncumbentProposal((3.,), 'worse')))

        def next_proposal(owner):
            return next(proposals, None)

        def expired(coordinator):
            return getattr(coordinator, '_observed_candidate_id', 0) >= 4

        with patch.object(lshaped_driver, 'next_proposal', next_proposal), \
             patch.object(lshaped_driver.Coordinator, 'gap_met', return_value=False), \
             patch.object(lshaped_driver.Coordinator, 'expired', expired):
            result = solve_lshaped(NAMES, scenario,
                self.options(stabilization_initial_reference='none', neighborhood_max_evaluations=1))
        self.assertEqual(result.termination, 'time_limit')
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 12.5)
        exported = [values for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                    for values in group.values()]
        self.assertEqual(len(exported), len(NAMES))
        for values in exported:
            self.assertAlmostEqual(values['x'], 0.)
        self.assertIn('worse', {r['source'] for r in result.incumbent_evaluations})

    def test_time_limit_during_replica_solve_retains_completed_incumbent(self):
        from mpisppy.opt import lshaped_driver
        comm = MPI.COMM_WORLD.Dup()
        evaluate = LShapedEvaluatorModel.evaluate_local
        expired = []
        def expire_after_start(coordinator):
            if not expired and comm.Iprobe(source=MPI.ANY_SOURCE, tag=0):
                comm.recv(source=MPI.ANY_SOURCE, tag=0)
                expired.append(True)
            return bool(expired)

        def in_flight(owner, candidate, *args, **kwargs):
            if owner.options.get('_incumbent_evaluation_replica'):
                if owner.cylinder_rank == 0:
                    comm.send(True, dest=0, tag=0)
                time.sleep(.05)
            return evaluate(owner, candidate, *args, **kwargs)

        with patch.object(lshaped_driver.Coordinator, 'expired', expire_after_start), \
             patch.object(lshaped_driver.Coordinator, 'gap_met', return_value=False), \
             patch.object(LShapedEvaluatorModel, 'evaluate_local', in_flight):
            result = solve_lshaped(NAMES, scenario,
                self.options(stabilization_initial_reference='none'),
                incumbent_source=lambda: IncumbentProposal((0.,), 'external'))
        self.assertEqual(result.termination, 'time_limit')
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 12.5)
        exports = MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
        self.assertEqual(sum(len(group) for group in exports), len(NAMES))
        self.assertTrue(all(values['x'] == 0. for group in exports for values in group.values()))
        comm.Free()

    def test_extension_row_generation_and_persistent_solver(self):
        from mpisppy.tests.test_lshaped_evaluation_context import ObserveRefinement
        from mpisppy.tests.test_lshaped_extensions_mpi import lazy_scenario
        for solver in ('highs', 'xpress_persistent'):
            if not all(MPI.COMM_WORLD.allgather(
                    pyo.SolverFactory(solver).available(exception_flag=False))):
                continue
            with self.subTest(solver=solver):
                options = dict(self.options(), root_solver=solver, sp_solver=solver,
                    stabilization_initial_reference='none')
                if solver.startswith('xpress'):
                    options.update(root_solver_options={'threads': 1}, sp_solver_options={'threads': 1})
                result = solve_lshaped(NAMES, lazy_scenario, options, extensions=ObserveRefinement,
                    incumbent_source=lambda: IncumbentProposal((1.,), 'external'))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 6.)
                owner = result.wheel.spcomm.opt
                if owner.options.get('_incumbent_evaluation_replica'):
                    self.assertEqual(bool(owner.extobject.contexts), bool(owner.local_scenario_names))
                    self.assertEqual(owner.extobject.events, ['pre_iter0', 'solvers', 'post_iter0', 'finished'])
                    self.assertTrue(all(context.phase in ('recourse', 'feasibility')
                                        for context in owner.extobject.contexts))
                    self.assertTrue(all(context.evaluation_id[0] in ('incumbent_runtime', 'incumbent_startup')
                                        for context in owner.extobject.contexts))


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestIncumbentEvaluatorWithoutHeuristic(unittest.TestCase):
    def test_hub_incumbent_can_replace_replica_incumbent(self):
        result = solve_lshaped(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', incumbent_evaluator=True,
                 stabilization_initial_reference='none', synchronous_stabilization=False,
                 lp_max_iter=0, abs_gap=1e-6, rel_gap=0., max_iter=30),
            root_scenarios=('low',), incumbent_source=lambda: IncumbentProposal((3.,), 'external'))
        self.assertEqual(result.termination, 'optimal')
        self.assertEqual(result.first_stage, (0.,))
        self.assertEqual(result.incumbent_source, 'master')
        self.assertEqual(result.wheel.spcomm.opt._solution_winner, 0)
        groups = MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
        self.assertEqual(sum(len(group) for group in groups), len(NAMES))
        self.assertTrue(all(values['x'] == 0. for group in groups for values in group.values()))
        if result.wheel.spcomm.opt.options.get('_incumbent_evaluation_replica'):
            self.assertIsNotNone(result.wheel.spcomm.opt.best_solution_obj_val)
            self.assertEqual(result.local_scenario_solutions, {})

    def test_imported_incumbent_with_embedded_scenario(self):
        result = solve_lshaped(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', incumbent_evaluator=True,
                 stabilization_initial_reference='none', abs_gap=1e-6, rel_gap=0., max_iter=30),
            root_scenarios=('low',), incumbent_source=lambda: IncumbentProposal((0.,), 'external'))
        self.assertEqual(result.termination, 'optimal')
        self.assertEqual(result.first_stage, (0.,))
        self.assertEqual(result.incumbent_source, 'external')
        self.assertAlmostEqual(result.inner_bound, 12.5)
        solutions = {name: values for group in MPI.COMM_WORLD.allgather(
            result.local_scenario_solutions) for name, values in group.items()}
        self.assertEqual(set(solutions), set(NAMES))

        with tempfile.TemporaryDirectory() as directory:
            path = MPI.COMM_WORLD.bcast(directory if MPI.COMM_WORLD.rank == 0 else None, root=0)
            result.write_first_stage_solution(str(Path(path) / 'xhat.csv'))
            result.wheel.write_tree_solution(str(Path(path) / 'tree'))
            MPI.COMM_WORLD.Barrier()
            if MPI.COMM_WORLD.rank == 0:
                _, value = (Path(path) / 'xhat.csv').read_text().strip().split(',')
                self.assertEqual(float(value), result.first_stage[0])
                self.assertTrue((Path(path) / 'tree' / 'low.csv').exists())
                self.assertTrue((Path(path) / 'tree' / 'high.csv').exists())
            MPI.COMM_WORLD.Barrier()


@unittest.skipUnless(MPI.COMM_WORLD.size == 5, 'requires five ranks')
class TestIncumbentEvaluatorTwoHeuristics(unittest.TestCase):
    def test_two_neighborhood_producers(self):
        result = solve_lshaped(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', incumbent_evaluator=True,
                 neighborhood_master=True, neighborhood_master_count=2,
                 neighborhood_strategy='rotation', lp_max_iter=0,
                 abs_gap=1e-6, rel_gap=0., max_iter=30))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 12.5)
