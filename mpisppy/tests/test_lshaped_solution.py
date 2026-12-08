"""Certified caches and standard wheel output, including embedded owners."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.generic.decomp import do_decomp
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_lshaped_integration import configuration
from mpisppy.tests.test_lshaped_mpi import NAMES, explicit_embedded_master, scenario
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.prepare import lshaped_cylinders, scenario_metadata


class TestCertifiedCache(unittest.TestCase):
    def owner(self, empty=False, maximizing=False):
        models = {} if empty else {'low': scenario('low', maximizing=maximizing)}
        for model in models.values():
            scenario_metadata(model, 1)
        context = MasterBuildContext(('low',), ('ROOT:0',), {'low': 0.}, (),
                                     not maximizing, 0.)
        owner = LShapedEvaluatorModel(('low',), context, 'cache', None,
            options={'sp_solver': 'highs', '_owned_scenario_names': tuple(models)},
            local_scenarios=models, mpicomm=MPI.COMM_SELF)
        # Match prepare(): pool diagnostics exist before snapshot caching.
        owner.cut_pools = make_cut_pools(context, models, owner.options)
        owner._cache_snapshot_variables()
        return owner

    def test_cache_uses_handles_and_export_uses_certified_values(self):
        owner = self.owner(maximizing=True)
        model = owner.local_scenarios['low']
        model.x.set_value(1)
        model.y.set_value(2)
        with patch.object(model, 'component_data_objects', side_effect=AssertionError('model walk')):
            self.assertTrue(owner.update_best_solution_if_improving(-8.))
            model.x.set_value(3)
            model.y.set_value(7)
            self.assertFalse(owner.update_best_solution_if_improving(-30.))
            self.assertEqual(owner.best_scenario_solutions, {'low': {'x': 1, 'y': 2}})
            self.assertTrue(owner.load_best_solution())
        self.assertEqual((model.x.value, model.y.value), (1, 2))
        owner.finalize_solution()
        self.assertEqual(model._mpisppy_data.best_solution_inner_bound, -8.)

    def test_empty_owner_requires_global_certificate(self):
        owner = self.owner(empty=True)
        self.assertFalse(owner.load_best_solution())
        self.assertFalse(owner.first_stage_solution_available)
        self.assertEqual(owner.best_scenario_solutions, {})
        owner.update_best_solution_if_improving(7.)
        self.assertTrue(owner.load_best_solution())

    def test_finalization_closes_all_recipient_aggregations_without_incumbent(self):
        owner = self.owner(empty=True)
        closed = []
        owner._recipient_aggregations = {
            index: SimpleNamespace(close=lambda i=index: closed.append(i))
            for index in range(3)}
        owner.aggregation = owner._recipient_aggregations[1]
        owner.finalize_solution()
        self.assertEqual(closed, [0, 1, 2])

    def test_nested_objective_restores_exact_component(self):
        from mpisppy.utils.lshaped.solution import (
            remember_application_model,
            restore_application_model,
        )
        model = scenario('low')
        expression = model.cost.expr
        model.del_component(model.cost)
        model.block = pyo.Block()
        model.block.cost = pyo.Objective(expr=expression)
        remember_application_model(model)
        model.block.cost.set_value(model.x)
        restore_application_model(model)
        self.assertEqual(list(model.component_data_objects(pyo.Objective, active=True)),
                         [model.block.cost])
        self.assertIs(model.block.cost.expr, expression)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestLShapedSolutionMPI(unittest.TestCase):
    def check_output(self, embedded=(), explicit=False, maximizing=False, names=NAMES,
                     solver='highs', incomplete=False):
        seen = []
        def denouement(rank, name, model):
            self.assertTrue(model.x.is_integer())
            self.assertEqual(model.x.bounds, (0, 3))
            self.assertEqual(model.cost.sense, pyo.maximize if maximizing else pyo.minimize)
            if getattr(model, '_lshaped_elasticized', False):
                self.assertEqual(model._mpisppy_l1_z.value, 0.)
                self.assertTrue(all(v.value == 0. for v in model._mpisppy_l1_corrections.values()))
            seen.append((name, model.x.value, model.y.value, pyo.value(model.cost)))
        options = dict(root_solver=solver, sp_solver=solver, max_iter=40,
                       abs_gap=1e-7, rel_gap=0., synchronous_stabilization=False,
                       root_solver_options={'threads': 1} if solver.startswith('xpress') else {},
                       sp_solver_options={'threads': 1} if solver.startswith('xpress') else {})
        # Single-scenario probabilities must still sum to one.
        def creator(name):
            model = scenario(name, maximizing=maximizing, incomplete=incomplete)
            if len(names) == 1:
                model._mpisppy_probability = 1.
            return model
        hub, spokes = lshaped_cylinders(names, creator, options,
            root_scenarios=embedded, master_creator=explicit_embedded_master if explicit else None,
            master_creator_kwargs=dict(embedded_scenarios=embedded),
            scenario_denouement=denouement)
        wheel = WheelSpinner(hub, spokes)
        wheel.spin()
        result = wheel.spcomm.result
        self.assertEqual(result['termination'], 'optimal')
        self.assertIsNotNone(result['incumbent_id'])
        owner = wheel.spcomm.opt
        if wheel.on_hub():
            self.assertEqual(wheel.spcomm.last_ib_idx, 0)
            self.assertEqual(owner.best_solution_obj_val, result['inner_bound'])
            self.assertTrue(owner.first_stage_solution_available)
        all_seen = [record for group in MPI.COMM_WORLD.allgather(seen) for record in group]
        self.assertEqual(sorted(record[0] for record in all_seen), sorted(names))
        for _, x, _, _ in all_seen:
            self.assertAlmostEqual(x, result['first_stage'][0])
        expected = sum((1. if len(names) == 1 else .25 if name == 'low' else .75)*cost
                       for name, _, _, cost in all_seen)
        self.assertAlmostEqual(expected, result['inner_bound'])
        directory = MPI.COMM_WORLD.bcast(tempfile.mkdtemp() if MPI.COMM_WORLD.rank == 0 else None)
        root_calls, tree_calls = [], []
        def root_writer(path, model, bundling):
            self.assertFalse(bundling)
            root_calls.append(model.x.value)
            sputils.first_stage_nonant_writer(path, model, bundling)
        def tree_writer(path, name, model, bundling):
            self.assertFalse(bundling)
            tree_calls.append(name)
            self.assertAlmostEqual(model.x.value, result['first_stage'][0])
            sputils.scenario_tree_solution_writer(path, name, model, bundling)
        wheel.write_first_stage_solution(directory+'/first.csv', root_writer)
        wheel.write_tree_solution(directory+'/tree', tree_writer)
        wheel.write_tree_solution(directory+'/default_tree')
        wheel.write_tree_nonants(directory+'/nonants.csv')
        self.assertEqual(sum(MPI.COMM_WORLD.allgather(len(root_calls))), 1)
        written = [s for group in MPI.COMM_WORLD.allgather(tree_calls) for s in group]
        self.assertEqual(sorted(written), sorted(names))
        MPI.COMM_WORLD.Barrier()
        if MPI.COMM_WORLD.rank == 0:
            self.assertTrue(Path(directory, 'first.csv').exists())
            self.assertIn('ROOT, x,', Path(directory, 'nonants.csv').read_text())
            self.assertEqual(sorted(p.stem for p in Path(directory, 'tree').glob('*.csv')), sorted(names))
            for path in Path(directory, 'default_tree').glob('*.csv'):
                contents = path.read_text()
                self.assertNotIn('_mpisppy_l1_', contents)
                self.assertNotIn('_mpisppy_lshaped_fix_rhs', contents)

    def test_standard_output(self):
        self.check_output()

    def test_incomplete_recourse_default_output(self):
        self.check_output(incomplete=True)

    def test_empty_worker(self):
        self.check_output(names=('low',))

    def test_maximization(self):
        self.check_output(maximizing=True)

    def test_embedded_and_all_embedded(self):
        for embedded in (('low',), NAMES):
            with self.subTest(embedded=embedded):
                self.check_output(embedded=embedded)

    def test_explicit_embedded(self):
        self.check_output(embedded=('low',), explicit=True)

    def test_persistent_output(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        self.check_output(solver='xpress_persistent')

    def test_no_incumbent_has_no_winner_or_callbacks(self):
        called = []
        hub, spokes = lshaped_cylinders(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', max_iter=0),
            scenario_denouement=lambda *args: called.append(args))
        wheel = WheelSpinner(hub, spokes)
        wheel.spin()
        self.assertEqual(called, [])
        self.assertFalse(wheel.spcomm.opt.load_best_solution())
        self.assertIsNone(wheel._solution_writer())

    def test_generic_application_writers(self):
        written = []
        directory = MPI.COMM_WORLD.bcast(tempfile.mkdtemp() if MPI.COMM_WORLD.rank == 0 else None)
        cfg = configuration()
        cfg.solution_base_name = directory+'/solution'
        def tree_writer(path, name, model, bundling):
            written.append(name)
        module = SimpleNamespace(scenario_names_creator=lambda count: NAMES,
                                 tree_solution_writer=tree_writer)
        wheel = do_decomp(module, cfg, scenario, {}, None)
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        self.assertEqual(sorted(s for group in MPI.COMM_WORLD.allgather(written) for s in group), sorted(NAMES))

    def abort_incomplete_embedded_mapping_on_output(self):
        def master_creator():
            descriptor = explicit_embedded_master(embedded_scenarios=('low',))
            del descriptor.scenario_solution_variables['low']['y']
            return descriptor
        hub, spokes = lshaped_cylinders(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', max_iter=40),
            root_scenarios=('low',), master_creator=master_creator)
        wheel = WheelSpinner(hub, spokes)
        wheel.spin()
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        directory = MPI.COMM_WORLD.bcast(tempfile.mkdtemp() if MPI.COMM_WORLD.rank == 0 else None)
        wheel.write_tree_solution(directory)
