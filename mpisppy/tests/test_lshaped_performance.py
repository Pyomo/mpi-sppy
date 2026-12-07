"""Structural regressions for large-coordinate L-shaped evaluations."""

import gc
import random
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from mpisppy import MPI
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus
from mpisppy.utils.lshaped.master import (
    InferredMasterBuilder,
    MasterBuildContext,
    MasterSolverState,
)
from mpisppy.utils.lshaped.numeric import NumericChunkSender, NumericCodec
from mpisppy.utils.lshaped.prepare import scenario_metadata
from mpisppy.utils.lshaped.protocol import (
    LShapedProtocolError,
    MasterCandidate,
    transport_sizes,
)


class TestPersistentFixingRows(unittest.TestCase):
    def check_solver(self, solver_name):
        solver = pyo.SolverFactory(solver_name)
        if not solver.available(exception_flag=False):
            self.skipTest(f'{solver_name} unavailable')
        # APPSI's legacy wrapper has no name; object-based registration
        # requires one (string-based registration supplies it directly).
        if not hasattr(solver, 'name'):
            solver.name = solver_name
        if solver_name.startswith('xpress'):
            solver.options['threads'] = 1
        root = pyo.ConcreteModel()
        root.x = pyo.Var(range(2))
        m = pyo.ConcreteModel()
        m.x = pyo.Var(range(2))
        m.y = pyo.Var(domain=pyo.NonNegativeReals, bounds=(0, 2))
        m.fixed_recourse = pyo.Var(domain=pyo.UnitInterval, initialize=.5)
        m.fixed_recourse.fix()
        m.demand = pyo.Constraint(expr=m.x[1] + m.y + m.fixed_recourse >= 3.5)
        m.obj = pyo.Objective(expr=2*m.y)
        oracle = StandardL1CutGenerator()
        oracle.set_input(list(root.x.values()), comm=MPI.COMM_SELF)
        oracle.set_scenarios(('s',))
        kwargs = {}
        if solver_name.endswith('_persistent'):
            original = solver.set_instance
            def register(model, **options):
                self.assertTrue(all(not v.fixed for v in model._mpisppy_lshaped_fix_rhs.values()))
                return original(model, **options)
            kwargs = {'new': register}
        from contextlib import nullcontext
        registration = patch.object(solver, 'set_instance', **kwargs) if kwargs else nullcontext()
        with registration:
            oracle.add_subproblem(lambda **kw: (m, pyo.ComponentMap(zip(root.x.values(), m.x.values()))),
                                  {'scenario_name': 's'}, None, subproblem_solver=solver)
        rows = tuple(m._mpisppy_lshaped_fix_cons.values())
        data = oracle.subproblem_data[0]
        self.assertIs(m.y.domain, pyo.NonNegativeReals)
        self.assertEqual(m.y.bounds, (0, 2))
        self.assertIs(m.fixed_recourse.domain, pyo.UnitInterval)
        self.assertEqual(m.fixed_recourse.bounds, (0, 1))
        self.assertTrue(m.fixed_recourse.fixed)
        self.assertFalse(hasattr(m, '_mpisppy_lshaped_bound_cons'))
        self.assertEqual(len(list(m.component_data_objects(pyo.Constraint, active=True))), 3)
        self.assertIsNone(data.l1_subproblem)
        results = []
        # Permit one structural conversion, then require pure bound/objective
        # updates for repeated feasible and infeasible evaluations.
        from contextlib import ExitStack
        with ExitStack() as stack:
            stack.enter_context(patch.object(m, 'clone', side_effect=AssertionError('clone')))
            if solver_name.endswith('_persistent'):
                stack.enter_context(patch.object(solver, 'set_instance',
                    side_effect=AssertionError('re-registration')))
            for cid, x in enumerate((1., 4., 0., 2., 0.), 1):
                evaluation = oracle.evaluate_scenario(0, cid, (17., x), save_solution=True)
                results.append(evaluation)
                self.assertEqual(tuple(m._mpisppy_lshaped_fix_cons.values()), rows)
                self.assertTrue(m.fixed_recourse.fixed)
                if cid < 3:
                    self.assertIsNone(data.l1_subproblem)
                    self.assertEqual(m.y.bounds, (0, 2))
                else:
                    self.assertIs(data.l1_subproblem, m)
                    self.assertIs(data.l1_solver, solver)
                    self.assertTrue(m._lshaped_elasticized)
                    self.assertEqual(m.y.bounds, (0, 2))
                    self.assertEqual(m._mpisppy_l1_z.bounds, (0, None))
                    self.assertFalse(m._mpisppy_l1_z.fixed)
                    self.assertTrue(m.obj.active)
                    self.assertFalse(m._mpisppy_l1_obj.active)
                if evaluation.status == EvaluationStatus.OPTIMAL:
                    self.assertAlmostEqual(evaluation.objective, 2*max(0., 3-x))
                    self.assertNotIn('ROOT:0', evaluation.cut.variable_ids)
                    self.assertEqual(set(dict(evaluation.solution)),
                                     {'x[0]', 'x[1]', 'y', 'fixed_recourse'})
                    if solver_name.endswith('_persistent'):
                        self.assertEqual(set(map(id, m.dual)), set(map(id, rows)))
                else:
                    self.assertEqual(evaluation.status, EvaluationStatus.INFEASIBLE)
                for feasible in (1., 2., 4.):
                    self.assertLessEqual(evaluation.cut.violation(
                        {'ROOT:0': -19., 'ROOT:1': feasible},
                        {'s': 2*max(0., 3-feasible)}), 1e-7)
                if cid == 3:
                    self.assertIs(m.y.domain, pyo.NonNegativeReals)
                    self.assertEqual(m.fixed_recourse.value, .5)
                    self.assertEqual(m.fixed_recourse.bounds, (0, 1))
                    self.assertFalse(hasattr(m, '_mpisppy_lshaped_bound_cons'))
                    self.assertEqual(len(m._mpisppy_l1_cons), 1)
                    if solver_name.endswith('_persistent'):
                        for name in ('add_constraint', 'remove_constraint', 'add_var', 'add_column'):
                            stack.enter_context(patch.object(solver, name,
                                side_effect=AssertionError('repeated structural update')))
        self.assertEqual(results[1].cut.coefficients, ())
        self.assertEqual(dict(results[0].solution)['y'], 2.)

    def test_gurobi_persistent(self):
        self.check_solver('gurobi_persistent')

    def test_cplex_persistent(self):
        self.check_solver('cplex_persistent')

    def test_xpress_persistent(self):
        self.check_solver('xpress_persistent')

    def test_highs(self):
        self.check_solver('highs')

    def test_appsi_highs(self):
        self.check_solver('appsi_highs')

    def test_xpress_direct(self):
        self.check_solver('xpress_direct')

    def test_glpk(self):
        self.check_solver('glpk')

    def test_legacy_adapter_preserves_sparse_coordinate_positions(self):
        root = pyo.ConcreteModel()
        root.x = pyo.Var(range(2), initialize=1.)
        root.eta = pyo.Var(['s'], initialize=0.)
        m = pyo.ConcreteModel()
        m.x = pyo.Var(range(2))
        m.y = pyo.Var(domain=pyo.NonNegativeReals)
        m.row = pyo.Constraint(expr=m.x[1] + m.y >= 3.)
        m.obj = pyo.Objective(expr=2*m.y)
        oracle = StandardL1CutGenerator()
        oracle.set_input(list(root.x.values()), comm=MPI.COMM_SELF)
        oracle.set_ls(SimpleNamespace(root=root))
        oracle.add_subproblem(lambda **kw: (m, pyo.ComponentMap(zip(root.x.values(), m.x.values()))),
                              {'scenario_name': 's'}, root.eta['s'], subproblem_solver='highs')
        row, = oracle.generate_cut()
        self.assertGreater(pyo.value(row.body-row.upper), 0.)
        root.x[0].set_value(-100.)
        root.x[1].set_value(3.)
        self.assertLessEqual(pyo.value(row.body-row.upper), 1e-8)
        self.assertNotIn(id(root.x[0]), {id(v) for v in identify_variables(row.body)})


class TestScaleRepresentation(unittest.TestCase):
    def test_inferred_master_releases_deleted_recourse_graph(self):
        refs = []
        def creator(name):
            m = pyo.ConcreteModel()
            m.x = pyo.Var(bounds=(0, 10))
            m.y = pyo.Var(domain=pyo.NonNegativeReals)
            m.rec = pyo.Constraint(expr=m.x + m.y >= 1)
            m.obj = pyo.Objective(expr=m.x + 3*m.y)
            sputils.attach_root_node(m, m.x, [m.x])
            scenario_metadata(m, 1)
            refs.extend((weakref.ref(m.y), weakref.ref(m.rec)))
            return m
        context = MasterBuildContext(('s',), ('ROOT:0',), {'s': 0.}, (), True, 0.)
        descriptor = InferredMasterBuilder(creator, {}, context).build()
        gc.collect()
        self.assertFalse(hasattr(descriptor.model, '_lshaped_startup_structure'))
        self.assertFalse(hasattr(descriptor.model, '_lshaped_prepared_objective_repn'))
        # Pyomo's global variable visitor can retain the last visited variables;
        # the detached recourse row/expression graph must be released.
        self.assertIsNone(refs[1]())
        state = MasterSolverState(descriptor, 'highs')
        row = state.install_cut(CutRecord('zero', 's', 1, 2., ('ROOT:0',), (0.,), (('s', -1.),)))
        self.assertEqual(list(identify_variables(row.body)), [descriptor.eta_variables['s']])

    def test_default_transport_fits_40000_coordinate_nine_scenario_batch(self):
        n = 40000
        rng = random.Random(13)
        ids = tuple(f'ROOT:{i}' for i in range(n))
        scenarios = tuple(f's{i}' for i in range(9))
        context = MasterBuildContext(scenarios, ids, dict.fromkeys(scenarios, 0.), (), True, 0.)
        point = tuple(rng.random() for _ in ids)
        coefs = tuple(2*rng.random()-1 for _ in ids)
        cuts = tuple(CutRecord(f'{s}:1', s, 1, .5, ids, coefs, ((s, -1.),), point)
                     for s in scenarios)
        candidate = MasterCandidate(1, point, tuple(0. for _ in scenarios))
        codec = NumericCodec(context)
        words, limit = transport_sizes(context, {})
        sender = NumericChunkSender((1, 2, 3, 4), words, limit)
        sender.queue(codec.pack_cuts(cuts, candidate))
        self.assertLess(sender.pending.nbytes, 9*n*8+4096)
        self.assertLessEqual(sender.pending.nbytes, limit)
        self.assertLessEqual(sender.pending.size, 9*words)
        self.assertEqual(codec.unpack_cuts(sender.pending, candidate), cuts)
        self.assertEqual(transport_sizes(context, {'payload_words': 7, 'max_message_bytes': 11}), (7, 11))
        larger = transport_sizes(context, {'cuts_per_chunk': 2, 'max_cuts_per_message': 20})
        self.assertGreater(larger[0], words)
        self.assertGreater(larger[1], limit)
        with self.assertRaises(LShapedProtocolError):
            transport_sizes(context, {'cuts_per_chunk': 0})


if __name__ == '__main__':
    unittest.main()
