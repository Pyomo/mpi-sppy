"""Run with three MPI ranks; exercise real extension-managed constraint generation."""
import unittest
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.extensions.extension import Extension, MultiExtension
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.spopt import SPOpt
from mpisppy.utils import sputils


def lazy_scenario(name):
    m = pyo.ConcreteModel(name=name)
    m.x = pyo.Var(bounds=(0, 3))
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.obj = pyo.Objective(expr=2*m.x + 3*m.y)
    m.lazy_rows = pyo.ConstraintList()
    m.demand = 1 if name == 'low' else 3
    sputils.attach_root_node(m, 2*m.x, [m.x])
    return m


class LazyRows(Extension):
    instances = []

    def __init__(self, opt):
        super().__init__(opt)
        assert isinstance(opt, SPOpt)
        self.comm = opt.mpicomm  # Must remain valid through startup and wheel.
        self.calls = []
        self.events = []
        self.instances.append(self)

    def pre_iter0(self):
        self.events.append('pre_iter0')

    def iter0_post_solver_creation(self):
        self.events.append('solvers')
        assert all(hasattr(m, '_solver_plugin') for m in self.opt.local_scenarios.values())

    def pre_solve_loop(self):
        self.comm.Barrier()

    def post_iter0(self):
        self.events.append('post_iter0')

    def setup_hub(self):
        self.events.append('hub')

    def post_everything(self):
        self.events.append('finished')

    def solve_subproblem(self, subproblem, subproblem_solve, *, outer_bound_only=False):
        assert not outer_bound_only
        attempts = 0
        while True:
            result = subproblem_solve()
            attempts += 1
            if not result.solution_available:
                return result
            x, y, demand = subproblem.x.value, subproblem.y.value, subproblem.demand
            # First row is discovered in WS; the second can first be violated
            # at xbar. The reduced model's first optimum is not a certificate.
            multiplier = next((a for a in (1, 2) if y < a*(demand-x)-1e-7), None)
            if multiplier is None:
                self.calls.append((subproblem._mpisppy_data.lshaped_phase, attempts,
                                   id(subproblem._solver_plugin)))
                return result
            row = subproblem.lazy_rows.add(subproblem.y >= multiplier*(demand-subproblem.x))
            if sputils.is_persistent(subproblem._solver_plugin):
                subproblem._solver_plugin.add_constraint(row)
            assert attempts < 4


class BrokenRows(LazyRows):
    def solve_subproblem(self, subproblem, subproblem_solve, **kwargs):
        if subproblem.name == 'high':
            raise RuntimeError('application separation failed')
        return super().solve_subproblem(subproblem, subproblem_solve, **kwargs)


class LocalScenarioRows(LazyRows):
    def __init__(self, opt):
        super().__init__(opt)
        self.template = next(iter(opt.local_scenarios.values()))


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestLShapedExtensions(unittest.TestCase):
    def test_spopt_adoption_with_empty_ranks_and_variable_probabilities(self):
        models = {'low': lazy_scenario('low')} if MPI.COMM_WORLD.rank == 0 else {}
        owner = SPOpt({}, ('low',), None, local_scenarios=models,
            variable_probability=lambda m: [(id(m.x), 1.)])
        self.assertEqual(owner._rank_slices, [[0], [], []])
        if models:
            self.assertIs(owner.local_scenarios['low'], models['low'])

    def run_case(self, solver, names=('low', 'high'), extension=LazyRows):
        LazyRows.instances.clear()
        calls = []
        original = SPOpt.solve_one
        def observed(owner, *args, **kwargs):
            calls.append(args[1])
            self.assertFalse(kwargs['update_objective'])
            return original(owner, *args, **kwargs)
        with patch.object(SPOpt, 'solve_one', observed):
            result = solve_lshaped(names, lazy_scenario,
                dict(root_solver=solver, sp_solver=solver, max_iter=40,
                     abs_gap=1e-7, rel_gap=0., synchronous_stabilization=False,
                     root_solver_options={'threads': 1} if solver.startswith('xpress') else {},
                     sp_solver_options={'threads': 1} if solver.startswith('xpress') else {}),
                extensions=MultiExtension, extension_kwargs={'ext_classes': [extension]})
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6. if len(names)==2 else 2.)
        self.assertAlmostEqual(result.inner_bound, result.outer_bound)
        self.assertEqual(MPI.COMM_WORLD.allgather(len(LazyRows.instances)), [1, 1, 0])
        if MPI.COMM_WORLD.rank < 2:
            ext = LazyRows.instances[0]
            self.assertEqual(ext.events[:3], ['pre_iter0', 'solvers', 'post_iter0'])
            self.assertEqual(ext.events[-2:], ['hub', 'finished'])
            self.assertEqual(len(calls), len(ext.calls))
            if ext.calls:
                self.assertTrue(any(n > 1 for _, n, _ in ext.calls))
                self.assertEqual(len({solver_id for _, _, solver_id in ext.calls}), 1)
            if len(names)==2 and MPI.COMM_WORLD.rank == 1:
                self.assertTrue(any(phase=='recourse' and n>1 for phase,n,_ in ext.calls))

    def test_constraint_generation_nonpersistent(self):
        self.run_case('highs')

    def test_extension_constructor_requires_local_scenario(self):
        self.run_case('highs', extension=LocalScenarioRows)

    def test_constraint_generation_legacy_persistent(self):
        solver = pyo.SolverFactory('xpress_persistent')
        if not solver.available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        self.run_case('xpress_persistent')

    def test_extension_with_empty_worker(self):
        self.run_case('highs', names=('low',))

    def abort_extension_failure(self):
        solve_lshaped(('low', 'high'), lazy_scenario,
            dict(root_solver='highs', sp_solver='highs'), extensions=BrokenRows)

    def test_embedded_extensions_require_master_integration(self):
        with self.assertRaisesRegex(ValueError, 'master-side separation'):
            solve_lshaped(('low', 'high'), lazy_scenario,
                dict(root_solver='highs', sp_solver='highs'),
                root_scenarios=('low',), extensions=LazyRows)
