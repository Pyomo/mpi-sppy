"""Standard distributed presolve before L-shaped model splitting."""
import unittest
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.extensions.extension import Extension
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_lshaped_integration import configuration
from mpisppy.utils import cfg_vanilla, sputils
from mpisppy.utils.lshaped.prepare import lshaped_cylinders


def scenario(name, maximizing=False, infeasible=False):
    m = pyo.ConcreteModel(name=name)
    m.x = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, 10))
    m.z = pyo.Var(bounds=(0, 10))
    m.y = pyo.Var(bounds=(0, 10))
    m.recourse = pyo.Constraint(expr=m.y >= 1)
    if name == 'a':
        m.lower = pyo.Constraint(expr=m.x >= 2)
        m.upper = pyo.Constraint(expr=m.x <= (1 if infeasible else 2))
    else:
        m.propagate = pyo.Constraint(expr=m.z <= m.x)
    sign = -1 if maximizing else 1
    m.cost = pyo.Objective(expr=sign*(-m.x-m.z+m.y),
                           sense=pyo.maximize if maximizing else pyo.minimize)
    sputils.attach_root_node(m, sign*(-m.x-m.z), [m.x, m.z])
    return m


class PresolveObserver(Extension):
    def __init__(self, opt):
        super().__init__(opt)
        self.original_comm = opt.mpicomm
        self.solvers = {}

    def pre_iter0(self):
        assert self.opt.options['presolve']
        for m in self.opt.local_scenarios.values():
            m.application_row = pyo.Constraint(expr=m.z >= 1)

    def iter0_post_solver_creation(self):
        assert self.opt.mpicomm is self.original_comm
        for m in self.opt.local_scenarios.values():
            assert m.x.bounds == (2., 2.)
            assert m.z.bounds == (1., 2.)

    def solve_subproblem(self, model, solve, **kwargs):
        self.solvers.setdefault(model.name, set()).add(id(model._solver_plugin))
        return solve()


class TestPresolveOptions(unittest.TestCase):
    def test_standard_obbt_options_follow_subproblem_role(self):
        cfg = configuration()
        cfg.presolve = True
        cfg.obbt = True
        cfg.full_obbt = True
        cfg.lshaped_subproblem_solver_name = 'xpress_persistent'
        opts = cfg_vanilla.lshaped_runtime_options(cfg)
        self.assertTrue(opts['presolve'])
        self.assertEqual(opts['presolve_options']['obbt_options']['solver_name'], 'xpress_persistent')
        cfg.obbt_solver = 'highs'
        cfg.obbt_solver_options = 'mip_rel_gap=0'
        opts = cfg_vanilla.lshaped_runtime_options(cfg)
        self.assertTrue(opts['presolve_options']['obbt'])
        self.assertFalse(opts['presolve_options']['obbt_options']['nonant_variables_only'])
        self.assertEqual(opts['presolve_options']['obbt_options']['solver_name'], 'highs')
        self.assertEqual(opts['presolve_options']['obbt_options']['solver_options'], {'mip_rel_gap': 0})


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestPresolveMPI(unittest.TestCase):
    def run_wheel(self, *, names=('a', 'b'), embedded=(), maximizing=False,
                  extensions=None, solver='highs', obbt=False, infeasible=False):
        options = dict(root_solver=solver, sp_solver=solver, presolve=True,
                       max_iter=20, lp_max_iter=0, synchronous_stabilization=False,
                       abs_gap=1e-7, rel_gap=0., verbose=False)
        if obbt:
            options['presolve_options'] = {'obbt': True, 'obbt_options': {
                'solver_name': 'xpress_direct', 'nonant_variables_only': False}}
        hub, spokes = lshaped_cylinders(names, scenario, options,
            scenario_creator_kwargs={'maximizing': maximizing, 'infeasible': infeasible},
            root_scenarios=embedded, extensions=extensions)
        wheel = WheelSpinner(hub, spokes)
        wheel.spin()
        return wheel

    def test_bound_agreement_includes_embedded_and_empty_owners(self):
        for embedded in ((), ('b',), ('a', 'b')):
            for maximizing in (False, True):
                with self.subTest(embedded=embedded, maximizing=maximizing):
                    wheel = self.run_wheel(embedded=embedded, maximizing=maximizing)
                    self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
                    self.assertEqual(wheel.spcomm.opt.context.first_stage_bounds, ((2., 2.), (0., 2.)))
                    self.assertAlmostEqual(wheel.spcomm.result['inner_bound'], 3. if maximizing else -3.)

    def test_empty_hub_worker(self):
        wheel = self.run_wheel(names=('a',))
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        self.assertAlmostEqual(wheel.spcomm.result['inner_bound'], -11.)
        if wheel.global_rank == 1:
            self.assertEqual(wheel.spcomm.opt.local_scenarios, {})

    def test_presolve_application_rows_and_persistent_reuse(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        wheel = self.run_wheel(extensions=PresolveObserver, solver='xpress_persistent')
        self.assertEqual(wheel.spcomm.opt.context.first_stage_bounds, ((2., 2.), (1., 2.)))
        if wheel.on_hub():
            self.assertTrue(all(len(ids) == 1 for ids in wheel.spcomm.opt.extobject.solvers.values()))

    def test_optional_full_obbt(self):
        if not pyo.SolverFactory('xpress_direct').available(exception_flag=False):
            self.skipTest('Xpress direct unavailable for Pyomo OBBT helper')
        wheel = self.run_wheel(obbt=True)
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        self.assertAlmostEqual(wheel.spcomm.result['inner_bound'], -3.)

    def test_presolve_infeasible_is_global_result(self):
        for embedded in ((), ('a',)):
            with self.subTest(embedded=embedded):
                wheel = self.run_wheel(infeasible=True, embedded=embedded)
                self.assertEqual(wheel.spcomm.result['termination'], 'infeasible')
                self.assertIsNone(wheel.spcomm.result['inner_bound'])

    def abort_local_presolve_failure(self):
        # Inject inside local FBBT work, before its next global reconciliation.
        from pyomo.contrib.appsi.fbbt import IntervalTightener
        real = IntervalTightener.perform_fbbt
        def broken(it, model, *args, **kwargs):
            if model.name == 'a':
                raise ArithmeticError('presolve application failure')
            return real(it, model, *args, **kwargs)
        with patch.object(IntervalTightener, 'perform_fbbt', broken):
            self.run_wheel()
