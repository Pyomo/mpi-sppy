"""Shared solver services, certified gaps, and collective runtime reporting."""
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
from mpisppy.cylinders.spcommunicator import SPCommunicator
from mpisppy.extensions.extension import Extension
from mpisppy.opt.lshaped_driver import Coordinator
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_lshaped_integration import configuration
from mpisppy.tests.test_lshaped_stabilization_mpi import scenario
from mpisppy.utils import cfg_vanilla, sputils
from mpisppy.utils.lshaped.master import MasterDescriptor, MasterSolverState


class TestSharedGaps(unittest.TestCase):
    def test_crossed_bounds_trigger_shared_hub_gap_stop(self):
        for minimizing in (True, False):
            for options in ({'abs_gap': -1.}, {'rel_gap': -1e-12},
                            {'abs_gap': 0., 'rel_gap': 0.}):
                with self.subTest(minimizing=minimizing, options=options):
                    owner = SimpleNamespace(is_minimizing=minimizing, options=options)
                    sign = 1 if minimizing else -1
                    hub = SimpleNamespace(opt=owner, options=options,
                        BestInnerBound=sign*1e8, BestOuterBound=sign*(1e8+2.))
                    hub.compute_gaps = lambda: SPCommunicator.compute_gaps(hub)
                    self.assertTrue(LShapedCutHub.determine_termination(hub, screen_trace=False))
                    # Ordered bounds must continue until a gap or stall limit is met.
                    hub.BestOuterBound = sign*(1e8-2.)
                    self.assertFalse(LShapedCutHub.determine_termination(hub, screen_trace=False))
                    options['max_stalled_iters'] = 1
                    hub.last_inner_bound, hub.last_outer_bound = hub.BestInnerBound, hub.BestOuterBound
                    hub.stalled_iter_cnt = 0
                    self.assertTrue(LShapedCutHub.determine_termination(hub, screen_trace=False))

    def test_original_sense_zero_crossing_and_missing_bounds(self):
        for inner, outer, minimizing, expected in (
                (2., 1., True, (1., .5)), (-2., -1., False, (1., .5)),
                (1e-7, 0., True, (1e-7, 1.)), (-1e-7, 0., False, (1e-7, 1.)),
                (1., -1., True, (2., 2.)), (0., 0., True, (0., 0.)),
                (math.inf, -math.inf, True, (math.inf, math.inf)),
                (-math.inf, math.inf, False, (math.inf, math.inf))):
            with self.subTest(inner=inner, outer=outer, minimizing=minimizing):
                self.assertEqual(sputils.bound_gaps(inner, outer, minimizing), expected)
                hub = SimpleNamespace(BestInnerBound=inner, BestOuterBound=outer,
                                      opt=SimpleNamespace(is_minimizing=minimizing))
                self.assertEqual(SPCommunicator.compute_gaps(hub), expected)

    def test_lshaped_uses_relative_scale_without_weakening_certificate(self):
        for minimizing in (True, False):
            coord = Coordinator(SimpleNamespace(is_minimizing=minimizing,
                options={'abs_gap': 0., 'rel_gap': .01,
                         'initial_outer_bound': 0.}))
            coord.upper = 1e-7
            self.assertFalse(coord.gap_met())  # Previously max(1, |UB|) accepted.
            coord.lower = .999e-7
            self.assertTrue(coord.gap_met())
            coord.lower = 1.
            with self.assertRaisesRegex(RuntimeError, 'contradicts'):
                coord.gap_met()


class TestMasterSolverServices(unittest.TestCase):
    def test_layers_native_translation_temporary_overrides_and_logs(self):
        for name in ('highs', 'xpress_persistent'):
            if not pyo.SolverFactory(name).available(exception_flag=False):
                continue
            with self.subTest(solver=name), tempfile.TemporaryDirectory() as directory:
                model = pyo.ConcreteModel()
                model.x = pyo.Var(bounds=(0., 2.))
                model.row = pyo.Constraint(expr=model.x >= 1.)
                model.obj = pyo.Objective(expr=model.x)
                descriptor = MasterDescriptor(model, {'ROOT:0': model.x}, {},
                                              actual_cost=lambda: pyo.value(model.x))
                defaults = {'mipgap': .1}
                # HiGHS keeps a process-global scheduler that earlier tests may
                # have initialized at another size. Exercise the native thread
                # control on Xpress; do not reconfigure that shared scheduler.
                if name.startswith('xpress'):
                    defaults['threads'] = 1
                state = MasterSolverState(descriptor, name, defaults,
                    solver_options_layers=[sputils.solver_options_layer('iterk', {'mipgap': .02})],
                    solver_log_dir=directory)
                solver_id = id(state.solver)
                key = 'miprelstop' if name.startswith('xpress') else 'mip_rel_gap'
                self.assertEqual(state.solver.options[key], .1)
                self.assertNotIn('mipgap', state.solver.options)
                state.iteration = 2
                result = state.solve(load_solutions=False, solver_options={'mipgap': .005})
                self.assertEqual(result.solver.termination_condition, pyo.TerminationCondition.optimal)
                self.assertEqual(state.solver.options[key], .005)
                state.solve(load_solutions=False)
                self.assertEqual(state.solver.options[key], .02)
                self.assertEqual(id(state.solver), solver_id)
                if state.persistent:
                    self.assertAlmostEqual(state.solver._solver_model.controls.miprelstop, .02)
                logs = sorted(Path(directory).glob('lshaped_master_*.log'))
                self.assertEqual(len(logs), 2)
                self.assertTrue(all(log.stat().st_size for log in logs))


class RuntimeObserver(Extension):
    def __init__(self, opt):
        super().__init__(opt)
        self.solves = []
        self.syncs = []

    def solve_subproblem(self, model, solve, **kwargs):
        result = solve()
        solver = model._solver_plugin
        key = 'miprelstop' if self.opt.options['sp_solver'].startswith('xpress') else 'mip_rel_gap'
        self.solves.append((self.opt._lshaped_iteration, solver.options[key], id(solver)))
        return result

    def sync_with_spokes(self):
        self.opt.mpicomm.Barrier()
        self.syncs.append((self.opt.spcomm.current_iteration(), self.opt._evaluation_ids[-1]))


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestRuntimeMPI(unittest.TestCase):
    def run_case(self, solver_name, *, embedded=False, hub_only=False, display_progress=False):
        comm = MPI.COMM_WORLD
        directory = tempfile.mkdtemp() if comm.rank == 0 else None
        directory = comm.bcast(directory, root=0)
        cfg = configuration()
        cfg.solver_name = solver_name
        cfg.max_solver_threads = 1 if solver_name.startswith('xpress') else None
        cfg.lshaped_stabilization = not embedded
        cfg.lshaped_master_iter0_mipgap = .1
        cfg.lshaped_master_iterk_mipgap = .02
        cfg.lshaped_subproblem_iter0_mipgap = .03
        cfg.lshaped_subproblem_iterk_mipgap = .04
        cfg.solver_log_dir = str(Path(directory) / 'logs')
        cfg.hub_only_solver_logs = hub_only
        cfg.display_progress = display_progress
        hub = cfg_vanilla.lshaped_hub(cfg, scenario, None, ('a', 'b'),
            root_scenarios=('a',) if embedded else (),
            extensions=None if embedded else RuntimeObserver)
        # Flat Python dictionaries supply defaults beneath configured layers.
        hub['opt_kwargs']['options']['sp_solver_options'] = {'mipgap': .5}
        wheel = WheelSpinner(hub, [])
        traces, master_solves, termination_checks = [], [], []
        trace_bounds = []
        solve = MasterSolverState.solve
        determine_termination = LShapedCutHub.determine_termination

        def observe_solve(state, **kwargs):
            result = solve(state, **kwargs)
            master_solves.append((state.iteration, state.evaluating_policy,
                                  id(state.solver), bool(kwargs.get('solver_options'))))
            return result

        def observe_termination(hub, **kwargs):
            termination_checks.append(hub.current_iteration())
            return determine_termination(hub, **kwargs)

        def observe_trace(hub):
            traces.append(hub.current_iteration())
            trace_bounds.append((hub.BestInnerBound, hub.BestOuterBound))
            hub.clear_latest_chars()  # Same source-marker reset as screen_trace.

        try:
            with patch.object(LShapedCutHub, 'screen_trace', observe_trace), \
                 patch.object(MasterSolverState, 'solve', observe_solve):
                with patch.object(LShapedCutHub, 'determine_termination', observe_termination):
                    wheel.spin()
            self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
            if comm.rank < 2:
                owner = wheel.spcomm.opt
                if not embedded:
                    observer = owner.extobject
                    self.assertEqual(len(observer.syncs), len(owner._evaluation_ids))
                    self.assertEqual(observer.syncs[-1][0], wheel.spcomm.result['iterations'])
                    self.assertTrue(any(candidate > iteration for iteration, candidate in observer.syncs))
                    for iteration, gap, _ in observer.solves:
                        self.assertEqual(gap, .03 if iteration == 0 else .04)
                    self.assertEqual(len({identity for _, _, identity in observer.solves}), 1)
                if comm.rank == 0:
                    self.assertEqual(traces[0], 0)
                    self.assertEqual(traces[-1], wheel.spcomm.result['iterations'])
                    self.assertTrue(set(range(wheel.spcomm.result['iterations']+1)) <= set(traces))
                    self.assertLessEqual(len(traces), len(owner._evaluation_ids) + 2)
                    # Initial and final reporting always print. Other repeated iteration
                    # numbers require an improved primal or dual bound.
                    for index in range(1, len(traces)-1):
                        if traces[index] == traces[index-1]:
                            self.assertNotEqual(trace_bounds[index], trace_bounds[index-1])
                self.assertEqual(termination_checks, list(range(1, wheel.spcomm.result['iterations']+1)))
            else:
                self.assertEqual(len({identity for _, _, identity, _ in master_solves}), 1)
                ordinary = [iteration for iteration, policy, _, auxiliary in master_solves
                            if not policy and not auxiliary]
                self.assertEqual(ordinary, list(range(1, len(ordinary)+1)))
            comm.Barrier()
            if comm.rank == 0:
                files = list(Path(cfg.solver_log_dir).glob('*.log'))
                self.assertTrue(files)
                self.assertEqual(any(p.name.startswith('lshaped_master_') for p in files), not hub_only)
                if embedded and hub_only:
                    self.assertFalse(any(p.name.startswith('a_') for p in files))
        finally:
            comm.Barrier()
            if comm.rank == 0:
                shutil.rmtree(directory)

    def test_shared_highs_services(self):
        for display_progress in (False, True):
            with self.subTest(display_progress=display_progress):
                self.run_case('highs', display_progress=display_progress)

    def test_shared_xpress_persistent_services(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        self.run_case('xpress_persistent')

    def test_hub_only_logs_exclude_embedded_master_startup(self):
        self.run_case('highs', embedded=True, hub_only=True)
