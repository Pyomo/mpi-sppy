"""Shared solver services, certified gaps, and collective runtime reporting."""
import io
import math
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
from mpisppy.cylinders.spcommunicator import SPCommunicator
from mpisppy.extensions.extension import Extension
from mpisppy.opt.lshaped_driver import (
    Coordinator,
    ScenarioCertificate,
    _publish_bounds,
    _report_evaluation,
)
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_lshaped_integration import configuration
from mpisppy.tests.test_lshaped_stabilization_mpi import scenario
from mpisppy.utils import cfg_vanilla, sputils
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.master import (
    MasterBuildContext,
    MasterDescriptor,
    MasterSolverState,
)
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.protocol import MasterCandidate


class TestSharedGaps(unittest.TestCase):
    def test_shared_hub_and_coordinator_compare_signed_gap_thresholds(self):
        for minimizing in (True, False):
            for absolute, relative, expected in (
                    (-.5, -1., False), (-.25, -1., True), (-.1, -1., True),
                    (-1., -.01, False), (-1., -.25/100.25, True), (-1., -.001, True),
                    (0., -1., True), (-1., 0., True)):
                options = dict(abs_gap=absolute, rel_gap=relative)
                with self.subTest(minimizing=minimizing, options=options):
                    owner = SimpleNamespace(is_minimizing=minimizing, options=options)
                    sign = 1 if minimizing else -1
                    hub = SimpleNamespace(opt=owner, options=options,
                        BestInnerBound=sign*100., BestOuterBound=sign*100.25)
                    hub.compute_gaps = lambda: SPCommunicator.compute_gaps(hub)
                    self.assertEqual(LShapedCutHub.determine_termination(hub, screen_trace=False), expected)
                    coord = Coordinator(owner)
                    coord.lower, coord.upper = 100.25, 100.
                    self.assertEqual(coord.gap_met(), expected)
                    # An open positive gap meets none of these thresholds.
                    hub.BestOuterBound = sign*99.
                    self.assertFalse(LShapedCutHub.determine_termination(hub, screen_trace=False))
                    options['max_stalled_iters'] = 1
                    hub.last_inner_bound, hub.last_outer_bound = hub.BestInnerBound, hub.BestOuterBound
                    hub.stalled_iter_cnt = 0
                    self.assertTrue(LShapedCutHub.determine_termination(hub, screen_trace=False))
                    # Negative thresholds must not mask the independent stall limit,
                    # including when the reported bounds have crossed.
                    hub.BestOuterBound = sign*100.25
                    hub.last_outer_bound = hub.BestOuterBound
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

    def test_lshaped_relative_gap_scale_and_crossing(self):
        for minimizing in (True, False):
            coord = Coordinator(SimpleNamespace(is_minimizing=minimizing,
                options={'abs_gap': 0., 'rel_gap': .01,
                         'initial_outer_bound': 0.}))
            coord.upper = 1e-7
            self.assertFalse(coord.gap_met())  # Previously max(1, |UB|) accepted.
            coord.lower = .999e-7
            self.assertTrue(coord.gap_met())
            coord.lower = 1.
            self.assertTrue(coord.gap_met())

    def test_coordinator_respects_gap_tolerances_without_changing_reported_bounds(self):
        for minimizing in (True, False):
            for tolerance in (0., -1.):
                with self.subTest(minimizing=minimizing, tolerance=tolerance):
                    coord = Coordinator(SimpleNamespace(is_minimizing=minimizing,
                        options={'abs_gap': tolerance, 'rel_gap': tolerance}))
                    coord.lower, coord.upper = 100.0005, 100.
                    coord.conclude(MasterCandidate(1, (0.,), (0.,), phase='lp'))
                    result = coord.as_dict()
                    self.assertEqual(result['termination'], 'optimal' if tolerance == 0. else None)
                    sign = 1 if minimizing else -1
                    self.assertEqual(result['outer_bound'], sign*100.0005)
                    self.assertEqual(result['inner_bound'], sign*100.)
                    absolute, relative = sputils.bound_gaps(
                        result['inner_bound'], result['outer_bound'], minimizing)
                    self.assertLess(absolute, 0.)
                    self.assertLess(relative, 0.)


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


class TestEvaluationReporting(unittest.TestCase):
    def test_incumbent_letters_survive_transport_and_mark_only_improvements(self):
        for minimizing in (False, True):
            for source, char in (('master', '*'), ('master_evaluation', '*'),
                                 ('stabilized_master', 'A'), ('rens', 'E'), ('rins', 'I'),
                                 ('local_search', 'L'), ('external', 'U'), ('file:policy.csv', 'U')):
                with self.subTest(minimizing=minimizing, source=source):
                    context = MasterBuildContext(('a',), ('x',), {'a': 0.}, (), minimizing, 0.)
                    owner = SimpleNamespace(options={}, is_minimizing=minimizing)
                    coordinator = Coordinator(owner)
                    coordinator.lower = 0.
                    candidate = MasterCandidate(1, (0.,), (0.,), master_cost=0., source=source)
                    codec = NumericCodec(context)
                    candidate = codec.unpack_candidate(codec.pack_candidate(candidate))
                    results = (ScenarioCertificate('a', 1, EvaluationStatus.OPTIMAL, 10.),)
                    coordinator.certify(candidate, results)
                    hub = LShapedCutHub.__new__(LShapedCutHub)
                    hub.opt, hub.options, hub.strata_rank = owner, {}, 0
                    hub.initialize_bound_values()
                    hub.clear_latest_chars()
                    _publish_bounds(hub, coordinator)
                    self.assertEqual(hub.latest_ib_char, char)
                    self.assertEqual(hub.latest_ob_char, '*')
                    self.assertEqual(hub.get_update_string(), '* ' + char)
                    hub.clear_latest_chars()
                    coordinator.certify(replace(candidate, candidate_id=2, source='external'),
                                        tuple(replace(r, candidate_id=2) for r in results))
                    _publish_bounds(hub, coordinator)
                    self.assertEqual(hub.get_update_string(), '   ')
                    self.assertEqual(coordinator.incumbent_source, source)

    def test_reports_only_current_metrics_and_active_worker_durations(self):
        candidate = MasterCandidate(7, (0.,), (0.,), phase='lp', source='master')
        diagnostics = {'lp_recourse': dict(candidate_id=7, positive_error=.25,
                       relative_error=.025, consecutive_rounds=2)}
        owner = SimpleNamespace(options={'display_progress': True, 'display_timing': True},
                                lshaped_diagnostics=diagnostics)
        hub = SimpleNamespace(opt=owner, global_rank=0)
        results = (ScenarioCertificate('a', 7, EvaluationStatus.OPTIMAL, 1.),
                   ScenarioCertificate('b', 7, EvaluationStatus.INFEASIBLE, None))
        output = io.StringIO()
        with redirect_stdout(output):
            _report_evaluation(hub, SimpleNamespace(iterations=3), candidate, results, (2, 1), (1., 3.))
        text = output.getvalue()
        self.assertIn('infeasible=1, optimal=1', text)
        self.assertIn('cuts selected: optimality=2, feasibility=1', text)
        self.assertIn('absolute=0.25, relative=0.025, consecutive acceptable rounds=2', text)
        self.assertIn('min=1.000, mean=2.000, max=3.000', text)
        diagnostics['lp_recourse']['candidate_id'] = 6
        output = io.StringIO()
        with redirect_stdout(output):
            _report_evaluation(hub, SimpleNamespace(iterations=3), candidate, (), (0, 0), ())
        self.assertNotIn('LP recourse error', output.getvalue())
        self.assertIn('no active recourse ranks', output.getvalue())
        hub.global_rank = 1
        with patch('mpisppy.opt.lshaped_driver.global_toc') as report:
            _report_evaluation(hub, None, candidate, results, None, None)
        report.assert_not_called()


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
    def run_case(self, solver_name, *, embedded=False, hub_only=False,
                 display_progress=False, display_timing=False, lp_max_iter=None):
        comm = MPI.COMM_WORLD
        directory = tempfile.mkdtemp() if comm.rank == 0 else None
        directory = comm.bcast(directory, root=0)
        cfg = configuration()
        cfg.solver_name = solver_name
        cfg.max_solver_threads = 1 if solver_name.startswith('xpress') else None
        cfg.lshaped_stabilization = not embedded
        cfg.lshaped_lp_max_iter = lp_max_iter
        cfg.lshaped_master_iter0_mipgap = .1
        cfg.lshaped_master_iterk_mipgap = .02
        cfg.lshaped_subproblem_iter0_mipgap = .03
        cfg.lshaped_subproblem_iterk_mipgap = .04
        cfg.solver_log_dir = str(Path(directory) / 'logs')
        cfg.hub_only_solver_logs = hub_only
        cfg.display_progress = display_progress
        cfg.display_timing = display_timing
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
            output = io.StringIO()
            with patch.object(LShapedCutHub, 'screen_trace', observe_trace), \
                 patch.object(MasterSolverState, 'solve', observe_solve), redirect_stdout(output):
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
                    self.assertEqual('cuts selected:' in output.getvalue(), display_progress)
                    self.assertEqual('recourse evaluation seconds' in output.getvalue(), display_timing)
                    self.assertEqual('cumulative execution time:' in output.getvalue(), display_timing)
                    self.assertEqual(traces[0], 0)
                    self.assertEqual(traces[-1], wheel.spcomm.result['iterations'])
                    self.assertTrue(set(range(wheel.spcomm.result['iterations']+1)) <= set(traces))
                    # Improved master bounds can print before recourse, even
                    # when gap closure skips that candidate's evaluation.
                    bound_updates = sum(trace_bounds[index][1] != trace_bounds[index-1][1]
                                        for index in range(1, len(traces)-1))
                    self.assertLessEqual(len(traces), len(owner._evaluation_ids) + bound_updates + 2)
                    # Initial and final reporting always print. Other repeated iteration
                    # numbers require an improved primal or dual bound.
                    for index in range(1, len(traces)-1):
                        if traces[index] == traces[index-1]:
                            self.assertNotEqual(trace_bounds[index], trace_bounds[index-1])
                self.assertEqual(termination_checks, list(range(1, wheel.spcomm.result['iterations']+1)))
            else:
                self.assertEqual('L-shaped main master' in output.getvalue(), display_progress or display_timing)
                self.assertEqual('submitted; awaiting recourse evaluation' in output.getvalue(), display_progress)
                self.assertEqual(any('L-shaped main master' in line and line.endswith(': starting')
                                     for line in output.getvalue().splitlines()), display_progress)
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
            for display_timing in (False, True):
                with self.subTest(display_progress=display_progress, display_timing=display_timing):
                    self.run_case('highs', display_progress=display_progress, display_timing=display_timing)

    def test_shared_xpress_persistent_services(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        self.run_case('xpress_persistent', display_progress=True, display_timing=True)

    def test_hub_only_logs_exclude_embedded_master_startup(self):
        self.run_case('highs', embedded=True, hub_only=True,
                      display_progress=True, display_timing=True)

    def test_reporting_with_skipped_lp_phase(self):
        self.run_case('highs', lp_max_iter=0, display_progress=True, display_timing=True)
