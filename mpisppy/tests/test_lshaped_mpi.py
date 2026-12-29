###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""mpiexec -np 3 python -m mpi4py -m pytest -q mpisppy/tests/test_lshaped_mpi.py"""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.tests.examples import farmer
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.master import MasterModel

NAMES = ("low", "high")


def scenario(name, maximizing=False, incomplete=False, differing_rows=False, infeasible=False,
             retention=False, reported_stage_cost=4):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 3), domain=pyo.Integers)
    model.y = pyo.Var(bounds=(0, 1 if incomplete else None))
    demand = 1 if name == "low" else (10 if infeasible else 3)
    model.row = pyo.Constraint(expr=model.x + model.y >= demand)
    if retention:
        model.row.set_value(10*model.x + model.y >= 10)
        model.other = pyo.Constraint(expr=model.x + model.y >= 9)
    if differing_rows and name == "high":
        model.extra = pyo.Constraint(expr=model.x >= 2)
    sign = -1 if maximizing else 1
    constant = 2 if name == "low" else 6
    q = 1 if retention else 3
    model.cost = pyo.Objective(expr=constant + sign * (4*model.x + q*model.y),
                               sense=pyo.maximize if maximizing else pyo.minimize)
    model._mpisppy_probability = .25 if name == "low" else .75
    sputils.attach_root_node(model, sign*reported_stage_cost*model.x, [model.x])
    return model


def explicit_master(maximizing=False):
    model = pyo.ConcreteModel()
    model.policy = pyo.Var(bounds=(0, 3), domain=pyo.Integers)
    model.obj = pyo.Objective(expr=(-4 if maximizing else 4)*model.policy,
                              sense=pyo.maximize if maximizing else pyo.minimize)
    return MasterModel(model, {"ROOT:0": model.policy})


def explicit_embedded_master(embedded_scenarios=NAMES):
    model = pyo.ConcreteModel()
    model.policy = pyo.Var(bounds=(0, 3), domain=pyo.Integers)
    model.recourse = pyo.Var(embedded_scenarios, domain=pyo.NonNegativeReals)
    model.rows = pyo.Constraint(embedded_scenarios,
                                rule=lambda m, s: m.policy + m.recourse[s] >= (1 if s == "low" else 3))
    cost = 4*model.policy + sum(
        (.25 if s == "low" else .75)*((2 if s == "low" else 6)+3*model.recourse[s])
        for s in embedded_scenarios)
    model.obj = pyo.Objective(expr=cost)
    return MasterModel(model, {"ROOT:0": model.policy}, embedded_scenarios=embedded_scenarios,
                       scenario_solution_variables={s: {"x": model.policy, "y": model.recourse[s]}
                                                    for s in embedded_scenarios})


def bounded_scenario(name, fixed=False, conflict=False, extra_row=False):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.NonNegativeReals, bounds=(1, 6) if name == "low" else (3, 8))
    model.y = pyo.Var(domain=pyo.NonNegativeReals)
    model.row = pyo.Constraint(expr=model.y >= 5-model.x)
    model.obj = pyo.Objective(expr=4*model.x + model.y)
    if name == "high":
        if fixed or conflict:
            model.x.fix(8 if conflict else 4)
        if extra_row:
            model.extra = pyo.Constraint(expr=model.x >= 4)
    sputils.attach_root_node(model, 4*model.x, [model.x])
    return model


def bounded_explicit_master():
    model = pyo.ConcreteModel()
    # Deliberately omit scenario bounds: the framework applies their intersection.
    model.policy = pyo.Var()
    model.obj = pyo.Objective(expr=4*model.policy)
    return MasterModel(model, {"ROOT:0": model.policy})


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, "needs exactly three ranks")
class TestSynchronousLShaped(unittest.TestCase):
    def options(self, **extra):
        options = dict(root_solver="highs", sp_solver="highs", valid_eta_lb=dict.fromkeys(NAMES, 0.),
                       max_iter=30, abs_gap=1e-6, rel_gap=0.)
        options.update(extra)
        return options

    def compare(self, embedded=(), explicit=False, **kwargs):
        # Automatic startup bounds include scenario constants in either sense;
        # zero is not a valid eta bound for this maximization fixture.
        result = solve_lshaped(NAMES, scenario, self.options(valid_eta_lb={}), scenario_creator_kwargs=kwargs,
                               root_scenarios=embedded,
                               master_creator=explicit_master if explicit else None,
                               master_creator_kwargs={'maximizing': kwargs.get('maximizing', False)})
        ef = sputils.create_EF(NAMES, scenario, scenario_creator_kwargs=kwargs)
        pyo.SolverFactory("highs").solve(ef)
        expected = pyo.value(sputils.find_active_objective(ef))
        self.assertEqual(result.termination, "optimal")
        self.assertAlmostEqual(result.inner_bound, expected, places=6)
        self.assertAlmostEqual(result.outer_bound, expected, places=6)
        solutions = {s: values for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, values in group.items()}
        self.assertEqual(set(solutions), set(NAMES))
        for name, values in solutions.items():
            self.assertAlmostEqual(values["x"], result.first_stage[0])
            self.assertGreaterEqual(values["x"] + values["y"], (1 if name == "low" else 3) - 1e-6)
        return result

    def test_integer_min_max_and_embedding(self):
        for maximizing in (False, True):
            for embedded in ((), ("high",), NAMES):
                with self.subTest(maximizing=maximizing, embedded=embedded):
                    self.compare(embedded, maximizing=maximizing)

    def test_farmer_matches_extensive_form(self):
        names = farmer.scenario_names_creator(3)
        kwargs = {"num_scens": len(names)}
        # Exercise moving references from the explicitly certified xbar.
        options = self.options(
            valid_eta_lb={}, max_iter=50, display_timing=True,
            stabilization_initial_reference="xbar",
            stabilization_initial_reference_weight=0.)
        result = solve_lshaped(names, farmer.scenario_creator, options,
                               scenario_creator_kwargs=kwargs)

        ef = sputils.create_EF(names, farmer.scenario_creator,
                              scenario_creator_kwargs=kwargs)
        ef_results = pyo.SolverFactory("highs").solve(ef)
        self.assertTrue(pyo.check_optimal_termination(ef_results))
        expected = pyo.value(sputils.find_active_objective(ef))
        self.assertAlmostEqual(expected, -108390., delta=1e-5)
        self.assertEqual(result.termination, "optimal")
        self.assertAlmostEqual(result.inner_bound, expected, delta=1e-5)
        self.assertAlmostEqual(result.outer_bound, expected, delta=1e-5)
        self.assertEqual(len(result.first_stage), len(ef.ref_vars))
        for i, acreage in enumerate(result.first_stage):
            self.assertAlmostEqual(acreage, pyo.value(ef.ref_vars["ROOT", i]),
                                   delta=1e-5)

    def test_timing_with_neighborhood_master(self):
        result = solve_lshaped(NAMES, scenario,
            self.options(display_timing=True, display_progress=True, neighborhood_master=True,
                         stabilization_initial_reference='xbar',
                         stabilization_initial_reference_weight=0.))
        ef = sputils.create_EF(NAMES, scenario)
        pyo.SolverFactory('highs').solve(ef)
        expected = pyo.value(sputils.find_active_objective(ef))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, expected, places=6)
        self.assertAlmostEqual(result.outer_bound, expected, places=6)

    def test_small_startup_feasibility_cut_matches_extensive_form(self):
        from mpisppy.tests.test_lshaped_startup import small_feasibility_scenario
        options = self.options(valid_eta_lb={}, cut_tolerance=1e-9, feasibility_tolerance=1e-9,
                               abs_gap=1e-9, synchronous_stabilization=False)
        result = solve_lshaped(('a', 'b'), small_feasibility_scenario, options)
        ef = sputils.create_EF(('a', 'b'), small_feasibility_scenario)
        pyo.SolverFactory('highs').solve(ef)
        objective = pyo.value(sputils.find_active_objective(ef))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.first_stage[0], 0., delta=1e-10)
        self.assertAlmostEqual(result.inner_bound, objective, delta=1e-10)
        self.assertAlmostEqual(result.outer_bound, objective, delta=1e-10)

    def test_owned_first_stage_rows_with_main_and_neighborhood_masters(self):
        from mpisppy.utils.lshaped import prepare
        original_split = prepare.split_recourse
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                split_rows, masters = [], []
                def create(name):
                    model = scenario(name, differing_rows=explicit)
                    if not explicit:
                        model.extra = pyo.Constraint(expr=model.x >= 2)
                    return model
                def build():
                    descriptor = explicit_master()
                    model = descriptor.model
                    # Enforce the union, including the high-only restriction,
                    # in BOTH masters even though low is the representative.
                    model.covered = pyo.Constraint(expr=model.policy >= 2)
                    masters.append(model)
                    return descriptor
                def split(model, *args, **kwargs):
                    result = original_split(model, *args, **kwargs)
                    if hasattr(model, 'extra'):
                        split_rows.append(model.extra.active)
                    return result
                with patch.object(prepare, 'split_recourse', split):
                    result = solve_lshaped(NAMES, create, self.options(
                        neighborhood_master=True, complete_recourse=True,
                        master_owns_first_stage_constraints=True),
                        master_creator=build if explicit else None)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 15.25)
                self.assertAlmostEqual(result.first_stage[0], 2.)
                self.assertGreater(MPI.COMM_WORLD.allreduce(len(split_rows)), 0)
                self.assertFalse(any(split_rows))
                if explicit:
                    self.assertEqual(MPI.COMM_WORLD.allreduce(len(masters)), 2)
                    self.assertTrue(all(m.covered.active for m in masters))

    def test_incomplete_recourse_and_differing_first_stage_rows(self):
        self.compare(incomplete=True, differing_rows=True)

    def test_incomplete_recourse_persistent_conversion(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
        original = StandardL1CutGenerator._get_l1_feasibility_problem
        conversions = []
        def observed(oracle, index, solver_name):
            data = oracle.subproblem_data[index]
            model, cmap, solver = original(oracle, index, solver_name)
            self.assertIs(model, data.subproblem)
            self.assertIs(solver, data.solver)
            conversions.append(index)
            return model, cmap, solver
        with patch.object(StandardL1CutGenerator, '_get_l1_feasibility_problem', observed):
            result = solve_lshaped(NAMES, scenario,
                self.options(root_solver='xpress_persistent', sp_solver='xpress_persistent',
                             root_solver_options={'threads': 1}, sp_solver_options={'threads': 1}),
                scenario_creator_kwargs={'incomplete': True})
        self.assertGreater(MPI.COMM_WORLD.allreduce(len(conversions)), 0)
        ef = sputils.create_EF(NAMES, scenario, scenario_creator_kwargs={'incomplete': True})
        pyo.SolverFactory('highs').solve(ef)
        expected = pyo.value(sputils.find_active_objective(ef))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, expected)
        self.assertAlmostEqual(result.outer_bound, expected)
        self.assertTrue(all(set(values) == {'x', 'y'}
                            for values in result.local_scenario_solutions.values()))

    def test_explicit_master(self):
        for maximizing in (False, True):
            # Deliberately disagree with the tree's reported stage cost. The
            # helper must use coefficients from the full active objective.
            self.compare(explicit=True, maximizing=maximizing, reported_stage_cost=20)

    def test_scenario_bound_intersection_inferred_explicit_and_embedded(self):
        for embedded, explicit in (((), False), (("high",), False),
                (NAMES, False), ((), True)):
            with self.subTest(embedded=embedded, explicit=explicit):
                result = solve_lshaped(NAMES, bounded_scenario,
                    self.options(), root_scenarios=embedded,
                    master_creator=bounded_explicit_master if explicit else None)
                self.assertEqual(result.termination, "optimal")
                self.assertAlmostEqual(result.inner_bound, 14.)
                self.assertAlmostEqual(result.outer_bound, 14.)
                self.assertEqual(result.first_stage, (3.,))

    def test_scenario_fix_and_non_bound_row_remain_enforced(self):
        for kwargs in ({"fixed": True}, {"extra_row": True}):
            for embedded in ((), ("high",)):
                with self.subTest(kwargs=kwargs, embedded=embedded):
                    result = solve_lshaped(NAMES, bounded_scenario, self.options(),
                                          scenario_creator_kwargs=kwargs, root_scenarios=embedded)
                    self.assertEqual(result.termination, "optimal")
                    self.assertEqual(result.first_stage, (4.,))
                    self.assertAlmostEqual(result.inner_bound, 17.)
                    self.assertAlmostEqual(result.outer_bound, 17.)

    def test_conflicting_scenario_bounds_stop_before_startup_solves(self):
        for embedded in ((), ("high",)):
            with self.subTest(embedded=embedded), \
                 patch("mpisppy.utils.lshaped.startup.full_scenario_lp",
                       side_effect=AssertionError("Known bound conflict reached startup solver")):
                result = solve_lshaped(NAMES, bounded_scenario,
                    self.options(),
                    scenario_creator_kwargs={"conflict": True}, root_scenarios=embedded)
                self.assertEqual(result.termination, "infeasible")
                self.assertIsNone(result.first_stage)

    def test_explicit_embedded_export_uses_descriptor_mapping(self):
        result = solve_lshaped(NAMES, scenario, self.options(), root_scenarios=NAMES,
                              master_creator=explicit_embedded_master)
        self.assertEqual(result.termination, "optimal")
        self.assertAlmostEqual(result.inner_bound, 12.5)
        solutions = {s: values for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, values in group.items()}
        self.assertEqual(set(solutions), set(NAMES))
        for name, values in solutions.items():
            self.assertEqual(set(values), {"x", "y"})
            self.assertEqual(values["x"], result.first_stage[0])
            self.assertGreaterEqual(values["x"] + values["y"], 1 if name == "low" else 3)

    def abort_explicit_embedded_mapping_missing(self):
        def missing():
            descriptor = explicit_embedded_master()
            descriptor.scenario_solution_variables = None
            return descriptor
        solve_lshaped(NAMES, scenario, self.options(), root_scenarios=NAMES, master_creator=missing)

    def test_infeasible_original(self):
        result = solve_lshaped(NAMES, scenario, self.options(),
                               scenario_creator_kwargs={"incomplete": True, "infeasible": True})
        self.assertEqual(result.termination, "infeasible")
        self.assertIsNone(result.inner_bound)
        self.assertIsNone(result.first_stage)

    def test_zero_time_and_iteration_limits(self):
        for key in ("max_iter", "time_limit"):
            options = self.options()
            options[key] = 0
            result = solve_lshaped(NAMES, scenario, options)
            self.assertEqual(result.termination, "iteration_limit" if key == "max_iter" else "time_limit")
            self.assertEqual(result.iterations, 0)
            self.assertIsNone(result.inner_bound)

    def test_snapshot_exports_after_lp_transition_at_iteration_limit(self):
        # This regression asserts the ordinary two-candidate trajectory.
        options = self.options(synchronous_stabilization=False)
        options["max_iter"] = 2
        result = solve_lshaped(NAMES, scenario, options, scenario_creator_kwargs={"retention": True})
        self.assertEqual(result.termination, "iteration_limit")
        self.assertEqual(result.incumbent_id, 2)
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 15.)
        with tempfile.TemporaryDirectory() as directory:
            path = MPI.COMM_WORLD.bcast(directory if MPI.COMM_WORLD.Get_rank() == 0 else None, root=0)
            result.write_first_stage_solution(str(Path(path) / "xhat.csv"))
            result.write_scenario_solutions(str(Path(path) / "solution.json"))
            exported = None
            if MPI.COMM_WORLD.Get_rank() == 0:
                exported = json.loads((Path(path) / "solution.json").read_text())
            exported = MPI.COMM_WORLD.bcast(exported, root=0)
            for values in exported["scenarios"].values():
                self.assertEqual(values["x"], 0.)
                self.assertEqual(values["y"], 10.)

    def test_named_results_are_optional_with_standard_wheel_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = MPI.COMM_WORLD.bcast(directory if MPI.COMM_WORLD.rank == 0 else None, root=0)
            with patch.object(LShapedEvaluatorModel, 'best_scenario_solutions',
                              new_callable=PropertyMock,
                              side_effect=AssertionError('unexpected named snapshot')):
                result = solve_lshaped(NAMES, scenario, self.options())
                self.assertNotIn('local_scenario_solutions', result.__dict__)
                result.write_first_stage_solution(str(Path(path) / 'xhat.csv'))
                result.wheel.write_tree_solution(str(Path(path) / 'tree'))
                if MPI.COMM_WORLD.rank == 0:
                    name, value = (Path(path) / 'xhat.csv').read_text().strip().split(',')
                    self.assertEqual(name, 'x')
                    self.assertEqual(float(value), result.first_stage[0])
                    self.assertTrue((Path(path) / 'tree' / 'low.csv').exists())
                    self.assertTrue((Path(path) / 'tree' / 'high.csv').exists())
            local = result.local_scenario_solutions
            self.assertIs(local, result.local_scenario_solutions)
            solutions = {name: values for group in MPI.COMM_WORLD.allgather(local)
                         for name, values in group.items()}
            self.assertEqual(set(solutions), set(NAMES))
            for values in solutions.values():
                self.assertEqual(values['x'], result.first_stage[0])
            result.write_scenario_solutions(str(Path(path) / 'solution.json'))
            if MPI.COMM_WORLD.rank == 0:
                self.assertEqual(json.loads((Path(path) / 'solution.json').read_text())['scenarios'],
                                 solutions)

    def test_best_snapshot_survives_worse_later_candidate(self):
        # Isolate the retained-solution regression from stronger startup cuts.
        # The natural Phase 1.2 trajectory visits x=0 then the worse x=1.
        with patch("mpisppy.utils.lshaped.startup.initialize", return_value=(None, ())):
            result = solve_lshaped(NAMES, scenario, self.options(max_iter=2, lp_max_iter=0),
                                  scenario_creator_kwargs={"retention": True})
        self.assertEqual(result.termination, "iteration_limit")
        self.assertEqual(result.incumbent_id, 1)
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 15.)
        solutions = {s: v for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, v in group.items()}
        for values in solutions.values():
            self.assertEqual(values["x"], 0.)
            self.assertEqual(values["y"], 10.)

    def test_stop_drains_cancelled_reply_before_master_exits(self):
        from mpisppy.opt import lshaped_driver
        original_finish = lshaped_driver._finish_master
        cancelled = []

        def observe_finish(master, decision, latest_bound=None, **kwargs):
            # Candidate two is worse than the saved incumbent. The stop can
            # overtake its long numeric reply, which the master may discard
            # but must still acknowledge through its final chunk.
            self.assertEqual(master.current_candidate.candidate_id, 2)
            self.assertEqual(decision["result"]["incumbent_id"], 1)
            self.assertTrue(any(not receiver.complete
                                for receiver in master.evaluation_receiver.receivers))
            cancelled.append(True)
            return original_finish(master, decision, latest_bound, **kwargs)

        # Fail promptly rather than hanging MPI forever on a shutdown regression.
        deadline = time.monotonic() + 15
        original_pause = lshaped_driver._pause
        def bounded_pause():
            if time.monotonic() > deadline:
                raise RuntimeError("Cancelled L-shaped reply failed to drain")
            original_pause()

        with patch("mpisppy.utils.lshaped.startup.initialize", return_value=(None, ())), \
             patch.object(lshaped_driver, "_finish_master", observe_finish), \
             patch.object(lshaped_driver, "_pause", bounded_pause):
            result = solve_lshaped(NAMES, scenario,
                self.options(max_iter=2, lp_max_iter=0, payload_words=1, control_payload_words=256),
                scenario_creator_kwargs={"retention": True})
        self.assertEqual(result.termination, "iteration_limit")
        self.assertEqual(result.incumbent_id, 1)
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 15.)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertEqual(cancelled, [True])
        solutions = {s: v for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, v in group.items()}
        self.assertEqual(set(solutions), set(NAMES))
        for values in solutions.values():
            self.assertEqual(values["x"], 0.)
            self.assertEqual(values["y"], 10.)

    def test_embedded_fractional_startup_restores_original_integer_optimum(self):
        from mpisppy.tests.test_lshaped_startup import scenario as fractional_scenario
        for embedded in (("b",), ("a", "b")):
            for maximizing in (False, True):
                result = solve_lshaped(("a", "b"), fractional_scenario,
                                      self.options(valid_eta_lb={}), root_scenarios=embedded,
                                      scenario_creator_kwargs={"maximizing": maximizing})
                self.assertEqual(result.termination, "optimal")
                self.assertAlmostEqual(result.inner_bound, 2.75 if maximizing else 8.75)
                self.assertEqual(result.first_stage, (3.,))

    def test_stop_after_evaluation_retains_incumbent_with_chunked_reply(self):
        options = self.options(payload_words=4)
        # Expiration is checked after certification but before observe advances
        # the round count. Trigger on the evaluation, not the later counter.
        with patch("mpisppy.opt.lshaped_driver.Coordinator.expired", lambda self: self.incumbent_id is not None), \
             patch("mpisppy.opt.lshaped_driver.Coordinator.gap_met", lambda self: False):
            result = solve_lshaped(NAMES, scenario, options, root_scenarios=("high",))
        self.assertEqual(result.termination, "time_limit")
        self.assertIsNotNone(result.first_stage)
        solutions = {s: v for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, v in group.items()}
        self.assertEqual(set(solutions), set(NAMES))
        for values in solutions.values():
            self.assertEqual(values["x"], result.first_stage[0])

    def test_time_limit_while_master_solve_is_in_flight(self):
        from mpisppy.utils.lshaped.master import MasterSolverState
        original_solve = MasterSolverState.solve
        calls, expired_flag = [], []
        tag = 3312
        def delayed(state, **kwargs):
            calls.append(1)
            MPI.COMM_WORLD.send(True, dest=0, tag=tag)
            time.sleep(.05)
            return original_solve(state, **kwargs)
        def expires_after_solve_starts(coordinator):
            if not expired_flag and MPI.COMM_WORLD.Iprobe(source=2, tag=tag):
                MPI.COMM_WORLD.recv(source=2, tag=tag)
                expired_flag.append(True)
            return bool(expired_flag)
        with patch.object(MasterSolverState, "solve", delayed), \
             patch("mpisppy.opt.lshaped_driver.Coordinator.expired", expires_after_solve_starts):
            result = solve_lshaped(NAMES, scenario,
                self.options(stabilization_initial_reference='none'))
        self.assertEqual(result.termination, "time_limit")
        self.assertEqual(result.iterations, 0)
        self.assertIsNone(result.first_stage)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertEqual(len(calls), 1)

    def test_expired_ready_candidate_is_not_evaluated(self):
        from mpisppy.cylinders.lshaped_transport import EvaluationHubProtocol

        receive = EvaluationHubProtocol.receive_candidate
        evaluate = LShapedEvaluatorModel.evaluate_local
        for neighborhood in (False, True):
            with self.subTest(neighborhood=neighborhood):
                received, evaluated = [], []

                def expire_on_receipt(channel):
                    candidate = receive(channel)
                    if candidate is not None:
                        received.append(candidate.candidate_id)
                        # Expire only once the full candidate is ready, so an
                        # idle-hub deadline check cannot mask dispatch ordering.
                        channel.opt.options['_solve_deadline'] = time.monotonic()-1.
                    return candidate

                def record_evaluation(owner, candidate, **kwargs):
                    evaluated.append(candidate.candidate_id)
                    return evaluate(owner, candidate, **kwargs)

                with patch.object(EvaluationHubProtocol, 'receive_candidate', expire_on_receipt), \
                     patch.object(LShapedEvaluatorModel, 'evaluate_local', record_evaluation):
                    result = solve_lshaped(NAMES, scenario,
                        self.options(stabilization_initial_reference='none',
                                     neighborhood_master=neighborhood, payload_words=4))
                any_received = any(MPI.COMM_WORLD.allgather(bool(received)))
                self.assertEqual(result.termination, 'time_limit')
                self.assertEqual(result.iterations, 0)
                self.assertIsNone(result.first_stage)
                self.assertEqual(evaluated, [])
                self.assertTrue(any_received)

    def test_startup_cuts_precede_first_lp_solve_and_mip_transition(self):
        from mpisppy.tests.test_lshaped_startup import scenario as fractional_scenario
        from mpisppy.utils.lshaped.master import MasterSolverState
        states = []
        original_solve = MasterSolverState.solve
        from mpisppy.opt.lshaped_driver import solve_master
        def checked_solve(owner):
            received = owner.descriptor.model._lshaped_received_cuts
            self.assertTrue(all(row.parent_component() is not received
                                for row in owner.validation_cache.rows))
            return solve_master(owner)
        def observed(state, **kwargs):
            states.append((state, bool(getattr(state, "lp_phase", False)),
                           tuple(state.installed_cut_ids)))
            return original_solve(state, **kwargs)
        for cap in (0, 1, 10):
            states.clear()
            with patch.object(MasterSolverState, "solve", observed), \
                 patch("mpisppy.opt.lshaped_driver.solve_master", checked_solve):
                result = solve_lshaped(("a", "b"), fractional_scenario,
                    self.options(valid_eta_lb={}, lp_max_iter=cap))
            self.assertEqual(result.termination, "optimal")
            self.assertAlmostEqual(result.inner_bound, 8.75)
            self.assertAlmostEqual(result.outer_bound, 8.75)
            if MPI.COMM_WORLD.Get_rank() == 2:
                # Two baseline rows, two wait-and-see supporting rows, and
                # two optimality rows from the certified reference.
                self.assertEqual(len(states[0][2]), 6)
                self.assertEqual(states[0][1], cap > 0)
                self.assertFalse(states[-1][1])
                self.assertTrue(states[-1][0].descriptor.first_stage_variables["ROOT:0"].is_integer())
                self.assertEqual(len({id(entry[0].solver) for entry in states}), 1)

    def test_recourse_switch_precedes_lp_convergence(self):
        def convex_recourse(name):
            model = pyo.ConcreteModel()
            model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 10))
            model.y = pyo.Var(domain=pyo.NonNegativeReals)
            # Opposing piecewise-linear quadratics leave unseen pieces after
            # wait-and-see/xbar initialization, unlike a two-piece recourse LP.
            distance = model.x if name == 'a' else 10-model.x
            model.pieces = pyo.Constraint(range(11), rule=lambda m, k: m.y >= 2*k*distance-k*k)
            model.obj = pyo.Objective(expr=model.x+model.y)
            model._mpisppy_probability = .5
            sputils.attach_root_node(model, model.x, [model.x])
            return model
        result = solve_lshaped(('a', 'b'), convex_recourse,
            self.options(valid_eta_lb={'a': 0., 'b': 0.}, synchronous_stabilization=False,
                         lp_max_iter=100, lp_stall_window=0,
                         lp_recourse_rel_tol=1., lp_recourse_window=1))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 30.)
        self.assertAlmostEqual(result.outer_bound, 30.)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertEqual(result.local_diagnostics['master_phases']['lp_switch_reason'],
                             'recourse_underestimation')
            self.assertEqual(result.local_diagnostics['master_phases']['lp_solves'], 1)

    def test_lp_auxiliary_integrality_blocks_incumbent_until_mip(self):
        from mpisppy.opt.lshaped_driver import Coordinator
        observations = []
        original_record = Coordinator.observe
        def auxiliary_master():
            descriptor = explicit_master()
            model = descriptor.model
            model.auxiliary = pyo.Var(domain=pyo.Integers, bounds=(0, 2))
            model.auxiliary_row = pyo.Constraint(expr=model.auxiliary >= .5)
            return descriptor
        def observed(coordinator, candidate, *args, **kwargs):
            observations.append((candidate.phase, candidate.incumbent_eligible, candidate.source))
            return original_record(coordinator, candidate, *args, **kwargs)
        with patch.object(Coordinator, "observe", observed):
            result = solve_lshaped(NAMES, scenario, self.options(valid_eta_lb={}),
                                  master_creator=auxiliary_master)
        self.assertEqual(result.termination, "optimal")
        if MPI.COMM_WORLD.Get_rank() < 2:
            self.assertEqual(observations[0][:2], ("warmup", False))
            self.assertIn(("lp", False), [entry[:2] for entry in observations])
            self.assertTrue(any(phase == 'mip' for phase, _, _ in observations))
            # MIP interpolation can leave the integer auxiliary fractional;
            # its separately evaluated raw point certifies the incumbent.
            self.assertEqual(observations[-1], ('incumbent', True, 'master_evaluation'))

    def test_gap_termination_during_lp_restores_integer_domains(self):
        from mpisppy.utils.lshaped.master import MasterSolverState
        states = []
        original_solve = MasterSolverState.solve
        def observed(state, **kwargs):
            states.append((state, getattr(state, "lp_phase", False)))
            return original_solve(state, **kwargs)
        with patch.object(MasterSolverState, "solve", observed):
            result = solve_lshaped(NAMES, scenario,
                                  self.options(valid_eta_lb={}, synchronous_stabilization=False))
        self.assertEqual(result.termination, "optimal")
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertEqual(len(states), 1)
            self.assertTrue(states[0][1])
            self.assertTrue(states[0][0].descriptor.first_stage_variables["ROOT:0"].is_integer())
            self.assertFalse(states[0][0].lp_phase)

    def test_automatic_bounds_with_constants_probabilities_and_maximization(self):
        for maximizing in (False, True):
            result = solve_lshaped(NAMES, scenario, self.options(valid_eta_lb={}),
                                  scenario_creator_kwargs={"maximizing": maximizing})
            self.assertEqual(result.termination, "optimal")
            self.assertAlmostEqual(result.inner_bound, -2.5 if maximizing else 12.5)

    def test_zero_probability_embedded_subset_matches_extensive_form(self):
        from mpisppy.tests.test_lshaped_master_cost import zero_probability_scenario
        names = ('zero_low', 'zero_high', 'positive')
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                kwargs = {'maximizing': maximizing}
                ef = sputils.create_EF(names, zero_probability_scenario,
                                      scenario_creator_kwargs=kwargs)
                pyo.SolverFactory('highs').solve(ef)
                expected = pyo.value(ef.EF_Obj)
                result = solve_lshaped(names, zero_probability_scenario,
                    self.options(valid_eta_lb={}), root_scenarios=names[:2],
                    scenario_creator_kwargs=kwargs)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, expected)
                self.assertAlmostEqual(result.outer_bound, expected)
                self.assertEqual(result.first_stage, (3.,))

    def test_zero_budget_skips_startup_solves(self):
        for option in ("max_iter", "time_limit"):
            with patch("mpisppy.utils.lshaped.startup.full_scenario_lp",
                       side_effect=AssertionError("startup solve with zero budget")):
                result = solve_lshaped(NAMES, scenario, self.options(**{option: 0}, valid_eta_lb={}))
            self.assertEqual(result.iterations, 0)

    def test_startup_time_counts_toward_global_budget(self):
        from mpisppy.utils.lshaped.startup import full_scenario_lp
        calls = []
        def delayed(*args, **kwargs):
            calls.append(1)
            time.sleep(.1)
            return full_scenario_lp(*args, **kwargs)
        with patch("mpisppy.utils.lshaped.startup.full_scenario_lp", delayed), \
             patch("mpisppy.utils.lshaped.master.MasterSolverState.solve",
                   side_effect=AssertionError("master solve after startup deadline")):
            result = solve_lshaped(NAMES, scenario, self.options(time_limit=.05))
        self.assertEqual(result.termination, "time_limit")
        self.assertEqual(result.iterations, 0)
        self.assertLessEqual(len(calls), 1)

    def abort_startup_failure(self):
        from mpisppy.utils.lshaped.startup import full_scenario_lp
        def fail_one(*args, **kwargs):
            if MPI.COMM_WORLD.Get_rank() == 0:
                raise RuntimeError("injected startup numerical failure")
            return full_scenario_lp(*args, **kwargs)
        with patch("mpisppy.utils.lshaped.startup.full_scenario_lp", fail_one):
            solve_lshaped(NAMES, scenario, self.options())

    def test_complete_recourse_skips_feasibility_solves(self):
        from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
        with patch.object(StandardL1CutGenerator, '_solve_l1_feasibility',
                          side_effect=AssertionError('unexpected feasibility solve')):
            result = solve_lshaped(NAMES, scenario, self.options(complete_recourse=True))
            self.assertEqual(result.termination, 'optimal')

    def abort_incomplete_recourse(self):
        # Feasible scenario LPs have an average that violates recourse capacity.
        solve_lshaped(NAMES, scenario, self.options(complete_recourse=True),
                      scenario_creator_kwargs={'incomplete': True})

    def abort_legacy_complete_recourse(self):
        from types import SimpleNamespace

        from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
        root = pyo.ConcreteModel()
        root.x = pyo.Var(initialize=0.)
        root.eta = pyo.Var(['s'], initialize=0.)
        oracle = StandardL1CutGenerator(complete_recourse=True)
        oracle.set_input([root.x], comm=MPI.COMM_WORLD)
        oracle.set_ls(SimpleNamespace(root=root))
        if MPI.COMM_WORLD.rank == 0:
            def recourse(scenario_name):
                m = pyo.ConcreteModel()
                m.x = pyo.Var()
                m.y = pyo.Var(bounds=(0, 1))
                m.row = pyo.Constraint(expr=m.x + m.y >= 5)
                m.obj = pyo.Objective(expr=2*m.y)
                return m, pyo.ComponentMap([(root.x, m.x)])
            oracle.add_subproblem(recourse, {'scenario_name': 's'}, root.eta['s'],
                                  subproblem_solver='highs')
        oracle.generate_cut()

    def test_xpress_root_and_recourse(self):
        solver = pyo.SolverFactory("xpress_persistent")
        if not solver.available(exception_flag=False):
            self.skipTest("Xpress persistent unavailable")
        from mpisppy.tests.test_lshaped_startup import scenario as fractional_scenario
        result = solve_lshaped(("a", "b"), fractional_scenario,
                              self.options(root_solver="xpress_persistent",
                                           sp_solver="xpress_persistent",
                                           valid_eta_lb={}, lp_max_iter=1))
        self.assertEqual(result.termination, "optimal")
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertAlmostEqual(result.outer_bound, 8.75)
        self.assertEqual(result.first_stage, (3.,))

    def test_persistent_root_and_recourse(self):
        from mpisppy.tests.utils import get_solver
        available, name, _, _ = get_solver()
        if not available or not name.endswith("_persistent"):
            self.skipTest("No traditional persistent solver installed")
        result = solve_lshaped(NAMES, scenario, self.options(root_solver=name, sp_solver=name))
        self.assertEqual(result.termination, "optimal")
        self.assertAlmostEqual(result.inner_bound, 12.5)
        self.assertAlmostEqual(result.outer_bound, 12.5)


if __name__ == "__main__":
    unittest.main()
