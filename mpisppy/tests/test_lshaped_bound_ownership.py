"""First-stage bound ownership without repeated recourse model validation."""

import unittest
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.master import MasterBuildContext, MasterDescriptor
from mpisppy.utils.lshaped.prepare import (
    intersect_first_stage_bounds,
    scenario_metadata,
    split_recourse,
)


def scenario(name):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.UnitInterval)
    model.y = pyo.Var(domain=pyo.NonNegativeReals, bounds=(None, 2))
    model.first_stage_row = pyo.Constraint(expr=model.x >= .25)
    model.row = pyo.Constraint(expr=model.y >= model.x)
    model.obj = pyo.Objective(expr=model.x + model.y)
    sputils.attach_root_node(model, model.x, [model.x])
    return model


class TestBoundOwnership(unittest.TestCase):
    def test_intersection_includes_domains_fixes_and_empty_owners(self):
        a, b = scenario('a'), scenario('b')
        a.x.setlb(.2)
        b.x.fix(.6)
        with patch.object(a, 'component_data_objects', side_effect=AssertionError('full model walk')):
            self.assertEqual(intersect_first_stage_bounds(MPI.COMM_SELF, {'a': a, 'b': b}, 1), ((.6, .6),))
        self.assertEqual(intersect_first_stage_bounds(MPI.COMM_SELF, {}, 1), ((None, None),))
        a.x.setlb(.8)
        self.assertEqual(intersect_first_stage_bounds(MPI.COMM_SELF, {'a': a, 'b': b}, 1), ((.8, .6),))

    def test_transfer_removes_domain_bounds_but_keeps_other_feasibility_rows(self):
        for transferred in (False, True):
            with self.subTest(transferred=transferred):
                model = scenario('a')
                model.x.fix(.6)
                scenario_metadata(model, 1)
                handles = pyo.ConcreteModel()
                handles.x = pyo.Var()
                oracle = StandardL1CutGenerator()
                oracle.set_input([handles.x], comm=MPI.COMM_SELF, variable_ids=('ROOT:0',))
                oracle.set_scenarios(('a',))
                oracle.add_subproblem(lambda scenario_name: split_recourse(
                    model, {'ROOT:0': handles.x}, master_owns_bounds=transferred,
                    master_bounds=((.6, .6),) if transferred else None),
                    {'scenario_name': 'a'}, None, subproblem_solver='highs')
                self.assertEqual(model.x.bounds, (None, None))
                self.assertIs(model.x.domain, pyo.Reals)
                self.assertFalse(model.x.fixed)
                self.assertEqual(len(model._lshaped_original_first_stage_bounds), 0 if transferred else 3)
                self.assertTrue(model.first_stage_row.active)
                self.assertIs(model.y.domain, pyo.NonNegativeReals)
                self.assertEqual(model.y.bounds, (0, 2))
                # This is an oracle-only test outside the original x bounds.
                # The production master prevents such candidate values.
                result = oracle.evaluate_scenario(0, 1, (1.5,))
                self.assertEqual(result.status, EvaluationStatus.OPTIMAL if transferred else EvaluationStatus.INFEASIBLE)
                if transferred:
                    self.assertAlmostEqual(result.objective, 1.5)
                    self.assertAlmostEqual(result.cut.violation({'ROOT:0': 1.5}, {'a': 1.5}), 0.)
                    # A non-bound first-stage row is still checked in recourse.
                    self.assertEqual(oracle.evaluate_scenario(0, 2, (0.,)).status, EvaluationStatus.INFEASIBLE)

    def test_owned_rows_removed_from_reused_startup_solver(self):
        from mpisppy.utils.lshaped.solution import restore_application_model
        from mpisppy.utils.lshaped.startup import full_scenario_lp
        for solver_name in ('highs', 'xpress_persistent'):
            if not pyo.SolverFactory(solver_name).available(exception_flag=False):
                continue
            for owned in (False, True):
                with self.subTest(solver=solver_name, owned=owned):
                    model = pyo.ConcreteModel()
                    model.x = pyo.Var(bounds=(0, 1))
                    model.y = pyo.Var(domain=pyo.NonNegativeReals)
                    model.first_stage_row = pyo.Constraint(expr=model.x >= 0)
                    model.row = pyo.Constraint(expr=model.y >= 1-model.x)
                    model.obj = pyo.Objective(expr=2*model.x+model.y)
                    sputils.attach_root_node(model, 2*model.x, [model.x])
                    scenario_metadata(model, 1, master_owns_first_stage_constraints=owned)
                    self.assertTrue(model.first_stage_row.active)
                    options = dict(sp_solver=solver_name, sp_solver_options=(
                        {'threads': 1, 'feastol': 1e-6} if solver_name == 'xpress_persistent'
                        else {'primal_feasibility_tolerance': 1e-6}))
                    bound, point, solver, rows = full_scenario_lp(model, options, None)
                    self.assertAlmostEqual(bound, 1.)
                    self.assertTrue(any(row is model.first_stage_row for row in rows))
                    handles = pyo.ConcreteModel()
                    handles.x = pyo.Var()
                    oracle = StandardL1CutGenerator(complete_recourse=owned)
                    oracle.set_input([handles.x], comm=MPI.COMM_SELF, variable_ids=('ROOT:0',))
                    oracle.set_scenarios(('a',))
                    persistent = solver_name == 'xpress_persistent'
                    guard = (patch.object(solver, 'set_instance', wraps=solver.set_instance)
                             if persistent else nullcontext())
                    with guard as rebuild:
                        deletion_guard = (patch.object(solver, 'remove_constraint',
                            side_effect=AssertionError('incremental row removal'))
                            if persistent else nullcontext())
                        with deletion_guard:
                            oracle.add_subproblem(lambda scenario_name: split_recourse(
                                model, {'ROOT:0': handles.x}, master_owns_bounds=True,
                                master_bounds=((0., 1.),), master_owns_first_stage_constraints=owned),
                                {'scenario_name': 'a'}, None, subproblem_solver=solver,
                                initialized_constraints=rows)
                        self.assertEqual(model.first_stage_row.active, not owned)
                        self.assertTrue(model.row.active)
                        if persistent:
                            self.assertEqual(model.first_stage_row in solver._pyomo_con_to_solver_con_map,
                                             not owned)
                        if owned:
                            # Master-feasible to its tolerance, but the retained
                            # pure-x row could become an inconsistent constant.
                            result = oracle.evaluate_scenario(0, 1, (-5e-8,))
                            self.assertEqual(result.status, EvaluationStatus.OPTIMAL)
                            self.assertAlmostEqual(result.objective, 1+5e-8)
                            self.assertAlmostEqual(result.cut.coefficients[0], -1.)
                        else:
                            # Scenario-specific first-stage restrictions remain
                            # binding unless the ownership assertion is made.
                            result = oracle.evaluate_scenario(0, 1, (-.01,))
                            self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
                    if persistent:
                        self.assertEqual(rebuild.call_count, int(owned))
                    restore_application_model(model)
                    self.assertTrue(model.first_stage_row.active)
                    self.assertEqual(model.x.bounds, (0, 1))

    def test_reused_solver_can_have_skipped_trivial_owned_row(self):
        solver = pyo.SolverFactory('xpress_persistent')
        if not solver.available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        model = scenario('a')
        model.x.fix(.6)
        scenario_metadata(model, 1, master_owns_first_stage_constraints=True)
        rows = tuple(model.component_data_objects(pyo.Constraint, active=True))
        solver.options['threads'] = 1
        solver.set_instance(model, skip_trivial_constraints=True)
        self.assertNotIn(model.first_stage_row, solver._pyomo_con_to_solver_con_map)
        handles = pyo.ConcreteModel()
        handles.x = pyo.Var()
        oracle = StandardL1CutGenerator()
        oracle.set_input([handles.x], comm=MPI.COMM_SELF, variable_ids=('ROOT:0',))
        oracle.set_scenarios(('a',))
        with patch.object(solver, 'set_instance', wraps=solver.set_instance) as rebuild, \
                patch.object(solver, 'remove_constraint',
                             side_effect=AssertionError('incremental row removal')):
            oracle.add_subproblem(lambda scenario_name: split_recourse(
                model, {'ROOT:0': handles.x}, master_owns_bounds=True,
                master_bounds=((.6, .6),), master_owns_first_stage_constraints=True),
                {'scenario_name': 'a'}, None, subproblem_solver=solver,
                initialized_constraints=rows)
        self.assertEqual(rebuild.call_count, 1)
        self.assertFalse(model.first_stage_row.active)
        self.assertNotIn(model.first_stage_row, solver._pyomo_con_to_solver_con_map)
        self.assertEqual(oracle.evaluate_scenario(0, 1, (.6,)).status, EvaluationStatus.OPTIMAL)

    def test_snapshot_preserves_fixed_recourse_and_extension_rows(self):
        from mpisppy.utils.lshaped.solution import restore_application_model
        model = scenario('a')
        model.x.fix(.5)
        model.y.fix(1.)
        model.fixed_mixed = pyo.Constraint(expr=model.x <= model.y)
        model.modified = pyo.Constraint(expr=model.x <= .9)
        model.cap = pyo.Param(initialize=.9, mutable=True)
        model.param_row = pyo.Constraint(expr=model.x <= model.cap)
        model.term = pyo.Expression(expr=model.x)
        model.nested_term = pyo.Expression(expr=model.term)
        model.named_row = pyo.Constraint(expr=model.nested_term <= .9)
        model.unchanged_term = pyo.Expression(expr=2*model.x)
        model.unchanged_named_row = pyo.Constraint(expr=model.unchanged_term >= .5)
        model.inactive = pyo.Constraint(expr=model.x >= .4)
        model.inactive.deactivate()
        model.constant = pyo.Constraint(expr=pyo.Constraint.Feasible)
        scenario_metadata(model, 1, master_owns_first_stage_constraints=True)
        model.modified.set_value(model.x <= .8)
        model.cap.set_value(.8)
        model.term.set_value(model.x+model.y)
        model.added = pyo.Constraint(expr=model.x >= .3)
        handles = pyo.ConcreteModel()
        handles.x = pyo.Var()
        with patch('mpisppy.utils.lshaped.prepare.generate_standard_repn',
                   side_effect=AssertionError('repeated row representation')):
            split_recourse(model, {'ROOT:0': handles.x}, master_owns_first_stage_constraints=True)
        self.assertFalse(model.first_stage_row.active)
        self.assertFalse(model.unchanged_named_row.active)
        for row in (model.row, model.fixed_mixed, model.modified, model.param_row, model.named_row, model.added, model.constant):
            self.assertTrue(row.active)
        restore_application_model(model)
        self.assertTrue(model.first_stage_row.active)
        self.assertFalse(model.inactive.active)
        self.assertTrue(model.unchanged_named_row.active)

    def test_custom_master_gets_intersection_without_losing_tighter_bounds(self):
        context = MasterBuildContext(('a',), ('ROOT:0',), {'a': 0.}, (), True, 0.,
                                     first_stage_bounds=((.3, .8),))
        def creator(ctx):
            self.assertEqual(ctx.first_stage_bounds, ((.3, .8),))
            model = pyo.ConcreteModel()
            model.policy = pyo.Var(bounds=(.4, .9))
            model.eta = pyo.Var(bounds=(0, None))
            model.obj = pyo.Objective(expr=model.policy + model.eta)
            return MasterDescriptor(model, {'ROOT:0': model.policy}, {'a': model.eta},
                                    actual_cost=lambda: pyo.value(model.policy))
        owner = LShapedMasterModel(('a',), context, 'bounds', master_creator=creator,
                                  options={'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        descriptor = owner.prepare()
        self.assertEqual(descriptor.model.policy.bounds, (.4, .8))
        self.assertIs(owner.prepare(), descriptor)
        result = owner.prepare_solver().solve()
        self.assertTrue(pyo.check_optimal_termination(result))
        self.assertAlmostEqual(descriptor.model.policy.value, .4)

    def test_conflicting_bounds_or_custom_fix_prove_infeasibility(self):
        context = MasterBuildContext(('a',), ('ROOT:0',), {'a': 0.}, (), True, 0.,
                                     first_stage_bounds=((.3, .8),))
        for bounds, fixed in ((((.9, .8),), False), (((.3, .8),), True)):
            with self.subTest(bounds=bounds, fixed=fixed):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(bounds=(0, 1), initialize=.1)
                if fixed:
                    model.x.fix()
                model.obj = pyo.Objective(expr=model.x)
                descriptor = MasterDescriptor(model, {'ROOT:0': model.x}, {})
                descriptor.apply_first_stage_bounds(replace(context, first_stage_bounds=bounds))
                self.assertEqual(model.x.bounds, (0, 1))  # no invalid LB > UB sent to solver
                result = pyo.SolverFactory('highs').solve(model, load_solutions=False)
                self.assertEqual(result.solver.termination_condition, pyo.TerminationCondition.infeasible)


if __name__ == '__main__':
    unittest.main()
