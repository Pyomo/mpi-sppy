"""SPOpt adoption and final-solve Benders certificates, without an MPI launcher."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pyomo.environ as pyo
from pyomo.opt.results import SolverResults

from mpisppy import MPI
from mpisppy.extensions.extension import Extension, SubproblemSolveOutcome
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.spopt import SPOpt
from mpisppy.tests.test_lshaped_extensions_mpi import LazyRows, lazy_scenario
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.prepare import (
    scenario_metadata,
    split_recourse,
)
from mpisppy.utils.lshaped.startup import initialize


class TestLShapedSPOpt(unittest.TestCase):
    def test_replacement_primal_without_final_solver_certificate_is_rejected(self):
        class Replacement(Extension):
            def solve_subproblem(self, model, solve, **kwargs):
                result = SolverResults()
                result.solver.termination_condition = pyo.TerminationCondition.optimal
                model.x.set_value(0.)
                model.y.set_value(0.)
                return SubproblemSolveOutcome(result, True, 0., 0.)
        model = lazy_scenario('low')
        cache = {'low': model}
        metadata = {'low': scenario_metadata(model, 1)}
        context = MasterBuildContext(('low',), ('ROOT:0',), {'low': 0.}, (), True, 0.)
        options = dict(sp_solver='highs')
        owner = LShapedEvaluatorModel(('low',), context, 'test', None,
            options=options, mpicomm=MPI.COMM_SELF, local_scenarios=cache, extensions=Replacement)
        with self.assertRaisesRegex(RuntimeError, 'final outcome from subproblem_solve'):
            initialize(MPI.COMM_SELF, cache, metadata, context, options,
                       split_recourse, solve_owner=owner)

    def test_adopt_scenarios_without_calling_creator(self):
        model = lazy_scenario('low')
        def forbidden(*args, **kwargs):
            self.fail('adopted models must not be recreated')
        owner = SPOpt({}, ('low',), forbidden, mpicomm=MPI.COMM_SELF,
                      local_scenarios={'low': model})
        self.assertIs(owner.local_scenarios['low'], model)
        self.assertIs(model._mpisppy_data.nonant_indices['ROOT', 0], model.x)
        self.assertEqual(owner._rank_slices, [[0]])

    def test_creation_timing_with_empty_and_nonempty_adopted_scenarios(self):
        for names in ((), ('low',)):
            with self.subTest(names=names):
                output = io.StringIO()
                with redirect_stdout(output):
                    owner = SPOpt({'display_timing': True}, names, None,
                        mpicomm=MPI.COMM_SELF,
                        local_scenarios={name: lazy_scenario(name) for name in names})
                self.assertTrue(owner.scenarios_constructed)
                self.assertEqual('Scenario instance creation times:' in output.getvalue(), bool(names))

    def check_final_duals(self, solver_name, maximizing=False):
        model = lazy_scenario('low')
        if maximizing:
            model.obj.set_value(-model.obj.expr)
            model.obj.sense = pyo.maximize
        cache = {'low': model}
        metadata = {'low': scenario_metadata(model, 1)}
        context = MasterBuildContext(('low',), ('ROOT:0',), {'low': 0.}, (), not maximizing, 0.)
        options = dict(sp_solver=solver_name)
        owner = LShapedEvaluatorModel(('low',), context, 'test', None,
            options=options, mpicomm=MPI.COMM_SELF, local_scenarios=cache, extensions=LazyRows)
        state, _ = initialize(MPI.COMM_SELF, cache, metadata, context, options,
                              split_recourse, solve_owner=owner)
        oracle = state[0]
        solver = model._solver_plugin
        # The second lazy row was not needed at the wait-and-see optimum.
        self.assertEqual(len(model.lazy_rows), 1)
        result = oracle.evaluate_scenario(0, 1, (0.,))
        self.assertEqual(len(model.lazy_rows), 2)
        self.assertEqual(result.objective, 6.)
        self.assertIs(model._solver_plugin, solver)
        self.assertEqual(result.cut.constant, 6.)
        self.assertEqual(result.cut.coefficients, (-6.,))
        self.assertEqual(owner.extobject.calls[-1][1], 2)
        for x in (0., .5, 1., 2., 3.):
            true_recourse = 6*max(0., 1-x)
            self.assertLessEqual(result.cut.violation({'ROOT:0': x}, {'low': true_recourse}), 1e-7)

    def test_final_duals_nonpersistent(self):
        self.check_final_duals('highs')

    def test_final_duals_maximization(self):
        for solver in ('highs', 'xpress_persistent'):
            if pyo.SolverFactory(solver).available(exception_flag=False):
                with self.subTest(solver=solver):
                    self.check_final_duals(solver, maximizing=True)

    def test_late_bound_tightening_survives_master_bound_transfer(self):
        model = lazy_scenario('low')
        cache = {'low': model}
        metadata = {'low': scenario_metadata(model, 1)}
        context = MasterBuildContext(('low',), ('ROOT:0',), {'low': 0.}, (), True, 0.,
                                     first_stage_bounds=((0., 3.),))
        options = dict(sp_solver='highs')
        owner = LShapedEvaluatorModel(('low',), context, 'test', None,
            options=options, mpicomm=MPI.COMM_SELF, local_scenarios=cache)
        model.x.setlb(2.)  # Application bound added after preparation metadata.
        def split(m, coordinates):
            return split_recourse(m, coordinates, master_owns_bounds=True,
                                  master_bounds=context.first_stage_bounds)
        state, _ = initialize(MPI.COMM_SELF, cache, metadata, context, options,
                              split, solve_owner=owner)
        result = state[0].evaluate_scenario(0, 1, (1.,))
        self.assertEqual(result.status.value, 'infeasible')
        self.assertGreater(result.cut.violation({'ROOT:0': 1.}, {'low': 0.}), 0.)

    def test_final_duals_legacy_persistent_without_rebuild(self):
        solver = pyo.SolverFactory('xpress_persistent')
        if not solver.available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        cls = type(solver)
        original_set, original_duals = cls.set_instance, cls.load_duals
        registrations, dual_rows = [], []
        def register(instance, model, *args, **kwargs):
            registrations.append(model)
            return original_set(instance, model, *args, **kwargs)
        def load(instance, cons_to_load=None):
            rows = list(cons_to_load)
            dual_rows.append(rows)
            return original_duals(instance, cons_to_load=rows)
        with patch.object(cls, 'set_instance', register), patch.object(cls, 'load_duals', load):
            self.check_final_duals('xpress_persistent')
        self.assertEqual(len(registrations), 1)
        self.assertEqual([len(rows) for rows in dual_rows], [1, 1])
