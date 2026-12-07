"""Shared presolve bounds, empty workers, and infeasibility results."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo
from pyomo.common.errors import InfeasibleConstraintException

from mpisppy import MPI
from mpisppy.opt.presolve import SPFBBT, SPPresolve
from mpisppy.utils import sputils


def scenario(name, tight=False):
    model = pyo.ConcreteModel(name=name)
    model.x = pyo.Var(bounds=(0, 10))
    model.y = pyo.Var(bounds=(0, 2))
    model.z = pyo.Var(bounds=(0, 10))
    model.row = pyo.Constraint(expr=model.x + model.y >= (5 if tight else 0))
    model.follow = pyo.Constraint(expr=model.z >= model.x)
    model.obj = pyo.Objective(expr=model.x + model.y + model.z)
    sputils.attach_root_node(model, model.x, [model.x])
    model._mpisppy_data = SimpleNamespace(nlens={'ROOT': 1},
                                         nonant_indices={('ROOT', 0): model.x})
    return model


class PresolveOwner(SimpleNamespace):
    pass


def owner(models, comm=MPI.COMM_SELF):
    return PresolveOwner(local_scenarios=models, mpicomm=comm,
                           comms={'ROOT': comm}, _presolve_nlens={'ROOT': 1},
                           options={'solver_name': 'highs'},
                           allreduce_or=lambda value: comm.allreduce(value, op=MPI.LOR))


class TestPresolveSerial(unittest.TestCase):
    def test_final_pass_reconciles_and_propagates_local_bounds(self):
        loose, tight = scenario('loose'), scenario('tight', True)
        opt = owner({'loose': loose, 'tight': tight})
        presolve = SPFBBT(opt)
        self.assertTrue(presolve.presolve())
        self.assertEqual(loose.x.lb, 3)
        self.assertEqual(loose.z.lb, 3)
        self.assertEqual(tight.x.lb, 3)
        self.assertEqual(presolve._lower_bound_cache['loose', 'ROOT'][0], 0)

    def test_no_constraint_model(self):
        model = scenario('empty')
        model.del_component(model.row)
        model.del_component(model.follow)
        opt = owner({'empty': model})
        presolve = SPFBBT(opt)
        self.assertFalse(presolve.presolve())

    def test_full_obbt_uses_variable_keys(self):
        solver = next((name for name in ('xpress_direct', 'gurobi_direct', 'cplex_direct', 'glpk')
                       if pyo.SolverFactory(name).available(exception_flag=False)), None)
        if solver is None:
            self.skipTest('requires a solver supported by Pyomo obbt_analysis')
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 10))
        model.y = pyo.Var(bounds=(0, 10))
        model.a = pyo.Constraint(expr=model.x + model.y <= 5)
        model.b = pyo.Constraint(expr=model.x - model.y <= 1)
        model.obj = pyo.Objective(expr=model.x + model.y)
        # Put y in the nonant list, so the stronger bound x<=3 demonstrates
        # that full OBBT updates recourse VarData keys as well as nonants.
        sputils.attach_root_node(model, model.y, [model.y])
        model._mpisppy_data = SimpleNamespace(nlens={'ROOT': 1},
            nonant_indices={('ROOT', 0): model.y})
        for full in (False, True):
            with self.subTest(full=full):
                clone = model.clone()
                opt = owner({'s': clone})
                SPPresolve(opt, {'obbt': True, 'obbt_options': {
                    'solver_name': solver, 'nonant_variables_only': not full}}).presolve()
                self.assertAlmostEqual(clone.x.ub, 3 if full else 5)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestPresolveMPI(unittest.TestCase):
    def test_empty_root_rank_joins_bounds_and_movement_collectives(self):
        rank = MPI.COMM_WORLD.rank
        models = {} if rank == 0 else {str(rank): scenario(str(rank), rank == 2)}
        opt = owner(models, MPI.COMM_WORLD)
        self.assertTrue(SPPresolve(opt).presolve())
        for model in models.values():
            self.assertEqual(model.x.lb, 3)
            self.assertEqual(model.z.lb, 3)

    def test_local_infeasibility_reaches_every_rank(self):
        rank = MPI.COMM_WORLD.rank
        models = {} if rank == 0 else {str(rank): scenario(str(rank), rank == 2)}
        if rank == 2:
            models[str(rank)].x.setub(1)
        opt = owner(models, MPI.COMM_WORLD)
        with self.assertRaises(InfeasibleConstraintException):
            SPPresolve(opt).presolve()

    def test_constructor_infeasibility_reaches_empty_workers(self):
        rank = MPI.COMM_WORLD.rank
        models = {} if rank == 0 else {str(rank): scenario(str(rank))}
        opt = owner(models, MPI.COMM_WORLD)
        from mpisppy.opt.presolve import IntervalTightener
        original = IntervalTightener.set_instance
        def infeasible(instance, model):
            if rank == 2:
                raise InfeasibleConstraintException('infeasible during setup')
            return original(instance, model)
        with patch.object(IntervalTightener, 'set_instance', infeasible):
            with self.assertRaisesRegex(InfeasibleConstraintException, 'infeasible during setup'):
                SPPresolve(opt)

    def test_conflicting_nonant_bounds_are_infeasible_on_every_rank(self):
        rank = MPI.COMM_WORLD.rank
        models = {} if rank == 0 else {str(rank): scenario(str(rank))}
        if rank == 1:
            models[str(rank)].x.setub(1)
        elif rank == 2:
            models[str(rank)].x.setlb(3)
        opt = owner(models, MPI.COMM_WORLD)
        with self.assertRaisesRegex(InfeasibleConstraintException, 'lower bound greater than upper'):
            SPPresolve(opt).presolve()

    def abort_constructor_failure(self, with_infeasibility=False):
        rank = MPI.COMM_WORLD.rank
        models = {} if rank == 0 else {str(rank): scenario(str(rank))}
        opt = owner(models, MPI.COMM_WORLD)
        from mpisppy.opt.presolve import IntervalTightener
        original = IntervalTightener.set_instance
        def fail_one(instance, model):
            if with_infeasibility and rank == 1:
                raise InfeasibleConstraintException('infeasible on another rank')
            if rank == 2:
                raise ArithmeticError('test interval backend failure')
            return original(instance, model)
        with patch.object(IntervalTightener, 'set_instance', fail_one):
            SPPresolve(opt)
