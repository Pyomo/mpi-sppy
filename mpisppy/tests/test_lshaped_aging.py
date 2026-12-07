"""Numeric slack, exact aging rounds, application ACKs, and reactivation."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import pyomo.environ as pyo

from mpisppy.opt.lshaped_driver import MasterValidationCache
from mpisppy.tests.test_lshaped_admission import add, owner
from mpisppy.utils.lshaped.admission import select_grouped, select_local
from mpisppy.utils.lshaped.aging import CutAging
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.master import MasterDescriptor, MasterSolverState
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate


def install(o, aging, candidate, rows, epoch=0):
    aging.stage(candidate, rows, (), epoch)
    for row in rows:
        if row.scenario_id is not None:
            o.cut_pools[row.scenario_id].mark_delivered((row.cut_id,))
    if o.aggregation is not None:
        o.aggregation.mark_delivered()
    aging.acknowledge(candidate.candidate_id)


class TestCutAging(unittest.TestCase):
    def setup_row(self, threshold=10):
        o = owner(limit=1)
        o.options['cut_age_limit'] = threshold
        key = add(o, 'a', 1, 1., 0., True)
        candidate = MasterCandidate(1, (0.,), (0.,))
        rows = select_local(o, candidate)
        aging = CutAging(o)
        install(o, aging, candidate, rows)
        return o, aging, key

    def test_tenth_inactive_solution_retires_only_after_application_ack(self):
        o, aging, key = self.setup_row()
        with patch('pyomo.environ.value', side_effect=AssertionError('Pyomo slack evaluation')):
            for cid in range(2, 11):
                self.assertEqual(aging.plan(MasterCandidate(cid, (0.,), (2.,)), 0), ())
            current = MasterCandidate(11, (0.,), (2.,))
            retire = aging.plan(current, 0)
        self.assertEqual(retire, (key,))
        aging.stage(current, (), retire, 0)
        self.assertTrue(aging.entries[key].installed)
        self.assertEqual(o.cut_pools['a'].numeric_row(key).delivery, 'delivered')
        with self.assertRaisesRegex(LShapedProtocolError, 'ACK'):
            aging.acknowledge(99)
        aging.acknowledge(11)
        self.assertFalse(aging.entries[key].installed)
        self.assertEqual(o.cut_pools['a'].numeric_row(key).delivery, 'available')

    def test_tight_reset_and_background_does_not_age(self):
        _, aging, key = self.setup_row(2)
        self.assertEqual(aging.plan(MasterCandidate(2, (0.,), (2.,)), 0), ())
        background = MasterCandidate(3, (0.,), (2.,), phase='incumbent', deliver_cuts=False)
        self.assertEqual(aging.plan(background, 0), ())
        self.assertEqual(aging.entries[key].age, 1)
        aging.plan(MasterCandidate(4, (0.,), (1.,)), 0)
        self.assertEqual(aging.entries[key].age, 0)
        self.assertEqual(aging.plan(MasterCandidate(5, (0.,), (2.,)), 0), ())
        self.assertEqual(aging.plan(MasterCandidate(6, (0.,), (2.,)), 0), (key,))

    def test_cancelled_update_does_not_claim_installation_or_retirement(self):
        o, aging, key = self.setup_row(1)
        current = MasterCandidate(2, (0.,), (2.,))
        retired = aging.plan(current, 0)
        aging.stage(current, (), retired, 0)
        aging.cancel_pending()
        self.assertTrue(aging.entries[key].installed)
        self.assertEqual(o.cut_pools['a'].numeric_row(key).delivery, 'delivered')
        other = add(o, 'a', 3, 3., 0.)
        o.cut_pools['a'].mark_pending((other,))
        aging.stage(replace(current, candidate_id=3), (o.cut_pools['a'].record(other),), (), 0)
        o.cut_pools['a'].mark_delivered((other,))
        aging.cancel_pending()
        self.assertFalse(aging.entries[other].installed)
        self.assertEqual(o.cut_pools['a'].numeric_row(other).delivery, 'available')

    def test_reactivation_protected_until_incumbent_version_changes(self):
        o, aging, key = self.setup_row(1)
        candidate = MasterCandidate(2, (0.,), (2.,))
        retired = aging.plan(candidate, 0)
        aging.stage(candidate, (), retired, 0)
        aging.acknowledge(2)
        current = MasterCandidate(3, (0.,), (0.,))
        install(o, aging, current, select_local(o, current), epoch=0)
        self.assertEqual(aging.stats['reactivated'], 1)
        self.assertEqual(aging.plan(MasterCandidate(4, (0.,), (2.,)), 0), ())
        self.assertEqual(aging.plan(MasterCandidate(5, (0.,), (2.,)), 1), (key,))

    def test_actual_master_snapshot_and_disabled_aging(self):
        o, aging, key = self.setup_row(1)
        current = MasterCandidate(2, (0.,), (0.,), source='stabilized_master',
                                  screening_values=(0.,), screening_eta_values=(2.,))
        self.assertEqual(aging.plan(current, 0), (key,))
        o, aging, _ = self.setup_row(0)
        self.assertEqual(aging.plan(current, 0), ())

    def test_startup_and_feasibility_never_registered(self):
        o = owner()
        key = add(o, 'a', 0, 1., 0.)
        o.cut_pools['a'].mark_pending((key,))
        o.cut_pools['a'].mark_delivered((key,))
        aging = CutAging(o)
        self.assertEqual(aging.entries, {})
        feasibility = CutRecord('feasibility', 'a', 1, 1., (), ())
        aging.stage(MasterCandidate(1, (0.,), (2.,)), (feasibility,), (), 0)
        aging.acknowledge(1)
        self.assertEqual(aging.entries, {})

    def test_group_age_and_reactivation_retain_constituent_identity(self):
        o = owner(grouped=True, limit=1)
        o.options['cut_age_limit'] = 1
        add(o, 'a', 1, 4., 0., True)
        add(o, 'b', 1, 1., 0., True)
        candidate = MasterCandidate(1, (0.,), (0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        key = rows[0].cut_id
        aging = CutAging(o)
        install(o, aging, candidate, rows)
        # The installed group cut has positive slack at eta_g=10.
        current = MasterCandidate(2, (0.,), (10.,))
        self.assertEqual(aging.plan(current, 0), (key,))
        aging.stage(current, (), (key,), 0)
        self.assertIn(key, o.aggregation._known)
        aging.acknowledge(2)
        self.assertNotIn(key, o.aggregation._known)
        self.assertNotIn(key, o.aggregation._local_sources)
        self.assertTrue(all(key not in pool.aggregation_history for pool in o.cut_pools.values()))
        # Same canonical constituents on a new evaluation reproduce that ID.
        add(o, 'a', 3, 4., 0., True)
        add(o, 'b', 3, 1., 0., True)
        new = MasterCandidate(3, (0.,), (0.,))
        rows = select_grouped(o, new, select_local(o, new))
        self.assertEqual(rows[0].cut_id, key)
        install(o, aging, new, rows)
        self.assertEqual(aging.entries[key].protected_version, 0)

    def test_master_deletes_rows_and_orphan_variable_use_without_expression_walks(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 5))
        model.eta = pyo.Var(bounds=(0, None))
        model.obj = pyo.Objective(expr=model.eta)
        descriptor = MasterDescriptor(model, {'x': model.x}, {'a': model.eta}, actual_cost=lambda: 0.)
        cache = MasterValidationCache(descriptor)
        state = MasterSolverState(descriptor, 'highs')
        cut = CutRecord('row', 'a', 1, 1., ('x',), (-1.,), (('a', -1.),))
        state.install_cut(cut)
        cache.add_cut(cut)
        self.assertEqual(cache._cut_used['row'].size, 1)  # eta used by original objective.
        self.assertIn(id(model.x), cache.used)

        state.persistent = True
        native = Mock()
        state.solver = native
        with patch('pyomo.environ.value', side_effect=AssertionError('expression evaluation')), \
             patch.object(model, 'component_data_objects', side_effect=AssertionError('model traversal')):
            state.retire_cut('row')
            cache.remove_cut('row')
            cache.complete_unused_variables()
        native.remove_constraint.assert_called_once()
        self.assertEqual(len(model._lshaped_received_cuts), 0)
        self.assertEqual(state._installed_cut_rows, {})
        self.assertNotIn(id(model.x), cache.used)
        self.assertEqual(model.x.value, 0.)
        state.install_cut(cut)
        cache.add_cut(cut)
        native.add_constraint.assert_called_once()
        self.assertEqual(len(model._lshaped_received_cuts), 1)
        self.assertIn(id(model.x), cache.used)

    def test_native_row_removal_and_reinstallation(self):
        for solver in ('highs', 'xpress_persistent', 'cplex_persistent', 'gurobi_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(bounds=(0, 5))
                model.eta = pyo.Var(bounds=(0, None))
                model.obj = pyo.Objective(expr=model.eta)
                descriptor = MasterDescriptor(model, {'x': model.x}, {'a': model.eta}, actual_cost=lambda: 0.)
                state = MasterSolverState(descriptor, solver)
                cut = CutRecord('row', 'a', 1, 8., ('x',), (-1.,), (('a', -1.),))
                state.install_cut(cut)
                state.solve()
                self.assertAlmostEqual(model.eta.value, 3.)
                state.retire_cut('row')
                state.solve()
                self.assertAlmostEqual(model.eta.value, 0.)
                self.assertEqual(len(model._lshaped_received_cuts), 0)
                state.install_cut(cut)
                state.solve()
                self.assertAlmostEqual(model.eta.value, 3.)


if __name__ == '__main__':
    unittest.main()
