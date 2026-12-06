###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Unit tests for ``XhatInnerBoundBase._try_file_xhat``.

Covers: off-by-default, missing file, multi-stage reject, length
mismatch, happy path (finite ``Eobj`` → ``update_if_improving``),
and infeasibility-style result (non-finite ``Eobj`` → no update, nonants
restored).

The tests stub out ``self.opt`` and the spoke's bound-update method so
that no MPI, solver, or full cylinder wiring is needed.
"""

import math
import os
import tempfile
import unittest

import numpy as np
import pyomo.environ as pyo

import mpisppy.utils.sputils as sputils
from mpisppy.cylinders.xhatbase import XhatInnerBoundBase
from mpisppy.spbase import SPBase


def _binary_scenario(sname, **_):
    m = pyo.ConcreteModel(name=sname)
    m.x = pyo.Var([0, 1, 2], domain=pyo.Binary)
    m.fsc = pyo.Expression(expr=m.x[0] + m.x[1] + m.x[2])
    m.obj = pyo.Objective(expr=m.x[0] + m.x[1] + m.x[2])
    sputils.attach_root_node(m, m.fsc, [m.x])
    m._mpisppy_probability = "uniform"
    return m


def _make_sp(num=2, options=None):
    opts = {"toc": False, "verbose": False}
    if options is not None:
        opts.update(options)
    return SPBase(
        options=opts,
        all_scenario_names=[f"scen{i}" for i in range(num)],
        scenario_creator=_binary_scenario,
    )


class _FakeXhatEval:
    """Just enough ``Xhat_Eval`` surface for ``_try_file_xhat``."""

    def __init__(self, sp, evaluate_result, infeasP=0.0, spcomm=None):
        self.local_scenarios = sp.local_scenarios
        self.options = sp.options
        self.multistage = sp.multistage
        self._evaluate_result = evaluate_result
        self._infeasP = infeasP
        self.spcomm = spcomm
        self.evaluate_calls = []
        self.restore_calls = 0

    def evaluate(self, nonant_cache):
        self.evaluate_calls.append(nonant_cache)
        return self._evaluate_result

    def no_incumbent_prob(self):
        return self._infeasP

    def _restore_nonants(self):
        self.restore_calls += 1


def _make_helper(sp, evaluate_result=None, infeasP=0.0, spcomm=None):
    """Build an ``XhatInnerBoundBase``-shaped object without going through
    its __init__ (which needs the whole spoke stack)."""
    h = XhatInnerBoundBase.__new__(XhatInnerBoundBase)
    h.opt = _FakeXhatEval(sp, evaluate_result, infeasP=infeasP, spcomm=spcomm)
    h.cylinder_rank = 0
    h.updates = []

    def _fake_update(eobj):
        h.updates.append(eobj)
        return True
    h.update_if_improving = _fake_update
    return h


def _write_npy(values):
    fd, path = tempfile.mkstemp(suffix=".npy")
    os.close(fd)
    np.save(path, np.array(values, dtype=float))
    return path


def _write_csv(node_to_rows):
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    sputils.write_nonant_tree_csv(path, node_to_rows)
    return path


class TestFileXhatDisabled(unittest.TestCase):

    def test_off_by_default_is_noop(self):
        sp = _make_sp()
        helper = _make_helper(sp, evaluate_result=10.0)
        helper._try_file_xhat()
        self.assertEqual(helper.opt.evaluate_calls, [])
        self.assertEqual(helper.updates, [])

    def test_empty_string_path_is_noop(self):
        sp = _make_sp(options={"xhat_from_file": ""})
        helper = _make_helper(sp, evaluate_result=10.0)
        helper._try_file_xhat()
        self.assertEqual(helper.opt.evaluate_calls, [])


class TestFileXhatHardFails(unittest.TestCase):

    def test_missing_file_raises(self):
        sp = _make_sp(options={"xhat_from_file": "/tmp/does_not_exist_xhat.npy"})
        helper = _make_helper(sp, evaluate_result=10.0)
        with self.assertRaises(RuntimeError) as cm:
            helper._try_file_xhat()
        self.assertIn("does not exist", str(cm.exception))

    def test_length_mismatch_raises(self):
        # Problem has 3 binary nonants; file has 2.
        path = _write_npy([1.0, 0.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=10.0)
            with self.assertRaises(RuntimeError) as cm:
                helper._try_file_xhat()
            msg = str(cm.exception)
            self.assertIn("length", msg)
            self.assertIn("2", msg)
            self.assertIn("3", msg)
        finally:
            os.remove(path)

    def test_multistage_raises(self):
        path = _write_npy([1.0, 0.0, 1.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=10.0)
            helper.opt.multistage = True  # force the multi-stage path
            with self.assertRaises(RuntimeError) as cm:
                helper._try_file_xhat()
            self.assertIn("two-stage", str(cm.exception))
        finally:
            os.remove(path)


class TestFileXhatCsv(unittest.TestCase):
    """The by-name .csv path (works for any number of stages)."""

    def test_csv_happy_path_evaluates_by_name(self):
        # node-local names for _binary_scenario's ROOT node are x[0..2]
        path = _write_csv(
            {"ROOT": [("x[0]", 1.0), ("x[1]", 0.0), ("x[2]", 1.0)]})
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=42.0)
            helper._try_file_xhat()
            self.assertEqual(len(helper.opt.evaluate_calls), 1)
            np.testing.assert_array_equal(
                helper.opt.evaluate_calls[0]["ROOT"], [1.0, 0.0, 1.0])
            self.assertEqual(helper.updates, [42.0])
            self.assertEqual(helper.opt.restore_calls, 1)
        finally:
            os.remove(path)

    def test_csv_order_follows_model_not_file(self):
        # file lists the vars in a different order; result must follow the
        # model's nonant_vardata_list order (x[0], x[1], x[2])
        path = _write_csv(
            {"ROOT": [("x[2]", 1.0), ("x[0]", 1.0), ("x[1]", 0.0)]})
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=1.0)
            helper._try_file_xhat()
            np.testing.assert_array_equal(
                helper.opt.evaluate_calls[0]["ROOT"], [1.0, 0.0, 1.0])
        finally:
            os.remove(path)

    def test_csv_extra_nodes_ignored(self):
        # a deeper node in the file is ignored for this two-stage model
        path = _write_csv({
            "ROOT": [("x[0]", 1.0), ("x[1]", 1.0), ("x[2]", 0.0)],
            "ROOT_0": [("y", 5.0)],
        })
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=2.0)
            helper._try_file_xhat()
            self.assertEqual(set(helper.opt.evaluate_calls[0]), {"ROOT"})
        finally:
            os.remove(path)

    def test_csv_missing_variable_raises(self):
        path = _write_csv({"ROOT": [("x[0]", 1.0), ("x[1]", 0.0)]})  # no x[2]
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=1.0)
            with self.assertRaises(RuntimeError) as cm:
                helper._try_file_xhat()
            self.assertIn("x[2]", str(cm.exception))
        finally:
            os.remove(path)


class TestFileXhatHappyPath(unittest.TestCase):

    def test_finite_eobj_updates_and_restores(self):
        path = _write_npy([1.0, 0.0, 1.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=42.0)
            helper._try_file_xhat()
            # evaluate was called with {'ROOT': [1,0,1]}
            self.assertEqual(len(helper.opt.evaluate_calls), 1)
            nc = helper.opt.evaluate_calls[0]
            self.assertIn("ROOT", nc)
            np.testing.assert_array_equal(nc["ROOT"], [1.0, 0.0, 1.0])
            # update_if_improving received Eobj
            self.assertEqual(helper.updates, [42.0])
            # nonants were restored for the subsequent main loop
            self.assertEqual(helper.opt.restore_calls, 1)
        finally:
            os.remove(path)

    def test_caches_file_values_not_restored_ones(self):
        """Issue #884: the solution caches are filled from whatever is on
        the nonants when update_if_improving runs. The restore puts back
        the xhat_prep cache, taken before any solve (None -> NaN), so the
        update has to see the file's values, not the restored ones. Runs
        the real Spoke.update_if_improving and
        SPBase.update_best_solution_if_improving; only the sends to the
        hub are stubbed."""
        path = _write_npy([1.0, 0.0, 1.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=42.0)

            def _evaluate(nonant_cache):  # like Xhat_Eval: fixes the nonants
                for s in sp.local_scenarios.values():
                    for v, val in zip(s._mpisppy_data.nonant_indices.values(),
                                      nonant_cache["ROOT"]):
                        v.fix(val)
                return 42.0

            def _restore():  # the pre-solve cache: no values yet
                for s in sp.local_scenarios.values():
                    for v in s._mpisppy_data.nonant_indices.values():
                        v.unfix()
                        v.set_value(None)

            helper.opt.evaluate = _evaluate
            helper.opt._restore_nonants = _restore
            helper.opt.update_best_solution_if_improving = \
                sp.update_best_solution_if_improving
            del helper.update_if_improving  # use the real Spoke method
            helper.is_minimizing = True
            helper.best_inner_bound = math.inf
            sent = []
            helper.send_latest_xhat = lambda: sent.append("latest")
            helper.send_best_xhat = lambda: sent.append("best")
            helper.send_bound = lambda value: sent.append(value)
            helper._maybe_write_incumbent_on_improvement = lambda: None

            helper._try_file_xhat()

            self.assertEqual(helper.best_inner_bound, 42.0)
            self.assertEqual(sp.best_solution_obj_val, 42.0)
            self.assertEqual(sent, ["latest", 42.0, "best"])
            for s in sp.local_scenarios.values():
                np.testing.assert_array_equal(
                    s._mpisppy_data.latest_nonant_solution_cache,
                    [1.0, 0.0, 1.0])
                cache = s._mpisppy_data.best_solution_cache
                self.assertEqual(
                    [cache[v] for v in
                     s._mpisppy_data.nonant_indices.values()],
                    [1, 0, 1])
                # and the main loop still starts from the restored state
                for v in s._mpisppy_data.nonant_indices.values():
                    self.assertIsNone(v.value)
        finally:
            os.remove(path)

    def test_infeasible_like_eobj_does_not_update_but_still_restores(self):
        """When evaluate reports a non-finite objective (some scenario
        was infeasible), the helper must NOT call update_if_improving —
        but it must still restore nonants."""
        path = _write_npy([1.0, 0.0, 1.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=float("inf"))
            helper._try_file_xhat()
            self.assertEqual(len(helper.opt.evaluate_calls), 1)
            self.assertEqual(helper.updates, [])
            self.assertEqual(helper.opt.restore_calls, 1)
        finally:
            os.remove(path)

    def test_none_eobj_does_not_update(self):
        """Evaluate returning None is the 'no expected value' case —
        skip the update, still restore."""
        path = _write_npy([1.0, 0.0, 1.0])
        try:
            sp = _make_sp(options={"xhat_from_file": path})
            helper = _make_helper(sp, evaluate_result=None)
            helper._try_file_xhat()
            self.assertEqual(helper.updates, [])
            self.assertEqual(helper.opt.restore_calls, 1)
        finally:
            os.remove(path)


class _FakeSendArray:
    def __init__(self, length):
        self._arr = np.zeros(length)

    def value_array(self):
        return self._arr


class _FakeSpcomm:
    """Just enough of SPCommunicator for ``pack_no_good_feasibility_cut``."""

    def __init__(self, buffer_length):
        from mpisppy.cylinders.spwindow import Field
        self.send_buffers = {
            Field.XHAT_FEASIBILITY_CUT: _FakeSendArray(buffer_length),
        }
        self.sent = []

    def is_send_field_registered(self, field):
        return field in self.send_buffers

    def put_send_buffer(self, send_array, field):
        self.sent.append((send_array.value_array().copy(), field))


def _set_xhat(sp, xhat_values):
    """Write xhat values into every local scenario's nonant vars."""
    for s in sp.local_scenarios.values():
        for v, val in zip(s._mpisppy_data.nonant_indices.values(), xhat_values):
            v.set_value(val)


class TestFileXhatEmitsFeasibilityCut(unittest.TestCase):
    """End-to-end on the cylinder side: feeding an infeasible binary xhat
    via ``--xhat-from-file`` plus ``--xhat-feasibility-cuts-count > 0``
    must populate the ``XHAT_FEASIBILITY_CUT`` send buffer with the
    no-good row for that xhat and call ``put_send_buffer``.

    Stubs ``Xhat_Eval`` so no solver/MPI is needed; the spcomm side is
    a simple capture, identical to the pattern in
    ``test_xhat_feasibility_cuts.py``."""

    def _setup(self, xhat_values, cuts_count=1):
        path = _write_npy(xhat_values)
        sp = _make_sp(options={
            "xhat_from_file": path,
            "xhat_feasibility_cuts_count": cuts_count,
        })
        # Fix nonants to the infeasible candidate so pack_no_good_*
        # reads them back correctly. (Real evaluate would do this via
        # _fix_nonants; the fake skips that, so we do it directly.)
        _set_xhat(sp, xhat_values)
        nonant_len = len(xhat_values)
        spcomm = _FakeSpcomm(cuts_count * (nonant_len + 1) + 1)
        # evaluate_result is irrelevant on the infeasible path; what
        # drives cut emission is no_incumbent_prob() != 0.
        helper = _make_helper(sp, evaluate_result=None, infeasP=0.5,
                              spcomm=spcomm)
        return path, helper, spcomm

    def test_infeasible_file_xhat_emits_no_good_cut(self):
        from mpisppy.cylinders.spwindow import Field
        path, helper, spcomm = self._setup([1.0, 0.0, 1.0])
        try:
            helper._try_file_xhat()
        finally:
            os.remove(path)
        # One emission, on the right field.
        self.assertEqual(len(spcomm.sent), 1)
        buf, field = spcomm.sent[0]
        self.assertEqual(field, Field.XHAT_FEASIBILITY_CUT)
        # Row format for xhat=[1,0,1]:
        #   constant = (#ones) - 1 = 1
        #   coefs    = [1 - 2*1, 1 - 2*0, 1 - 2*1] = [-1, 1, -1]
        #   tail count slot = 1.0
        np.testing.assert_array_equal(buf[:4], [1.0, -1.0, 1.0, -1.0])
        self.assertEqual(buf[-1], 1.0)
        # Cut excludes its own xhat: constant + sum(coef * xhat) < 0.
        lhs = buf[0] + sum(c * x for c, x in zip(buf[1:4], [1.0, 0.0, 1.0]))
        self.assertLess(lhs, 0.0)
        # No inner-bound improvement (infeasible candidate).
        self.assertEqual(helper.updates, [])
        # Nonants restored.
        self.assertEqual(helper.opt.restore_calls, 1)

    def test_feature_off_file_xhat_does_not_emit(self):
        """Same setup but xhat_feasibility_cuts_count=0 — pack helper
        early-returns and put_send_buffer is never called."""
        path, helper, spcomm = self._setup([1.0, 0.0, 1.0], cuts_count=0)
        # cuts_count=0 means the buffer would be size 1; rebuild spcomm.
        helper.opt.spcomm = _FakeSpcomm(1)
        try:
            helper._try_file_xhat()
        finally:
            os.remove(path)
        self.assertEqual(helper.opt.spcomm.sent, [])
        self.assertEqual(helper.updates, [])
        self.assertEqual(helper.opt.restore_calls, 1)

    def test_feasible_file_xhat_does_not_emit(self):
        """Eobj is finite and no_incumbent_prob is 0 — no cut emission,
        and update_if_improving is called."""
        path = _write_npy([1.0, 0.0, 1.0])
        sp = _make_sp(options={
            "xhat_from_file": path,
            "xhat_feasibility_cuts_count": 1,
        })
        _set_xhat(sp, [1.0, 0.0, 1.0])
        spcomm = _FakeSpcomm(1 * (3 + 1) + 1)
        helper = _make_helper(sp, evaluate_result=42.0, infeasP=0.0,
                              spcomm=spcomm)
        try:
            helper._try_file_xhat()
        finally:
            os.remove(path)
        self.assertEqual(spcomm.sent, [])
        self.assertEqual(helper.updates, [42.0])
        self.assertEqual(helper.opt.restore_calls, 1)


class TestMathIsfinite(unittest.TestCase):
    """Sanity check that math.isfinite is the predicate we intend:
    inf is not finite, large real is finite."""

    def test_finite_positive(self):
        self.assertTrue(math.isfinite(1e18))

    def test_infinity_not_finite(self):
        self.assertFalse(math.isfinite(float("inf")))

    def test_nan_not_finite(self):
        self.assertFalse(math.isfinite(float("nan")))


class TestConfigArgRegistration(unittest.TestCase):
    def test_xhat_from_file_args_registers_with_default_none(self):
        from mpisppy.utils import config as cfgmod
        cfg = cfgmod.Config()
        cfg.xhat_from_file_args()
        self.assertIn("xhat_from_file", cfg)
        self.assertIsNone(cfg.get("xhat_from_file"))

    def test_generic_parsing_registers_the_flag(self):
        """Covers the cfg.xhat_from_file_args() call inside
        mpisppy.generic.parsing.parse_args."""
        import sys
        import types

        import mpisppy.generic.parsing as parsing

        stub = types.ModuleType("__stub_model_for_parse_args__")
        def inparser_adder(cfg):
            cfg.add_to_config("num_scens", "stub", int, default=1)
        stub.inparser_adder = inparser_adder

        saved_argv = sys.argv
        sys.argv = ["prog"]
        try:
            cfg = parsing.parse_args(stub)
        finally:
            sys.argv = saved_argv

        self.assertIn("xhat_from_file", cfg)


class TestXhatPrepCallSite(unittest.TestCase):
    """Covers the ``self._try_file_xhat()`` call inside ``xhat_prep``.

    We stub ``self.opt`` with the minimum that xhat_prep touches and
    leave ``options['xhat_from_file']`` unset, so the real
    ``_try_file_xhat`` early-returns and the spoke's xhat_prep flow
    exercises the call site without needing an npy file."""

    def test_xhat_prep_invokes_try_file_xhat(self):
        import mpisppy.cylinders.xhatbase as cxb
        from mpisppy.utils.xhat_eval import Xhat_Eval

        sp = _make_sp()

        class _StubExt:
            def pre_iter0(self): pass
            def post_iter0(self): pass

        class _StubXhatEval(Xhat_Eval):
            def __init__(self2):
                # Skip Xhat_Eval.__init__; set the attributes used by
                # xhat_prep and _try_file_xhat's early-return branch.
                self2.options = {"verbose": False, "xhat_from_file": None}
                self2.local_scenarios = sp.local_scenarios
                self2.extensions = None
                self2.multistage = sp.multistage
                self2.E1 = 1.0
                self2.E1_tolerance = 1e-5
            def _save_original_nonants(self2): pass
            def _lazy_create_solvers(self2): pass
            def _update_E1(self2): pass
            def _save_nonants(self2): pass

        spoke_obj = cxb.XhatInnerBoundBase.__new__(cxb.XhatInnerBoundBase)
        spoke_obj.opt = _StubXhatEval()
        spoke_obj.cylinder_rank = 0
        spoke_obj.xhat_extension = lambda: _StubExt()

        calls = {"n": 0}
        original_try = cxb.XhatInnerBoundBase._try_file_xhat

        def _spy(self):
            calls["n"] += 1
            original_try(self)  # exercises the "path is None → return" branch
        cxb.XhatInnerBoundBase._try_file_xhat = _spy
        try:
            spoke_obj.xhat_prep()
        finally:
            cxb.XhatInnerBoundBase._try_file_xhat = original_try
        self.assertEqual(calls["n"], 1)


if __name__ == "__main__":
    unittest.main()
