###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Tests for mpisppy/utils/solver_spec.py solver_specification() function.

These tests cover the logic that looks up a solver name and options from
a Config object, supporting plain, prefixed, and list-of-prefix lookups.
No actual solver is required.
"""

import unittest
from unittest.mock import patch

import mpisppy.tests.examples.farmer as farmer
from mpisppy.opt.ef import ExtensiveForm
from mpisppy.utils.amalgamator import Amalgamator
from mpisppy.utils.config import Config
from mpisppy.utils.solver_spec import solver_specification


class TestSolverSpecificationNoPrefix(unittest.TestCase):
    """Tests with an empty-string prefix (the common case)."""

    def _make_cfg(self, solver_name=None, solver_options=None):
        cfg = Config()
        cfg.add_solver_specs()
        if solver_name is not None:
            cfg.solver_name = solver_name
        if solver_options is not None:
            cfg.solver_options = solver_options
        return cfg

    def test_returns_solver_name(self):
        cfg = self._make_cfg(solver_name="glpk")
        sroot, name, opts = solver_specification(cfg, prefix="")
        self.assertEqual(name, "glpk")

    def test_returns_empty_string_sroot(self):
        cfg = self._make_cfg(solver_name="glpk")
        sroot, name, opts = solver_specification(cfg, prefix="")
        self.assertEqual(sroot, "")

    def test_returns_empty_options_when_none(self):
        cfg = self._make_cfg(solver_name="glpk")
        sroot, name, opts = solver_specification(cfg, prefix="")
        self.assertEqual(opts, {})

    def test_returns_parsed_options(self):
        cfg = self._make_cfg(solver_name="glpk", solver_options="threads=4 mipgap=0.01")
        sroot, name, opts = solver_specification(cfg, prefix="")
        self.assertEqual(opts["threads"], 4)
        self.assertAlmostEqual(opts["mipgap"], 0.01)

    def test_missing_solver_name_raises_runtime_error(self):
        cfg = self._make_cfg()  # solver_name stays None
        with self.assertRaises(RuntimeError):
            solver_specification(cfg, prefix="")

    def test_missing_solver_name_no_required_does_not_raise(self):
        cfg = self._make_cfg()  # solver_name stays None
        # name_required=False: the for/else skips without raising;
        # returns None for solver_name and {} for solver_options.
        sroot, name, opts = solver_specification(cfg, prefix="", name_required=False)
        self.assertIsNone(name)
        self.assertEqual(opts, {})


class TestSolverSpecificationWithPrefix(unittest.TestCase):
    """Tests with a non-empty prefix (e.g. 'PH')."""

    def _make_cfg_with_prefix(self, prefix, solver_name=None, solver_options=None):
        cfg = Config()
        cfg.add_solver_specs(prefix=prefix)
        name_key = f"{prefix}_solver_name"
        opts_key = f"{prefix}_solver_options"
        if solver_name is not None:
            cfg[name_key] = solver_name
        if solver_options is not None:
            cfg[opts_key] = solver_options
        return cfg

    def test_prefixed_solver_name(self):
        cfg = self._make_cfg_with_prefix("PH", solver_name="cplex")
        sroot, name, opts = solver_specification(cfg, prefix="PH")
        self.assertEqual(name, "cplex")
        self.assertEqual(sroot, "PH")

    def test_prefixed_solver_options_parsed(self):
        cfg = self._make_cfg_with_prefix("EF", solver_name="cplex",
                                          solver_options="threads=2")
        sroot, name, opts = solver_specification(cfg, prefix="EF")
        self.assertEqual(opts["threads"], 2)

    def test_prefix_not_in_cfg_raises(self):
        cfg = Config()
        cfg.add_solver_specs(prefix="PH")
        # PH_solver_name is None → should raise
        with self.assertRaises(RuntimeError):
            solver_specification(cfg, prefix="PH")


class TestSolverSpecificationListOfPrefixes(unittest.TestCase):
    """Tests with a list of prefixes."""

    def test_first_found_in_list(self):
        cfg = Config()
        cfg.add_solver_specs(prefix="PH")
        cfg.add_solver_specs()  # empty-prefix solver_name
        cfg["PH_solver_name"] = "gurobi"
        cfg["solver_name"] = "cplex"
        sroot, name, opts = solver_specification(cfg, prefix=["PH", ""])
        # PH comes first, so we should get gurobi
        self.assertEqual(name, "gurobi")
        self.assertEqual(sroot, "PH")

    def test_fallback_to_second_in_list(self):
        cfg = Config()
        cfg.add_solver_specs(prefix="PH")
        cfg.add_solver_specs()
        # PH_solver_name is None, but solver_name is set
        cfg["solver_name"] = "xpress"
        sroot, name, opts = solver_specification(cfg, prefix=["PH", ""])
        self.assertEqual(name, "xpress")
        self.assertEqual(sroot, "")

    def test_none_found_in_list_raises(self):
        cfg = Config()
        cfg.add_solver_specs(prefix="PH")
        cfg.add_solver_specs()
        # Neither PH_solver_name nor solver_name is set
        with self.assertRaises(RuntimeError):
            solver_specification(cfg, prefix=["PH", ""])

    def test_single_element_tuple_same_as_string(self):
        cfg = Config()
        cfg.add_solver_specs()
        cfg["solver_name"] = "glpk"
        sroot, name, opts = solver_specification(cfg, prefix=("",))
        self.assertEqual(name, "glpk")


class TestEFMipgap(unittest.TestCase):
    """--EF-mipgap reaches the options of every EF solve."""

    def _cfg(self, **values):
        cfg = Config()
        cfg.popular_args()
        cfg.EF_base()
        for name, value in dict({"EF_solver_name": "cplex"}, **values).items():
            cfg[name] = value
        return cfg

    def test_flag_is_used(self):
        for prefix in ("EF", ["EF", ""]):
            with self.subTest(prefix=prefix):
                _, _, opts = solver_specification(self._cfg(EF_mipgap=0.25), prefix)
                self.assertEqual(opts, {"mipgap": 0.25})

    def test_flag_overrides_the_string(self):
        cfg = self._cfg(EF_mipgap=0.25, EF_solver_options="threads=2 mipgap=0.5")
        _, _, opts = solver_specification(cfg, "EF")
        self.assertEqual(opts, {"threads": 2, "mipgap": 0.25})

    def test_string_alone(self):
        cfg = self._cfg(EF_solver_options="mipgap=0.5")
        _, _, opts = solver_specification(cfg, "EF")
        self.assertEqual(opts, {"mipgap": 0.5})

    def test_used_when_only_the_general_solver_is_named(self):
        cfg = self._cfg(EF_solver_name=None, solver_name="cplex", EF_mipgap=0.25)
        _, _, opts = solver_specification(cfg, ["EF", ""])
        self.assertEqual(opts, {"mipgap": 0.25})

    def test_other_prefixes_do_not_get_it(self):
        cfg = self._cfg(solver_name="cplex", EF_mipgap=0.25)
        _, _, opts = solver_specification(cfg, "")
        self.assertEqual(opts, {})


class _Stop(Exception):
    """Raised in place of a solve."""


class _RecordingSolver:
    def __init__(self):
        self.options = {}

    def solve(self, *args, **kwargs):
        raise _Stop


class TestEFOptionNames(unittest.TestCase):
    """The EF solves give the solver its own names for mpi-sppy's options."""

    # (solver, what {"mipgap": 0.25} becomes)
    CASES = (("gurobi", {"mipgap": 0.25}),
             ("appsi_highs", {"mip_rel_gap": 0.25}),
             ("cplex", {"mip_tolerances_mipgap": 0.25}))

    def test_extensive_form(self):
        for name, expected in self.CASES:
            with self.subTest(solver=name):
                ef = ExtensiveForm({"solver": name}, farmer.scenario_names_creator(3),
                                   farmer.scenario_creator,
                                   scenario_creator_kwargs={"num_scens": 3},
                                   suppress_warnings=True)
                ef.solver = _RecordingSolver()
                with self.assertRaises(_Stop):
                    ef.solve_extensive_form(solver_options={"mipgap": 0.25})
                self.assertEqual(ef.solver.options, expected)

    def test_amalgamator(self):
        for name, expected in self.CASES:
            with self.subTest(solver=name):
                cfg = Config()
                cfg.EF2()
                cfg.quick_assign("EF_2stage", bool, True)
                cfg.num_scens = 3
                cfg.EF_solver_name = name
                cfg.EF_mipgap = 0.25
                ama = Amalgamator(cfg, farmer.scenario_names_creator(3),
                                  farmer.scenario_creator,
                                  lambda cfg: {"num_scens": 3})
                solver = _RecordingSolver()
                with patch("mpisppy.utils.amalgamator.pyo.SolverFactory",
                           return_value=solver):
                    with self.assertRaises(_Stop):
                        ama.run()
                self.assertEqual(solver.options, expected)


if __name__ == "__main__":
    unittest.main()
