###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Tests for mpisppy/utils/config.py Config class."""

import unittest
from unittest.mock import patch

from mpisppy.utils.config import Config


class TestConfigAddToConfig(unittest.TestCase):
    """Tests for Config.add_to_config()."""

    def setUp(self):
        self.cfg = Config()

    def test_add_simple_entry(self):
        self.cfg.add_to_config("my_int",
                               description="an integer",
                               domain=int,
                               default=42)
        self.assertIn("my_int", self.cfg)

    def test_default_value_accessible(self):
        self.cfg.add_to_config("my_str",
                               description="a string",
                               domain=str,
                               default="hello")
        self.assertEqual(self.cfg.my_str, "hello")

    def test_value_assignment(self):
        self.cfg.add_to_config("my_float",
                               description="a float",
                               domain=float,
                               default=0.0)
        self.cfg.my_float = 3.14
        self.assertAlmostEqual(self.cfg.my_float, 3.14)

    def test_duplicate_is_ignored_with_complain(self):
        self.cfg.add_to_config("dup",
                               description="first",
                               domain=int,
                               default=1)
        # Adding again with complain=True should not raise; just print a message
        self.cfg.add_to_config("dup",
                               description="second",
                               domain=int,
                               default=2,
                               complain=True)
        # Original entry should remain
        self.assertEqual(self.cfg.dup, 1)

    def test_duplicate_without_complain_is_silently_ignored(self):
        self.cfg.add_to_config("dup2",
                               description="first",
                               domain=int,
                               default=10)
        self.cfg.add_to_config("dup2",
                               description="second",
                               domain=int,
                               default=99)
        self.assertEqual(self.cfg.dup2, 10)

    def test_bool_domain(self):
        self.cfg.add_to_config("flag",
                               description="a boolean flag",
                               domain=bool,
                               default=False)
        self.assertFalse(self.cfg.flag)
        self.cfg.flag = True
        self.assertTrue(self.cfg.flag)

    def test_no_argparse(self):
        # argparse=False: entry is added but not exposed as CLI arg
        self.cfg.add_to_config("hidden",
                               description="hidden from CLI",
                               domain=int,
                               default=0,
                               argparse=False)
        self.assertIn("hidden", self.cfg)


class TestConfigAddAndAssign(unittest.TestCase):
    """Tests for Config.add_and_assign()."""

    def setUp(self):
        self.cfg = Config()

    def test_adds_and_assigns(self):
        self.cfg.add_and_assign("my_val",
                                description="test val",
                                domain=int,
                                default=0,
                                value=99)
        self.assertEqual(self.cfg.my_val, 99)

    def test_duplicate_raises(self):
        self.cfg.add_and_assign("dup",
                                description="first",
                                domain=int,
                                default=0,
                                value=1)
        with self.assertRaises(RuntimeError):
            self.cfg.add_and_assign("dup",
                                    description="second",
                                    domain=int,
                                    default=0,
                                    value=2)

    def test_duplicate_no_complain_does_not_raise(self):
        self.cfg.add_and_assign("dup2",
                                description="first",
                                domain=int,
                                default=0,
                                value=1,
                                complain=False)
        # With complain=False a second add_and_assign silently skips
        self.cfg.add_and_assign("dup2",
                                description="second",
                                domain=int,
                                default=0,
                                value=2,
                                complain=False)
        self.assertEqual(self.cfg.dup2, 1)


class TestConfigDictAssign(unittest.TestCase):
    """Tests for Config.dict_assign()."""

    def setUp(self):
        self.cfg = Config()

    def test_creates_new_entry(self):
        self.cfg.dict_assign("newkey",
                             description="new",
                             domain=str,
                             default="",
                             value="world")
        self.assertEqual(self.cfg.newkey, "world")

    def test_updates_existing_entry(self):
        self.cfg.add_to_config("existing",
                               description="existing",
                               domain=int,
                               default=0)
        self.cfg.dict_assign("existing",
                             description="existing",
                             domain=int,
                             default=0,
                             value=42)
        self.assertEqual(self.cfg.existing, 42)


class TestConfigQuickAssign(unittest.TestCase):
    """Tests for Config.quick_assign()."""

    def setUp(self):
        self.cfg = Config()

    def test_creates_and_assigns(self):
        self.cfg.quick_assign("answer", int, 42)
        self.assertEqual(self.cfg.answer, 42)

    def test_updates_existing(self):
        self.cfg.quick_assign("x", float, 1.0)
        self.cfg.quick_assign("x", float, 2.0)
        self.assertAlmostEqual(self.cfg.x, 2.0)

    def test_string_value(self):
        self.cfg.quick_assign("label", str, "test")
        self.assertEqual(self.cfg.label, "test")


class TestConfigGet(unittest.TestCase):
    """Tests for Config.get()."""

    def setUp(self):
        self.cfg = Config()

    def test_get_existing_key(self):
        self.cfg.add_to_config("k",
                               description="k",
                               domain=int,
                               default=7)
        self.assertEqual(self.cfg.get("k"), 7)

    def test_get_missing_key_returns_none(self):
        self.assertIsNone(self.cfg.get("nonexistent"))

    def test_get_missing_key_returns_default(self):
        self.assertEqual(self.cfg.get("nonexistent", ifmissing=99), 99)

    def test_get_after_assignment(self):
        self.cfg.add_to_config("val",
                               description="val",
                               domain=float,
                               default=0.0)
        self.cfg.val = 3.14
        self.assertAlmostEqual(self.cfg.get("val"), 3.14)


class TestConfigPopularArgs(unittest.TestCase):
    """Tests for Config.popular_args() which registers commonly-used options."""

    def setUp(self):
        self.cfg = Config()
        self.cfg.popular_args()

    def test_max_iterations_exists(self):
        self.assertIn("max_iterations", self.cfg)

    def test_max_iterations_default(self):
        self.assertEqual(self.cfg.max_iterations, 1)

    def test_solver_name_exists(self):
        self.assertIn("solver_name", self.cfg)

    def test_seed_default(self):
        self.assertEqual(self.cfg.seed, 1134)

    def test_verbose_default_false(self):
        self.assertFalse(self.cfg.verbose)

    def test_slurm_buffer_default_is_disabled(self):
        self.assertIsNone(self.cfg.slurm_buffer_seconds)

    def test_slurm_buffer_parses_from_cli(self):
        with patch("sys.argv", ["prog", "--slurm-buffer-seconds", "7200"]):
            self.cfg.parse_command_line("prog")
        self.assertEqual(self.cfg.slurm_buffer_seconds, 7200.0)


class TestConfigTwoSidedArgsInitialOuterBound(unittest.TestCase):
    def test_initial_outer_bound_default(self):
        cfg = Config()
        cfg.two_sided_args()
        self.assertIsNone(cfg.initial_outer_bound)

    def test_initial_outer_bound_parses_from_cli(self):
        cfg = Config()
        cfg.two_sided_args()
        with patch("sys.argv", ["prog", "--initial-outer-bound", "12.5"]):
            cfg.parse_command_line("prog")
        self.assertEqual(cfg.initial_outer_bound, 12.5)


class TestConfigLShapedArgs(unittest.TestCase):
    """Tests for L-shaped CLI options."""

    def test_lshaped_cut_generator_default(self):
        cfg = Config()
        cfg.lshaped_args()
        self.assertEqual(cfg.lshaped_cut_generator, "standard_l1")

    def test_removed_lshaped_generator_is_rejected(self):
        cfg = Config()
        cfg.lshaped_args()
        with self.assertRaisesRegex(ValueError, "standard_l1"):
            cfg.lshaped_cut_generator = "pyomo_feasibility"

    def test_lshaped_options_forwards_cut_generator(self):
        import mpisppy.utils.cfg_vanilla as vanilla

        cfg = Config()
        cfg.popular_args()
        cfg.lshaped_args()
        cfg.solver_name = "gurobi"
        cfg.max_iterations = 12
        cfg.lshaped_cut_generator = "standard_l1"

        opts = vanilla.lshaped_options(cfg)
        self.assertEqual(opts["lshaped_cut_generator"], "standard_l1")

    def test_lshaped_options_default_cut_generator(self):
        import mpisppy.utils.cfg_vanilla as vanilla

        cfg = Config()
        cfg.popular_args()
        cfg.solver_name = "gurobi"
        cfg.max_iterations = 12

        opts = vanilla.lshaped_options(cfg)
        self.assertEqual(opts["lshaped_cut_generator"], "standard_l1")

    def test_lshaped_cut_generator_parses_from_cli(self):
        cfg = Config()
        cfg.lshaped_args()

        with patch("sys.argv", ["prog", "--lshaped-cut-generator",
                                "standard_l1"]):
            cfg.parse_command_line("prog")

        self.assertEqual(cfg.lshaped_cut_generator, "standard_l1")


class TestConfigAddSolverSpecs(unittest.TestCase):
    """Tests for Config.add_solver_specs()."""

    def setUp(self):
        self.cfg = Config()

    def test_adds_solver_name(self):
        self.cfg.add_solver_specs()
        self.assertIn("solver_name", self.cfg)

    def test_adds_solver_options(self):
        self.cfg.add_solver_specs()
        self.assertIn("solver_options", self.cfg)

    def test_prefix_adds_prefixed_names(self):
        self.cfg.add_solver_specs(prefix="ef")
        self.assertIn("ef_solver_name", self.cfg)
        self.assertIn("ef_solver_options", self.cfg)

    def test_defaults_are_none(self):
        self.cfg.add_solver_specs()
        self.assertIsNone(self.cfg.solver_name)
        self.assertIsNone(self.cfg.solver_options)


class TestConfigPhArgs(unittest.TestCase):
    """Tests for Config.ph_args()."""

    def setUp(self):
        self.cfg = Config()
        self.cfg.ph_args()

    def test_linearize_binary_proximal_terms_added(self):
        self.assertIn("linearize_binary_proximal_terms", self.cfg)

    def test_linearize_binary_proximal_terms_default_false(self):
        self.assertFalse(self.cfg.linearize_binary_proximal_terms)

    def test_linearize_proximal_terms_added(self):
        self.assertIn("linearize_proximal_terms", self.cfg)

    def test_linearize_proximal_terms_default_false(self):
        self.assertFalse(self.cfg.linearize_proximal_terms)

    def test_proximal_linearization_tolerance_added(self):
        self.assertIn("proximal_linearization_tolerance", self.cfg)

    def test_proximal_linearization_tolerance_default(self):
        self.assertAlmostEqual(self.cfg.proximal_linearization_tolerance, 1e-1)


class TestConfigAphArgs(unittest.TestCase):
    """Tests for Config.aph_args()."""

    def setUp(self):
        self.cfg = Config()
        self.cfg.aph_args()

    def test_aph_flag_added(self):
        self.assertIn("APH", self.cfg)

    def test_aph_flag_default_false(self):
        self.assertFalse(self.cfg.APH)

    def test_aph_gamma_default(self):
        self.assertAlmostEqual(self.cfg.aph_gamma, 1.0)

    def test_aph_nu_default(self):
        self.assertAlmostEqual(self.cfg.aph_nu, 1.0)

    def test_aph_frac_needed_default(self):
        self.assertAlmostEqual(self.cfg.aph_frac_needed, 1.0)

    def test_aph_dispatch_frac_default(self):
        self.assertAlmostEqual(self.cfg.aph_dispatch_frac, 1.0)

    def test_aph_sleep_seconds_default(self):
        self.assertAlmostEqual(self.cfg.aph_sleep_seconds, 0.01)


class TestConfigTwoSidedArgs(unittest.TestCase):
    """Tests for Config.two_sided_args()."""

    def setUp(self):
        self.cfg = Config()
        self.cfg.two_sided_args()

    def test_rel_gap_added(self):
        self.assertIn("rel_gap", self.cfg)

    def test_rel_gap_default(self):
        self.assertAlmostEqual(self.cfg.rel_gap, 0.05)

    def test_abs_gap_added(self):
        self.assertIn("abs_gap", self.cfg)

    def test_abs_gap_default(self):
        self.assertAlmostEqual(self.cfg.abs_gap, 0.0)

    def test_max_stalled_iters_added(self):
        self.assertIn("max_stalled_iters", self.cfg)

    def test_max_stalled_iters_default(self):
        self.assertEqual(self.cfg.max_stalled_iters, 100)


class TestConfigAddMipgapSpecs(unittest.TestCase):
    """Tests for Config.add_mipgap_specs()."""

    def setUp(self):
        self.cfg = Config()
        self.cfg.add_mipgap_specs()

    def test_iter0_mipgap_added(self):
        self.assertIn("iter0_mipgap", self.cfg)

    def test_iter0_mipgap_default_none(self):
        self.assertIsNone(self.cfg.iter0_mipgap)

    def test_iterk_mipgap_added(self):
        self.assertIn("iterk_mipgap", self.cfg)

    def test_iterk_mipgap_default_none(self):
        self.assertIsNone(self.cfg.iterk_mipgap)

    def test_prefix_mipgap_specs(self):
        cfg2 = Config()
        cfg2.add_mipgap_specs(prefix="EF")
        self.assertIn("EF_iter0_mipgap", cfg2)
        self.assertIn("EF_iterk_mipgap", cfg2)


class TestConfigNumScens(unittest.TestCase):
    """Tests for Config.num_scens_optional() and num_scens_required()."""

    def test_num_scens_optional_adds_entry(self):
        cfg = Config()
        cfg.num_scens_optional()
        self.assertIn("num_scens", cfg)

    def test_num_scens_optional_default_none(self):
        cfg = Config()
        cfg.num_scens_optional()
        self.assertIsNone(cfg.num_scens)

    def test_num_scens_optional_can_be_set(self):
        cfg = Config()
        cfg.num_scens_optional()
        cfg.num_scens = 10
        self.assertEqual(cfg.num_scens, 10)

    def test_num_scens_required_adds_entry(self):
        cfg = Config()
        cfg.num_scens_required()
        self.assertIn("num_scens", cfg)


class TestConfigChecker(unittest.TestCase):
    """Tests for Config.checker()."""

    def _make_rho_cfg(self, **flags):
        """Build a Config with rho-setter flags.

        Note: the key lists below mirror the checks inside Config.checker().
        If new rho setters are added to checker(), this helper must be updated
        to match.
        """
        cfg = Config()
        # Rho-setter keys checked by checker() via get() -- keep in sync with
        # the condition in Config.checker()
        rho_keys = ["grad_rho", "sensi_rho", "coeff_rho",
                    "reduced_costs_rho", "sep_rho"]
        dynamic_keys = ["dynamic_rho_primal_crit", "dynamic_rho_dual_crit"]
        other_keys = ["ph_primal_hub", "ph_dual", "relaxed_ph",
                      "rc_fixer", "reduced_costs"]
        for k in rho_keys + dynamic_keys + other_keys:
            cfg.add_to_config(k, description=k, domain=bool,
                              default=flags.get(k, False), argparse=False)
        return cfg

    def test_valid_config_does_not_raise(self):
        cfg = self._make_rho_cfg()
        # all flags False => no conflict => should not raise
        cfg.checker()

    def test_two_rho_setters_raises(self):
        cfg = self._make_rho_cfg(grad_rho=True, sensi_rho=True)
        with self.assertRaises(ValueError):
            cfg.checker()

    def test_dynamic_rho_without_setter_raises(self):
        cfg = self._make_rho_cfg(dynamic_rho_primal_crit=True)
        with self.assertRaises(ValueError):
            cfg.checker()

    def test_dynamic_rho_with_setter_does_not_raise(self):
        cfg = self._make_rho_cfg(grad_rho=True, dynamic_rho_primal_crit=True)
        # grad_rho is set so dynamic_rho is allowed
        cfg.checker()

    def test_ph_primal_hub_without_ph_dual_raises(self):
        cfg = self._make_rho_cfg(ph_primal_hub=True)
        with self.assertRaises(ValueError):
            cfg.checker()

    def test_ph_primal_hub_with_ph_dual_does_not_raise(self):
        cfg = self._make_rho_cfg(ph_primal_hub=True, ph_dual=True)
        cfg.checker()

    def test_rc_fixer_without_reduced_costs_raises(self):
        cfg = self._make_rho_cfg(rc_fixer=True)
        with self.assertRaises(ValueError):
            cfg.checker()

    def test_rc_fixer_with_reduced_costs_does_not_raise(self):
        cfg = self._make_rho_cfg(rc_fixer=True, reduced_costs=True)
        cfg.checker()

    def _make_grad_rho_cfg(self, eval_at_xhat, xhat_spokes=()):
        cfg = self._make_rho_cfg(grad_rho=True)
        cfg.add_to_config("eval_at_xhat", description="x", domain=bool,
                          default=eval_at_xhat, argparse=False)
        for name in Config.XHAT_SPOKES:
            cfg.add_to_config(name, description=name, domain=bool,
                              default=name in xhat_spokes, argparse=False)
        return cfg

    def test_grad_rho_without_eval_at_xhat_needs_no_xhat_spoke(self):
        # #973: the default grad rho never reads the incumbent
        self._make_grad_rho_cfg(eval_at_xhat=False).checker()

    def test_eval_at_xhat_with_one_xhat_spoke_does_not_raise(self):
        for name in Config.XHAT_SPOKES:
            with self.subTest(name=name):
                self._make_grad_rho_cfg(True, (name,)).checker()

    def test_eval_at_xhat_without_xhat_spoke_raises(self):
        cfg = self._make_grad_rho_cfg(eval_at_xhat=True)
        with self.assertRaisesRegex(ValueError, "exactly one xhat spoke"):
            cfg.checker()

    def test_eval_at_xhat_with_two_xhat_spokes_raises(self):
        cfg = self._make_grad_rho_cfg(True, ("xhatshuffle", "xhatxbar"))
        with self.assertRaisesRegex(ValueError, "--xhatshuffle, --xhatxbar"):
            cfg.checker()

    def test_eval_at_xhat_rule_skips_the_ef(self):
        cfg = self._make_grad_rho_cfg(eval_at_xhat=True)
        cfg.add_to_config("EF", description="x", domain=bool, default=True,
                          argparse=False)
        cfg.checker()

    def test_eval_at_xhat_rule_waits_for_out_of_the_box(self):
        # parse_args checks before OOTB can add the xhat spoke;
        # apply_decision checks again with ootb_applied=True.
        cfg = self._make_grad_rho_cfg(eval_at_xhat=True)
        cfg.add_to_config("out_of_the_box", description="x", domain=str,
                          default="", argparse=False)
        cfg.checker()
        with self.assertRaisesRegex(ValueError, "exactly one xhat spoke"):
            cfg.checker(ootb_applied=True)

    def _add_log_dir_keys(self, cfg, hub_only=False, log_dir=None):
        cfg.add_to_config("hub_only_solver_logs", description="x",
                          domain=bool, default=hub_only, argparse=False)
        cfg.add_to_config("solver_log_dir", description="x",
                          domain=str, default=log_dir, argparse=False)

    def test_hub_only_solver_logs_without_log_dir_raises(self):
        cfg = self._make_rho_cfg()
        self._add_log_dir_keys(cfg, hub_only=True, log_dir=None)
        with self.assertRaises(ValueError):
            cfg.checker()

    def test_hub_only_solver_logs_with_log_dir_does_not_raise(self):
        cfg = self._make_rho_cfg()
        self._add_log_dir_keys(cfg, hub_only=True, log_dir="/tmp/logs")
        cfg.checker()

    def test_hub_only_solver_logs_default_off_does_not_raise(self):
        cfg = self._make_rho_cfg()
        self._add_log_dir_keys(cfg, hub_only=False, log_dir=None)
        cfg.checker()

    def _make_checkpoint_cfg(self, **values):
        """A checker-runnable Config carrying the real checkpoint flags."""
        cfg = self._make_rho_cfg()
        cfg.checkpoint_args()
        for k, v in values.items():
            cfg[k] = v
        return cfg

    def test_checkpoint_before_seconds_without_a_directory_raises(self):
        """Ignoring it would leave exactly the run the option protects --
        one stopped by a wall clock -- with no checkpoint at its deadline."""
        cfg = self._make_checkpoint_cfg(checkpoint_before_seconds=60.0)
        with self.assertRaises(ValueError) as ctx:
            cfg.checker()
        self.assertIn("--checkpoint-dir", str(ctx.exception))

    def test_checkpoint_before_seconds_with_a_directory_does_not_raise(self):
        cfg = self._make_checkpoint_cfg(checkpoint_before_seconds=60.0,
                                        checkpoint_dir="somewhere")
        cfg.checker()

    def test_checkpoint_flags_default_off_does_not_raise(self):
        self._make_checkpoint_cfg().checker()

    def test_checkpoint_nl_validation_opt_out_parses_and_is_forwarded(self):
        from mpisppy.utils.cfg_vanilla import add_checkpointing

        cfg = self._make_checkpoint_cfg(checkpoint_dir="somewhere")
        self.assertFalse(cfg.disable_checkpoint_nl_fingerprint)
        with patch("sys.argv", ["prog", "--disable-checkpoint-nl-fingerprint"]):
            cfg.parse_command_line("prog")
        self.assertTrue(cfg.disable_checkpoint_nl_fingerprint)
        cfg.checker()
        cylinder = {"opt_kwargs": {"options": {}}}
        cylinder = add_checkpointing(cylinder, cfg)
        options = cylinder["opt_kwargs"]["options"]
        self.assertTrue(options["disable_checkpoint_nl_fingerprint"])
        self.assertNotIn("disable_checkpoint_nl_fingerprint",
                         options["checkpoint_structural_cfg"])


class TestSharedOptionsLogDir(unittest.TestCase):
    """Tests for solver_log_dir propagation through cfg_vanilla.shared_options."""

    def _make_cfg(self, log_dir=None, hub_only=False):
        cfg = Config()
        cfg.popular_args()
        cfg.solver_name = "gurobi"
        cfg.solver_log_dir = log_dir
        cfg.hub_only_solver_logs = hub_only
        return cfg

    def test_log_dir_propagates_to_hub_and_spoke_by_default(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(log_dir="/tmp/logs", hub_only=False)
        self.assertEqual(vanilla.shared_options(cfg, is_hub=True)["solver_log_dir"],
                         "/tmp/logs")
        self.assertEqual(vanilla.shared_options(cfg, is_hub=False)["solver_log_dir"],
                         "/tmp/logs")

    def test_hub_only_suppresses_spoke_but_keeps_hub(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(log_dir="/tmp/logs", hub_only=True)
        self.assertEqual(vanilla.shared_options(cfg, is_hub=True)["solver_log_dir"],
                         "/tmp/logs")
        self.assertNotIn("solver_log_dir",
                         vanilla.shared_options(cfg, is_hub=False))

    def test_no_log_dir_no_key_anywhere(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(log_dir=None, hub_only=False)
        self.assertNotIn("solver_log_dir",
                         vanilla.shared_options(cfg, is_hub=True))
        self.assertNotIn("solver_log_dir",
                         vanilla.shared_options(cfg, is_hub=False))

    def test_slurm_buffer_propagates_only_to_hub(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg()
        cfg.slurm_buffer_seconds = 7200.0
        self.assertEqual(
            vanilla.shared_options(cfg, is_hub=True)["slurm_buffer_seconds"],
            7200.0,
        )
        self.assertNotIn(
            "slurm_buffer_seconds", vanilla.shared_options(cfg, is_hub=False)
        )


class TestConfigFixerArgs(unittest.TestCase):
    """Tests for Config.fixer_args() and related extension args."""

    def test_fixer_args_adds_fixer(self):
        cfg = Config()
        cfg.fixer_args()
        self.assertIn("fixer", cfg)

    def test_fixer_default_false(self):
        cfg = Config()
        cfg.fixer_args()
        self.assertFalse(cfg.fixer)

    def test_fixer_tol_default(self):
        cfg = Config()
        cfg.fixer_args()
        self.assertAlmostEqual(cfg.fixer_tol, 1e-4)

    def test_grad_rho_args_added(self):
        cfg = Config()
        cfg.gradient_args()
        self.assertIn("grad_rho", cfg)

    def test_sep_rho_args_added(self):
        cfg = Config()
        cfg.sep_rho_args()
        self.assertIn("sep_rho", cfg)

    def test_sep_rho_multiplier_default(self):
        cfg = Config()
        cfg.sep_rho_args()
        self.assertAlmostEqual(cfg.sep_rho_multiplier, 1.0)

    def test_sensi_rho_args_added(self):
        cfg = Config()
        cfg.sensi_rho_args()
        self.assertIn("sensi_rho", cfg)

    def test_coeff_rho_args_added(self):
        cfg = Config()
        cfg.coeff_rho_args()
        self.assertIn("coeff_rho", cfg)


class TestFWPHLinearizeForwarding(unittest.TestCase):
    """The fwph_hub / fwph_spoke factories must forward
    cfg.linearize_proximal_terms and cfg.linearize_binary_proximal_terms
    into the options dict so FWPH._options_checks_fw can warn that
    FWPH cannot honor them (issue #274)."""

    def _make_cfg(self, lin_prox=True, lin_bin=True):
        cfg = Config()
        cfg.popular_args()
        cfg.ph_args()
        cfg.fwph_args()
        cfg.two_sided_args()
        cfg.solver_name = "gurobi"
        cfg.linearize_proximal_terms = lin_prox
        cfg.linearize_binary_proximal_terms = lin_bin
        return cfg

    def _beans(self, cfg):
        # placeholder values for the positional args of the factories;
        # nothing here is actually called because the factories just
        # stuff them into the returned dict.
        return dict(
            scenario_creator=lambda *a, **kw: None,
            scenario_denouement=None,
            all_scenario_names=["Scenario1"],
        )

    def test_fwph_hub_forwards_linearize_options(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(lin_prox=True, lin_bin=True)
        hub = vanilla.fwph_hub(cfg, **self._beans(cfg))
        opts = hub["opt_kwargs"]["options"]
        self.assertTrue(opts["linearize_proximal_terms"])
        self.assertTrue(opts["linearize_binary_proximal_terms"])

    def test_fwph_spoke_forwards_linearize_options(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(lin_prox=True, lin_bin=True)
        spoke = vanilla.fwph_spoke(cfg, **self._beans(cfg))
        opts = spoke["opt_kwargs"]["options"]
        self.assertTrue(opts["linearize_proximal_terms"])
        self.assertTrue(opts["linearize_binary_proximal_terms"])

    def test_fwph_hub_forwards_false_when_off(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(lin_prox=False, lin_bin=False)
        hub = vanilla.fwph_hub(cfg, **self._beans(cfg))
        opts = hub["opt_kwargs"]["options"]
        self.assertFalse(opts["linearize_proximal_terms"])
        self.assertFalse(opts["linearize_binary_proximal_terms"])


class TestFWPHOptionsChecksWarnings(unittest.TestCase):
    """FWPH._options_checks_fw must print a warning (rank 0 only) when
    linearize_proximal_terms or linearize_binary_proximal_terms is on,
    and must clear the flag so the QP solve proceeds."""

    def _stub(self, lin_prox=False, lin_bin=False, rank=0):
        import types
        stub = types.SimpleNamespace()
        stub.cylinder_rank = rank
        stub.options = {
            "linearize_proximal_terms": lin_prox,
            "linearize_binary_proximal_terms": lin_bin,
        }
        stub.FW_options = {
            "FW_iter_limit": 1,
            "FW_weight": 0.0,
            "FW_conv_thresh": 1e-4,
            "solver_name": "gurobi",
        }
        return stub

    def _run(self, stub):
        import contextlib
        import io

        from mpisppy.opt.fwph import FWPH
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            FWPH._options_checks_fw(stub)
        return buf.getvalue()

    def test_warn_and_clear_linearize_proximal_on_rank0(self):
        stub = self._stub(lin_prox=True, rank=0)
        out = self._run(stub)
        self.assertIn("linearize_proximal_terms cannot be used", out)
        self.assertFalse(stub.options["linearize_proximal_terms"])

    def test_warn_and_clear_linearize_binary_proximal_on_rank0(self):
        stub = self._stub(lin_bin=True, rank=0)
        out = self._run(stub)
        self.assertIn("linearize_binary_proximal_terms cannot be used", out)
        self.assertFalse(stub.options["linearize_binary_proximal_terms"])

    def test_no_warning_on_nonzero_rank(self):
        stub = self._stub(lin_prox=True, lin_bin=True, rank=1)
        out = self._run(stub)
        self.assertEqual(out, "")
        # flag is still cleared regardless of rank
        self.assertFalse(stub.options["linearize_proximal_terms"])
        self.assertFalse(stub.options["linearize_binary_proximal_terms"])

    def test_no_warning_when_flags_off(self):
        stub = self._stub(lin_prox=False, lin_bin=False, rank=0)
        out = self._run(stub)
        self.assertEqual(out, "")


class TestFWPHSeparateSolvers(unittest.TestCase):
    """FWPH can use separate MIP and QP solvers (issue #712), so that an
    LP/MIP-only solver (glpk, cbc) can be paired with an open-source QP
    solver (ipopt). Each falls back to solver_name when unset."""

    def _make_cfg(self, mip=None, qp=None):
        cfg = Config()
        cfg.popular_args()
        cfg.ph_args()
        cfg.fwph_args()
        cfg.two_sided_args()
        cfg.solver_name = "gurobi"
        if mip is not None:
            cfg.fwph_mip_solver_name = mip
        if qp is not None:
            cfg.fwph_qp_solver_name = qp
        return cfg

    def _beans(self, cfg):
        return dict(
            scenario_creator=lambda *a, **kw: None,
            scenario_denouement=None,
            all_scenario_names=["Scenario1"],
        )

    def test_args_registered_default_none(self):
        cfg = self._make_cfg()
        self.assertIsNone(cfg.fwph_mip_solver_name)
        self.assertIsNone(cfg.fwph_qp_solver_name)

    def test_fwph_options_omits_when_unset(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg()
        opts = vanilla._fwph_options(cfg)
        self.assertNotIn("mip_solver_name", opts)
        self.assertNotIn("qp_solver_name", opts)
        self.assertEqual(opts["solver_name"], "gurobi")

    def test_fwph_options_forwards_when_set(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(mip="glpk", qp="ipopt")
        opts = vanilla._fwph_options(cfg)
        self.assertEqual(opts["mip_solver_name"], "glpk")
        self.assertEqual(opts["qp_solver_name"], "ipopt")

    def test_hub_forwards_solver_names(self):
        import mpisppy.utils.cfg_vanilla as vanilla
        cfg = self._make_cfg(mip="cbc", qp="ipopt")
        hub = vanilla.fwph_hub(cfg, **self._beans(cfg))
        opts = hub["opt_kwargs"]["options"]
        self.assertEqual(opts["mip_solver_name"], "cbc")
        self.assertEqual(opts["qp_solver_name"], "ipopt")

    def test_resolve_falls_back_to_solver_name(self):
        from mpisppy.opt.fwph import FWPH
        mip, qp = FWPH._resolve_solver_names({"solver_name": "gurobi"})
        self.assertEqual(mip, "gurobi")
        self.assertEqual(qp, "gurobi")

    def test_resolve_uses_dedicated_names(self):
        from mpisppy.opt.fwph import FWPH
        mip, qp = FWPH._resolve_solver_names(
            {"solver_name": "gurobi",
             "mip_solver_name": "glpk",
             "qp_solver_name": "ipopt"}
        )
        self.assertEqual(mip, "glpk")
        self.assertEqual(qp, "ipopt")

    def test_resolve_partial_override(self):
        from mpisppy.opt.fwph import FWPH
        # only the QP solver is overridden; MIP falls back to solver_name
        mip, qp = FWPH._resolve_solver_names(
            {"solver_name": "cbc", "qp_solver_name": "ipopt"}
        )
        self.assertEqual(mip, "cbc")
        self.assertEqual(qp, "ipopt")


if __name__ == "__main__":
    unittest.main()
