"""Configuration and deferred preparation through the standard wheel API."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mpisppy import MPI
from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
from mpisppy.generic.decomp import do_decomp
from mpisppy.generic.parsing import add_driver_args
from mpisppy.spin_the_wheel import WheelSpinner, add_required_spokes
from mpisppy.tests.test_lshaped_extensions_mpi import LazyRows, lazy_scenario
from mpisppy.utils import cfg_vanilla as vanilla
from mpisppy.utils.config import (
    LSHAPED_FORWARD_NONE,
    LSHAPED_OPTIONS,
    LSHAPED_PYTHON_OPTIONS,
    Config,
)
from mpisppy.utils.lshaped.prepare import lshaped_cylinders


def configuration():
    cfg = Config()
    add_driver_args(cfg)
    cfg.lshaped_hub = True
    cfg.solver_name = 'highs'
    cfg.max_iterations = 40
    cfg.abs_gap = 1e-7
    cfg.rel_gap = 0.
    cfg.lshaped_stabilization = False
    return cfg


class TestLShapedConfiguration(unittest.TestCase):
    def test_option_table_covers_declarations_and_default_forwarding(self):
        cfg = configuration()
        solver_cfg = Config()
        for role in ('lshaped_master', 'lshaped_subproblem', 'lshaped_neighborhood'):
            solver_cfg.add_solver_specs(role)
            if role != 'lshaped_neighborhood':
                solver_cfg.add_mipgap_specs(role)
        special = {'lshaped_hub', 'lshaped_legacy', 'lshaped_cut_generator',
                   'lshaped_stabilization', 'lshaped_cut_groups_file',
                   'lshaped_cut_group_scales_file'}
        declared = {key for key in cfg if key.startswith('lshaped_')}
        ordinary = declared - set(solver_cfg) - special
        specs = LSHAPED_OPTIONS + LSHAPED_PYTHON_OPTIONS
        self.assertCountEqual(ordinary, ['lshaped_' + name for name, _, _, _ in specs])
        options = vanilla.lshaped_options(cfg)
        conditional = {'cut_aggregation': 'multicut', 'max_cuts_per_scenario': 1}
        for name, _, _, default in specs:
            with self.subTest(option=name):
                self.assertEqual(cfg['lshaped_' + name], default)
                if default is not None or name in LSHAPED_FORWARD_NONE:
                    self.assertIn(name, options)
                    self.assertEqual(options[name], default)
                elif name in conditional:
                    self.assertEqual(options[name], conditional[name])
                else:
                    self.assertNotIn(name, options)

    def test_table_boolean_cli_overrides_and_python_only_values(self):
        cfg = configuration()
        parser = cfg.create_parser('lshaped')
        for name, _, domain, _ in LSHAPED_OPTIONS:
            if domain is not bool:
                continue
            flag = 'lshaped-' + name.replace('_', '-')
            for prefix, value in (('--', True), ('--no-', False), ('--disable-', False)):
                with self.subTest(option=name, prefix=prefix):
                    cfg.import_argparse(parser.parse_args([prefix + flag]))
                    self.assertIs(vanilla.lshaped_options(cfg)[name], value)
        cfg.lshaped_cut_groups = {'week': ['day1', 'day2']}
        options = vanilla.lshaped_options(cfg)
        self.assertEqual(options['cut_groups'], {'week': ['day1', 'day2']})
        cfg.lshaped_cut_groups = None
        cfg.lshaped_cut_grouping = 'solution'
        cfg.lshaped_cut_group_max_count = 2
        cfg.lshaped_cut_group_scales = [None, 2.]
        options = vanilla.lshaped_options(cfg)
        self.assertEqual(options['cut_group_scales'], [None, 2.])
        for name, _, _, _ in LSHAPED_PYTHON_OPTIONS:
            self.assertNotIn('--lshaped-' + name.replace('_', '-') + ' ', parser.format_help())

    def test_rens_widening_cli_and_validation(self):
        from mpisppy.utils.lshaped.defaults import validate_rens_widening_options
        cfg = configuration()
        self.assertFalse(vanilla.lshaped_runtime_options(cfg)['neighborhood_rens_widening'])
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-neighborhood-master', '--lshaped-neighborhood-rens-widening',
            '--lshaped-neighborhood-rens-band-rel', '.002',
            '--lshaped-neighborhood-rens-tilt', '.3']))
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertTrue(options['neighborhood_rens_widening'])
        self.assertEqual(options['neighborhood_master_count'], 1)
        self.assertEqual(options['neighborhood_rens_group_policy'], 'feedback')
        self.assertEqual(options['neighborhood_rens_band_rel'], .002)
        self.assertEqual(options['neighborhood_rens_tilt'], .3)
        validate_rens_widening_options(options)
        for invalid in ({'neighborhood_rens_widening': 1},
                        {'neighborhood_rens_group_policy': 'other'},
                        {'neighborhood_strategy': 'rotation'},
                        {'neighborhood_rens_band_rel': float('nan')},
                        {'neighborhood_rens_band_abs': -1.},
                        {'neighborhood_rens_tilt': True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_rens_widening_options(dict(options, **invalid))

    def test_lp_recourse_auto_cli_preserves_disabled_and_explicit_values(self):
        from mpisppy.utils.lshaped.defaults import resolve_lp_recourse_rel_tol
        for argument, parsed, resolved in ((None, 'auto', .02), ('auto', 'auto', .02),
                                           ('none', None, None), ('0', 0., 0.), ('.003', .003, .003)):
            with self.subTest(argument=argument):
                cfg = configuration()
                flags = ['--rel-gap', '.02']
                if argument is not None:
                    flags += ['--lshaped-lp-recourse-rel-tol', argument]
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(flags))
                options = vanilla.lshaped_runtime_options(cfg)
                self.assertEqual(options['lp_recourse_rel_tol'], parsed)
                self.assertEqual(resolve_lp_recourse_rel_tol(options), resolved)

    def test_count_only_cli_enables_groups_and_default_remains_multicut(self):
        for flags, mode in (([], 'multicut'),
                (['--lshaped-cut-group-count', '2'], 'groups'),
                (['--lshaped-cut-group-count', '2', '--lshaped-cut-aggregation', 'groups'], 'groups')):
            with self.subTest(flags=flags):
                cfg = configuration()
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(flags))
                options = vanilla.lshaped_runtime_options(cfg)
                self.assertEqual(options['cut_aggregation'], mode)
                self.assertEqual(options.get('cut_group_count'), 2 if flags else None)

    def test_count_cli_conflicts_are_rejected(self):
        for flags in (['--lshaped-cut-aggregation', 'multicut'],
                      ['--lshaped-cut-aggregation', 'single'],
                      ['--lshaped-cut-groups-file', '/not/read/on/conflict.json']):
            with self.subTest(flags=flags):
                cfg = configuration()
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(
                    ['--lshaped-cut-group-count', '2'] + flags))
                with self.assertRaisesRegex(ValueError, 'cut_group_count'):
                    vanilla.lshaped_runtime_options(cfg)
        cfg = configuration()
        cfg.lshaped_cut_group_count = 2
        cfg.lshaped_cut_groups = {'a': ['low'], 'b': ['high']}
        with self.assertRaisesRegex(ValueError, 'cut_group_count'):
            vanilla.lshaped_runtime_options(cfg)

    def test_first_stage_constraint_ownership_cli_is_opt_in(self):
        cfg = configuration()
        self.assertFalse(vanilla.lshaped_runtime_options(cfg)['master_owns_first_stage_constraints'])
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-master-owns-first-stage-constraints']))
        self.assertTrue(vanilla.lshaped_runtime_options(cfg)['master_owns_first_stage_constraints'])

    def test_complete_recourse_is_opt_in_and_can_be_disabled(self):
        for flags, expected in (([], False), (['--lshaped-complete-recourse'], True),
                (['--lshaped-complete-recourse', '--no-lshaped-complete-recourse'], False)):
            with self.subTest(flags=flags):
                cfg = configuration()
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(flags))
                self.assertEqual(vanilla.lshaped_runtime_options(cfg)['complete_recourse'], expected)

    def test_feasible_average_reference_cli(self):
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args(
            ['--lshaped-stabilization-reference', 'feasible_average']))
        self.assertEqual(vanilla.lshaped_runtime_options(cfg)['stabilization_reference'], 'feasible_average')

    def test_neighborhood_lp_restart_cli_default_and_opt_in(self):
        for policy in (None, 'new_reference', 'changed_neighborhood'):
            with self.subTest(policy=policy):
                cfg = configuration()
                flags = [] if policy is None else ['--lshaped-neighborhood-lp-restart', policy]
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(flags))
                self.assertEqual(vanilla.lshaped_runtime_options(cfg)['neighborhood_lp_restart'],
                                 'new_reference' if policy is None else policy)

    def test_average_half_life_cli(self):
        cfg = configuration()
        self.assertEqual(vanilla.lshaped_runtime_options(cfg)['stabilization_average_half_life'], 2.)
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-stabilization-reference', 'feasible_average',
            '--lshaped-stabilization-average-half-life', '10']))
        self.assertEqual(vanilla.lshaped_runtime_options(cfg)['stabilization_average_half_life'], 10.)
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-stabilization-average-half-life', 'none']))
        self.assertIsNone(vanilla.lshaped_runtime_options(cfg)['stabilization_average_half_life'])

    def test_cut_anchor_relative_tolerance_cli(self):
        for flags, expected in (([], 1e-8), (['--lshaped-cut-anchor-rel-tol', '0'], 0.),
                                (['--lshaped-cut-anchor-rel-tol', '1e-9'], 1e-9)):
            with self.subTest(flags=flags):
                cfg = configuration()
                cfg.import_argparse(cfg.create_parser('lshaped').parse_args(flags))
                options = vanilla.lshaped_runtime_options(cfg)
                self.assertEqual(options['cut_anchor_rel_tol'], expected)
                self.assertEqual(options['feasibility_tolerance'], 1e-6)

    def test_api_and_generic_defaults_agree_without_changing_ph(self):
        cfg = Config()
        add_driver_args(cfg)
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args(
            ['--solver-name', 'highs', '--lshaped-hub']))
        options = vanilla.lshaped_runtime_options(cfg)
        hub, spokes = lshaped_cylinders(('low',), lazy_scenario,
                                       {'root_solver': 'highs', 'sp_solver': 'highs'})
        expected = dict(max_iter=None, max_stalled_iters=None, lp_max_iter=None,
                        lp_stall_window=0, lp_recourse_rel_tol='auto',
                        stabilization_adaptive_alpha=True, neighborhood_strategy='rens_then_rins',
                        stabilization_reference='feasible_average', stabilization_average_half_life=2.,
                        stabilization_initial_reference='qp', stabilization_initial_reference_weight=0.,
                        stabilization_initial_reference_economic_lp=False,
                        stabilization_target_distance=1e-4,
                        stabilization_refresh_window=5, stabilization_refresh_gap_fraction=.1,
                        stabilization_refresh_max_rounds=3,
                        heuristic_mipgap_ratio=.5,
                        rel_gap=1e-4, abs_gap=1e-6, cut_anchor_rel_tol=1e-8,
                        cut_cleanup_abs_tol=1e-12, cut_cleanup_max_loss=1e-9)
        expected.update(cut_pool_age_limit=30, cut_pool_hash_digits=8, incumbent_mip_start=False)
        for key, value in expected.items():
            self.assertEqual(options[key], value, key)
            self.assertEqual(hub['opt_kwargs']['options'][key], value, key)
        self.assertFalse(cfg.lshaped_neighborhood_master)
        self.assertEqual(options['aggregation_batch_size'], 8)
        self.assertEqual(len(spokes), 1)
        self.assertEqual(cfg.max_iterations, 1)  # Other hubs retain shared defaults.
        self.assertEqual(cfg.rel_gap, .05)
        cfg.lshaped_legacy = True
        legacy = vanilla.lshaped_options(cfg)
        self.assertEqual(legacy['max_iter'], 1)
        self.assertEqual(legacy['rel_gap'], .05)

    def test_cut_cleanup_cli_overrides(self):
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-cut-cleanup-abs-tol', '1e-10',
            '--lshaped-cut-cleanup-max-loss', '0']))
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['cut_cleanup_abs_tol'], 1e-10)
        self.assertEqual(options['cut_cleanup_max_loss'], 0.)

    def test_pool_eviction_cli_overrides(self):
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--lshaped-cut-pool-age-limit', '0',
            '--lshaped-cut-pool-hash-digits', '12']))
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['cut_pool_age_limit'], 0)
        self.assertEqual(options['cut_pool_hash_digits'], 12)

    def test_explicit_generic_limits_win_even_when_equal_to_old_defaults(self):
        cfg = Config()
        add_driver_args(cfg)
        cfg.solver_name = 'highs'
        cfg.max_iterations, cfg.rel_gap, cfg.abs_gap, cfg.max_stalled_iters = 1, .05, 0., 100
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual((options['max_iter'], options['rel_gap'], options['abs_gap'],
                          options['max_stalled_iters']), (1, .05, 0., 100))

    def test_cli_algorithm_controls_and_group_file(self):
        cfg = Config()
        add_driver_args(cfg)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'groups.json'
            path.write_text(json.dumps({'g': ['low', 'high']}))
            args = cfg.create_parser('lshaped').parse_args([
                '--lshaped-hub', '--solver-name', 'highs',
                '--lshaped-neighborhood-master', '--max-iterations', '4',
                '--rel-gap', '-1', '--abs-gap', '-1',
                '--lshaped-lp-max-iter', 'none', '--lshaped-lp-recourse-rel-tol', 'none',
                '--no-lshaped-stabilization-adaptive-alpha',
                '--no-lshaped-evaluate-master-point', '--lshaped-cut-aggregation', 'groups',
                '--lshaped-cut-groups-file', str(path), '--lshaped-aggregation-batch-size', '3',
                '--lshaped-neighborhood-solver-name', 'gurobi_persistent',
                '--lshaped-neighborhood-solver-options', 'Threads=1'])
            cfg.import_argparse(args)
            options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['max_iter'], 4)
        self.assertEqual(options['rel_gap'], -1)
        self.assertEqual(options['abs_gap'], -1)
        self.assertIsNone(options['lp_max_iter'])
        self.assertIsNone(options['lp_recourse_rel_tol'])
        self.assertFalse(options['stabilization_adaptive_alpha'])
        self.assertFalse(options['evaluate_master_point'])
        self.assertEqual(options['cut_groups'], {'g': ['low', 'high']})
        self.assertEqual(options['aggregation_batch_size'], 3)
        self.assertEqual(options['neighborhood_solver'], 'gurobi_persistent')
        # Required-spoke assembly consumes the parsed opt-in, not the strategy alone.
        hub, spokes = lshaped_cylinders(('low', 'high'), lazy_scenario, options)
        self.assertEqual(len(spokes), 2)
        self.assertTrue(all(spoke['rank_count'] == 1 for spoke in spokes))

    def test_incompatible_cli_spokes_fail_before_callbacks_or_models(self):
        from mpisppy.generic.out_of_the_box import SPOKE_FLAGS
        from mpisppy.generic.spokes import validate_lshaped_spokes
        creator = Mock(side_effect=AssertionError('premature model construction'))
        for flag in SPOKE_FLAGS:
            cfg = configuration()
            key = flag[2:].replace('-', '_')
            if key not in cfg:
                continue
            setattr(cfg, key, True)
            with self.subTest(flag=flag):
                with patch('mpisppy.generic.decomp.configure_extensions') as extensions:
                    with self.assertRaisesRegex(ValueError, 'cannot attach these spokes') as error:
                        do_decomp(SimpleNamespace(), cfg, creator, {}, None)
                    self.assertIn(flag, str(error.exception))
                    extensions.assert_not_called()
                cfg.lshaped_legacy = True
                validate_lshaped_spokes(cfg)  # Existing legacy rosters remain permitted.
        creator.assert_not_called()

    def test_factory_defers_all_work_and_supplies_master(self):
        creator = Mock(side_effect=AssertionError('scenario construction is premature'))
        hub = vanilla.lshaped_hub(configuration(), creator, None, ('low', 'high'))
        self.assertIs(hub['hub_class'], LShapedCutHub)
        wheel = WheelSpinner(hub, [])
        self.assertEqual(len(wheel.list_of_spoke_dict), 1)
        master = wheel.list_of_spoke_dict[0]
        self.assertIs(master['spoke_class'], LShapedMasterSpoke)
        self.assertEqual(master['rank_count'], 1)
        self.assertNotIn('opt_object', hub)
        creator.assert_not_called()
        # Assembly is idempotent, including an application-supplied master.
        replacement = dict(master)
        self.assertEqual(add_required_spokes(hub, [replacement]), [replacement])

    def test_ph_only_extensions_fail_before_callbacks_or_model_creation(self):
        from mpisppy.generic.extensions import (
            configure_extensions,
            validate_lshaped_extensions,
        )
        settings = dict.fromkeys(('fixer', 'rc_fixer', 'relaxed_ph_fixer', 'integer_relax_then_enforce', 'grad_rho', 'sep_rho', 'coeff_rho', 'sensi_rho', 'W_and_xbar_reader', 'W_and_xbar_writer', 'wtracker', 'use_norm_rho_updater', 'use_primal_dual_rho_updater', 'primal_dual_converger'), True)
        settings.update(xhat_feasibility_cuts_count=1, starting_mipgap=0.,
                        mipgaps_json='unused-gap-schedule.json',
                        slamming_directives_file='unused.json',
                        detect_W_oscillations=0, interrupt_W_oscillations=0)
        creator = Mock(side_effect=AssertionError('unexpected scenario construction'))
        for key, value in settings.items():
            with self.subTest(option=key):
                cfg = configuration()
                setattr(cfg, key, value)
                with patch('mpisppy.generic.decomp.name_lists') as names, \
                        patch('mpisppy.generic.decomp.configure_extensions') as configure:
                    with self.assertRaisesRegex(ValueError, 'PH-specific') as error:
                        do_decomp(SimpleNamespace(), cfg, creator, {}, None)
                    self.assertIn('--'+key.replace('_', '-'), str(error.exception))
                    if key in ('starting_mipgap', 'mipgaps_json'):
                        self.assertIn('--lshaped-master-mipgap-ratio', str(error.exception))
                        self.assertIn('--lshaped-neighborhood-mipgap', str(error.exception))
                    names.assert_not_called()
                    configure.assert_not_called()
                # Direct calls to the extension wiring have the same guard.
                with self.assertRaisesRegex(ValueError, 'PH-specific'):
                    configure_extensions({}, SimpleNamespace(), cfg)
                cfg.lshaped_legacy = True
                validate_lshaped_extensions(cfg)
                cfg.lshaped_legacy = False
                cfg.lshaped_hub = False
                validate_lshaped_extensions(cfg)
        creator.assert_not_called()

    def test_user_solve_extensions_remain_supported(self):
        from mpisppy.generic.extensions import configure_extensions
        cfg = configuration()
        cfg.user_defined_extensions = ['application_solve_extension']
        hub = vanilla.lshaped_hub(cfg, lazy_scenario, None, ('low', 'high'))
        with patch('mpisppy.generic.extensions.load_user_extension_module',
                   return_value=('application_solve_extension', [LazyRows], None)):
            configure_extensions(hub, SimpleNamespace(), cfg)
        self.assertIs(hub['opt_kwargs']['extensions'], LazyRows)

    def test_legacy_static_gap_schedule_configuration_unchanged(self):
        from mpisppy.generic.extensions import configure_extensions
        from mpisppy.utils.sputils import fold_solver_options_layers
        cfg = configuration()
        cfg.lshaped_legacy = True
        hub = vanilla.lshaped_hub(cfg, lazy_scenario, None, ('low', 'high'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'gaps.json'
            path.write_text(json.dumps({'0': .02, '3': .005}))
            cfg.mipgaps_json = str(path)
            configure_extensions(hub, SimpleNamespace(), cfg)
        layers = hub['opt_kwargs']['options']['solver_options_layers']
        self.assertEqual(fold_solver_options_layers(layers, 0)['mipgap'], .02)
        self.assertEqual(fold_solver_options_layers(layers, 3)['mipgap'], .005)

    def test_explicit_legacy_route(self):
        from mpisppy.cylinders.hub import LShapedHub
        cfg = configuration()
        cfg.lshaped_legacy = True
        hub = vanilla.lshaped_hub(cfg, lazy_scenario, None, ('low', 'high'))
        self.assertIs(hub['hub_class'], LShapedHub)
        self.assertNotIn('prepare_cylinders', hub)
        self.assertNotIn('required_spokes', hub)

    def test_algorithm_options_and_conditional_defaults(self):
        cfg = configuration()
        cfg.lshaped_stabilization = None
        cfg.lshaped_cut_aggregation = 'single'
        cfg.lshaped_cut_age_limit = 0
        cfg.lshaped_lp_max_iter = 2
        self.assertIsNone(cfg.lshaped_lp_time_limit)
        cfg.lshaped_lp_time_limit = 30.
        self.assertEqual(cfg.lshaped_lp_recourse_rel_tol, 'auto')
        cfg.lshaped_lp_recourse_rel_tol = .001
        cfg.lshaped_lp_recourse_abs_tol = 2.
        cfg.lshaped_lp_recourse_window = 4
        opts = vanilla.lshaped_options(cfg)
        self.assertNotIn('synchronous_stabilization', opts)
        self.assertEqual(opts['cut_aggregation'], 'single')
        self.assertEqual(opts['cut_age_limit'], 0)
        self.assertEqual(opts['lp_max_iter'], 2)
        self.assertEqual(opts['lp_time_limit'], 30.)
        self.assertEqual(opts['lp_recourse_rel_tol'], .001)
        self.assertEqual(opts['lp_recourse_abs_tol'], 2.)
        self.assertEqual(opts['lp_recourse_window'], 4)

    def test_wheel_preparation_uses_final_dictionaries(self):
        hub, spokes = lshaped_cylinders(('low',), lazy_scenario, {})
        class Prepared(Exception):
            pass
        def prepare(final_hub, final_spokes, comm):
            self.assertIs(final_hub, hub)
            self.assertIs(final_spokes[0], spokes[0])
            self.assertEqual(final_hub['opt_kwargs']['options']['application'], 17)
            self.assertIs(comm, MPI.COMM_WORLD)
            raise Prepared()
        hub['prepare_cylinders'] = prepare
        wheel = WheelSpinner(hub, spokes)
        hub['opt_kwargs']['options']['application'] = 17
        with self.assertRaises(Prepared):
            wheel.spin()


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestLShapedGenericMPI(unittest.TestCase):
    def test_rens_feedback_enabled_by_spoke_override(self):
        from mpisppy.cylinders.lshaped_master import LShapedNeighborhoodSpoke
        from mpisppy.tests.test_lshaped_neighborhood import scenario
        cfg = configuration()
        cfg.lshaped_neighborhood_master = True
        def callback(hub, spokes, cfg):
            spokes[1]['opt_kwargs']['options']['neighborhood_rens_widening'] = True
        module = SimpleNamespace(scenario_names_creator=lambda count: ('low', 'high'),
                                 hub_and_spoke_dict_callback=callback)
        wheel = do_decomp(module, cfg, scenario, {}, None)
        owner = wheel.spcomm.opt
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        if isinstance(wheel.spcomm, LShapedCutHub):
            self.assertGreater(owner.lshaped_diagnostics['group_feedback']['observations'], 0)
        elif isinstance(wheel.spcomm, LShapedNeighborhoodSpoke):
            self.assertIsNotNone(owner._rens_widening)
            self.assertIsNone(owner._rens_widening.events)

    def test_neighborhood_inherits_final_callback_solver_settings(self):
        from mpisppy.cylinders.lshaped_master import LShapedNeighborhoodSpoke
        from mpisppy.tests.test_lshaped_neighborhood import scenario
        from mpisppy.utils.sputils import (
            fold_solver_options_layers,
            solver_options_layer,
        )
        for explicit in (False, True):
            with self.subTest(explicit_neighborhood_override=explicit):
                cfg = configuration()
                cfg.lshaped_neighborhood_master = True
                cfg.rel_gap = .002
                cfg.lshaped_master_solver_name = 'placeholder_replaced_by_callback'
                cfg.lshaped_master_solver_options = 'stale_option=1'
                if explicit:
                    cfg.lshaped_neighborhood_solver_name = 'highs'
                    cfg.lshaped_neighborhood_solver_options = 'mipgap=.02'
                def callback(hub, spokes, cfg):
                    spokes[0]['opt_kwargs']['options'].update(
                        root_solver='highs', root_solver_options_layers=[
                            solver_options_layer('default', {'mipgap': .01})])
                module = SimpleNamespace(scenario_names_creator=lambda count: ('low', 'high'),
                                         hub_and_spoke_dict_callback=callback)
                wheel = do_decomp(module, cfg, scenario, {}, None)
                self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
                self.assertAlmostEqual(wheel.spcomm.result['inner_bound'], 6.25)
                self.assertEqual(wheel.spcomm.opt.options['lp_recourse_rel_tol'], .002)
                if isinstance(wheel.spcomm, LShapedNeighborhoodSpoke):
                    options = wheel.spcomm.opt.options
                    self.assertEqual(options['root_solver'], 'highs')
                    self.assertEqual(fold_solver_options_layers(options['root_solver_options_layers'], 2),
                                     {'mipgap': .02 if explicit else .01})

    def test_generic_defaults_with_optional_neighborhood_and_role_override(self):
        import pyomo.environ as pyo

        from mpisppy.cylinders.lshaped_master import LShapedNeighborhoodSpoke
        from mpisppy.tests.test_lshaped_neighborhood import scenario
        cfg = Config()
        add_driver_args(cfg)
        cfg.lshaped_hub = True
        cfg.solver_name = 'highs'
        cfg.lshaped_neighborhood_master = True
        use_xpress = pyo.SolverFactory('xpress_persistent').available(exception_flag=False)
        if use_xpress:
            cfg.lshaped_neighborhood_solver_name = 'xpress_persistent'
            cfg.lshaped_neighborhood_solver_options = 'threads=1'
        def callback(hub, spokes, cfg):
            self.assertEqual([s['spoke_class'] for s in spokes],
                             [LShapedMasterSpoke, LShapedNeighborhoodSpoke])
            self.assertEqual([s['rank_count'] for s in spokes], [1, 1])
            self.assertNotIn('opt_object', hub)
            self.assertIsNone(hub['opt_kwargs']['options']['lp_max_iter'])
        module = SimpleNamespace(scenario_names_creator=lambda count: ('low', 'high'),
                                 hub_and_spoke_dict_callback=callback)
        wheel = do_decomp(module, cfg, scenario, {}, None)
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        self.assertAlmostEqual(wheel.spcomm.result['inner_bound'], 6.25)
        owner = wheel.spcomm.opt
        self.assertEqual(owner.options['neighborhood_strategy'], 'rens_then_rins')
        # Preparation resolves the public automatic default on every role,
        # including the secondary master with its own solver gap settings.
        self.assertEqual(owner.options['lp_recourse_rel_tol'], owner.options['rel_gap'])
        self.assertEqual(owner.options['lp_recourse_rel_tol'], 1e-4)
        if isinstance(wheel.spcomm, LShapedNeighborhoodSpoke) and use_xpress:
            self.assertEqual(owner.options['root_solver'], 'xpress_persistent')
            self.assertEqual(owner.options['root_solver_options']['keepbasis'], 0)
            self.assertEqual(owner.prepare_solver().effective_solver_options()['threads'], 1)

    def run_generic(self, names):
        LazyRows.instances.clear()
        created = []
        def creator(name):
            created.append(name)
            return lazy_scenario(name)
        def callback(hub, spokes, cfg):
            self.assertEqual(created, [])
            self.assertEqual(len(spokes), 1)
            self.assertIs(spokes[0]['spoke_class'], LShapedMasterSpoke)
            vanilla.extension_adder(hub, LazyRows)
            hub['opt_kwargs']['options']['application'] = 'configured'
            hub['opt_kwargs']['options']['root_solver'] = 'must-be-overridden'
            spokes[0]['opt_kwargs']['options']['root_solver'] = 'highs'
        module = SimpleNamespace(scenario_names_creator=lambda count: names,
                                 hub_and_spoke_dict_callback=callback)
        wheel = do_decomp(module, configuration(), creator, {}, None)
        owner = wheel.spcomm.opt
        self.assertEqual(wheel.spcomm.result['termination'], 'optimal')
        self.assertEqual(owner.options['application'], 'configured')
        self.assertEqual(owner.options['root_solver'], 'highs')
        if wheel.on_hub():
            self.assertAlmostEqual(wheel.BestInnerBound, 6. if len(names) == 2 else 2.)
            self.assertEqual(LazyRows.instances[0].events[:3],
                             ['pre_iter0', 'solvers', 'post_iter0'])
        self.assertEqual(MPI.COMM_WORLD.allgather(len(LazyRows.instances)), [1, 1, 0])

    def test_callback_configured_extension_and_master(self):
        self.run_generic(('low', 'high'))

    def test_generic_with_empty_hub_worker(self):
        self.run_generic(('low',))

    def test_extra_spoke_rejected_before_scenarios(self):
        creator = Mock(side_effect=AssertionError('must reject before constructing models'))
        hub, spokes = lshaped_cylinders(('low',), creator,
                                       {'root_solver': 'highs', 'sp_solver': 'highs'})
        spokes.append(dict(spokes[0]))
        with self.assertRaisesRegex(ValueError, 'additional spokes are not yet supported'):
            WheelSpinner(hub, spokes).spin()
        creator.assert_not_called()
