"""L-shaped uses the same solver hierarchy as other mpi-sppy cylinders."""
import json
import tempfile
import unittest
from pathlib import Path

from mpisppy.utils import cfg_vanilla as vanilla
from mpisppy.utils.config import Config
from mpisppy.utils.sputils import fold_solver_options_layers


def configuration():
    cfg = Config()
    cfg.popular_args()
    cfg.two_sided_args()
    cfg.add_mipgap_specs()
    cfg.lshaped_args()
    cfg.solver_name = 'highs'
    return cfg


class TestLShapedSolverConfig(unittest.TestCase):
    def test_neighborhood_inherits_master_and_accepts_separate_overrides(self):
        cfg = configuration()
        cfg.lshaped_master_solver_name = 'xpress_persistent'
        cfg.lshaped_master_solver_options = 'keepbasis=0 threads=8'
        cfg.max_solver_threads = 1
        inherited = vanilla.lshaped_runtime_options(cfg)
        self.assertNotIn('neighborhood_solver', inherited)  # Inherit at preparation time.
        self.assertEqual(fold_solver_options_layers(inherited['root_solver_options_layers'] +
                                                    inherited['neighborhood_solver_options_layers'], 2),
                         {'keepbasis': 0, 'threads': 1})
        cfg.lshaped_neighborhood_solver_options = 'keepbasis=1 threads=4'
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(fold_solver_options_layers(options['root_solver_options_layers'] +
                                                    options['neighborhood_solver_options_layers'], 2),
                         {'keepbasis': 1, 'threads': 1})
        self.assertEqual(fold_solver_options_layers(options['root_solver_options_layers'], 2),
                         {'keepbasis': 0, 'threads': 1})
        self.assertFalse(cfg.lshaped_neighborhood_master)

    def test_separate_roles_and_global_fallback(self):
        cfg = configuration()
        cfg.solver_options = 'threads=2 mipgap=0.03'
        cfg.lshaped_master_solver_name = 'xpress_persistent'
        cfg.lshaped_master_solver_options = 'mipgap=0.02'
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['root_solver'], 'xpress_persistent')
        self.assertEqual(options['sp_solver'], 'highs')
        self.assertEqual(options['solver_name'], 'highs')
        self.assertEqual(fold_solver_options_layers(options['solver_options_layers'], 3),
                         {'threads': 2, 'mipgap': .03})
        self.assertEqual(fold_solver_options_layers(options['root_solver_options_layers'], 3),
                         {'threads': 2, 'mipgap': .02})
        self.assertEqual(options['sp_solver_options'], {})
        self.assertEqual(options['root_solver_options'], {})

    def test_file_inline_iteration_and_thread_cap_precedence(self):
        cfg = configuration()
        with tempfile.TemporaryDirectory() as directory:
            global_file = Path(directory) / 'global.json'
            master_file = Path(directory) / 'master.json'
            global_file.write_text(json.dumps({
                'default': {'threads': 8, 'mipgap': .1, 'global_only': 1},
                'iter0': {'mipgap': .09},
                'starting_at_iter': {'4': {'late': 4}},
                'spokes': {
                    'lshaped_master': {'default': {'mipgap': .08, 'role_file': 2}},
                    'lshaped_subproblem': {'iterk': {'mipgap': .07}},
                },
            }))
            master_file.write_text(json.dumps({
                'default': {'mipgap': .06, 'dedicated': 3},
                'starting_at_iter': {'2': {'late': 2}},
            }))
            cfg.solver_options_file = str(global_file)
            cfg.solver_options = 'mipgap=0.05'
            cfg.lshaped_master_solver_options_file = str(master_file)
            cfg.lshaped_master_solver_options = 'mipgap=0.04 threads=16'
            cfg.lshaped_master_iter0_mipgap = .03
            cfg.lshaped_subproblem_iterk_mipgap = .02
            cfg.max_solver_threads = 1
            options = vanilla.lshaped_runtime_options(cfg)
        master = options['root_solver_options_layers']
        recourse = options['solver_options_layers']
        self.assertEqual(fold_solver_options_layers(master, 0),
                         {'threads': 1, 'mipgap': .03, 'global_only': 1,
                          'role_file': 2, 'dedicated': 3})
        self.assertEqual(fold_solver_options_layers(master, 4),
                         {'threads': 1, 'mipgap': .04, 'global_only': 1,
                          'role_file': 2, 'dedicated': 3, 'late': 2})
        self.assertEqual(fold_solver_options_layers(recourse, 4),
                         {'threads': 1, 'mipgap': .02, 'global_only': 1, 'late': 4})

    def test_logging_progress_and_bounds(self):
        cfg = configuration()
        cfg.solver_log_dir = '/unused/solver-logs'
        cfg.display_progress = True
        cfg.tee_rank0_solves = True
        cfg.max_stalled_iters = 7
        cfg.initial_outer_bound = -12.
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['solver_log_dir'], cfg.solver_log_dir)
        self.assertEqual(options['root_solver_log_dir'], cfg.solver_log_dir)
        self.assertTrue(options['display_progress'])
        self.assertTrue(options['tee-rank0-solves'])
        self.assertEqual(options['max_stalled_iters'], 7)
        self.assertEqual(options['initial_outer_bound'], -12.)
        cfg.hub_only_solver_logs = True
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertTrue(options['hub_only_solver_logs'])
        self.assertEqual(options['solver_log_dir'], cfg.solver_log_dir)
        self.assertIsNone(options['root_solver_log_dir'])

    def test_legacy_factory_does_not_consume_new_role_settings(self):
        cfg = configuration()
        cfg.solver_options = 'mipgap=0.03'
        cfg.lshaped_master_solver_name = 'xpress_persistent'
        cfg.lshaped_subproblem_solver_options = 'threads=9'
        cfg.lshaped_legacy = True
        options = vanilla.lshaped_hub(cfg, None, None, ('s',))['opt_kwargs']['options']
        self.assertEqual(options, vanilla.lshaped_options(cfg))
        self.assertEqual(options['root_solver'], 'highs')
        self.assertEqual(options['sp_solver_options'], {'mipgap': .03})
        self.assertNotIn('root_solver_options_layers', options)

    def test_minimal_configuration_and_cli_role_registration(self):
        cfg = Config()
        cfg.add_solver_specs()
        cfg.lshaped_args()
        cfg.add_to_config('max_iterations', '', int, 4)
        cfg.solver_name = 'highs'
        cfg.lshaped_subproblem_solver_name = 'xpress_persistent'
        parser = cfg.create_parser('lshaped')
        args = parser.parse_args(['--lshaped-master-solver-options', 'threads=1',
                                  '--lshaped-stabilization-adaptive-alpha',
                                  '--lshaped-subproblem-iterk-mipgap', '.01'])
        cfg.import_argparse(args)
        self.assertEqual(cfg.lshaped_master_solver_options, 'threads=1')
        self.assertEqual(cfg.lshaped_subproblem_iterk_mipgap, .01)
        options = vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['sp_solver'], 'xpress_persistent')
        self.assertEqual(options['root_solver'], 'highs')
        self.assertTrue(options['stabilization_adaptive_alpha'])
