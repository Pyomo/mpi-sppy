###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
""" **** cfg version of vanilla that uses the Pyomo configuration system
    Plain versions of dictionaries that can be modified for each example as needed.
    ASSUME the corresponding args have been set up.
    IDIOM: we feel free to have unused dictionary entries."""

import copy
import json
import warnings

import mpisppy.MPI as MPI

# Hub and spoke SPBase classes
import mpisppy.utils.sputils as sputils
from mpisppy.utils.lshaped.defaults import DEFAULTS as LSHAPED_DEFAULTS


def _hasit(cfg, argname):
    # aside: Config objects act like a dict or an object
    val = cfg.get(argname)
    # For boolean flags, require True. For non-bool values, treat any non-None
    # value as "set".
    if isinstance(val, bool):
        return val
    return val is not None

def _maybe_attach_jensens(spoke_dict, cfg, spoke_prefix,
                          average_scenario_creator, scenario_creator_kwargs):
    """Attach Jensen's options to spoke_dict when the corresponding
    --<spoke_prefix>-try-jensens-first flag is set.

    The spoke reads these at runtime via self.opt.options["jensens"] and
    drives _PreLoopXhatMixin. See doc/designs/jensens_bound_design.md.
    """
    flag = f"{spoke_prefix}_try_jensens_first"
    if not cfg.get(flag, False):
        return
    if average_scenario_creator is None:
        raise RuntimeError(
            f"--{spoke_prefix.replace('_', '-')}-try-jensens-first was set, "
            "but the scenario module does not define average_scenario_creator. "
            "Either implement average_scenario_creator on the module, or turn "
            "the flag off."
        )
    spoke_dict["opt_kwargs"]["options"]["jensens"] = {
        "average_scenario_creator": average_scenario_creator,
        "scenario_creator_kwargs": scenario_creator_kwargs,
    }

def _find_feasible_xhat_creator(module, cfg):
    """Look up ``feasible_xhat_creator`` only when at least one
    ``--<xhat>-try-feasible-xhat-first`` flag is set. Tries the main
    scenario module first; falls back to importing
    ``<module_name>_auxiliary`` and looking there.

    Returns ``None`` when no flag is set; raises if any flag is set
    but the function cannot be located on the module or in
    ``<module>_auxiliary``.
    """
    xhat_prefixes = ("xhatshuffle", "xhatxbar", "xhatlooper", "xhatspecific")
    flags_set = [
        p for p in xhat_prefixes
        if cfg.get(f"{p}_try_feasible_xhat_first", False)
    ]
    if not flags_set:
        return None
    fn = getattr(module, "feasible_xhat_creator", None)
    if fn is not None:
        return fn
    import importlib
    aux_name = f"{module.__name__}_auxiliary"
    flag_cli = f"--{flags_set[0].replace('_', '-')}-try-feasible-xhat-first"
    try:
        aux = importlib.import_module(aux_name)
    except ModuleNotFoundError as e:
        # Narrow to "the aux module itself is missing." If the aux
        # module exists but its own imports fail (e.name != aux_name),
        # let that bubble up unmasked so the real cause is visible.
        if e.name != aux_name:
            raise
        raise RuntimeError(
            f"{flag_cli} was set, but feasible_xhat_creator was not "
            f"found on {module.__name__} and {aux_name} could not be "
            f"imported. Define feasible_xhat_creator on the module or "
            f"create {aux_name} with one, or turn the flag off."
        ) from e
    fn = getattr(aux, "feasible_xhat_creator", None)
    if fn is None:
        raise RuntimeError(
            f"{flag_cli} was set, but neither {module.__name__} nor "
            f"{aux_name} defines feasible_xhat_creator."
        )
    return fn


def _maybe_attach_feasible_xhat(spoke_dict, cfg, spoke_prefix,
                                feasible_xhat_creator, scenario_creator_kwargs):
    """Attach feasible_xhat options to spoke_dict when the corresponding
    --<spoke_prefix>-try-feasible-xhat-first flag is set.

    The spoke reads these at runtime via self.opt.options["feasible_xhat"]
    and drives _PreLoopXhatMixin._try_feasible_xhat. See doc/src/feasible_xhat.rst.

    Raises if the user enabled both --<spoke_prefix>-try-jensens-first and
    --<spoke_prefix>-try-feasible-xhat-first on the same xhat spoke; the
    two pre-loop xhat candidates are mutually exclusive per spoke.
    """
    flag = f"{spoke_prefix}_try_feasible_xhat_first"
    if not cfg.get(flag, False):
        return
    jensens_flag = f"{spoke_prefix}_try_jensens_first"
    if cfg.get(jensens_flag, False):
        raise RuntimeError(
            f"--{spoke_prefix.replace('_', '-')}-try-jensens-first and "
            f"--{spoke_prefix.replace('_', '-')}-try-feasible-xhat-first "
            "were both set; they are mutually exclusive per xhat spoke."
        )
    if feasible_xhat_creator is None:
        raise RuntimeError(
            f"--{spoke_prefix.replace('_', '-')}-try-feasible-xhat-first "
            "was set, but the scenario module does not define "
            "feasible_xhat_creator (looked up on the module and in "
            "<module>_auxiliary). Either implement feasible_xhat_creator, "
            "or turn the flag off."
        )
    spoke_dict["opt_kwargs"]["options"]["feasible_xhat"] = {
        "feasible_xhat_creator": feasible_xhat_creator,
        "scenario_creator_kwargs": scenario_creator_kwargs,
    }

def shared_solver_options(cfg, is_hub=False):
    """Build the common solver hierarchy without requiring PH configuration.

    Keep this source of truth shared by ordinary cylinders and L-shaped's
    two solver roles. Role-specific settings are applied by apply_solver_specs.
    """
    options = {
        "solver_name": cfg.get("solver_name"),
        "iter0_solver_options": {},
        "iterk_solver_options": {},
        "solver_options_layers": [],
    }
    # The options-file (--solver-options-file) sits at the bottom of
    # axis 2: any CLI flags below override file entries at the same
    # predicate. Load and apply it first so the rest of the axis-2
    # chain can overlay on top.
    if cfg.get("solver_options_file"):  # treats None and "" as unset
        file_data = sputils.load_solver_options_file(cfg.solver_options_file)
        options["iter0_solver_options"].update(file_data["default"])
        options["iter0_solver_options"].update(file_data["iter0"])
        options["iterk_solver_options"].update(file_data["default"])
        options["iterk_solver_options"].update(file_data["iterk"])
        options["solver_options_layers"].extend(
            sputils.options_file_section_to_layers(file_data))
        # Stash the per-spoke sub-block so apply_solver_specs can pull
        # spoke-specific layers from the same file on a per-spoke
        # call (without re-reading the file).
        options["_solver_options_file_spokes"] = file_data["spokes"]
    if _hasit(cfg, "solver_options"):
        odict = sputils.option_string_to_dict(cfg.solver_options)
        options["iter0_solver_options"].update(odict)
        options["iterk_solver_options"].update(odict)
        options["solver_options_layers"].append(
            sputils.solver_options_layer("default", odict))
    # note that specific options such as mipgap will override
    if _hasit(cfg, "max_solver_threads"):
        options["iter0_solver_options"]["threads"] = cfg.max_solver_threads
        options["iterk_solver_options"]["threads"] = cfg.max_solver_threads
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "default", {"threads": cfg.max_solver_threads}))
    if _hasit(cfg, "iter0_mipgap"):
        options["iter0_solver_options"]["mipgap"] = cfg.iter0_mipgap
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "iter0", {"mipgap": cfg.iter0_mipgap}))
    if _hasit(cfg, "iterk_mipgap"):
        options["iterk_solver_options"]["mipgap"] = cfg.iterk_mipgap
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "iterk", {"mipgap": cfg.iterk_mipgap}))
    if _hasit(cfg, "solver_log_dir"):
        if is_hub or not cfg.get("hub_only_solver_logs", False):
            options["solver_log_dir"] = cfg.solver_log_dir
    return options


def shared_presolve_options(cfg, solver_name=None):
    """Map the standard optional OBBT settings for any distributed presolver."""
    return {
        'obbt': cfg.get('obbt', False),
        'obbt_options': {
            'nonant_variables_only': not cfg.get('full_obbt', False),
            'solver_name': cfg.get('obbt_solver') or solver_name or cfg.get('solver_name'),
            'solver_options': sputils.option_string_to_dict(cfg.get('obbt_solver_options')),
        },
    }


def shared_options(cfg, is_hub=False):
    shoptions = {
        "solver_name": cfg.solver_name,
        "defaultPHrho": cfg.default_rho,
        "convthresh": 0,
        "PHIterLimit": cfg.max_iterations,  # not needed by all
        "time_limit": cfg.time_limit,  # not needed by all
        "verbose": cfg.verbose,
        "display_progress": cfg.display_progress,
        "display_convergence_detail": cfg.display_convergence_detail,
        "display_timing": cfg.display_timing,
        "iter0_solver_options": dict(),
        "iterk_solver_options": dict(),
        # Layered representation of solver options. Built in parallel
        # with the legacy iter0/iterk dicts above and folds to the
        # same values; PHBase consumes via _effective_solver_options.
        # Each layer is {"when": <predicate>, "options": <dict>}.
        "solver_options_layers": [],
        "tee-rank0-solves": cfg.tee_rank0_solves,
        "trace_prefix" : cfg.trace_prefix,
        "presolve" : cfg.presolve,
        "rounding_bias" : cfg.rounding_bias,
        "warmstart_subproblems" : cfg.warmstart_subproblems,
        "user_warmstart" : cfg.user_warmstart,
        "turn_off_names_check" : cfg.turn_off_names_check
                                or cfg.get("scenarios_per_bundle") is not None,
        "iter0_from_pickle": cfg.get("iter0_from_pickle", False),
        # Optional initial xhat candidate file (.npy); None disables.
        # Consumed by XhatInnerBoundBase._try_file_xhat.
        "xhat_from_file" : cfg.get("xhat_from_file", None),
        # Cap for feasibility cuts emitted by xhat spokes. The hub
        # extension reads this (when attached); each xhat spoke reads
        # it to gate _maybe_emit_feasibility_cut; spwindow.FieldLengths
        # reads it to size the shared-memory buffer. Default 0 disables.
        "xhat_feasibility_cuts_count" : cfg.get("xhat_feasibility_cuts_count", 0) or 0,
        "inspect_buffers_on_shutdown" : cfg.get("inspect_buffers_on_shutdown", False),
        # IIS-on-xhatter-infeasibility (issue #356); consumed by
        # SPOpt.write_iis_on_xhatter_infeasible. See doc/src/iis.rst.
        "xhatter_write_iis" : cfg.get("xhatter_write_iis", False),
        "xhatter_iis_method" : cfg.get("xhatter_iis_method", "auto"),
        "xhatter_iis_dir" : cfg.get("xhatter_iis_dir", None),
        # Optional filename prefix; if set, _BoundSpoke.update_if_improving
        # writes a first-stage solution snapshot on each new best incumbent.
        "incumbent_on_improvement_filename_prefix" : cfg.get(
            "incumbent_on_improvement_filename_prefix", None),
    }
    if is_hub and cfg.get("slurm_buffer_seconds", None) is not None:
        shoptions["slurm_buffer_seconds"] = cfg.slurm_buffer_seconds
    shoptions.update(shared_solver_options(cfg, is_hub=is_hub))
    if _hasit(cfg, "reduced_costs"):
        shoptions["rc_bound_tol"] = cfg.rc_bound_tol
    if _hasit(cfg, "obbt"):
        shoptions["presolve_options"] = shared_presolve_options(cfg)

    if cfg.get("bundles_per_rank") is not None and cfg.bundles_per_rank > 0:
        raise RuntimeError(
            "Loose bundling (bundles_per_rank > 0) was removed in 2026.\n"
            "Use 'proper bundles' instead (--scenarios-per-bundle).\n"
            "See doc/src/properbundles.rst and mpisppy/generic_cylinders.py."
        )

    return shoptions

def apply_solver_specs(name, spoke, cfg, thread_cap=True):
    options = spoke["opt_kwargs"]["options"]
    # Per-spoke option specs (--{name}-solver-options,
    # --{name}-iter0-mipgap, etc.) overlay on top of the global
    # --solver-options dict already populated by shared_options:
    # the global options remain in place; the spoke options take
    # priority on the keys they name and add any new keys.
    options.setdefault("solver_options_layers", [])
    if _hasit(cfg, name+"_solver_name"):
        options["solver_name"] = cfg.get(name+"_solver_name")
    # Per-spoke sources, in axis-2 order (lowest priority first):
    #   1. global options-file's "spokes.<name>" sub-block
    #   2. --{name}-solver-options-file (dedicated per-spoke file)
    #   3. --{name}-solver-options (inline)
    #   4. --{name}-iter0-mipgap / --{name}-iterk-mipgap (sugar)
    #   5. --max-solver-threads re-apply (system-level cap)
    spoke_file_blocks = options.get(
        "_solver_options_file_spokes", {}).get(name)
    if spoke_file_blocks:
        options["iter0_solver_options"].update(spoke_file_blocks["default"])
        options["iter0_solver_options"].update(spoke_file_blocks["iter0"])
        options["iterk_solver_options"].update(spoke_file_blocks["default"])
        options["iterk_solver_options"].update(spoke_file_blocks["iterk"])
        options["solver_options_layers"].extend(
            sputils.options_file_section_to_layers(spoke_file_blocks))
    if cfg.get(name+"_solver_options_file"):  # treats None and "" as unset
        spoke_file_data = sputils.load_solver_options_file(
            cfg.get(name+"_solver_options_file"))
        # Per-spoke files only consume their own predicates; the
        # nested "spokes" sub-block at this level is meaningless and
        # rejected by load_solver_options_file's validator when it
        # appears under "spokes.<name>" -- but a dedicated per-spoke
        # file is parsed with allow_spokes=True (since that's what
        # the loader provides). Any nested "spokes" sub-block here
        # is silently ignored: a spoke's own file applies only to
        # that spoke.
        options["iter0_solver_options"].update(spoke_file_data["default"])
        options["iter0_solver_options"].update(spoke_file_data["iter0"])
        options["iterk_solver_options"].update(spoke_file_data["default"])
        options["iterk_solver_options"].update(spoke_file_data["iterk"])
        options["solver_options_layers"].extend(
            sputils.options_file_section_to_layers(spoke_file_data))
    if _hasit(cfg, name+"_solver_options"):
        odict = sputils.option_string_to_dict(cfg.get(name+"_solver_options"))
        options["iter0_solver_options"].update(odict)
        options["iterk_solver_options"].update(odict)
        options["solver_options_layers"].append(
            sputils.solver_options_layer("default", odict))
    if _hasit(cfg, name+"_iter0_mipgap"):
        options["iter0_solver_options"]["mipgap"] = cfg.get(name+"_iter0_mipgap")
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "iter0", {"mipgap": cfg.get(name+"_iter0_mipgap")}))
    if _hasit(cfg, name+"_iterk_mipgap"):
        options["iterk_solver_options"]["mipgap"] = cfg.get(name+"_iterk_mipgap")
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "iterk", {"mipgap": cfg.get(name+"_iterk_mipgap")}))
    # Re-apply max_solver_threads so the global thread cap wins
    # even when --{name}-solver-options explicitly sets a different
    # threads value (system-level cap beats user preference).
    # thread_cap=False is for a spoke that takes none of the global layers.
    if thread_cap and _hasit(cfg, "max_solver_threads"):
        options["iter0_solver_options"]["threads"] = cfg.max_solver_threads
        options["iterk_solver_options"]["threads"] = cfg.max_solver_threads
        options["solver_options_layers"].append(
            sputils.solver_options_layer(
                "default", {"threads": cfg.max_solver_threads}))

def add_multistage_options(cylinder_dict,all_nodenames,branching_factors):
    cylinder_dict = copy.deepcopy(cylinder_dict)
    if branching_factors is not None:
        if hasattr(cylinder_dict["opt_kwargs"], "options"):
            cylinder_dict["opt_kwargs"]["options"]["branching_factors"] = branching_factors
        if all_nodenames is None:
            all_nodenames = sputils.create_nodenames_from_branching_factors(branching_factors)
    if all_nodenames is not None:
        cylinder_dict["opt_kwargs"]["all_nodenames"] = all_nodenames
    return cylinder_dict

def lshaped_options(cfg):
    from mpisppy.utils.config import (
        LSHAPED_FORWARD_NONE,
        LSHAPED_OPTIONS,
        LSHAPED_PYTHON_OPTIONS,
    )
    if _hasit(cfg, "solver_options"):
        odict = sputils.option_string_to_dict(cfg.solver_options)
    else:
        odict=dict()

    lshoptions = {
        "root_solver": cfg.solver_name,
        "sp_solver": cfg.solver_name,
        "sp_solver_options" : odict,
        "root_solver_options": dict(odict),
        "lshaped_cut_generator": cfg.get("lshaped_cut_generator",
                                         ifmissing="standard_l1"),
        "max_iter": cfg.max_iterations,
        "verbose": False,
        "root_scenarios":None,
        "abs_gap": cfg.get("abs_gap", 1e-6),
        "rel_gap": cfg.get("rel_gap", 1e-4),
   }

    if not cfg.get('lshaped_legacy', False):
        # Only replace generic defaults. CLI/programmatic assignments, even
        # assignments equal to a generic default, remain authoritative.
        assigned = {value.name() for value in cfg.user_values()}
        for key, configured, generic_default in (
                ('max_iter', 'max_iterations', 1), ('abs_gap', 'abs_gap', 0.),
                ('rel_gap', 'rel_gap', .05), ('max_stalled_iters', 'max_stalled_iters', 100)):
            value = cfg.get(configured)
            lshoptions[key] = (value if configured in assigned or
                               (value is not None and value != generic_default)
                               else LSHAPED_DEFAULTS[key])

    for key in ("time_limit", "presolve", "slurm_buffer_seconds"):
        value = cfg.get(key)
        if value is not None:
            lshoptions[key] = value
    for key, _, _, _ in LSHAPED_OPTIONS + LSHAPED_PYTHON_OPTIONS:
        configured = "lshaped_" + key
        value = cfg.get(configured)
        if value is not None or (key in LSHAPED_FORWARD_NONE and configured in cfg):
            lshoptions[key] = value
    lshoptions.setdefault('max_cuts_per_scenario',
                          2 if lshoptions.get('neighborhood_master', False) else 1)
    stabilization = cfg.get("lshaped_stabilization")
    if stabilization is not None:
        lshoptions["synchronous_stabilization"] = stabilization
    if cfg.get('lshaped_cut_groups_file') is not None:
        from mpisppy.utils.lshaped.grouping import solution_grouping_requested
        if solution_grouping_requested(lshoptions):
            raise ValueError('Solution grouping conflicts with lshaped_cut_groups_file')
        if cfg.get('lshaped_cut_group_count') is not None:
            raise ValueError('Specify lshaped_cut_group_count or lshaped_cut_groups_file, not both')
        if cfg.get('lshaped_cut_groups') is not None:
            raise ValueError('Specify lshaped_cut_groups or lshaped_cut_groups_file, not both')
        with open(cfg.lshaped_cut_groups_file) as stream:
            groups = json.load(stream)
        if not isinstance(groups, dict):
            raise ValueError('lshaped_cut_groups_file must contain a JSON object')
        lshoptions['cut_groups'] = groups

    if cfg.get('lshaped_cut_group_scales_file') is not None:
        if cfg.get('lshaped_cut_group_scales') is not None:
            raise ValueError('Specify lshaped_cut_group_scales or lshaped_cut_group_scales_file, not both')
        with open(cfg.lshaped_cut_group_scales_file) as stream:
            scales = json.load(stream)
        if not isinstance(scales, list):
            raise ValueError('lshaped_cut_group_scales_file must contain a JSON list')
        lshoptions['cut_group_scales'] = scales

    from mpisppy.utils.lshaped.grouping import validate_grouping_options
    automatic = validate_grouping_options(lshoptions)
    if automatic and cfg.get('lshaped_legacy', False):
        raise ValueError('Solution grouping is supported by the new L-shaped driver, not lshaped_legacy')
    if lshoptions.get('incumbent_evaluator') and cfg.get('lshaped_legacy', False):
        raise ValueError('The incumbent evaluator is supported by the new L-shaped driver, not lshaped_legacy')

    if lshoptions.get('cut_group_count') is not None:
        if lshoptions.get('cut_groups') is not None:
            raise ValueError('Specify lshaped_cut_group_count or lshaped_cut_groups, not both')
        if lshoptions.get('cut_aggregation', 'groups') != 'groups':
            raise ValueError('lshaped_cut_group_count requires groups or an omitted aggregation mode')
    lshoptions.setdefault('cut_aggregation',
                          'groups' if automatic or lshoptions.get('cut_group_count') is not None else 'multicut')

    return lshoptions

def lshaped_runtime_options(cfg):
    """Options for the distributed cut hub and its master solver role."""
    options = lshaped_options(cfg)
    common = shared_solver_options(cfg, is_hub=True)
    subproblem = copy.deepcopy(common)
    master = copy.deepcopy(common)
    for role, configured in (("lshaped_subproblem", subproblem),
                             ("lshaped_master", master)):
        apply_solver_specs(role, {"opt_kwargs": {"options": configured}}, cfg)
    neighborhood = copy.deepcopy(master)
    # Keep only role overrides here. The main configuration may still change
    # in an application callback before deferred cylinder preparation.
    neighborhood['solver_options_layers'] = []
    apply_solver_specs('lshaped_neighborhood',
                       {'opt_kwargs': {'options': neighborhood}}, cfg)
    if cfg.get('lshaped_neighborhood_solver_name'):
        options['neighborhood_solver'] = cfg.lshaped_neighborhood_solver_name
    options.update(
        neighborhood_solver_options_layers=neighborhood['solver_options_layers'],
        solver_name=subproblem["solver_name"],
        sp_solver=subproblem["solver_name"],
        solver_options_layers=subproblem["solver_options_layers"],
        root_solver=master["solver_name"],
        root_solver_options_layers=master["solver_options_layers"],
        # The complete layers above are authoritative. Direct solve_lshaped
        # callers can still supply these flat dictionaries as base defaults;
        # configured layers (including thread caps) take precedence.
        sp_solver_options={}, root_solver_options={},
        solver_log_dir=common.get("solver_log_dir"),
        hub_only_solver_logs=cfg.get("hub_only_solver_logs", False),
        root_solver_log_dir=(None if cfg.get("hub_only_solver_logs", False)
                             else common.get("solver_log_dir")),
        **{"tee-rank0-solves": cfg.get("tee_rank0_solves", False)})
    options['presolve_options'] = shared_presolve_options(cfg, subproblem['solver_name'])
    for key in ("display_progress", "display_convergence_detail", "display_timing",
                "verbose", "initial_outer_bound"):
        value = cfg.get(key)
        if value is not None:
            options[key] = value
    return options


def ph_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        ph_extensions=None,
        extension_kwargs=None,
        ph_converger=None,
        rho_setter=None,
        variable_probability=None,
        all_nodenames=None,
):
    from mpisppy.cylinders.hub import PHHub
    from mpisppy.opt.ph import PH
    shoptions = shared_options(cfg, is_hub=True)
    options = copy.deepcopy(shoptions)
    options["convthresh"] = cfg.intra_hub_conv_thresh

    options["linearize_binary_proximal_terms"] = cfg.linearize_binary_proximal_terms
    options["linearize_proximal_terms"] = cfg.linearize_proximal_terms
    options["proximal_linearization_tolerance"] = cfg.proximal_linearization_tolerance
    options["smoothed"] = 2 if cfg.smoothing else 0
    options["defaultPHp"] = cfg.smoothing_rho_ratio
    options["defaultPHbeta"] = cfg.smoothing_beta

    hub_dict = {
        "hub_class": PHHub,
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.initial_outer_bound,
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": PH,
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "rho_setter": rho_setter,
            "variable_probability": variable_probability,
            "extensions": ph_extensions,
            "extension_kwargs": extension_kwargs,
            "ph_converger": ph_converger,
            "all_nodenames": all_nodenames
        }
    }
    add_wxbar_read_write(hub_dict, cfg)
    add_ph_tracking(hub_dict, cfg)
    add_timed_mipgap(hub_dict, cfg)
    add_checkpointing(hub_dict, cfg)
    return hub_dict

def cg_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        extension_kwargs=None,
        variable_probability=None,
        all_nodenames=None,
):
    from mpisppy.cylinders.hub import CGHub
    from mpisppy.opt.cg import CG

    shoptions = shared_options(cfg)
    options = copy.deepcopy(shoptions)# most of them are not needed but otherwise cep_cylinder crashes
    if _hasit(cfg, "sp_solver_options"):
        odictsp = sputils.option_string_to_dict(cfg.sp_solver_options)
        options["sp_solver_options"] = odictsp
    if _hasit(cfg, "mp_solver_options"):
        odictmp = sputils.option_string_to_dict(cfg.mp_solver_options)
        options["mp_solver_options"] = odictmp
    options["convthresh"] = cfg.intra_hub_conv_thresh
    options["bundles_per_rank"] = cfg.bundles_per_rank
    options["CGIterLimit"]=cfg.max_iterations  
    options["relaxed_nonant"]=cfg.relaxed_nonant    
    hub_dict = {
        "hub_class": CGHub,
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.initial_outer_bound,
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": CG,
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "variable_probability": variable_probability,
            "extension_kwargs": extension_kwargs,
            "all_nodenames": all_nodenames
        }
    }
    add_wxbar_read_write(hub_dict, cfg)
    add_ph_tracking(hub_dict, cfg)
    add_timed_mipgap(hub_dict, cfg)
    return hub_dict

def dualcg_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        extension_kwargs=None,
        variable_probability=None,
        all_nodenames=None,
):
    from mpisppy.cylinders.hub import DCGHub  # Your dual CG hub class
    from mpisppy.opt.dualcg import DCG  # Your dual CG optimizer class
    shoptions = shared_options(cfg)
    options = copy.deepcopy(shoptions)# most of them are not needed but otherwise cep_cylinder crashes
    odictsp = sputils.option_string_to_dict(cfg.sp_solver_options)
    options["sp_solver_options"] = odictsp
    odictmp = sputils.option_string_to_dict(cfg.mp_solver_options)
    options["mp_solver_options"] = odictmp
    options["convthresh"] = cfg.intra_hub_conv_thresh
    options["bundles_per_rank"] = cfg.bundles_per_rank
    options["CGIterLimit"]=cfg.max_iterations  
    hub_dict = {
        "hub_class": DCGHub,   # <-- Use your dual hub class here
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.initial_outer_bound,
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": DCG,      # <-- Use your dual optimizer class here
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "variable_probability": variable_probability,
            "extension_kwargs": extension_kwargs,
            "all_nodenames": all_nodenames
        }
    }
    add_wxbar_read_write(hub_dict, cfg)
    add_ph_tracking(hub_dict, cfg)
    add_timed_mipgap(hub_dict, cfg)
    return hub_dict

def ph_primal_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        ph_extensions=None,
        extension_kwargs=None,
        ph_converger=None,
        rho_setter=None,
        variable_probability=None,
        all_nodenames=None,
):
    from mpisppy.cylinders.hub import PHPrimalHub
    hub_dict = ph_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
        ph_converger=ph_converger,
        rho_setter=rho_setter,
        variable_probability=variable_probability,
        all_nodenames=all_nodenames,
    )
    # use PHNonantHub instead of PHHub
    hub_dict["hub_class"] = PHPrimalHub
    return hub_dict

def aph_hub(cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    rho_setter=None,
    variable_probability=None,
    all_nodenames=None,
):
    from mpisppy.cylinders.hub import APHHub
    from mpisppy.opt.aph import APH
    from mpisppy.utils.config import aphfw_hub_only_options, refuse_set_options
    # Options only the compiled hub (--aphfw-hub) reads would do nothing here.
    refuse_set_options(lambda name, default: cfg.get(name, default),
                       aphfw_hub_only_options(),
                       "is used only by --aphfw-hub, not by --APH")
    # TBD: March 2023: multiple extensions needs work
    hub_dict = ph_hub(cfg,
                      scenario_creator,
                      scenario_denouement,
                      all_scenario_names,
                      scenario_creator_kwargs=scenario_creator_kwargs,
                      ph_extensions=ph_extensions,
                      extension_kwargs=extension_kwargs,
                      rho_setter=rho_setter,
                      variable_probability=variable_probability,
                      all_nodenames = all_nodenames,
                    )

    hub_dict['hub_class'] = APHHub
    hub_dict['opt_class'] = APH

    hub_dict['opt_kwargs']['options']['APHgamma'] = cfg.aph_gamma
    hub_dict['opt_kwargs']['options']['APHnu'] = cfg.aph_nu
    hub_dict['opt_kwargs']['options']['async_frac_needed'] = cfg.aph_frac_needed
    hub_dict['opt_kwargs']['options']['dispatch_frac'] = cfg.aph_dispatch_frac
    hub_dict['opt_kwargs']['options']['async_sleep_secs'] = cfg.aph_sleep_seconds

    return hub_dict

def subgradient_hub(cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    ph_converger=None,
    rho_setter=None,
    variable_probability=None,
    all_nodenames=None,
):
    from mpisppy.cylinders.hub import SubgradientHub
    from mpisppy.opt.subgradient import Subgradient
    shoptions = shared_options(cfg, is_hub=True)
    options = copy.deepcopy(shoptions)
    options["convthresh"] = cfg.intra_hub_conv_thresh

    options["smoothed"] = 0

    hub_dict = {
        "hub_class": SubgradientHub,
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.initial_outer_bound,
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": Subgradient,
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "rho_setter": rho_setter,
            "variable_probability": variable_probability,
            "extensions": ph_extensions,
            "extension_kwargs": extension_kwargs,
            "ph_converger": ph_converger,
            "all_nodenames": all_nodenames
        }
    }
    add_wxbar_read_write(hub_dict, cfg)
    add_ph_tracking(hub_dict, cfg)
    add_timed_mipgap(hub_dict, cfg)
    return hub_dict

def fwph_hub(cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    ph_converger=None,
    rho_setter=None,
    variable_probability=None,
    all_nodenames=None,
):
    from mpisppy.cylinders.hub import FWPHHub
    from mpisppy.opt.fwph import FWPH
    shoptions = shared_options(cfg, is_hub=True)
    options = copy.deepcopy(shoptions)
    options["convthresh"] = cfg.intra_hub_conv_thresh

    options["smoothed"] = 0

    options.update(_fwph_options(cfg))

    # Forward linearize_* options so FWPH._options_checks_fw can warn that
    # FWPH cannot honor them. Without this forwarding, the user sets
    # --linearize-proximal-terms, FWPH never sees it in self.options, and
    # there is no warning when FWPH proceeds with its (intended) quadratic
    # objective.
    options["linearize_proximal_terms"] = cfg.linearize_proximal_terms
    options["linearize_binary_proximal_terms"] = cfg.linearize_binary_proximal_terms

    hub_dict = {
        "hub_class": FWPHHub,
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.initial_outer_bound,
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": FWPH,
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "rho_setter": rho_setter,
            "variable_probability": variable_probability,
            "extensions": ph_extensions,
            "extension_kwargs": extension_kwargs,
            "ph_converger": ph_converger,
            "all_nodenames": all_nodenames
        }
    }
    add_wxbar_read_write(hub_dict, cfg)
    add_ph_tracking(hub_dict, cfg)
    return hub_dict

def _check_aphfw_compat(cfg):
    """Reject cfg combinations the C++ FW-APH hub cannot honor.

    The C++ hub solves from static MPS files and does not observe in-hub Pyomo
    variable-*type* changes, so integer-relax-then-enforce cannot work. (Rho-
    and bound-based drivers are fine: APHFWOpt pushes updated rho and nonant
    bounds into C++ every cycle.) Other Pyomo-only extensions -- e.g. slamming,
    W-oscillation interruption -- attach but are inert against the C++ hub;
    they are left to run rather than hard-rejected.
    """
    if cfg.get("integer_relax_then_enforce", False):
        raise RuntimeError(
            "--integer-relax-then-enforce is not supported with --aphfw-hub. "
            "The C++ hub solves from MPS files and does not see Pyomo variable "
            "type changes. FW-APH's LP/MIP split already provides the benefit "
            "this extension targets in standard PH."
        )

def aphfw_hub(cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    rho_setter=None,
    variable_probability=None,
    all_nodenames=None,
):
    """Hub dict for the C++ FW-APH hub (needs the optional aphfw_cpp build)."""
    from mpisppy.cylinders.hub import APHFWHub
    from mpisppy.opt.aphfw import APHFWOpt, _import_aphfw_cpp
    _check_aphfw_compat(cfg)
    if variable_probability is not None:
        raise RuntimeError(
            "variable_probability is not supported with --aphfw-hub: the C++ "
            "hub uses one probability per scenario.")
    # Fail here, on every rank, rather than inside the wheel once the hub runs.
    _import_aphfw_cpp()

    options = copy.deepcopy(shared_options(cfg, is_hub=True))
    options["cfg"] = cfg

    hub_dict = {
        "hub_class": APHFWHub,
        "hub_kwargs": {"options": {"initial_outer_bound": cfg.get("initial_outer_bound"),
                                   "rel_gap": cfg.rel_gap,
                                   "abs_gap": cfg.abs_gap,
                                   "max_stalled_iters": cfg.max_stalled_iters}},
        "opt_class": APHFWOpt,
        "opt_kwargs": {
            "options": options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "rho_setter": rho_setter,
            "variable_probability": variable_probability,
            "extensions": ph_extensions,
            "extension_kwargs": extension_kwargs,
            "all_nodenames": all_nodenames
        }
    }
    return hub_dict

def ef_extension_adder(ef_dict, ext_class):
    '''
    logic copied from extension_adder(), adapted for EFExtensions
    '''
    from mpisppy.extensions.extension import EFMultiExtension

    if "extensions" not in ef_dict or ef_dict["extensions"] is None:
        ef_dict["extensions"] = ext_class
    elif ef_dict["extensions"] == EFMultiExtension:
        if ef_dict["extension_kwargs"] is None:
            ef_dict["extension_kwargs"] = {"ext_classes": []}
        if ext_class not in ef_dict["extension_kwargs"]["ext_classes"]:
            ef_dict["extension_kwargs"]["ext_classes"].append(ext_class)
    elif ef_dict["extensions"] != ext_class:
        #ext_class is the second extension
        if "extension_kwargs" not in ef_dict:
            ef_dict["extension_kwargs"] = {}
        ef_dict["extension_kwargs"]["ext_classes"] = \
            [ef_dict["extensions"], ext_class]
        ef_dict["extensions"] = EFMultiExtension
    return ef_dict

def extension_adder(hub_dict,ext_class):
    from mpisppy.extensions.extension import MultiExtension
    # TBD March 2023: this is not really good enough
    if "extensions" not in hub_dict["opt_kwargs"] or \
        hub_dict["opt_kwargs"]["extensions"] is None:
        hub_dict["opt_kwargs"]["extensions"] = ext_class
    elif hub_dict["opt_kwargs"]["extensions"] == MultiExtension:
        if hub_dict["opt_kwargs"]["extension_kwargs"] is None:
            hub_dict["opt_kwargs"]["extension_kwargs"] = {"ext_classes": []}
        if ext_class not in hub_dict["opt_kwargs"]["extension_kwargs"]["ext_classes"]:
            hub_dict["opt_kwargs"]["extension_kwargs"]["ext_classes"].append(ext_class)
    elif hub_dict["opt_kwargs"]["extensions"] != ext_class:
        #ext_class is the second extension
        if "extensions_kwargs" not in hub_dict["opt_kwargs"]:
            hub_dict["opt_kwargs"]["extension_kwargs"] = {}
        hub_dict["opt_kwargs"]["extension_kwargs"]["ext_classes"] = \
            [hub_dict["opt_kwargs"]["extensions"], ext_class]
        hub_dict["opt_kwargs"]["extensions"] = MultiExtension
    return hub_dict

def add_gapper(hub_dict, cfg, name=None):
    """Wire mipgap schedule / auto mipgap into a hub or spoke dict.

    Two modes:
      * static schedule (``--mipgaps-json`` or, per-spoke,
        ``--{name}-mipgaps-json``): the JSON is parsed into
        ``starting_at_iter`` solver-options layers appended to
        ``solver_options_layers`` on the cylinder dict. No Gapper
        extension is registered; the layer fold drives the per-iter
        mipgap directly.
      * auto mipgap (``--starting-mipgap`` + ``--mipgap-ratio``,
        also per-spoke as e.g. ``--lagrangian-starting-mipgap``):
        the Gapper extension is registered and observes inner/outer
        bound cylinders at runtime to tighten mipgap.

    The two modes are mutually exclusive at the same scope; the
    static path no longer goes through Gapper.
    """
    prefix = "" if name is None else name + "_"
    starting_mipgap = getattr(cfg, f"{prefix}starting_mipgap", None)
    mipgap_ratio = getattr(cfg, f"{prefix}mipgap_ratio", None)
    mipgaps_json = getattr(cfg, f"{prefix}mipgaps_json", None)

    if mipgaps_json is not None and starting_mipgap is not None:
        flag = "--mipgaps-json" if name is None else f"--{name}-mipgaps-json"
        sm_flag = (
            "--starting-mipgap" if name is None
            else f"--{name}-starting-mipgap"
        )
        raise RuntimeError(
            f"{flag} (static schedule) and {sm_flag} (auto mipgap) "
            "are mutually exclusive; pick one."
        )

    if mipgaps_json is not None:
        flag = "--mipgaps-json" if name is None else f"--{name}-mipgaps-json"
        if MPI.COMM_WORLD.Get_rank() == 0:
            # Setup-time function called on every rank; gate so only
            # one rank prints (avoids flooding HPC runs).
            warnings.warn(
                f"{flag} is planned for deprecation in a future release. "
                "Your schedule is still being applied to the per-iteration "
                "solver options.",
                DeprecationWarning,
                stacklevel=2,
            )
        with open(mipgaps_json) as fin:
            din = json.load(fin)
        mipgapdict = {int(i): din[i] for i in din}
        layers = hub_dict["opt_kwargs"]["options"].setdefault(
            "solver_options_layers", [])
        for N in sorted(mipgapdict.keys()):
            # N == 0 in --mipgaps-json means "from iteration 0 onward"
            # — which is the `default` predicate. Don't build
            # ("starting_at_iter", 0); the validator rejects N=0 (it
            # would silently outrank iter0/iterk in axis 1).
            when = "default" if N == 0 else ("starting_at_iter", N)
            layers.append(
                sputils.solver_options_layer(
                    when, {"mipgap": mipgapdict[N]}))
        return

    # Auto-mipgap mode: Gapper observes bound cylinders and tightens
    # mipgap at runtime. starting_mipgap (and the per-spoke variants)
    # must be set; the caller gates on this.
    from mpisppy.extensions.mipgapper import Gapper
    hub_dict = extension_adder(hub_dict, Gapper)
    hub_dict["opt_kwargs"]["options"]["gapperoptions"] = {
        "verbose": cfg.verbose,
        "starting_mipgap": starting_mipgap,
        "mipgap_ratio": mipgap_ratio,
    }

def add_fixer(hub_dict,
              cfg,
              module=None,
              ):
    from mpisppy.extensions.fixer import Fixer
    hub_dict = extension_adder(hub_dict,Fixer)
    id_fix_list_fct = cfg.get("id_fix_list_fct")
    if id_fix_list_fct is None:
        if module is None:
            raise RuntimeError(
                "add_fixer needs an id_fix_list_fct: set cfg.id_fix_list_fct "
                "(e.g. uc_ama.py does) or pass a module that exposes "
                "id_fix_list_fct as the third argument."
            )
        id_fix_list_fct = module.id_fix_list_fct
    hub_dict["opt_kwargs"]["options"]["fixeroptions"] = {"verbose":cfg.verbose,
                                                         "boundtol": cfg.fixer_tol,
                                                         "id_fix_list_fct": id_fix_list_fct}
    return hub_dict

def add_integer_relax_then_enforce(hub_dict,
              cfg,
              ):
    from mpisppy.extensions.integer_relax_then_enforce import IntegerRelaxThenEnforce
    hub_dict = extension_adder(hub_dict,IntegerRelaxThenEnforce)
    hub_dict["opt_kwargs"]["options"]["integer_relax_then_enforce_options"] = {"ratio":cfg.integer_relax_then_enforce_ratio}
    return hub_dict

def add_sep_rho(hub_dict, cfg):
    from mpisppy.extensions.sep_rho import SepRho
    hub_dict = extension_adder(hub_dict,SepRho)
    hub_dict["opt_kwargs"]["options"]["sep_rho_options"] = {"multiplier" : cfg.sep_rho_multiplier, "cfg": cfg}

def add_grad_rho(hub_dict, cfg):
    from mpisppy.extensions.grad_rho import GradRho
    hub_dict = extension_adder(hub_dict,GradRho)
    hub_dict['opt_kwargs']['options']['grad_rho_options'] = {'cfg': cfg}

def add_coeff_rho(hub_dict, cfg):
    from mpisppy.extensions.coeff_rho import CoeffRho
    hub_dict = extension_adder(hub_dict,CoeffRho)
    hub_dict["opt_kwargs"]["options"]["coeff_rho_options"] = {"multiplier" : cfg.coeff_rho_multiplier}

def add_sensi_rho(hub_dict, cfg):
    from mpisppy.extensions.sensi_rho import SensiRho
    hub_dict = extension_adder(hub_dict,SensiRho)
    hub_dict["opt_kwargs"]["options"]["sensi_rho_options"] = {"multiplier" : cfg.sensi_rho_multiplier, "cfg": cfg}

def add_cross_scenario_cuts(hub_dict,
                            cfg,
                            ):
    #WARNING: Do not use without a cross_scenario_cuts spoke
    from mpisppy.extensions.cross_scen_extension import CrossScenarioExtension
    hub_dict = extension_adder(hub_dict, CrossScenarioExtension)
    hub_dict["opt_kwargs"]["options"]["cross_scen_options"]\
            = {"check_bound_improve_iterations" : cfg.cross_scenario_iter_cnt}
    return hub_dict


def add_xhat_feasibility_cuts(hub_dict, cfg):
    """Wire the hub-side receiver for xhat feasibility cuts.

    No-op if ``cfg.xhat_feasibility_cuts_count`` is zero. Otherwise
    attaches ``XhatFeasibilityCutExtension`` to the hub; the hub
    extension's ``setup_hub`` hard-fails if any first-stage nonant is
    not binary. Propagates the cap into hub options so the extension
    sees it. See ``doc/src/xhat_feasibility_cuts.rst``.
    """
    n = cfg.get("xhat_feasibility_cuts_count", 0) or 0
    if n <= 0:
        return hub_dict
    from mpisppy.extensions.xhat_feasibility_cut_extension import (
        XhatFeasibilityCutExtension,
    )
    hub_dict = extension_adder(hub_dict, XhatFeasibilityCutExtension)
    hub_dict["opt_kwargs"]["options"]["xhat_feasibility_cuts_count"] = n
    return hub_dict

def add_reduced_costs_fixer(hub_dict,
                            cfg,
                            ):
    #WARNING: Do not use without a reduced_costs_spoke spoke
    from mpisppy.extensions.reduced_costs_fixer import ReducedCostsFixer
    hub_dict = extension_adder(hub_dict, ReducedCostsFixer)

    hub_dict["opt_kwargs"]["options"]["rc_options"] = {
            "verbose": cfg.rc_verbose,
            "debug": cfg.rc_debug,
            "zero_rc_tol": cfg.rc_zero_tol,
            "fix_fraction_target_pre_iter0": cfg.rc_fix_fraction_pre_iter0,
            "fix_fraction_target_iter0": cfg.rc_fix_fraction_iter0,
            "fix_fraction_target_iterK": cfg.rc_fix_fraction_iterk,
            "rc_bound_tol": cfg.rc_bound_tol,
            "rc_fixer_require_improving_lagrangian": cfg.rc_fixer_require_improving_lagrangian,
        }

    return hub_dict

def add_relaxed_ph_fixer(hub_dict,
                            cfg,
                            ):
    #WARNING: Do not use without a reduced_costs_spoke spoke
    from mpisppy.extensions.relaxed_ph_fixer import RelaxedPHFixer
    hub_dict = extension_adder(hub_dict, RelaxedPHFixer)

    hub_dict["opt_kwargs"]["options"]["relaxed_ph_fixer_options"] = {
            "bound_tol": cfg.relaxed_ph_fixer_tol,
        }

    return hub_dict

def add_slammer(hub_dict,
                cfg,
                ):
    # Preference-driven in-hub slamming; activated only when the directives
    # file is supplied (see doc/designs/slamming_design.md).
    from mpisppy.extensions.slammer import Slammer
    hub_dict = extension_adder(hub_dict, Slammer)

    # slam_start_iter / iters_between_slams default to None in Config so the
    # checker can detect "supplied without a file"; resolve to the Slammer's
    # built-in defaults here.
    slammer_options = {
        "directives_file": cfg.slamming_directives_file,
        "rounding_bias": cfg.rounding_bias,
        "verbose": cfg.verbose,
    }
    if cfg.get("slam_start_iter") is not None:
        slammer_options["slam_start_iter"] = cfg.slam_start_iter
    if cfg.get("iters_between_slams") is not None:
        slammer_options["iters_between_slams"] = cfg.iters_between_slams

    hub_dict["opt_kwargs"]["options"]["slammer_options"] = slammer_options
    return hub_dict

def add_w_oscillation(hub_dict, cfg):
    # W-oscillation detection/reporting and (optionally) interruption; activated
    # when either JSON control file is supplied (see
    # doc/designs/w_oscillation_design.md).
    from mpisppy.extensions.w_oscillation import WOscillationMonitor
    hub_dict = extension_adder(hub_dict, WOscillationMonitor)
    hub_dict["opt_kwargs"]["options"]["w_oscillation_options"] = {
        "detect_json": cfg.detect_W_oscillations,
        "interrupt_json": cfg.interrupt_W_oscillations,
        "verbose": cfg.verbose,
    }
    return hub_dict

def add_wxbar_read_write(hub_dict, cfg):
    """
    Add the wxbar read and write extensions to the hub_dict

    NOTE
    At the moment, the options are not stored in a extension options dict()
    but are 'loose' in the hub options dict
    """
    if _hasit(cfg, 'init_W_fname') or _hasit(cfg, 'init_Xbar_fname'):
        from mpisppy.utils.w_utils.wxbarreader import WXBarReader
        hub_dict = extension_adder(hub_dict, WXBarReader)
        hub_dict["opt_kwargs"]["options"].update(
            {"init_W_fname" : cfg.init_W_fname,
             "init_Xbar_fname" : cfg.init_Xbar_fname,
             "init_separate_W_files" : cfg.init_separate_W_files
            })
    if _hasit(cfg, 'W_fname') or _hasit(cfg, 'Xbar_fname'):
        from mpisppy.utils.w_utils.wxbarwriter import WXBarWriter
        hub_dict = extension_adder(hub_dict, WXBarWriter)
        hub_dict["opt_kwargs"]["options"].update(
            {"W_fname" : cfg.W_fname,
             "Xbar_fname" : cfg.Xbar_fname,
             "separate_W_files" : cfg.separate_W_files
            })
    return hub_dict

def add_checkpointing(cylinder_dict, cfg, role="hub"):
    """Attach the Checkpointer extension and forward its options.

    Used for the PH hub, for the xhat spokes, which checkpoint the best
    solution they have found (the hub checkpoint does not carry it -- see
    section 9 item 6 of the design), and for the dual cylinders, which
    checkpoint the W they produce. The extension can tell the first two apart
    by the opt class it is attached to; ``role`` is how it learns about the
    third, whose opt is a PH like the hub's.

    Both --checkpoint-dir (write) and --resume-from (read) are handled here.
    On the hub, resuming does not need the extension -- that resume branch
    lives in PHBase.Iter0 -- but it does need resume_from in the options
    dict, so a resume-only run (stop today, resume tomorrow with a fresh
    checkpoint dir) still works. On a spoke the extension does the restore
    itself, and needs resume_from for the same reason.

    See doc/designs/checkpointing_design.md.
    """
    from mpisppy.utils.checkpointing import _is_non_structural

    # Attached for a resume too, not just a write: a spoke's restore is the
    # extension's own pre_iter0, so a --resume-from run with no
    # --checkpoint-dir would otherwise start every spoke without the
    # incumbent sitting on disk. The extension switches writing off when
    # there is no directory to write to.
    if _hasit(cfg, 'checkpoint_dir') or _hasit(cfg, 'resume_from'):
        from mpisppy.extensions.checkpointer import Checkpointer
        cylinder_dict = extension_adder(cylinder_dict, Checkpointer)
        cylinder_dict["opt_kwargs"]["options"].update(
            {"checkpoint_dir": cfg.get("checkpoint_dir", None),
             "checkpoint_backend": cfg.checkpoint_backend,
             "checkpoint_every_iterations": cfg.checkpoint_every_iterations,
             "disable_checkpoint_nl_fingerprint":
                 cfg.disable_checkpoint_nl_fingerprint,
             # Forwarded to the spokes too, which ignore it: they write
             # whenever they have something new, so there is nothing for a
             # deadline to anticipate.
             "checkpoint_before_seconds":
                 cfg.get("checkpoint_before_seconds", None),
             # Which of the three kinds of cylinder this is. The extension
             # can tell an xhat spoke from the hub by its opt class, but a
             # dual cylinder runs PH too, so it is told.
             "checkpoint_role": role,
            })

    # Outside the guard above: --stop-at-iteration-number bounds the study,
    # and a study is one or more runs, so it is meaningful on its own. A run
    # that sets it without asking for checkpointing gets a plain "stop at this
    # iteration number" rather than an option that is silently dropped.
    #
    # Not for a dual cylinder, which counts its own iterations and is given a
    # deliberately enormous PHIterLimit so that it runs until the hub is done.
    # A study bound is a number of *hub* iterations; letting it reach the
    # cylinder's own loop would stop it at that count and starve the hub of
    # duals for the rest of the run.
    if role != "dual_spoke":
        cylinder_dict["opt_kwargs"]["options"]["stop_at_iteration_number"] = \
            cfg.get("stop_at_iteration_number", None)

    if _hasit(cfg, 'resume_from'):
        cylinder_dict["opt_kwargs"]["options"]["resume_from"] = cfg.resume_from

    if _hasit(cfg, 'checkpoint_dir') or _hasit(cfg, 'resume_from'):
        # Every cfg entry except the ones a resume may legitimately differ on.
        # Checking by default is what catches the options a model's own
        # inparser_adder registers -- those never appear in opt.options, and an
        # allowlist silently missed them.
        cylinder_dict["opt_kwargs"]["options"]["checkpoint_structural_cfg"] = {
            k: cfg.get(k, None) for k in cfg
            if not _is_non_structural(k)
        }

    return cylinder_dict

def add_ph_tracking(cylinder_dict, cfg, spoke=False):
    """ Manage the phtracker extension and bridge gap between config and ph options dict
        Args:
            cylinder_dict (dict): the hub or spoke dictionary
            cfg (dict): the configuration dictionary
            spoke (bool, optional): Whether the cylinder is a spoke. Defaults to False.
        Returns:
            cylinder_dict (dict): the updated hub or spoke dictionary

        for cfg.track_* flags, the ints are mapped as followed:

        0: do not track
        1: track for all cylinders
        2: track for hub only
        3: track for spokes only
        4: track and plot for all cylinders
        5: track and plot for hub
        6: track and plot for spokes

        If 'ph_track_progress' is True in the cfg dictionary, this function adds the
        ph tracking extension to the cylinder dict with the specified tracking options.
    """
    if _hasit(cfg, 'ph_track_progress') and cfg.ph_track_progress:
        from mpisppy.extensions.phtracker import PHTracker
        cylinder_dict = extension_adder(cylinder_dict, PHTracker)
        phtrackeroptions = {"results_folder": cfg.tracking_folder}

        t_vars = ['convergence', 'xbars', 'duals', 'nonants', 'scen_gaps', 'reduced_costs']
        for t_var in t_vars:
            if _hasit(cfg, f'track_{t_var}'):
                trval = cfg[f'track_{t_var}']
                if (trval in {1, 4} or \
                    (not spoke and trval in {2, 5}) or \
                    (spoke and trval in {3, 6})):
                    phtrackeroptions[f'track_{t_var}'] = True

                    if trval in {4, 5, 6}:
                        phtrackeroptions[f'plot_{t_var}'] = True

        # because convergence maps to multiple tracking options
        if phtrackeroptions.get('track_convergence'):
            phtrackeroptions['track_bounds'] = True
            phtrackeroptions['track_gaps'] = True
        if phtrackeroptions.get('plot_convergence'):
            phtrackeroptions['plot_bounds'] = True
            phtrackeroptions['plot_gaps'] = True

        cylinder_dict["opt_kwargs"]["options"]["phtracker_options"] = phtrackeroptions

    return cylinder_dict

def add_timed_mipgap(cylinder_dict, cfg):
    if getattr(cfg, "timed_mipgap", None) is not None:
        from mpisppy.extensions.timed_mipgap import TimedMIPGapCB
        cylinder_dict = extension_adder(cylinder_dict, TimedMIPGapCB)
        cylinder_dict['opt_kwargs']['options']['timed_mipgap']= {'timecurve':cfg.timed_mipgap}

    return cylinder_dict        

def _fwph_options(cfg):

    mip_solver_options, qp_solver_options = dict(), dict()
    if _hasit(cfg, "max_solver_threads"):
        mip_solver_options["threads"] = cfg.max_solver_threads
        qp_solver_options["threads"] = cfg.max_solver_threads
    if _hasit(cfg, "fwph_mipgap"):
        mip_solver_options["mipgap"] = cfg.fwph_mipgap

    fw_options = {
        "FW_iter_limit": cfg.fwph_sdm_iter_limit,
        "FW_weight": cfg.fwph_weight if not cfg.fwph_objgap_hub else cfg.fwph_objgap_start_weight,
        "FW_conv_thresh": cfg.fwph_conv_thresh,
        "stop_check_tol": cfg.fwph_stop_check_tol,
        "solver_name": cfg.solver_name,
        "FW_verbose": cfg.verbose,
        "mip_solver_options": mip_solver_options,
        "qp_solver_options": qp_solver_options,
        "FW_LP_start_iterations": cfg.fwph_lp_start_iterations,
        "objgap_mode": cfg.fwph_objgap_hub,
        "mip_fw_effort_balance": cfg.fwph_objgap_mip_fw_effort_balance,
        "objgap_decrease_base": cfg.fwph_objgap_decrease_base,
        "objgap_decrease_coeff": cfg.fwph_objgap_decrease_coeff,
        "objgap_initial_floor": cfg.fwph_objgap_initial_gap_floor,
        "add_cylinder_columns": cfg.fwph_add_cylinder_columns,
    }

    # Separate MIP/QP solvers (issue #712). FWPH falls back to solver_name
    # for either one when it is None, so only forward what the user set.
    if _hasit(cfg, "fwph_mip_solver_name") and cfg.fwph_mip_solver_name:
        fw_options["mip_solver_name"] = cfg.fwph_mip_solver_name
    if _hasit(cfg, "fwph_qp_solver_name") and cfg.fwph_qp_solver_name:
        fw_options["qp_solver_name"] = cfg.fwph_qp_solver_name

    # optional save_file passthrough (only if user provided it)
    if _hasit(cfg, "fwph_save_file") and cfg.fwph_save_file:
        fw_options["save_file"] = cfg.fwph_save_file

    return fw_options


def fwph_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    all_nodenames=None,
    rho_setter=None,
):
    from mpisppy.cylinders.fwph_spoke import FrankWolfeOuterBound
    from mpisppy.opt.fwph import FWPH
    shoptions = shared_options(cfg)
    options = copy.deepcopy(shoptions)

    # Match fwph_hub: FWPH attaches no proximal term, so there is nothing for
    # smoothing to ride on and fwph_main refuses it. shared_options does not
    # carry the key today, so options_check would default it -- but a caller
    # who hands us an options dict built for a PH hub does carry it.
    options["smoothed"] = 0

    options.update(_fwph_options(cfg))

    # Match fwph_hub: forward linearize_* so FWPH._options_checks_fw can
    # warn that FWPH cannot honor them. See the comment in fwph_hub.
    options["linearize_proximal_terms"] = cfg.linearize_proximal_terms
    options["linearize_binary_proximal_terms"] = cfg.linearize_binary_proximal_terms

    fw_dict = {
        "spoke_class": FrankWolfeOuterBound,
        "opt_class": FWPH,
        "opt_kwargs": {
            "options": options,  # be sure convthresh is zero for fwph
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "all_nodenames": all_nodenames,
            "rho_setter" : rho_setter,
        },
    }
    return fw_dict


# The next function is to provide some standardization
def _PHBase_spoke_foundation(
        spoke_class,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        rho_setter=None,
        all_nodenames=None,
        ph_extensions=None,
        extension_kwargs=None,
        ):
    from mpisppy.phbase import PHBase
    # only the shared options
    shoptions = shared_options(cfg)
    my_options = copy.deepcopy(shoptions)  # extra safe...    
    spoke_dict = {
        "spoke_class": spoke_class,
        "opt_class": PHBase,
        "opt_kwargs": {
            "options": my_options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            'scenario_denouement': scenario_denouement,
        }
    }
    if all_nodenames is not None:
        spoke_dict["opt_kwargs"]["all_nodenames"] = all_nodenames
    if rho_setter is not None:
        spoke_dict["opt_kwargs"]["rho_setter"] = rho_setter
    if ph_extensions is not None:
        spoke_dict["opt_kwargs"]["extensions"] = ph_extensions
    if extension_kwargs is not None:
        spoke_dict["opt_kwargs"]["extension_kwargs"] = extension_kwargs

    return spoke_dict

def _Xhat_Eval_spoke_foundation(
        spoke_class,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        rho_setter=None,
        all_nodenames=None,
        ph_extensions=None,
        extension_kwargs=None,
        ):
    from mpisppy.utils.xhat_eval import Xhat_Eval
    spoke_dict = _PHBase_spoke_foundation(
        spoke_class,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
        )
    spoke_dict["opt_class"] = Xhat_Eval
    # Every xhat spoke checkpoints its own best solution; the hub's checkpoint
    # does not carry one (design section 5.4).
    add_checkpointing(spoke_dict, cfg)
    return spoke_dict


def lagrangian_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
):
    from mpisppy.cylinders.lagrangian_bounder import LagrangianOuterBound
    lagrangian_spoke = _PHBase_spoke_foundation(
        LagrangianOuterBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    apply_solver_specs("lagrangian", lagrangian_spoke, cfg)
    add_ph_tracking(lagrangian_spoke, cfg, spoke=True)
    _maybe_attach_jensens(lagrangian_spoke, cfg, "lagrangian",
                          average_scenario_creator, scenario_creator_kwargs)

    return lagrangian_spoke


def certified_outer_bound_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
):
    from mpisppy.cylinders.certified_outer_bound import CertifiedOuterBound
    certified_ob_spoke = _PHBase_spoke_foundation(
        CertifiedOuterBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )

    # This spoke does NOT inherit the global --solver-options layer, unlike
    # every other spoke. The hub and this spoke usually run different solvers,
    # and Ipopt (the default here) hard-fails on an unrecognized keyword rather
    # than ignoring it, so an ordinary run -- a MIP solver and its options for
    # the hub, this spoke attached alongside -- would kill the spoke on its
    # first solve with an error naming Ipopt rather than the option routing.
    # This spoke's solver settings come in through
    # --certified-outer-bound-solver-options. Filtering the global dict against
    # a list of keywords each solver knows was considered and rejected: the
    # lists would have to track solver releases, and silently dropping an
    # option the user set is worse than never applying it.
    options = certified_ob_spoke["opt_kwargs"]["options"]
    options["iter0_solver_options"] = dict()
    options["iterk_solver_options"] = dict()
    options["solver_options_layers"] = []

    # Same reasoning one level up from the option dicts: shared_options copies
    # --warmstart-subproblems in, and solve_one turns it into a `warmstart=`
    # keyword on the solve call, which the shell Ipopt interface rejects
    # outright -- an error naming Ipopt rather than the flag that caused it,
    # from a run that merely asked the HUB's solver to warmstart. Ipopt is an
    # interior-point method and gains little from a warmstart anyway, so the
    # spoke declines it rather than routing it. (user_warmstart is only read
    # inside this branch, so it needs no separate reset.)
    options["warmstart_subproblems"] = False

    # Presolve, for the same reason one level further out. SPOpt.__init__ runs
    # SPPresolve at CONSTRUCTION, before _check_setup_guards can reject
    # anything, and shared_options hands presolve_options an obbt_options whose
    # solver_name is the GLOBAL --solver-name. So a MIP solver would be invoked
    # on this spoke's convex NLPs from inside the constructor, and the pass is
    # in any case redundant here: the setup guard runs fbbt itself, and does it
    # where the certificate can reason about the result.
    options["presolve"] = False
    options.pop("presolve_options", None)

    # Nor the --max-solver-threads cap, for the same reason: Ipopt has no
    # `threads` option and translate_solver_options has no mapping for it, so
    # it would reach the solver verbatim and hard-fail the spoke's first solve.
    # A spoke solver that does take a thread count gets one through
    # --certified-outer-bound-solver-options.
    apply_solver_specs("certified_outer_bound", certified_ob_spoke, cfg,
                       thread_cap=False)

    # apply_solver_specs only sets solver_name when the per-spoke flag was
    # given; without this the spoke would silently inherit the global solver,
    # which is usually a MIP solver chosen for the hub. Ipopt is the default
    # because a local NLP solver reports no bound of its own, which is the case
    # this spoke was written for; --certified-outer-bound-solver-name names any
    # other.
    if not cfg.get("certified_outer_bound_solver_name"):
        options["solver_name"] = "ipopt"
    options["certified_outer_bound_cushion"] = cfg.certified_outer_bound_cushion
    add_ph_tracking(certified_ob_spoke, cfg, spoke=True)

    return certified_ob_spoke


def reduced_costs_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
):
    from mpisppy.cylinders.reduced_costs_spoke import ReducedCostsSpoke
    rc_spoke = _PHBase_spoke_foundation(
        ReducedCostsSpoke,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )

    apply_solver_specs("reduced_costs", rc_spoke, cfg)
    add_ph_tracking(rc_spoke, cfg, spoke=True)
    _maybe_attach_jensens(rc_spoke, cfg, "reduced_costs",
                          average_scenario_creator, scenario_creator_kwargs)

    return rc_spoke


# special lagrangian: computes its own xhat and W (does not seem to work well)
# ph_dual is probably better
def lagranger_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames = None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
):
    if MPI.COMM_WORLD.Get_rank() == 0:
        # Setup-time function called on every rank; gate so only
        # one rank prints (avoids flooding HPC runs).
        warnings.warn(
            "The lagranger spoke is slated for removal in a future "
            "release: it does not seem to perform as well as the other "
            "outer-bound options (--lagrangian, --ph-dual, --subgradient, "
            "--fwph). No removal timeline is committed yet; this warning "
            "is the heads-up.",
            DeprecationWarning,
            stacklevel=2,
        )
    from mpisppy.cylinders.lagranger_bounder import LagrangerOuterBound
    lagranger_spoke = _PHBase_spoke_foundation(
        LagrangerOuterBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    if cfg.lagranger_iter0_mipgap is not None:
        lagranger_spoke["opt_kwargs"]["options"]["iter0_solver_options"]\
            ["mipgap"] = cfg.lagranger_iter0_mipgap
    if cfg.lagranger_iterk_mipgap is not None:
        lagranger_spoke["opt_kwargs"]["options"]["iterk_solver_options"]\
            ["mipgap"] = cfg.lagranger_iterk_mipgap
    if cfg.lagranger_rho_rescale_factors_json is not None:
        lagranger_spoke["opt_kwargs"]["options"]\
            ["lagranger_rho_rescale_factors_json"]\
            = cfg.lagranger_rho_rescale_factors_json
    add_ph_tracking(lagranger_spoke, cfg, spoke=True)
    _maybe_attach_jensens(lagranger_spoke, cfg, "lagranger",
                          average_scenario_creator, scenario_creator_kwargs)
    return lagranger_spoke


def subgradient_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
):
    from mpisppy.cylinders.subgradient_bounder import SubgradientOuterBound
    from mpisppy.opt.subgradient import Subgradient
    subgradient_spoke = _PHBase_spoke_foundation(
        SubgradientOuterBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    subgradient_spoke["opt_class"] = Subgradient
    apply_solver_specs("subgradient", subgradient_spoke, cfg)
    if cfg.subgradient_rho_multiplier is not None:
        subgradient_spoke["opt_kwargs"]["options"]["subgradient_rho_multiplier"]\
            = cfg.subgradient_rho_multiplier

    options = subgradient_spoke["opt_kwargs"]["options"]
    # make sure this spoke doesn't hit the time or iteration limit
    options["time_limit"] = None
    options["PHIterLimit"] = cfg.max_iterations * 1_000_000
    options["display_progress"] = False
    options["display_convergence_detail"] = False
    options["display_timing"] = False

    add_ph_tracking(subgradient_spoke, cfg, spoke=True)
    _maybe_attach_jensens(subgradient_spoke, cfg, "subgradient",
                          average_scenario_creator, scenario_creator_kwargs)

    return subgradient_spoke


def ph_xfeas_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
):
    from mpisppy.cylinders.ph_xfeas_spoke import PHXFeasSpoke
    ph_xfeas_spoke = _PHBase_spoke_foundation(
        PHXFeasSpoke,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    options = ph_xfeas_spoke["opt_kwargs"]["options"]
    if cfg.ph_xfeas_spoke_rescale_rho_factor is not None:
        options["rho_factor"] = cfg.ph_xfeas_spoke_rescale_rho_factor

    # make sure this spoke doesn't hit the time or iteration limit
    options["time_limit"] = None
    options["PHIterLimit"] = cfg.max_iterations * 1_000_000
    options["display_progress"] = False
    options["display_convergence_detail"] = False

    add_ph_tracking(ph_xfeas_spoke, cfg, spoke=True)

    return ph_xfeas_spoke


def ph_dual_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
):
    from mpisppy.cylinders.ph_dual_spoke import PHDualSpoke
    ph_dual_spoke = _PHBase_spoke_foundation(
        PHDualSpoke,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    options = ph_dual_spoke["opt_kwargs"]["options"]
    if cfg.ph_dual_rescale_rho_factor is not None:
        options["rho_factor"] = cfg.ph_dual_rescale_rho_factor
    apply_solver_specs("ph_dual", ph_dual_spoke, cfg)

    # make sure this spoke doesn't hit the time or iteration limit
    options["time_limit"] = None
    options["PHIterLimit"] = cfg.max_iterations * 1_000_000
    options["display_progress"] = False
    options["display_convergence_detail"] = False
    options["display_timing"] = False

    add_ph_tracking(ph_dual_spoke, cfg, spoke=True)
    # Same reason as relaxed_ph below: the W this cylinder produces is state
    # no other cylinder's checkpoint holds.
    add_checkpointing(ph_dual_spoke, cfg, role="dual_spoke")

    return ph_dual_spoke


def relaxed_ph_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    rho_setter=None,
    all_nodenames=None,
    ph_extensions=None,
    extension_kwargs=None,
):
    from mpisppy.cylinders.relaxed_ph_spoke import RelaxedPHSpoke
    relaxed_ph_spoke = _PHBase_spoke_foundation(
        RelaxedPHSpoke,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        rho_setter=rho_setter,
        all_nodenames=all_nodenames,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    options = relaxed_ph_spoke["opt_kwargs"]["options"]
    if cfg.relaxed_ph_rescale_rho_factor is not None:
        options["rho_factor"] = cfg.relaxed_ph_rescale_rho_factor
    apply_solver_specs("relaxed_ph", relaxed_ph_spoke, cfg)

    # make sure this spoke doesn't hit the time or iteration limit
    options["time_limit"] = None
    options["PHIterLimit"] = cfg.max_iterations * 1_000_000
    options["display_progress"] = False
    options["display_convergence_detail"] = False
    options["display_timing"] = False

    add_ph_tracking(relaxed_ph_spoke, cfg, spoke=True)
    # This cylinder produces the W the primal hub iterates on, so a resumed
    # wheel that let it start from zero would hand the hub a different dual
    # than the study had reached.
    add_checkpointing(relaxed_ph_spoke, cfg, role="dual_spoke")

    return relaxed_ph_spoke


def xhatlooper_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
    feasible_xhat_creator=None,
):

    from mpisppy.cylinders.xhatlooper_bounder import XhatLooperInnerBound
    xhatlooper_dict = _Xhat_Eval_spoke_foundation(
        XhatLooperInnerBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )

    apply_solver_specs("xhatlooper", xhatlooper_dict, cfg)

    xhatlooper_dict["opt_kwargs"]["options"]["xhat_looper_options"] = {
        "xhat_solver_options": xhatlooper_dict["opt_kwargs"]["options"]["iterk_solver_options"],
        "scen_limit": cfg.xhat_scen_limit,
        "dump_prefix": "delme",
        "csvname": "looper.csv",
    }
    _maybe_attach_jensens(xhatlooper_dict, cfg, "xhatlooper",
                          average_scenario_creator, scenario_creator_kwargs)
    _maybe_attach_feasible_xhat(xhatlooper_dict, cfg, "xhatlooper",
                                feasible_xhat_creator, scenario_creator_kwargs)

    return xhatlooper_dict


def xhatxbar_spoke(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        variable_probability=None,
        ph_extensions=None,
        extension_kwargs=None,
        all_nodenames=None,
        average_scenario_creator=None,
        feasible_xhat_creator=None,
):
    from mpisppy.cylinders.xhatxbar_bounder import XhatXbarInnerBound
    xhatxbar_dict = _Xhat_Eval_spoke_foundation(
        XhatXbarInnerBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
        all_nodenames=all_nodenames,
    )

    apply_solver_specs("xhatxbar", xhatxbar_dict, cfg)

    xhatxbar_dict["opt_kwargs"]["options"]["xhat_xbar_options"] = {
        "xhat_solver_options": xhatxbar_dict["opt_kwargs"]["options"]["iterk_solver_options"],
        "dump_prefix": "delme",
        "csvname": "looper.csv",
    }

    xhatxbar_dict["opt_kwargs"]["variable_probability"] = variable_probability
    _maybe_attach_jensens(xhatxbar_dict, cfg, "xhatxbar",
                          average_scenario_creator, scenario_creator_kwargs)
    _maybe_attach_feasible_xhat(xhatxbar_dict, cfg, "xhatxbar",
                                feasible_xhat_creator, scenario_creator_kwargs)

    return xhatxbar_dict


def xhatshuffle_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    all_nodenames=None,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
    feasible_xhat_creator=None,
):

    from mpisppy.cylinders.xhatshufflelooper_bounder import XhatShuffleInnerBound
    xhatshuffle_dict = _Xhat_Eval_spoke_foundation(
        XhatShuffleInnerBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        all_nodenames=all_nodenames,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    apply_solver_specs("xhatshuffle", xhatshuffle_dict, cfg)

    xhatshuffle_dict["opt_kwargs"]["options"]["xhat_looper_options"] = {
        "xhat_solver_options": xhatshuffle_dict["opt_kwargs"]["options"]["iterk_solver_options"],
        "dump_prefix": "delme",
        "csvname": "looper.csv",
    }
    if _hasit(cfg, "add_reversed_shuffle"):
        xhatshuffle_dict["opt_kwargs"]["options"]["xhat_looper_options"]["reverse"] = cfg.add_reversed_shuffle
    if _hasit(cfg, "add_reversed_shuffle"):
        xhatshuffle_dict["opt_kwargs"]["options"]["xhatshuffle_iter_step"] = cfg.xhatshuffle_iter_step
    _maybe_attach_jensens(xhatshuffle_dict, cfg, "xhatshuffle",
                          average_scenario_creator, scenario_creator_kwargs)
    _maybe_attach_feasible_xhat(xhatshuffle_dict, cfg, "xhatshuffle",
                                feasible_xhat_creator, scenario_creator_kwargs)

    return xhatshuffle_dict


def xhatspecific_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_dict,
    all_nodenames=None,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
    average_scenario_creator=None,
    feasible_xhat_creator=None,
):

    from mpisppy.cylinders.xhatspecific_bounder import XhatSpecificInnerBound
    xhatspecific_dict = _Xhat_Eval_spoke_foundation(
        XhatSpecificInnerBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        all_nodenames=all_nodenames,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    apply_solver_specs("xhatspecific", xhatspecific_dict, cfg)

    xhatspecific_dict["opt_kwargs"]["options"]["xhat_specific_options"] = {
        "xhat_solver_options": xhatspecific_dict["opt_kwargs"]["options"]["iterk_solver_options"],
        "xhat_scenario_dict": scenario_dict,
        "csvname": "specific.csv",
    }
    _maybe_attach_jensens(xhatspecific_dict, cfg, "xhatspecific",
                          average_scenario_creator, scenario_creator_kwargs)
    _maybe_attach_feasible_xhat(xhatspecific_dict, cfg, "xhatspecific",
                                feasible_xhat_creator, scenario_creator_kwargs)
    return xhatspecific_dict

def xhatlshaped_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
    extension_kwargs=None,
):

    from mpisppy.cylinders.lshaped_bounder import XhatLShapedInnerBound
    xhatlshaped_dict = _Xhat_Eval_spoke_foundation(
        XhatLShapedInnerBound,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
        extension_kwargs=extension_kwargs,
    )
    apply_solver_specs("xhatlshaped", xhatlshaped_dict, cfg)
    return xhatlshaped_dict

def slammax_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
):

    from mpisppy.cylinders.slam_heuristic import SlamMaxHeuristic
    slammax_dict = _Xhat_Eval_spoke_foundation(
        SlamMaxHeuristic,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
    )
    return slammax_dict

def slammin_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    ph_extensions=None,
):
    from mpisppy.cylinders.slam_heuristic import SlamMinHeuristic
    slammin_dict = _Xhat_Eval_spoke_foundation(
        SlamMinHeuristic,
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=scenario_creator_kwargs,
        ph_extensions=ph_extensions,
    )
    return slammin_dict


def lshaped_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
        extensions=None,
        extension_kwargs=None,
        root_scenarios=(),
        master_creator=None,
        master_creator_kwargs=None,
        incumbent_source=None,
):
    """Declare L-shaped cylinders without constructing or solving scenarios.

    WheelSpinner includes the required single-rank master and prepares the
    final configuration after application callbacks have run. Set
    ``cfg.lshaped_legacy`` or call ``legacy_lshaped_hub`` for the old path.
    """
    if cfg.get("lshaped_legacy", False):
        if (extensions is not None or extension_kwargs is not None or root_scenarios
                or master_creator is not None or master_creator_kwargs is not None
                or incumbent_source is not None):
            raise ValueError("New L-shaped factory arguments are not supported by legacy_lshaped_hub")
        return legacy_lshaped_hub(cfg, scenario_creator, scenario_denouement,
                                 all_scenario_names, scenario_creator_kwargs)
    from mpisppy.utils.lshaped.prepare import lshaped_cylinders
    hub, _ = lshaped_cylinders(
        all_scenario_names, scenario_creator, lshaped_runtime_options(cfg),
        scenario_creator_kwargs=scenario_creator_kwargs,
        root_scenarios=root_scenarios, master_creator=master_creator,
        master_creator_kwargs=master_creator_kwargs, incumbent_source=incumbent_source,
        extensions=extensions, extension_kwargs=extension_kwargs,
        scenario_denouement=scenario_denouement)
    return hub


def legacy_lshaped_hub(
        cfg,
        scenario_creator,
        scenario_denouement,
        all_scenario_names,
        scenario_creator_kwargs=None,
):
    from mpisppy.cylinders.hub import LShapedHub
    from mpisppy.opt.lshaped_legacy import LShapedMethod
    hub_dict = {
        "hub_class": LShapedHub,
        "hub_kwargs": {
            "options": {
                "initial_outer_bound": cfg.initial_outer_bound,
                "rel_gap": cfg.rel_gap,
                "abs_gap": cfg.abs_gap,
            },
        },
        "opt_class": LShapedMethod,
        "opt_kwargs": { # Args passed to LShapedMethod __init__
            "options": lshaped_options(cfg),
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_denouement": scenario_denouement,
            "scenario_creator_kwargs": scenario_creator_kwargs,        
        }
        }
    return hub_dict

def cross_scenario_cuts_spoke(
    cfg,
    scenario_creator,
    scenario_denouement,
    all_scenario_names,
    scenario_creator_kwargs=None,
    all_nodenames=None,
):

    from mpisppy.cylinders.cross_scen_spoke import CrossScenarioCutSpoke
    from mpisppy.opt.lshaped_legacy import LShapedMethod
    if _hasit(cfg, "max_solver_threads"):
        sp_solver_options = {"threads":cfg.max_solver_threads}
    else:
        sp_solver_options = dict()

    if _hasit(cfg, "eta_bounds_mipgap"):
        sp_solver_options["mipgap"] = cfg.eta_bounds_mipgap

    ls_options = { "root_solver" : cfg.solver_name,
                   "sp_solver": cfg.solver_name,
                   "sp_solver_options" : sp_solver_options,
                    "verbose": cfg.verbose,
                 }
    cut_spoke = {
        "spoke_class": CrossScenarioCutSpoke,
        "opt_class": LShapedMethod,
        "opt_kwargs": {
            "options": ls_options,
            "all_scenario_names": all_scenario_names,
            "scenario_creator": scenario_creator,
            "scenario_creator_kwargs": scenario_creator_kwargs,
            "scenario_denouement": scenario_denouement,
            "all_nodenames": all_nodenames
            },
        }

    return cut_spoke

# run PH with smaller rho to compute LB
##def ph_ob_spoke( deprecated and replaced with ph_dual


def ef_options(cfg,
               scenario_creator,
               scenario_denouement,
               all_scenario_names,
               scenario_creator_kwargs=None,
               extensions=None,
               extension_kwargs=None,
               all_nodenames=None):
    '''
    vanilla options for an EF object with generic_cylinders
    '''
    import mpisppy.utils.solver_spec as solver_spec

    sroot, solver_name, solver_options = solver_spec.solver_specification(cfg, "EF")

    ef_dict = {
        "scenario_creator": scenario_creator,
        "scenario_creator_kwargs": scenario_creator_kwargs,
        "scenario_denouement": scenario_denouement,
        "all_scenario_names": all_scenario_names,
        "all_nodenames": all_nodenames,
        "options": {
            "solver": solver_name,
            "turn_off_names_check": cfg.get("turn_off_names_check", ifmissing=False)
                or cfg.get("scenarios_per_bundle", ifmissing=None) is not None,
        },
        "solver_options": solver_options,
        "extensions": extensions,
        "extension_kwargs": extension_kwargs,
        }

    if _hasit(cfg, "solver_log_dir"):
        ef_dict["options"]["solver_log_dir"] = cfg.solver_log_dir

    return ef_dict
