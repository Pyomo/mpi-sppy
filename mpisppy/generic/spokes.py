###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Spoke dict construction for generic_cylinders."""

import copy

import mpisppy.utils.cfg_vanilla as vanilla
from mpisppy.generic import out_of_the_box as ootb


def validate_lshaped_spokes(cfg):
    """Reject incompatible CLI spokes before building models or extensions."""
    if not cfg.get('lshaped_hub', False) or cfg.get('lshaped_legacy', False):
        return
    selected = sorted(flag for flag in ootb.SPOKE_FLAGS
                      if cfg.get(flag[2:].replace('-', '_'), False))
    if selected:
        raise ValueError(
            "The distributed --lshaped-hub cannot attach these spokes: "
            + ', '.join(selected) + ". Remove those flags; its main-master spoke "
            "is automatic. Use --lshaped-neighborhood-master for an optional "
            "single-rank RENS/RINS incumbent search. To run the old L-shaped "
            "wheel with its existing spokes, explicitly add --lshaped-legacy.")


def build_spoke_list(cfg, beans, scenario_creator_kwargs,
                     rho_setter, all_nodenames,
                     variable_probability=None,
                     average_scenario_creator=None,
                     feasible_xhat_creator=None):
    """Build and return the list of spoke dicts for WheelSpinner.

    Args:
        cfg: Config object
        beans: tuple of (cfg, scenario_creator, scenario_denouement, all_scenario_names)
        scenario_creator_kwargs: dict for scenario creator
        rho_setter: rho setter function or None
        all_nodenames: list of node names or None
        variable_probability: variable probability list or None (used by ADMM)
        average_scenario_creator: module's average_scenario_creator (or None),
            needed by any spoke whose --*-try-jensens-first flag is set.
        feasible_xhat_creator: module's feasible_xhat_creator (or None),
            needed by any xhat spoke whose --*-try-feasible-xhat-first
            flag is set.

    Returns:
        list: list of spoke dicts
    """
    validate_lshaped_spokes(cfg)
    # FWPH spoke
    if cfg.fwph:
        fw_spoke = vanilla.fwph_spoke(*beans,
                                      scenario_creator_kwargs=scenario_creator_kwargs,
                                      all_nodenames=all_nodenames,
                                      rho_setter=rho_setter,
                                      )
        fw_spoke["rank_ratio"] = cfg.fwph_rank_ratio

    # Standard Lagrangian bound spoke
    if cfg.lagrangian:
        lagrangian_spoke = vanilla.lagrangian_spoke(*beans,
                                              scenario_creator_kwargs=scenario_creator_kwargs,
                                                rho_setter=rho_setter,
                                                all_nodenames=all_nodenames,
                                                average_scenario_creator=average_scenario_creator,
                                                )
        if (cfg.lagrangian_starting_mipgap is not None
                or cfg.lagrangian_mipgaps_json is not None):
            vanilla.add_gapper(lagrangian_spoke, cfg, "lagrangian")
        lagrangian_spoke["rank_ratio"] = cfg.lagrangian_rank_ratio

    # Certified outer bound for convex continuous subproblems
    if cfg.certified_outer_bound:
        certified_outer_bound_spoke = vanilla.certified_outer_bound_spoke(*beans,
                                                scenario_creator_kwargs=scenario_creator_kwargs,
                                                rho_setter=rho_setter,
                                                all_nodenames=all_nodenames,
                                                )
        certified_outer_bound_spoke["rank_ratio"] = cfg.certified_outer_bound_rank_ratio

    # dual ph spoke
    if cfg.ph_dual:
        ph_dual_spoke = vanilla.ph_dual_spoke(*beans,
                                          scenario_creator_kwargs=scenario_creator_kwargs,
                                          rho_setter=rho_setter,
                                          all_nodenames=all_nodenames,
                                          )
        if cfg.sep_rho or cfg.coeff_rho or cfg.sensi_rho or cfg.grad_rho:
            # Note that this deepcopy might be expensive if certain wrappers were used.
            # (Could we do the modification to cfg in ph_dual to obviate the need?)
            modified_cfg = copy.deepcopy(cfg)
            modified_cfg["grad_rho_multiplier"] = cfg.ph_dual_rho_multiplier
        if cfg.sep_rho:
            vanilla.add_sep_rho(ph_dual_spoke, modified_cfg)
        if cfg.coeff_rho:
            vanilla.add_coeff_rho(ph_dual_spoke, modified_cfg)
        if cfg.sensi_rho:
            vanilla.add_sensi_rho(ph_dual_spoke, modified_cfg)
        if cfg.grad_rho:
            modified_cfg["grad_order_stat"] = cfg.ph_dual_grad_order_stat
            vanilla.add_grad_rho(ph_dual_spoke, modified_cfg)
        ph_dual_spoke["rank_ratio"] = cfg.ph_dual_rank_ratio

    # PH xhat-feasible spoke
    if cfg.ph_xfeas_spoke:
        ph_xfeas_spoke = vanilla.ph_xfeas_spoke(*beans,
                                          scenario_creator_kwargs=scenario_creator_kwargs,
                                          rho_setter = rho_setter,
                                          all_nodenames = all_nodenames,
                                          )
        if cfg.sep_rho or cfg.coeff_rho or cfg.sensi_rho or cfg.grad_rho:
            # Note that this deepcopy might be expensive if certain wrappers were used.
            # (Could we do the modification to cfg in ph_dual to obviate the need?)
            modified_cfg = copy.deepcopy(cfg)
            modified_cfg["grad_rho_multiplier"] = cfg.ph_xfeas_spoke_rho_multiplier
        if cfg.sep_rho:
            vanilla.add_sep_rho(ph_xfeas_spoke, modified_cfg)
        if cfg.coeff_rho:
            vanilla.add_coeff_rho(ph_xfeas_spoke, modified_cfg)
        if cfg.sensi_rho:
            vanilla.add_sensi_rho(ph_xfeas_spoke, modified_cfg)
        if cfg.grad_rho:
            modified_cfg["grad_order_stat"] = cfg.ph_xfeas_spoke_grad_order_stat
            vanilla.add_grad_rho(ph_xfeas_spoke, modified_cfg)
        ph_xfeas_spoke["rank_ratio"] = cfg.ph_xfeas_spoke_rank_ratio

    # relaxed ph spoke
    if cfg.relaxed_ph:
        relaxed_ph_spoke = vanilla.relaxed_ph_spoke(*beans,
                                          scenario_creator_kwargs=scenario_creator_kwargs,
                                          rho_setter=rho_setter,
                                          all_nodenames=all_nodenames,
                                          )
        if cfg.sep_rho:
            vanilla.add_sep_rho(relaxed_ph_spoke, cfg)
        if cfg.coeff_rho:
            vanilla.add_coeff_rho(relaxed_ph_spoke, cfg)
        if cfg.sensi_rho:
            vanilla.add_sensi_rho(relaxed_ph_spoke, cfg)
        relaxed_ph_spoke["rank_ratio"] = cfg.relaxed_ph_rank_ratio

    # subgradient outer bound spoke
    if cfg.subgradient:
        subgradient_spoke = vanilla.subgradient_spoke(*beans,
                                          scenario_creator_kwargs=scenario_creator_kwargs,
                                          rho_setter=rho_setter,
                                          all_nodenames=all_nodenames,
                                          average_scenario_creator=average_scenario_creator,
                                          )
        if cfg.sep_rho:
            vanilla.add_sep_rho(subgradient_spoke, cfg)
        if cfg.coeff_rho:
            vanilla.add_coeff_rho(subgradient_spoke, cfg)
        if cfg.sensi_rho:
            vanilla.add_sensi_rho(subgradient_spoke, cfg)
        subgradient_spoke["rank_ratio"] = cfg.subgradient_rank_ratio

    # xhat shuffle bound spoke
    if cfg.xhatshuffle:
        xhatshuffle_spoke = vanilla.xhatshuffle_spoke(*beans,
                                                      scenario_creator_kwargs=scenario_creator_kwargs,
                                                      all_nodenames=all_nodenames,
                                                      average_scenario_creator=average_scenario_creator,
                                                      feasible_xhat_creator=feasible_xhat_creator)
        # special code for multi-stage (e.g., hydro)
        if cfg.get("stage2_ef_solver_name") is not None:
            xhatshuffle_spoke["opt_kwargs"]["options"]["stage2_ef_solver_name"] = cfg["stage2_ef_solver_name"]
            xhatshuffle_spoke["opt_kwargs"]["options"]["branching_factors"] = cfg["branching_factors"]
        xhatshuffle_spoke["rank_ratio"] = cfg.xhatshuffle_rank_ratio

    if cfg.xhatlshaped:
        xhatlshaped_spoke = vanilla.xhatlshaped_spoke(*beans, scenario_creator_kwargs=scenario_creator_kwargs)

    if cfg.xhatxbar:
        xhatxbar_spoke = vanilla.xhatxbar_spoke(*beans,
                                                   scenario_creator_kwargs=scenario_creator_kwargs,
                                                   variable_probability=variable_probability,
                                                   all_nodenames=all_nodenames,
                                                   average_scenario_creator=average_scenario_creator,
                                                   feasible_xhat_creator=feasible_xhat_creator)
        xhatxbar_spoke["rank_ratio"] = cfg.xhatxbar_rank_ratio

    # reduced cost fixer options setup
    if cfg.reduced_costs:
        reduced_costs_spoke = vanilla.reduced_costs_spoke(*beans,
                                              scenario_creator_kwargs=scenario_creator_kwargs,
                                              all_nodenames=all_nodenames,
                                              rho_setter=None,
                                              average_scenario_creator=average_scenario_creator)

    made = {}
    if cfg.fwph:
        made["--fwph"] = fw_spoke
    if cfg.lagrangian:
        made["--lagrangian"] = lagrangian_spoke
    if cfg.certified_outer_bound:
        made["--certified-outer-bound"] = certified_outer_bound_spoke
    if cfg.ph_dual:
        made["--ph-dual"] = ph_dual_spoke
    if cfg.relaxed_ph:
        made["--relaxed-ph"] = relaxed_ph_spoke
    if cfg.subgradient:
        made["--subgradient"] = subgradient_spoke
    if cfg.xhatshuffle:
        made["--xhatshuffle"] = xhatshuffle_spoke
    if cfg.xhatxbar:
        made["--xhatxbar"] = xhatxbar_spoke
    if cfg.reduced_costs:
        made["--reduced-costs"] = reduced_costs_spoke
    if cfg.xhatlshaped:
        made["--xhatlshaped"] = xhatlshaped_spoke
    if cfg.ph_xfeas_spoke:
        made["--ph-xfeas-spoke"] = ph_xfeas_spoke

    # Assembled from the shared tuple rather than a second hand-written
    # sequence: WheelSpinner sees the spokes in this order, apportion_ranks
    # breaks rank ties by position, and out_of_the_box models the split in the
    # same order so its "rank split" note names the right cylinders.
    missing = [f for f in made if f not in ootb.SPOKE_BUILD_ORDER]
    if missing:
        raise RuntimeError(
            f"spoke(s) {missing} are built here but absent from "
            "out_of_the_box.SPOKE_BUILD_ORDER; add them there so the launch "
            "order stays declared in one place")
    return [made[f] for f in ootb.SPOKE_BUILD_ORDER if f in made]
