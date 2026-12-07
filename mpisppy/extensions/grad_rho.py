###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.calculus.derivatives import Modes, differentiate

import mpisppy.extensions.dyn_rho_base
import mpisppy.MPI as MPI
import mpisppy.utils.sputils as sputils
from mpisppy import global_toc
from mpisppy.cylinders.spwindow import Field
from mpisppy.utils.nonant_sensitivities import _bundle_consensus_groups
from mpisppy.utils.rho_utils import assign_rho_with_fallback


class GradRho(mpisppy.extensions.dyn_rho_base.Dyn_Rho_extension_base):
    """
    Gradient-based rho from
    Gradient-based rho Parameter for Progressive Hedging
    U. Naepels, David L. Woodruff, 2023

    Includes modifications to extend scenario-based denominators
    to multi-stage problems and calculation of gradients from objective
    expressions on the fly. 
    A. Asger, B. Knueven, 2025
    """

    def __init__(self, opt):
        cfg = opt.options["grad_rho_options"]["cfg"]
        super().__init__(opt, cfg)
        self.opt = opt
        self.alpha = cfg.grad_order_stat
        assert (self.alpha >= 0 and self.alpha <= 1), f"For grad_order_stat 0 is the min, 0.5 the average, 1 the max; {self.alpha=} is invalid."
        self.multiplier = cfg.grad_rho_multiplier
        self.denom_bound = 1/cfg.grad_rho_relative_bound

        self.eval_at_xhat = cfg.eval_at_xhat
        self.indep_denom = cfg.indep_denom
        # The BEST_XHAT receive buffer; register_receive_fields sets it, and
        # only when eval_at_xhat asks for the gradient at the incumbent.
        self.best_xhat_buf = None
        # remembers the last reported zero-rho count to avoid log spam
        self._rho_report_state = {}

    def _scen_dep_denom(self, s):
        """ Computes scenario dependent denominator for grad rho calculation.

        Args:
           s (Pyomo Concrete Model): scenario

        Returns:
           scen_dep_denom (numpy array): denominator

        """

        scen_dep_denom = {}

        xbars = s._mpisppy_model.xbars

        for ndn_i, v in s._mpisppy_data.nonant_indices.items():
            scen_dep_denom[ndn_i] = abs(v._value - xbars[ndn_i]._value)

        denom_max = max(scen_dep_denom.values())

        for ndn_i, v in s._mpisppy_data.nonant_indices.items():
            if (scen_dep_denom[ndn_i]) <= self.denom_bound * v._value:
                # denom_max is over all nonants, so if not >0 we will stop
                scen_dep_denom[ndn_i] = max(denom_max, self.denom_bound * v._value)

        return scen_dep_denom

    def _scen_indep_denom(self):
        """ Computes scenario independent denominator for grad rho calculation.

        Returns:
           scen_indep_denom (numpy array): denominator

        """
        opt = self.opt
        local_nodenames = []
        local_denoms = {}
        global_denoms = {}

        for k, s in opt.local_scenarios.items():
            nlens = s._mpisppy_data.nlens
            for node in s._mpisppy_node_list:
                if node.name not in local_nodenames:
                    ndn = node.name
                    local_nodenames.append(ndn)
                    nlen = nlens[ndn]

                    local_denoms[ndn] = np.zeros(nlen, dtype="d")
                    global_denoms[ndn] = np.zeros(nlen, dtype="d")

        for k, s in opt.local_scenarios.items():
            nlens = s._mpisppy_data.nlens
            xbars = s._mpisppy_model.xbars
            for node in s._mpisppy_node_list:
                ndn = node.name
                denoms = local_denoms[ndn]

                unweighted_denoms = np.fromiter(
                    (
                        abs(v._value - xbars[ndn, i]._value)
                        for i, v in enumerate(node.nonant_vardata_list)
                    ),
                    dtype="d",
                    count=nlens[ndn],
                )
                denoms += s._mpisppy_data.prob_coeff[ndn] * unweighted_denoms

        for nodename in local_nodenames:
            opt.comms[nodename].Allreduce(
                [local_denoms[nodename], MPI.DOUBLE],
                [global_denoms[nodename], MPI.DOUBLE],
                op=MPI.SUM,
            )

        # max over *all* nodes
        denom_max = max(max(denom) for denom in global_denoms.values())
        scen_indep_denom = {}
        for ndn, global_denom in global_denoms.items():
            for i, denom in enumerate(global_denom):
                # xbar is for rescaling, e.g., if the variable value is "naturally" small
                if denom <= self.denom_bound * xbars[ndn, i]._value:
                    scen_indep_denom[ndn, i] = max(denom_max, self.denom_bound * xbars[ndn, i]._value)
                else:
                    scen_indep_denom[ndn, i] = denom

        return scen_indep_denom

    def _get_grad_exprs(self):
        """ Grabs and caches the gradient expressions for each scenario's objective (without proximal term).

        Proper bundles need special handling: ``s._mpisppy_data.nonant_indices``
        holds the bundle's ref Vars, but those ref Vars *are* one specific
        sub-scenario's nonant Vars (sputils.create_EF picks the first scenario's
        Var as the ref); other sub-scenarios' nonants are tied to the ref by
        equality constraints. Differentiating the bundle objective w.r.t. the
        ref Vars therefore captures only that "representative" sub-scenario's
        contribution. Instead, differentiate w.r.t. every per-sub-scenario
        nonant Var and sum the resulting partials per bundle position
        ``(ndn, k)``. For unbundled scenarios the consensus group at each
        position is a singleton, so the same loop produces one partial per
        position — the previous unbundled behavior — without an extra branch.
        """

        self.grad_exprs = dict()
        self._per_scen_vars = dict()

        for s in self.opt.local_scenarios.values():
            active_obj = sputils.find_active_objective(s)

            # Uniform across bundled and unbundled: real consensus groups for
            # bundles, singleton groups for the unbundled case. create_EF
            # stashes the bundle mapping at construction time, so this is an
            # O(1) attribute read for bundles.
            per_scen_vars = _bundle_consensus_groups(s)

            wrt_vars = []
            wrt_keys = []
            for bundle_key, vars_at_pos in per_scen_vars.items():
                for v in vars_at_pos:
                    wrt_vars.append(v)
                    wrt_keys.append(bundle_key)

            partials = differentiate(active_obj,
                                     wrt_list=wrt_vars,
                                     mode=Modes.reverse_symbolic,
                                     )

            grad_dict = dict.fromkeys(s._mpisppy_data.nonant_indices, 0)
            for bundle_key, partial in zip(wrt_keys, partials):
                grad_dict[bundle_key] = grad_dict[bundle_key] + partial
            self.grad_exprs[s] = grad_dict
            self._per_scen_vars[s] = per_scen_vars

        return

    def _xhat_by_scenario(self):
        """ Each local scenario's nonant values from the BEST_XHAT buffer.

        The sending spoke lays the buffer out scenario by scenario, each
        scenario's nonants followed by its objective value (see
        InnerBoundSpoke.send_best_xhat), over the same local scenarios
        this rank holds. Returns None for every scenario when there is no
        buffer or no incumbent has arrived yet (the buffer is still NaN).
        """
        scens = list(self.opt.local_scenarios.values())
        xhats = dict.fromkeys(scens)
        if not self.eval_at_xhat or self.best_xhat_buf is None:
            return xhats
        values = self.best_xhat_buf.value_array()
        if np.isnan(values).any():
            return xhats
        ci = 0
        for s in scens:
            n = len(s._mpisppy_data.nonant_indices)
            xhats[s] = values[ci:ci + n]
            ci += n + 1  # skip the scenario's objective value
        return xhats

    def _eval_grad_exprs(self, s, xhat):
        """ Evaluates the gradient expressions of the objectives for scenario s
        at xhat, this scenario's nonant values from _xhat_by_scenario, or at
        the current values when xhat is None. The Var values are restored
        before returning. """

        grads = {}

        # The cached gradient expressions reference per-sub-scenario nonant
        # Vars (singletons for unbundled scenarios). All Vars in a consensus
        # group are equal at an NA-feasible xhat, so set every one of them
        # to the bundle's xhat value at that position. Unbundled is the
        # singleton case of the same loop.
        saved_values = []
        if self.eval_at_xhat and xhat is not None:
            per_scen_vars = self._per_scen_vars[s]
            for ci, ndn_i in enumerate(s._mpisppy_data.nonant_indices):
                for v in per_scen_vars.get(ndn_i, ()):
                    saved_values.append((v, v.value))
                    v.value = xhat[ci]

        # Current-values branch (the default path: cfg.eval_at_xhat is False,
        # or eval_at_xhat is True but no best xhat has been received yet).
        # Pyomo evaluates the cached gradient expressions against whatever
        # values are currently on the Vars — the most recent post-solve
        # state. For a bundle this is correct ONLY because the NA equality
        # constraints leave every per-sub-scenario nonant at bundle
        # position k equal to the bundle's consensus value at that
        # position; the cached expression is a sum of partials over those
        # Vars and therefore evaluates the consensus-direction gradient.
        # If a future caller invokes _eval_grad_exprs while the bundle is
        # in a non-NA-feasible intermediate state, this branch would
        # silently return a non-consensus gradient.
        #
        # The cached partials are of whatever objective the model carried
        # when _get_grad_exprs ran. On a fresh run that is the user's
        # objective, because post_iter0 runs before PH attaches its W and
        # prox terms. On a resume the reloaded model already carries them,
        # so each partial also holds W_on*W[ndn_i] and
        # prox_on*rho[ndn_i]*(x - xbar[ndn_i]) -- the gradient of the
        # PH-augmented subproblem, not of the user's cost, and rho would be
        # scaled from it. Zeroing the two flags while evaluating removes
        # those terms exactly: each becomes a product with zero added to
        # the user's partial, so the value is the same on both kinds of run.
        ph_model = s._mpisppy_model
        flags = [getattr(ph_model, name) for name in ("W_on", "prox_on")
                 if hasattr(ph_model, name)]
        saved = [flag.value for flag in flags]
        # The zeroing is inside the try: half-applied flags left behind by a
        # failure part way through would leave PH solving every later
        # subproblem with its dual term switched off, and nothing checks.
        try:
            for flag in flags:
                flag.value = 0
            for ndn_i, var in s._mpisppy_data.nonant_indices.items():
                grads[ndn_i] = pyo.value(self.grad_exprs[s][ndn_i])
        finally:
            for flag, value in zip(flags, saved):
                flag.value = value
            # PH and the extensions after this one read the nonants as the
            # last solve left them, so the xhat values must not stay.
            for v, value in saved_values:
                v.value = value

        return grads

    def _compute_and_update_rho(self):
        """ Computes and sets rhos for each scenario and each variable based on scenario dependence of
        the denominator in rho calculation.
        """

        opt = self.opt
        local_scens = opt.local_scenarios.values()

        if self.indep_denom:
            grad_denom = self._scen_indep_denom()
            loc_denom = dict.fromkeys(local_scens, grad_denom)
        else:
            loc_denom = {s: self._scen_dep_denom(s)
                           for s in opt.local_scenarios.values()}

        if self.eval_at_xhat and self.best_xhat_buf is None:
            # register_receive_fields sets the buffer; it did not run on
            # this cylinder, or this run has no cylinders.
            raise RuntimeError(
                "GradRho with eval_at_xhat never registered a BEST_XHAT buffer; "
                "it has to run in a hub or spoke (WheelSpinner) alongside "
                "exactly one xhat spoke")
        xhats = self._xhat_by_scenario()
        costs = {s: self._eval_grad_exprs(s, xhats[s])
                     for s in opt.local_scenarios.values()}

        local_nodenames = []
        local_rhos = {}
        local_rho_mins = {}
        local_rho_maxes = {}
        local_rho_means = {}
        global_rho_mins = {}
        global_rho_maxes = {}
        global_rho_means = {}

        for k, s in opt.local_scenarios.items():
            nlens = s._mpisppy_data.nlens
            for node in s._mpisppy_node_list:
                if node.name not in local_nodenames:
                    ndn = node.name
                    local_nodenames.append(ndn)
                    nlen = nlens[ndn]

                    local_rhos[ndn] = np.zeros(nlen, dtype="d")
                    local_rho_mins[ndn] = np.zeros(nlen, dtype="d")
                    local_rho_maxes[ndn] = np.zeros(nlen, dtype="d")
                    local_rho_means[ndn] = np.zeros(nlen, dtype="d")
                    global_rho_mins[ndn] = np.zeros(nlen, dtype="d")
                    global_rho_maxes[ndn] = np.zeros(nlen, dtype="d")
                    global_rho_means[ndn] = np.zeros(nlen, dtype="d")

        for k, s in opt.local_scenarios.items():
            nlens = s._mpisppy_data.nlens
            for node in s._mpisppy_node_list:
                ndn = node.name
                rhos = local_rhos[ndn]
                rho_mins = local_rho_mins[ndn]
                rho_maxes = local_rho_maxes[ndn]
                rho_means = local_rho_means[ndn]

                rhos = np.fromiter(
                    (
                        abs(costs[s][ndn, i]/loc_denom[s][ndn, i])
                        for i, v in enumerate(node.nonant_vardata_list)
                    ),
                    dtype="d",
                    count=nlens[ndn],
                )

                np.minimum(rho_mins, rhos, out=rho_mins, where=(s._mpisppy_data.prob_coeff[ndn] > 0))
                np.maximum(rho_maxes, rhos, out=rho_maxes, where=(s._mpisppy_data.prob_coeff[ndn] > 0))
                rho_means += s._mpisppy_data.prob_coeff[ndn] * rhos

        for nodename in local_nodenames:
            opt.comms[nodename].Allreduce(
                [local_rho_mins[nodename], MPI.DOUBLE],
                [global_rho_mins[nodename], MPI.DOUBLE],
                op=MPI.MIN,
            )

            opt.comms[nodename].Allreduce(
                [local_rho_maxes[nodename], MPI.DOUBLE],
                [global_rho_maxes[nodename], MPI.DOUBLE],
                op=MPI.MAX,
            )

            opt.comms[nodename].Allreduce(
                [local_rho_means[nodename], MPI.DOUBLE],
                [global_rho_means[nodename], MPI.DOUBLE],
                op=MPI.SUM,
            )

        if self.alpha == 0.5:
            rhos = {(ndn, i): float(v) for ndn, rho_mean in global_rho_means.items() for i, v in enumerate(rho_mean)}
        elif self.alpha == 0.0:
            rhos = {(ndn, i): float(v) for ndn, rho_min in global_rho_mins.items() for i, v in enumerate(rho_min)}
        elif self.alpha == 1.0:
            rhos = {(ndn, i): float(v) for ndn, rho_max in global_rho_maxes.items() for i, v in enumerate(rho_max)}
        elif self.alpha < 0.5:
            rhos = {(ndn, i): float(min_v + self.alpha * 2 * (mean_v - min_v))
                    for ndn in global_rho_mins.keys()
                    for i, (min_v, mean_v) in enumerate(zip(global_rho_mins[ndn], global_rho_means[ndn]))}
        elif self.alpha > 0.5:
            rhos = {(ndn, i): float(2 * mean_v - max_v + self.alpha * 2 * (max_v - mean_v))
                    for ndn in global_rho_maxes.keys()
                    for i, (max_v, mean_v) in enumerate(zip(global_rho_maxes[ndn], global_rho_means[ndn]))}
        else:
            raise RuntimeError("Coding error.")

        # A computed rho that is near-zero or negative (e.g. from a ~zero
        # objective gradient, or sign cancellation when grad_order_stat > 0.5)
        # is not a usable rho, and neither is an infinite one: the denominator
        # is zero whenever every scenario already agrees on a nonant whose
        # consensus value is also zero, which a proper bundle makes likely at
        # iteration 0 because only the root nonants survive bundling (issue
        # #873). Those nonants fall back to the positive default rho. We report
        # the fallback rather than substituting silently; see issue #560.
        default_rho = opt.options.get("defaultPHrho")
        assign_rho_with_fallback(opt, default_rho, "GradRho",
                                 self._rho_report_state,
                                 lambda s, ndn_i: self.multiplier * rhos[ndn_i],
                                 reason="a computed rho that was near-zero, "
                                        "negative, or undefined for want of a "
                                        "nonzero denominator")

    def compute_and_update_rho(self):
        self._compute_and_update_rho()
        sum_rho = 0.0
        num_rhos = 0   # could be computed...
        for sname, s in self.opt.local_scenarios.items():
            derived_targets = getattr(
                s._mpisppy_data, "linear_surrogate_target_indices", ()
            )
            for ndn_i, nonant in s._mpisppy_data.nonant_indices.items():
                if ndn_i in derived_targets:
                    continue
                sum_rho += s._mpisppy_model.rho[ndn_i]._value
                num_rhos += 1
        rho_avg = sum_rho / num_rhos
        global_toc(f"Rho values recomputed - average rank 0 rho={rho_avg}")

    def pre_iter0(self):
        pass

    def iter0_post_solver_creation(self):
        pass

    def post_iter0(self):
        if getattr(self.opt, "_resumed_from_checkpoint", False):
            # rho rides in the reloaded models -- including whatever
            # adaptation had happened by the checkpoint -- so recomputing it
            # from scratch here would clobber it (the same reason Iter0 skips
            # the rho_setter on a resume). There is also no iteration-0 solve
            # behind this hook on a resume for the gradients to describe.
            global_toc("GradRho: resuming from a checkpoint; keeping the "
                       "checkpointed rho", self.opt.cylinder_rank == 0)
            # The caches still have to be seeded. update_caches is what puts
            # the first entry in primal_conv_cache and the first W set in the
            # WTracker, and miditer reads both on the very next pass -- so
            # skipping it here does not leave rho alone, it takes the run down
            # at the first resumed iteration.
            if self._dynamic_updates_enabled():
                self.update_caches()
            # _get_grad_exprs is called from here and nowhere else, and
            # _eval_grad_exprs reads what it builds on every rho update. The
            # expressions are differentiated from the models, not from an
            # iteration-0 solve, so they can be built here against the
            # models the splice just installed. Unlike a fresh run, those
            # models already carry the W and prox terms in their objectives;
            # _eval_grad_exprs masks them when it evaluates.
            self._get_grad_exprs()
            return
        global_toc("Using grad-rho rho setter")
        # PHBase.Iter0 has set xbar before this hook: the mean of the
        # iteration-0 solutions, or the xbar WXBarReader supplied. Computing
        # it again here would replace a supplied one.
        self.update_caches()
        self._get_grad_exprs()
        self.compute_and_update_rho()

    def miditer(self):
        if not self._dynamic_updates_enabled():
            return
        self.update_caches()
        if self.best_xhat_buf is not None:
            self.opt.spcomm.get_receive_buffer(
                self.best_xhat_buf,
                Field.BEST_XHAT,
                self.best_xhat_spoke_index,
            )
        if self._update_recommended():
            self.compute_and_update_rho()

    def enditer(self):
        pass

    def post_everything(self):
        pass

    def register_receive_fields(self):
        # Only eval_at_xhat reads the incumbent; otherwise the gradient is
        # taken at the current values and no xhat spoke is needed.
        if not self.eval_at_xhat:
            return
        spcomm = self.opt.spcomm
        best_xhat_ranks = spcomm.fields_to_ranks.get(Field.BEST_XHAT, [])
        if len(best_xhat_ranks) != 1:
            raise RuntimeError(
                "GradRho with eval_at_xhat needs exactly one cylinder that "
                f"publishes the incumbent (BEST_XHAT), found {len(best_xhat_ranks)}; "
                "use exactly one xhat spoke (e.g. --xhatshuffle)")
        index = best_xhat_ranks[0]

        self.best_xhat_spoke_index = index

        self.best_xhat_buf = spcomm.register_recv_field(
            Field.BEST_XHAT,
            self.best_xhat_spoke_index,
        )

        return
