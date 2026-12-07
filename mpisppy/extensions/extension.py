###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
''' A template for creating PH_extension.py files
    NOTE: we pass in the ph object, so extensions can wreck everything
    if they want to!
    Written:  DLW Jan 2019
    Modified: DTM Aug 2019

    NOTE: Method return values are ignored except for ``solve_subproblem``.
'''

from dataclasses import dataclass
from enum import Enum
from typing import Any


class _BoundValue(Enum):
    INFER = "infer"


INFER_BOUND = _BoundValue.INFER


@dataclass
class SubproblemSolveOutcome:
    '''The result and usable state produced by ``solve_subproblem``.

    ``solution_available=True`` promises that the corresponding solution is
    already loaded in the subproblem. Bounds set to ``INFER_BOUND`` are read
    from the Pyomo results by SPOpt, including non-optimal results that carry
    a usable bound; ``None`` explicitly reports no bound.
    '''

    results: Any
    solution_available: bool
    outer_bound: Any = None
    inner_bound: Any = None


class Extension:
    """ Abstract base class for extensions to general SPOpt/SPCommunicator objects.
    """
    # pyfory-rebuild recreates scenario models and overlays named state. An
    # extension must opt in only when it can recreate its model changes from
    # pre_iter0 plus the model-state hooks below.
    checkpoint_rebuild_safe = False

    def __init__(self, spopt_object):
        self.opt = spopt_object

    def setup_hub(self):
        '''
        Method called when the Hub SPCommunicator is set up (if used)

        Returns
        -------
        None
        '''

    def register_send_fields(self):
        '''
        Method called by the SPCommunicator (hub or spoke) that carries this
        extension, to get any fields the extension will make available to
        other cylinders.
        '''
        return

    def register_receive_fields(self):
        '''
        Method called by the SPCommunicator (hub or spoke) that carries this
        extension, to register any fields the extension reads from other
        cylinders.

        Returns
        -------
        None
        '''

    def sync_with_spokes(self):
        '''
        Method called when the Hub SPCommunicator syncs with spokes

        Returns
        -------
        None
        '''

    def pre_solve(self, subproblem):
        '''
        Method called before every subproblem solve

        Inputs
        ------
        subproblem : Pyomo subproblem (could be a scenario or bundle)

        Returns
        -------
        None
        '''

    def solve_subproblem(
            self, subproblem, subproblem_solve, *, outer_bound_only=False):
        '''Wrap or replace one logical subproblem solve.

        ``subproblem_solve`` is a zero-argument callable supplied by mpi-sppy.
        Each call performs one configured solver attempt, classifies its
        results, loads an available solution through the correct solver path,
        and returns a ``SubproblemSolveOutcome``. It does not start another PH
        iteration or invoke the surrounding ``pre_solve`` / ``post_solve``
        hooks.

        Implementations may call ``subproblem_solve`` zero, one, or multiple
        times and must return the final outcome. If the returned outcome has
        ``solution_available=True``, its solution must already be loaded into
        ``subproblem``. A numeric bound is used directly, ``INFER_BOUND`` asks
        SPOpt to read the bound from the returned results, and ``None`` reports
        that no bound is available.

        When ``outer_bound_only`` is true, the callback deliberately does not
        load a candidate solution, so wrappers must not inspect variable
        values. A replacement that does not call ``subproblem_solve`` assumes
        all of the same loading and outcome-reporting responsibilities.

        This hook is not supported when SPOpt delegates solves through its
        Agnostic interface. Agnostic dispatch is itself a solve-replacement
        mechanism, and combining the two raises ``RuntimeError``.
        '''
        return subproblem_solve()

    def post_solve(self, subproblem, results):
        '''Observe a completed subproblem solve.

        The final solution status, bounds, and variable values have already
        been recorded. Return values are ignored; use ``solve_subproblem`` to
        replace or repeat the solve itself.
        '''

    def pre_solve_loop(self):
        ''' Method called before every solve loop within
            mpisppy.spot.SPOpt.solve_loop()
        '''

    def post_solve_loop(self):
        ''' Method called after every solve loop within
            mpisppy.spot.SPOpt.solve_loop()
        '''

    def pre_iter0(self):
        ''' When this method is called, all scenarios have been created, and
            the dual/prox terms have been attached to the objective, but the
            solvers have not yet been created.
        '''

    def iter0_post_solver_creation(self):
        ''' When this method is called, PH iteration 0 has been initiated and
            all solver objects have been created.
        '''

    def post_iter0(self):
        ''' Method called after the first PH iteration.
            When this method is called, one call to solve_loop() has been
            completed, and we have ensured that none of the models are
            infeasible. The rho_setter, if present, has not yet been applied.
        '''

    def post_iter0_after_sync(self):
        ''' Method called after the first PH iteration, after the
            synchronization of sending messages between cylinders
            has completed.
        '''

    def miditer(self):
        ''' Method called after x-bar has been computed and the dual weights
            have been updated, but before solve_loop().
            If a converger is present, this method is called between the
            convergence_value() method and the is_converged() method.
        '''

    def enditer(self):
        ''' Method called after the solve_loop(), but before the next x-bar and
            weight update.
        '''

    def enditer_after_sync(self):
        ''' Method called after the solve_loop(), after the
            synchronization of sending messages between cylinders
            has completed.
        '''

    def maybe_checkpoint(self):
        ''' Method called at each point where the algorithm's state is
            coherent enough to be checkpointed: after the solve and after
            every enditer() on the hub, and once per pass through an
            xhatter spoke's main loop plus once more when the spoke
            finalizes.

            Unlike the hooks above, this one is called by the algorithm
            drivers directly rather than being one hook among many, so what
            a checkpoint contains does not depend on the order extensions
            were attached in. It exists because the hub and the xhatter
            spokes have differently shaped loops but need the same
            checkpoint writer; see mpisppy/extensions/checkpointer.py and
            doc/designs/checkpointing_design.md.
        '''

    def post_everything(self):
        ''' Method called after the termination of the algorithm.
            This method is called after the scenario_denouement, if a
            denouement is present. This function will not begin on any rank
            within self.opt.mpicomm until the scenario_denouement has completed
            on all other ranks.
        '''

    def checkpoint_state(self):
        ''' Return this extension's own state as picklable plain data, or
            None if it has none worth carrying across a stop and resume.

            State that lives on a *scenario model* needs nothing here: the
            checkpoint dills the models, so it comes back on its own and
            comes back consistent with the variable values and fixedness it
            pairs with. This hook is for state on the extension *object*,
            which no model carries and which is therefore lost outright
            unless it is written down.

            It matters for any extension whose behavior depends on what it
            did in earlier iterations -- a rho updater comparing against the
            previous xbar, a fixer counting how long a variable has been
            converged, a slammer remembering what it already pinned. Such an
            extension that starts fresh on a resumed run does not merely lose
            a statistic; it takes a different action at the next iteration
            than the uninterrupted run would have, and the two runs diverge
            from there.

            Return plain data (dicts, lists, numbers, strings, tuples), not
            Pyomo objects: a resume replaces every model, so a saved vardata
            addresses something that no longer exists. Key by ``(ndn, i)``
            nonant index or by variable *name*, as the rest of the checkpoint
            code does.

            An extension with no such state -- no history, no counter, no
            record of what it has already changed -- overrides this to return
            None, and ``restore_state`` to do nothing. That is a decision
            somebody made after looking, which is why the base does not make
            it: the base raises, and a run with checkpointing or a resume
            refuses at startup any attached extension that does not override
            both. Runs without checkpointing never call either.

            Called by the Checkpointer at each checkpoint point, which is
            always the end of a completed iteration. See
            doc/designs/checkpointing_design.md section 5.5.
        '''
        raise NotImplementedError(
            f"{type(self).__name__} does not implement checkpoint_state")

    def restore_state(self, state):
        ''' Restore what checkpoint_state() returned, on a resumed run.

            Called once, near the end of Iter0 -- deliberately *after*
            pre_iter0 and post_iter0 have run, because those hooks are where
            extensions rebuild their bookkeeping from the models, and
            restoring first would simply have it overwritten.

            ``state`` is whatever this extension's own checkpoint_state()
            produced; entries are matched to extensions by class name, so an
            extension that was not attached when the checkpoint was written
            is never called.

            Not collective. Every restore runs inside an agreement across
            the cylinder's ranks (checkpointing.run_agreed), which is what
            keeps a restore that fails on one rank from stranding the others
            in the next collective -- and an MPI call in here would be that
            collective, reached by some ranks and not others.
        '''
        raise NotImplementedError(
            f"{type(self).__name__} does not implement restore_state")

    def checkpoint_model_state(self):
        """Return plain data needed to reconstruct model changes on a rebuild.

        Used only by the ``pyfory-rebuild`` checkpoint backend.
        The default implementation cannot attest that arbitrary changes made
        by an extension can be reproduced.
        """
        return None

    def restore_checkpoint_model_state(self, state):
        """Recreate model structure saved by :meth:`checkpoint_model_state`.

        Called after ``pre_iter0`` and before solver creation on resume. It
        must restore extension-added components needed by the saved state.
        """
        return None


class RebuildSafeNoModelChanges(Extension):
    """Opt in when the PH snapshot captures every persistent model change.

    This is appropriate for extensions that only update existing PH Params,
    variable values, fixedness, bounds, or domains. Extensions that add model
    components or keep extra per-scenario model data must implement their own
    model-state hooks instead.
    """

    checkpoint_rebuild_safe = True

    def checkpoint_model_state(self):
        return None

    def restore_checkpoint_model_state(self, state):
        if state is not None:
            raise ValueError(
                f"{type(self).__name__} does not expect saved model state")


def _refuse_duplicate_names(ext_classes):
    """Raise if two different classes in ext_classes share a ``__name__``.

    The containers below store each extension under its class name, so the
    second of two such classes would silently replace the first.
    """
    seen = {}
    for constr in ext_classes:
        other = seen.setdefault(constr.__name__, constr)
        if other is not constr:
            raise RuntimeError(
                f"Two extension classes are named {constr.__name__}: "
                f"{other.__module__}.{other.__qualname__} and "
                f"{constr.__module__}.{constr.__qualname__}. "
                "Rename one of them."
            )


class MultiExtension(Extension):
    """ Container for all the extension classes we are using.
        Also grabs ph and rank, so ad hoc calls (e.g., lagrangian) can use them.
    """
    def __init__(self, ph, ext_classes):
        super().__init__(ph)
        self.extdict = dict()
        _refuse_duplicate_names(ext_classes)

        # Construct multiple extension objects
        for constr in ext_classes:
            name = constr.__name__
            self.extdict[name] = constr(ph)

        solve_overrides = [
            extension
            for extension in self.extdict.values()
            if type(extension).solve_subproblem is not Extension.solve_subproblem
        ]
        if len(solve_overrides) > 1:
            names = ", ".join(type(extension).__name__
                              for extension in solve_overrides)
            raise RuntimeError(
                "Only one extension may override solve_subproblem; "
                f"found: {names}")
        self._solve_subproblem_extension = (
            solve_overrides[0] if solve_overrides else None)

    def setup_hub(self):
        for lobject in self.extdict.values():
            lobject.setup_hub()

    def register_send_fields(self):
        for lobject in self.extdict.values():
            lobject.register_send_fields()

    def register_receive_fields(self):
        for lobject in self.extdict.values():
            lobject.register_receive_fields()

    def sync_with_spokes(self):
        for lobject in self.extdict.values():
            lobject.sync_with_spokes()

    def pre_solve(self, subproblem):
        for lobject in self.extdict.values():
            lobject.pre_solve(subproblem)

    def solve_subproblem(
            self, subproblem, subproblem_solve, *, outer_bound_only=False):
        if self._solve_subproblem_extension is None:
            return super().solve_subproblem(
                subproblem, subproblem_solve, outer_bound_only=outer_bound_only)
        return self._solve_subproblem_extension.solve_subproblem(
            subproblem, subproblem_solve, outer_bound_only=outer_bound_only)

    def post_solve(self, subproblem, results):
        for lobject in self.extdict.values():
            lobject.post_solve(subproblem, results)

    def pre_solve_loop(self):
        for lobject in self.extdict.values():
            lobject.pre_solve_loop()

    def post_solve_loop(self):
        for lobject in self.extdict.values():
            lobject.post_solve_loop()

    def pre_iter0(self):
        for lobject in self.extdict.values():
            lobject.pre_iter0()

    def iter0_post_solver_creation(self):
        for lobject in self.extdict.values():
            lobject.iter0_post_solver_creation()

    def post_iter0(self):
        for lobject in self.extdict.values():
            lobject.post_iter0()

    def post_iter0_after_sync(self):
        for lobject in self.extdict.values():
            lobject.post_iter0_after_sync()

    def miditer(self):
        for lobject in self.extdict.values():
            lobject.miditer()

    def enditer(self):
        for lobject in self.extdict.values():
            lobject.enditer()

    def enditer_after_sync(self):
        for lobject in self.extdict.values():
            lobject.enditer_after_sync()

    def maybe_checkpoint(self):
        for lobject in self.extdict.values():
            lobject.maybe_checkpoint()

    def post_everything(self):
        for lobject in self.extdict.values():
            lobject.post_everything()


class EFExtension:
    """ Abstract base class for extensions to general EF objects when used with generic_cylinders
    """


    def __init__(self, ef_object):
        self.ef = ef_object


    def pre_solve(self):
        """
        called after EF creation, before passing the model to the solver
        """

    def post_solve(self, results):
        """
        called after solver returns
        """
        return results

    def get_objective_value(self, obj_val, **kwargs):
        """
        for performing anything before returning the objective value (e.g. excluding the value of soft
        penalties)
        """
        return obj_val    

class EFMultiExtension(EFExtension):
    """ Container for all the extension classes we are using, for EF objects when used with generic_cylinders
    """
    def __init__(self, ef_object, ext_classes):
        super().__init__(ef_object)
        self.extdict = dict()
        _refuse_duplicate_names(ext_classes)

        # Construct multiple extension objects
        for constr in ext_classes:
            name = constr.__name__
            self.extdict[name] = constr(ef_object)

    def pre_solve(self):
        """
        called after EF creation, before passing the model to the solver
        """
        for lobject in self.extdict.values():
            lobject.pre_solve()

    def post_solve(self, results):
        """
        called after solver returns
        """
        for lobject in self.extdict.values():
            results = lobject.post_solve(results)
        return results

    def get_objective_value(self, obj_val, **kwargs):
        """
        for performing anything before returning the objective value (e.g. excluding the value of soft
        penalties)
        """
        for lobject in self.extdict.values():
            obj_val = lobject.get_objective_value(obj_val, **kwargs)
        return obj_val
