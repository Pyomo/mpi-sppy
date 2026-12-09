###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################

import abc
import math
import os
import time
import warnings

import mpisppy.utils.checkpointing as ckpt
from mpisppy import global_toc
from mpisppy.cylinders.spcommunicator import (
    ReadConsistency,
    SendCircularBuffer,
    SPCommunicator,
)
from mpisppy.cylinders.spwindow import Field
from mpisppy.debug_utils.buffer_inspect import InspectContext, inspect_buffer
from mpisppy.utils import sputils


class Spoke(SPCommunicator):

    send_fields = (*SPCommunicator.send_fields, )
    receive_fields = (*SPCommunicator.receive_fields, Field.SHUTDOWN, Field.BEST_OBJECTIVE_BOUNDS, )

    def got_kill_signal(self):
        """ Spoke should call this method at least every iteration
            to see if the Hub terminated
        """
        shutdown_buf = self.receive_buffers[self._make_key(Field.SHUTDOWN, 0)]
        self.get_receive_buffer(shutdown_buf, Field.SHUTDOWN, 0, synchronize=False)
        fired = bool(shutdown_buf[0] == 1.0)
        if fired and self.opt.options.get("inspect_buffers_on_shutdown"):
            self._inspect_buffers_on_shutdown(shutdown_buf)
        return self.allreduce_or(fired)

    def _inspect_buffers_on_shutdown(self, shutdown_buf):
        """Sweep every registered receive and send buffer through the
        inspector and emit a RuntimeWarning for each non-OK report.

        The SHUTDOWN recv buffer is inspected first and verbose so the
        diagnostic dump is in the warning text. All other buffers are
        inspected non-verbose. InspectContext.spbase is set so checkers
        that need nonant length pick it up via the fallback.
        """
        ctx = InspectContext(
            spbase=self.opt,
            recent_xhats_versions=(self._field_lengths[Field.RECENT_XHATS]
                                   // self._field_lengths[Field.BEST_XHAT]),
        )
        shutdown_key = self._make_key(Field.SHUTDOWN, 0)

        rep = inspect_buffer(shutdown_buf, Field.SHUTDOWN, ctx,
                             send=False, verbose=True)
        self._warn_if_buffer_bad(rep, Field.SHUTDOWN, direction="recv")

        for key, buf in self.receive_buffers.items():
            if key == shutdown_key:
                continue
            fld, _origin = self._split_key(key)
            rep = inspect_buffer(buf, fld, ctx, send=False, verbose=False)
            self._warn_if_buffer_bad(rep, fld, direction="recv")

        for fld, buf in self.send_buffers.items():
            rep = inspect_buffer(buf, fld, ctx, send=True, verbose=False)
            self._warn_if_buffer_bad(rep, fld, direction="send")

    def _warn_if_buffer_bad(self, rep, fld, *, direction):
        if rep.ok:
            return
        warnings.warn(
            f"[buffer_inspect] field={fld.name} ({direction}) "
            f"{self.cylinder_rank=} {self.strata_rank=} {self.global_rank=}\n{rep}",
            RuntimeWarning,
            stacklevel=3,
        )

    def is_converged(self, screen_trace=False):
        """ Alias for got_kill_signal; useful for algorithms working as both
            hub and spoke
        """
        return self.got_kill_signal()

    @abc.abstractmethod
    def main(self):
        """
        The main call for the Spoke. Derived classe
        should call the got_kill_signal method
        regularly to ensure all ranks terminate
        with the Hub.
        """


class _BoundSpoke(Spoke):
    """ A base class for bound spokes
    """

    def __init__(self, spbase_object, fullcomm, strata_comm, cylinder_comm,
                 communicators, options=None):
        super().__init__(spbase_object, fullcomm, strata_comm, cylinder_comm,
                         communicators, options=options)
        if self.cylinder_rank == 0 and \
                'trace_prefix' in spbase_object.options and \
                spbase_object.options['trace_prefix'] is not None:
            trace_prefix = spbase_object.options['trace_prefix']

            filen = trace_prefix+self.__class__.__name__+'.csv'
            if os.path.exists(filen):
                raise RuntimeError(f"Spoke trace file {filen} already exists!")
            with open(filen, 'w') as f:
                f.write("time,bound\n")
            self.trace_filen = filen
            self.start_time = spbase_object.start_time
        else:
            self.trace_filen = None

        return


    def register_send_fields(self) -> None:
        super().register_send_fields()
        self._bound = self.send_buffers[self.bound_type()]
        return

    def register_receive_fields(self) -> None:
        super().register_receive_fields()
        self._hub_bounds = self.register_recv_field(Field.BEST_OBJECTIVE_BOUNDS, 0, 2)

    @abc.abstractmethod
    def bound_type(self) -> Field:
        pass

    @property
    def bound(self):
        return self._bound[0]

    def send_bound(self, value):
        if self.bound_type() == Field.OBJECTIVE_INNER_BOUND:
            self.BestInnerBound = self.InnerBoundUpdate(value)
        elif self.bound_type() == Field.OBJECTIVE_OUTER_BOUND:
            self.BestOuterBound = self.OuterBoundUpdate(value)
        else:
            raise RuntimeError(f"Unexpected bound_type {self.bound_type()}")
        self._append_trace(value)
        self._bound[0] = value
        self.put_send_buffer(self._bound, self.bound_type())
        return

    def update_hub_bounds(self) -> None:
        """ get new hub inner / outer bounds from the hub """
        return self.get_receive_buffer(self._hub_bounds, Field.BEST_OBJECTIVE_BOUNDS, 0)

    @property
    def hub_inner_bound(self):
        """Returns the local copy of the inner bound from the hub"""
        return self._hub_bounds[1]

    @property
    def hub_outer_bound(self):
        """Returns the local copy of the outer bound from the hub"""
        return self._hub_bounds[0]

    def _append_trace(self, value):
        if self.cylinder_rank != 0 or self.trace_filen is None:
            return
        with open(self.trace_filen, 'a') as f:
            f.write(f"{time.perf_counter()-self.start_time},{value}\n")


class _BoundNonantLenSpoke(_BoundSpoke):
    """ A base class for bound spokes which also
        want something of len nonants from OPT
    """

    @abc.abstractmethod
    def nonant_len_type(self) -> Field:
        # TODO: Make this a static method?
        pass

    def register_receive_fields(self) -> None:
        super().register_receive_fields()
        nonant_len_ranks = self.fields_to_ranks[self.nonant_len_type()]
        if len(nonant_len_ranks) > 1:
            raise RuntimeError(
                f"More than one cylinder to select from for {self.nonant_len_type()}!"
            )
        key = self._make_key(self.nonant_len_type(), nonant_len_ranks[0])
        self._nonant_len_receive_buffer = self.receive_buffers[key]
        self._nonant_len_receive_rank = nonant_len_ranks[0]

    def _update_nonant_len_buffer(self) -> bool:
        """ get new data from the hub """
        return self.get_receive_buffer(self._nonant_len_receive_buffer, self.nonant_len_type(), self._nonant_len_receive_rank)


class InnerBoundSpoke(_BoundSpoke):
    """ For Spokes that provide an inner bound through self.send_bound to the
        Hub, and do not need information from the main PH OPT hub.
    """

    send_fields = (*_BoundSpoke.send_fields, Field.OBJECTIVE_INNER_BOUND, Field.BEST_XHAT, Field.RECENT_XHATS, )
    receive_fields = (*_BoundSpoke.receive_fields, )

    converger_spoke_char = 'I'

    def __init__(self, spbase_object, fullcomm, strata_comm, cylinder_comm,
                 communicators, options=None):
        super().__init__(spbase_object, fullcomm, strata_comm, cylinder_comm,
                         communicators, options=options)
        self.is_minimizing = self.opt.is_minimizing
        self.best_inner_bound = math.inf if self.is_minimizing else -math.inf
        self.solver_options = None # can be overwritten by derived classes
        self._incumbent_write_counter = 0
        self._incumbent_write_disabled = False

    def register_send_fields(self):
        super().register_send_fields()
        self._recent_xhat_send_circular_buffer = SendCircularBuffer(
            self.send_buffers[Field.RECENT_XHATS],
            self._field_lengths[Field.BEST_XHAT],
            self._field_lengths[Field.RECENT_XHATS] // self._field_lengths[Field.BEST_XHAT],
        )

    def update_if_improving(self, candidate_inner_bound, update_best_solution_cache=True):
        if candidate_inner_bound is None:
            return False
        if update_best_solution_cache:
            update = self.opt.update_best_solution_if_improving(candidate_inner_bound)
        else:
            update = ( (candidate_inner_bound < self.best_inner_bound)
                if self.is_minimizing else
                (self.best_inner_bound < candidate_inner_bound)
                )
        self.send_latest_xhat()
        if update:
            self.best_inner_bound = candidate_inner_bound
            # send to hub
            self.send_bound(candidate_inner_bound)
            self.send_best_xhat()
            self._maybe_write_incumbent_on_improvement()
            return True
        return False

    def _maybe_write_incumbent_on_improvement(self):
        """ If --incumbent-on-improvement-filename-prefix is set, write the
            current first-stage solution to <prefix>_<NNNN>.csv and
            <prefix>_<NNNN>.npy. Fails soft: if no first-stage solution is
            available (e.g. an xhatter spoke that bypasses the best-solution
            cache), warn once on rank 0 and stop trying.
        """
        prefix = self.opt.options.get("incumbent_on_improvement_filename_prefix")
        if prefix is None or self._incumbent_write_disabled:
            return
        counter = self._incumbent_write_counter
        try:
            self.opt.write_first_stage_solution(f"{prefix}_{counter:04d}.csv")
            self.opt.write_first_stage_solution(
                f"{prefix}_{counter:04d}.npy",
                first_stage_solution_writer=sputils.first_stage_nonant_npy_serializer,
            )
        except RuntimeError as exc:
            if self.cylinder_rank == 0:
                warnings.warn(
                    f"incumbent_on_improvement_filename_prefix is set but no "
                    f"first-stage solution was available on this update: {exc}. "
                    f"Disabling further per-improvement writes from this spoke."
                )
            self._incumbent_write_disabled = True
            return
        self._incumbent_write_counter = counter + 1

    def send_best_xhat(self):
        """Publish the incumbent xhat and, per scenario, its own objective.

        The trailing value has to be the objective *of the xhat in this
        buffer*: FWPH reads the pair back as one column of its QP, taking
        the values as the column and the objective as that column's recourse
        cost (``FWPH_Cylinder._add_QP_columns_from_buf`` ->
        ``FWPH._add_QP_column``), so an objective belonging to some other
        xhat is a wrong coefficient with nothing to reveal it.

        So it is ``best_solution_inner_bound``, the objective snapshotted
        with the values, and not the live ``inner_bound``, which every solve
        overwrites. The two are the same number on the ordinary path, where
        this is called straight after the solve that improved the incumbent
        -- and they are not once any later solve has moved the live one
        while the incumbent stayed put.
        """
        best_xhat_buf = self.send_buffers[Field.BEST_XHAT]
        ci = 0
        for s in self.opt.local_scenarios.values():
            solution_cache = s._mpisppy_data.best_solution_cache
            for var in s._mpisppy_data.nonant_indices.values():
                best_xhat_buf[ci] = solution_cache[var]
                ci += 1
            best_xhat_buf[ci] = s._mpisppy_data.best_solution_inner_bound
            ci += 1
        # print(f"{self.cylinder_rank=} sending {best_xhat_buf.value_array()=}")
        self.put_send_buffer(best_xhat_buf, Field.BEST_XHAT)

    def send_latest_xhat(self):
        recent_xhat_buf = self._recent_xhat_send_circular_buffer.next_value_array_reference()
        ci = 0
        for s in self.opt.local_scenarios.values():
            solution_cache = s._mpisppy_data.latest_nonant_solution_cache
            len_nonants = len(s._mpisppy_data.nonant_indices)
            recent_xhat_buf[ci:ci+len_nonants] = solution_cache[:]
            ci += len_nonants
            recent_xhat_buf[ci] = s._mpisppy_data.inner_bound
            ci += 1
        # print(f"{self.cylinder_rank=} sending {recent_xhat_buf=}")
        self.put_send_buffer(self._recent_xhat_send_circular_buffer.data, Field.RECENT_XHATS)

    def finalize(self):
        if self.opt.load_best_solution():
            self.final_bound = self.bound
            return self.final_bound
        return None

    def bound_type(self) -> Field:
        return Field.OBJECTIVE_INNER_BOUND


class OuterBoundSpoke(_BoundSpoke):
    """ For Spokes that provide an outer bound through self.send_bound to the
        Hub, and do not need information from the main PH OPT hub.
    """

    send_fields = (*_BoundSpoke.send_fields, Field.OBJECTIVE_OUTER_BOUND, )
    receive_fields = (*_BoundSpoke.receive_fields, )

    converger_spoke_char = 'O'

    def bound_type(self) -> Field:
        return Field.OBJECTIVE_OUTER_BOUND


class _BoundWSpoke(_BoundNonantLenSpoke):
    """ A base class for bound spokes which also want the W's from the OPT
        threads
    """

    def nonant_len_type(self) -> Field:
        return Field.DUALS

    def register_receive_fields(self) -> None:
        super().register_receive_fields()
        source_class = self.communicators[
            self._nonant_len_receive_rank
        ]["spcomm_class"]
        self._dual_source_is_asynchronous = bool(getattr(
            source_class, "publishes_asynchronous_duals", False))
        if self._dual_source_is_asynchronous:
            # The first APH publication can reach only some spoke ranks. The
            # collective update decision then sends every spoke rank into the
            # solve, so a rank that has not received its first piece needs the
            # actual generation-zero dual value rather than RecvArray's NaN
            # diagnostic fill. APH initializes W to zero.
            self._nonant_len_receive_buffer.value_array().fill(0.0)

    @property
    def localWs(self):
        """Returns the local copy of the weights"""
        return self._nonant_len_receive_buffer.value_array()

    def update_Ws(self) -> bool:
        """ Check for new Ws from the source.
        Returns True if the Ws are new. False otherwise.
        Puts the result in `localWs`.
        """
        if not self._dual_source_is_asynchronous:
            return self._update_nonant_len_buffer()

        # APH ranks advance independently, so requiring one write ID across
        # the publisher cylinder can starve this spoke forever. Take each
        # receiver rank's latest available piece instead, then make one
        # collective decision so every rank enters the Lagrangian solve. The
        # assembled W is projected back onto E[W] == 0 by
        # LagrangianOuterBound before it is used.
        previous_W = self._nonant_len_receive_buffer.value_array().copy()
        local_new = self.get_receive_buffer(
            self._nonant_len_receive_buffer,
            self.nonant_len_type(),
            self._nonant_len_receive_rank,
            consistency=ReadConsistency.ASYNC_LATEST,
        )
        if not local_new:
            # The equal-rank reader Gets directly into the receive buffer
            # before deciding whether its write ID advanced. Preserve the last
            # accepted piece when that poll was stale (including an APH rank's
            # unpublished, NaN-filled generation zero).
            self._nonant_len_receive_buffer.value_array()[:] = previous_W
        return self.allreduce_or(local_new)


class OuterBoundWSpoke(_BoundWSpoke):
    """
    For Spokes that provide an outer bound
    through self.send_bound to the Hub,
    and receive the Ws (or weights) from
    the main PH OPT hub.
    """

    send_fields = (*_BoundWSpoke.send_fields, Field.OBJECTIVE_OUTER_BOUND, )
    receive_fields = (*_BoundWSpoke.receive_fields, Field.DUALS)

    converger_spoke_char = 'O'

    def bound_type(self) -> Field:
        return Field.OBJECTIVE_OUTER_BOUND


class _BoundNonantSpoke(_BoundNonantLenSpoke):
    """ A base class for bound spokes which also
        want the xhat's from the OPT threads
    """

    def nonant_len_type(self) -> Field:
        return Field.NONANTS_VALS

    @property
    def localnonants(self):
        """Returns the local copy of the nonants"""
        return self._nonant_len_receive_buffer.value_array()

    def update_nonants(self) -> bool:
        """ Check for new nonants from the source.
        Returns True if the nonants are new. False otherwise.
        Puts the result in `localnonants`.
        """
        return self._update_nonant_len_buffer()


class InnerBoundNonantSpoke(_BoundNonantSpoke, InnerBoundSpoke):
    """ For Spokes that provide an inner (incumbent)
        bound through self.send_bound to the Hub,
        and receive the nonants from
        the main SPOpt hub.

        Includes some helpful methods for saving
        and restoring results
    """

    send_fields = (*InnerBoundSpoke.send_fields, )
    receive_fields = (*InnerBoundSpoke.receive_fields, Field.NONANTS_VALS)

    converger_spoke_char = 'I'

    def restore_checkpointed_incumbent(self):
        """Give the extensions their pre-loop hook, once, before the main loop.

        This is where the Checkpointer restores an incumbent written by an
        earlier run. Every inner-bound spoke needs it, not just the ones
        derived from XhatInnerBoundBase: cfg_vanilla attaches the
        Checkpointer through _Xhat_Eval_spoke_foundation, which also builds
        the L-shaped xhatter and the two slammers.

        Call it from the spoke's prep, before its loop starts.
        """
        if self.opt.extensions is not None:
            self.opt.extobject.pre_iter0()

    def _restore_extension_state_if_resuming(self):
        """Hand this spoke's extensions the state a resume read for them.

        Call it from the spoke's prep, after every hook in which an extension
        rebuilds its bookkeeping from the models (post_iter0, for the xhat
        spokes), and before the loop. Every spoke the Checkpointer is attached
        to writes its extensions' state, so every one has to call this, or
        the state is written and then silently dropped on a resume.
        """
        ext = getattr(self.opt, "extobject", None)
        if ext is None:
            return
        candidates = list(getattr(ext, "extdict", {}).values()) + [ext]
        state = None
        for candidate in candidates:
            state = getattr(candidate, "restored_extension_state", None)
            if state is not None:
                break
        # Agreed, and reached whether or not this rank has state to hand
        # over: an extension puts its state back on the models this rank
        # owns, so one that cannot is a refusal one rank makes alone, and
        # the spoke's loop that follows is collective. What there is to
        # restore was agreed when the file was read (agree_spoke_restore),
        # so the ranks arrive here with the same answer.
        messages = ckpt.run_agreed(
            self.opt,
            lambda: [] if state is None
            else ckpt.restore_extension_state(self.opt, state),
            "hand their extensions the checkpointed state, so none of them "
            "resumes")
        for message in messages:
            global_toc(f"WARNING: {message}", self.cylinder_rank == 0)

    def maybe_checkpoint(self):
        """Offer the extensions a checkpoint point, once per loop pass.

        A spoke's main loop is not a sequence of PH iterations and has no
        ``enditer`` to hang a write off, so it calls this instead: it is the
        spoke's half of the hook the hub fires at the end of every iteration,
        and it is what lets one Checkpointer serve both. The extension
        decides whether the pass is worth a write -- for a spoke that means
        "has my incumbent improved, or has my loop cursor moved, since the
        last one" -- so a loop spinning while it waits on the hub costs
        nothing but the call.

        Call it at the *bottom* of a pass: what a spoke checkpoints is the
        best xhat it has found, so the pass that finds one has to finish
        before the write is worth making. ``finalize`` calls it once more,
        for a loop that exits at its top check before reaching a bottom.

        See section 9, items 6 and 8 of
        doc/designs/checkpointing_design.md.
        """
        if self.opt.extensions is not None:
            self.opt.extobject.maybe_checkpoint()

    def checkpoint_loop_state(self):
        """This spoke's place in its own loop, or None if it has none.

        Duck-typed, and None is the honest answer for most spokes: only
        xhatshuffle walks a cursor across the scenarios that a resume could
        pick up. The others re-evaluate from scratch whenever new nonants
        arrive, so their loop counters describe nothing worth carrying.
        """
        return None

    def restore_loop_state(self, state):
        """Accept what checkpoint_loop_state() returned. Returns warnings."""
        return []

    def loop_state_progress(self, state):
        """The part of a loop state that means this spoke did some work.

        The write decision compares this rather than the whole loop state, so
        a counter that ticks on every pass of a loop that spins while it waits
        on the hub does not turn every idle pass into a file write. The whole
        state is the right answer by default; a spoke whose state mixes
        progress with bookkeeping overrides it.
        """
        return state

    def finalize(self):
        # One last checkpoint point after the loop. A loop can exit at its
        # top check without ever reaching a bottom -- the hub may finish
        # while this spoke is still in its prep -- and an incumbent found
        # before the loop (a Jensen or feasible xhat, an xhat from a file)
        # would otherwise never be written. Before load_best_solution, which
        # is about the model's values, not the incumbent this writes.
        self.maybe_checkpoint()
        return super().finalize()


class OuterBoundNonantSpoke(_BoundNonantSpoke):
    """ For Spokes that provide an outer
        bound through self.send_bound to the Hub,
        and receive the nonants from
        the main OPT hub.
    """

    send_fields = (*_BoundNonantSpoke.send_fields, Field.OBJECTIVE_OUTER_BOUND, )
    receive_fields = (*_BoundNonantSpoke.receive_fields, Field.NONANTS_VALS)

    converger_spoke_char = 'A'  # probably Lagrangian

    def bound_type(self) -> Field:
        return Field.OBJECTIVE_OUTER_BOUND
