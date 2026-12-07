###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################

from collections import Counter

from pyomo.environ import value

from mpisppy import MPI, global_toc, haveMPI
from mpisppy.utils import nice_join
from mpisppy.utils.mpi_abort import abort_on_uncaught_exception
from mpisppy.utils.rank_apportionment import cylinder_rank_counts, rank_to_cylinder
from mpisppy.utils.sputils import (
    first_stage_nonant_writer,
    scenario_tree_solution_writer,
)


def _format_equal_window_distribution(records, n_cylinders):
    """Summarize one record per rank into distinct strata-window groups."""
    groups = {}
    for group_id, nodes in records:
        nodes = tuple(nodes)
        previous = groups.setdefault(group_id, nodes)
        if previous != nodes:
            raise RuntimeError(
                f"Inconsistent node placement reported for RMA window group "
                f"{group_id}: {previous} versus {nodes}"
            )

    spans = Counter(len(nodes) for nodes in groups.values())
    total = len(groups)
    node_local = spans.get(1, 0)
    histogram = ", ".join(
        f"{node_count} node{'s' if node_count != 1 else ''}: {count}"
        for node_count, count in sorted(spans.items())
    )
    return (
        f"RMA payload window placement: {total} strata windows "
        f"({n_cylinders} ranks each, one matching rank from every "
        f"equal-sized cylinder); {node_local} node-local and "
        f"{total - node_local} cross-node; node spans [{histogram}]."
    )


def _format_flexible_window_distribution(hosts, rank_counts):
    node_count = len(set(hosts))
    return (
        f"RMA payload window placement: flexible cylinders use one "
        f"full-world window with {len(hosts)} ranks spanning {node_count} "
        f"node{'s' if node_count != 1 else ''}; per-cylinder rank counts "
        f"{rank_counts}."
    )


def _report_window_distribution(fullcomm, strata_comm, cylinder_comm,
                                n_cylinders, rank_counts=None):
    """Collect and print the physical-node span of the payload windows."""
    hostname = MPI.Get_processor_name()
    global_rank = fullcomm.Get_rank()

    if strata_comm is None:
        hosts = fullcomm.gather(hostname, root=0)
        if global_rank == 0:
            message = _format_flexible_window_distribution(hosts, rank_counts)
    else:
        group_nodes = tuple(sorted(set(strata_comm.allgather(hostname))))
        record = (cylinder_comm.Get_rank(), group_nodes)
        records = fullcomm.gather(record, root=0)
        if global_rank == 0:
            message = _format_equal_window_distribution(records, n_cylinders)

    if global_rank == 0:
        global_toc(message, True)

def add_required_spokes(hub_dict, spoke_dicts):
    """Include algorithm-required spokes, leaving explicit instances in place.

    Dictionary factories may declare ``required_spokes`` on the hub. Generic
    drivers call this before application callbacks so those callbacks can
    configure every cylinder; WheelSpinner also calls it for direct users.
    A supplied spoke with the required class replaces the factory default.
    """
    for required in hub_dict.get("required_spokes", ()):
        role = required["spoke_class"]
        if not any(spoke.get("spoke_class") is role for spoke in spoke_dicts):
            spoke_dicts.append(required)
    return spoke_dicts


class WheelSpinner:

    def __init__(self, hub_dict, list_of_spoke_dict):
        """ top level for the hub and spoke system
        Args:
            hub_dict(dict): controls hub creation
            list_of_spoke_dict(list dict): controls creation of spokes

        A cylinder dictionary may supply ``opt_object`` alongside ``opt_class``
        to reuse an already initialized owner. Its communicator must have the
        same members and rank order as the assigned cylinder. Keeping that
        communicator preserves references held by extensions during preparation.

        A hub may declare ``required_spokes`` and a collective
        ``prepare_cylinders(hub_dict, spoke_dicts, comm_world)`` callback. The
        callback materializes configured dictionaries in place at run time,
        before communicator allocation or owner construction. Factories can
        therefore remain free of model construction and solver calls.

        Returns:
            spcomm (Hub or Spoke object): the object that did the work (windowless)
            spcomm_dict (dict): the dictionary that controlled creation for this rank

        NOTE: the return is after termination; the objects are provided for query.

        """
        if not haveMPI:
            raise RuntimeError("spin_the_wheel called, but cannot import mpi4py")
        self.hub_dict = hub_dict
        self.list_of_spoke_dict = add_required_spokes(hub_dict, list_of_spoke_dict)

        self._ran = False

    def spin(self, comm_world=None):
        return self.run(comm_world=comm_world)

    def run(self, comm_world=None):
        """ top level for the hub and spoke system
        Args:
            comm_world (MPI comm): the world for this hub-spoke system

        A failure here need not strike every rank -- a solver license, a
        scenario file, one cylinder's options -- and the ranks it misses go
        on to the next collective and block there.  Importing mpi-sppy has
        already arranged for an *uncaught* exception to end the job instead;
        see ``mpisppy.utils.mpi_abort``.  A failure this caller catches is
        its own business and is not touched.

        The call below is not redundant with that install.  A driver that
        sets its own ``sys.excepthook`` after importing mpi-sppy -- a crash
        reporter, a traceback formatter -- displaces ours, and one that
        chains to ``sys.__excepthook__`` rather than to the hook it replaced
        drops the abort entirely.  Re-asserting it here puts it back in
        front of whatever is now installed, which is why the module holds
        the hook object rather than a bool.
        """
        abort_on_uncaught_exception()

        if self._ran:
            raise RuntimeError("WheelSpinner can only be run once")

        hub_dict = self.hub_dict
        list_of_spoke_dict = self.list_of_spoke_dict
        if comm_world is None:
            comm_world = MPI.COMM_WORLD
        prepare = hub_dict.get("prepare_cylinders")
        if prepare is not None:
            prepare(hub_dict, list_of_spoke_dict, comm_world)
        # Confirm that the provided dictionaries specifying
        # the hubs and spokes contain the appropriate keys
        if "hub_class" not in hub_dict:
            raise RuntimeError(
                "The hub_dict must contain a 'hub_class' key specifying "
                "the hub class to use"
            )
        if "opt_class" not in hub_dict:
            raise RuntimeError(
                "The hub_dict must contain an 'opt_class' key specifying "
                "the SPBase class to use (e.g. PHBase, etc.)"
            )
        if "hub_kwargs" not in hub_dict:
            hub_dict["hub_kwargs"] = dict()
        if "opt_kwargs" not in hub_dict:
            hub_dict["opt_kwargs"] = dict()
        for spoke_dict in list_of_spoke_dict:
            if "spoke_class" not in spoke_dict:
                raise RuntimeError(
                    "Each spoke_dict must contain a 'spoke_class' key "
                    "specifying the spoke class to use"
                )
            if "opt_class" not in spoke_dict:
                raise RuntimeError(
                    "Each spoke_dict must contain an 'opt_class' key "
                    "specifying the SPBase class to use (e.g. PHBase, etc.)"
                )
            if "spoke_kwargs" not in spoke_dict:
                spoke_dict["spoke_kwargs"] = dict()
            if "opt_kwargs" not in spoke_dict:
                spoke_dict["opt_kwargs"] = dict()

        _key_conversion = {
            "hub_class" : "spcomm_class",
            "hub_kwargs" : "spcomm_kwargs",
            "spoke_class" : "spcomm_class",
            "spoke_kwargs" : "spcomm_kwargs",
        }

        # Put the hub at the beginning so its strata_rank is 0
        communicator_list = [hub_dict] + list_of_spoke_dict

        # TODO: we should change the API upstream eventually
        for d in communicator_list:
            for oldk, newk in _key_conversion.items():
                if oldk in d:
                    d[newk] = d.pop(oldk)

        n_spcomms = len(communicator_list)

        # Some algorithmic roles (the L-shaped master) require an exact count.
        # Resolve this on every rank before constructing models/communicators.
        for cylinder in communicator_list:
            required = getattr(cylinder["spcomm_class"], "required_rank_count", None)
            if required is not None:
                requested = cylinder.get("rank_count", required)
                if requested != required:
                    raise ValueError(
                        f"{cylinder['spcomm_class'].__name__} requires "
                        f"rank_count={required}, got {requested}"
                    )
                cylinder["rank_count"] = required

        # Create the necessary communicators
        fullcomm = comm_world
        global_rank = fullcomm.Get_rank()

        # Flexible rank assignments: each cylinder may request a rank ratio
        # relative to the hub (default 1.0) via a "rank_ratio" dict key.
        #
        # A rank_count key reserves exactly that many ranks for a cylinder.
        # Equal-rank path (all ratios 1.0 and no reservations): build
        # strata_comm and cylinder_comm with the uniform split, exactly as
        # before.
        #
        # Unequal-rank path (any ratio != 1.0): apportion the rank pool into
        # contiguous global-rank blocks, one per cylinder (largest-remainder,
        # floor of one). The strata grouping ("rank i of every cylinder") is
        # undefined when cylinders differ in size, so strata_comm is NOT
        # created; strata_comm is passed as None and the communicator layer
        # puts its window on fullcomm and addresses peers by global rank via
        # overlap maps (Option D in doc/designs/flexible_rank_assignments.md).
        # The cylinder index plays strata_rank's role (it selects the
        # spcomm dict and marks the hub as 0).
        rank_ratios = [d.get("rank_ratio", 1.0) for d in communicator_list]
        rank_counts = cylinder_rank_counts(communicator_list, fullcomm.Get_size())
        if rank_counts is not None:
            global_toc(
                f"Flexible rank assignment: ratios {rank_ratios} -> "
                f"per-cylinder rank counts {rank_counts}",
                global_rank == 0,
            )
            strata_comm = None
            cylinder_index, cylinder_rank = rank_to_cylinder(global_rank, rank_counts)
            cylinder_comm = fullcomm.Split(key=global_rank, color=cylinder_index)
            strata_rank = cylinder_index
        else:
            strata_comm, cylinder_comm = _make_comms(n_spcomms, fullcomm=fullcomm)
            strata_rank = strata_comm.Get_rank()
            cylinder_rank = cylinder_comm.Get_rank()

        _report_window_distribution(
            fullcomm,
            strata_comm,
            cylinder_comm,
            n_spcomms,
            rank_counts=rank_counts,
        )

        spcomm_dict = communicator_list[strata_rank]

        # Assign hub/spokes to individual ranks
        sp_class = spcomm_dict["spcomm_class"]
        sp_kwargs = spcomm_dict["spcomm_kwargs"]
        opt_class = spcomm_dict["opt_class"]
        opt_kwargs = spcomm_dict["opt_kwargs"]

        # print a message for the user about the configuration
        items = (_dict['spcomm_class'].__name__ for _dict in communicator_list)
        msg = (
            f"Using cylinder{'s' if n_spcomms >= 2 else ''} {nice_join(items, conjunction='and')}"
            f" to solve a problem with {len(opt_kwargs['all_scenario_names'])} scenarios"
            f" using {comm_world.size} MPI ranks."
        )
        global_toc(msg, comm_world.rank == 0)

        # Create the appropriate opt object locally
        opt_kwargs["mpicomm"] = cylinder_comm
        opt = spcomm_dict.get('opt_object')
        if opt is None:
            opt = opt_class(**opt_kwargs)
        else:
            if not isinstance(opt, opt_class):
                raise TypeError('opt_object must be an instance of opt_class')
            if MPI.Comm.Compare(opt.mpicomm, cylinder_comm) not in (MPI.IDENT, MPI.CONGRUENT):
                raise ValueError('Prepared opt_object has different cylinder membership or rank order')
            if opt.spcomm is not None:
                raise ValueError('Prepared opt_object is already attached to a cylinder')

        # Create the SPCommunicator object (hub/spoke) with
        # the appropriate SPBase object attached
        spcomm = sp_class(opt, fullcomm, strata_comm, cylinder_comm,
                          communicator_list, **sp_kwargs)

        spcomm.make_windows()

        # Run main()
        if strata_rank == 0:
            spcomm.setup_hub()

        global_toc("Starting spcomm.main()", comm_world.rank == 0)
        spcomm.main()
        if strata_rank == 0: # If this is the hub
            spcomm.send_terminate()

        # Anything that's left to do
        spcomm.finalize()

        # Unequal-rank runs: per-field multi-source read-outcome summary
        # (collective on cylinder_comm; inert at equal ranks)
        spcomm.report_coherence_diagnostics()

        # to ensure the messages below are True
        cylinder_comm.Barrier()
        global_toc(f"Hub algorithm {opt_class.__name__} complete, waiting for spoke finalization", comm_world.rank == 0)
        global_toc(f"Spoke {sp_class.__name__} finalized", (cylinder_rank == 0 and strata_rank != 0))

        fullcomm.Barrier()

        ## give the hub the chance to catch new values
        spcomm.hub_finalize()
        # Optional local post-solver restoration/callbacks.
        finalize_solution = getattr(opt, 'finalize_solution', None)
        if finalize_solution is not None:
            finalize_solution()
        spcomm.free_windows()

        fullcomm.Barrier()
        global_toc("Cylinder finalization complete", comm_world.rank == 0)


        self.spcomm = spcomm
        self.spcomm_dict = spcomm_dict
        self.global_rank = global_rank
        self.strata_rank = strata_rank
        self.cylinder_rank = cylinder_rank

        if self.strata_rank == 0:
            self.BestInnerBound = spcomm.BestInnerBound
            self.BestOuterBound = spcomm.BestOuterBound
        else: # the cylinder ranks don't track the inner / outer bounds
            self.BestInnerBound = None
            self.BestOuterBound = None

        self._ran = True

    def on_hub(self):
        if not self._ran:
            raise RuntimeError("Need to call WheelSpinner.run() before finding out.")
        return self.strata_rank == 0

    def write_first_stage_solution(self, solution_file_name,
            first_stage_solution_writer=first_stage_nonant_writer):
        """ Write a solution file, if a solution is available, to the solution_file_name provided
        Args:
            solution_file_name : filename to write the solution to
            first_stage_solution_writer (optional) : custom first stage solution writer function
        """
        if not self._ran:
            raise RuntimeError("Need to call WheelSpinner.run() before querying solutions.")
        self._write_solution('write_first_stage_solution', solution_file_name,
                             first_stage_solution_writer)

    def write_tree_solution(self, solution_directory_name,
            scenario_tree_solution_writer=scenario_tree_solution_writer):
        """ Write a tree solution directory, if available, to the solution_directory_name provided
        Args:
            solution_file_name : filename to write the solution to
            scenario_tree_solution_writer (optional) : custom scenario solution writer function
        """
        if not self._ran:
            raise RuntimeError("Need to call WheelSpinner.run() before querying solutions.")
        self._write_solution('write_tree_solution', solution_directory_name,
                             scenario_tree_solution_writer)

    def write_tree_nonants(self, solution_file_name):
        """ Write the whole nonant tree (the xhat) to one by-name CSV, if a
        solution is available. Single-file, nonant-only companion to
        write_tree_solution.
        Args:
            solution_file_name : path of the CSV file to write the xhat tree to
        """
        if not self._ran:
            raise RuntimeError("Need to call WheelSpinner.run() before querying solutions.")
        self._write_solution('write_tree_nonants', solution_file_name)

    def local_nonant_cache(self):
        """ Returns a dict with non-anticipative values at each local node
            We assume that the optimization has been done before calling this
        """
        if not self._ran:
            raise RuntimeError("Need to call WheelSpinner.run() before querying solutions.")
        local_xhats = dict()
        for k,s in self.spcomm.opt.local_scenarios.items():
            for node in s._mpisppy_node_list:
                if node.name not in local_xhats:
                    local_xhats[node.name] = [
                        value(var) for var in node.nonant_vardata_list]
        return local_xhats

    def _solution_writer(self):
        """Allow a certified solution to have owners in several cylinders.

        An optional ``opt.solution_writer_for(winner_index)`` returns this
        rank's writer or None. It is called on every rank, including when no
        winner exists (-1); the default retains the single-cylinder behavior.
        """
        winner = self._determine_innerbound_winner(return_index=True)
        adapter = getattr(self.spcomm.opt, 'solution_writer_for', None)
        if adapter is not None:
            return adapter(winner)
        return self.spcomm.opt if self.spcomm.strata_rank == winner else None

    def _write_solution(self, method, *args):
        writer = self._solution_writer()
        prepare = getattr(writer, 'prepare_solution_write', None)
        if prepare is not None:
            prepare(method)
        if writer is not None:
            getattr(writer, method)(*args)

    def _determine_innerbound_winner(self, return_index=False):
        if self.spcomm.global_rank == 0:
            if self.spcomm.last_ib_idx is None:
                best_strata_rank = -1
                global_toc("No incumbent solution available to write!")
            else:
                best_strata_rank = self.spcomm.last_ib_idx
        else:
            best_strata_rank = None

        best_strata_rank = self.spcomm.fullcomm.bcast(best_strata_rank, root=0)
        return best_strata_rank if return_index else self.spcomm.strata_rank == best_strata_rank

def _make_comms(n_spcomms, fullcomm=None):
    """ Create the strata_comm and cylinder_comm for hub/spoke style runs
    """
    if not haveMPI:
        raise RuntimeError("make_comms called, but cannot import mpi4py")
    # Ensure that the proper number of processes have been invoked
    if fullcomm is None:
        fullcomm = MPI.COMM_WORLD
    n_proc = fullcomm.Get_size()
    if n_proc % n_spcomms != 0:
        raise RuntimeError(f"Need a multiple of {n_spcomms} processes (got {n_proc})")

    # Create the strata_comm and cylinder_comm
    # Cryptic comment: intra is vertical, inter is around the hub
    global_rank = fullcomm.Get_rank()
    strata_comm = fullcomm.Split(key=global_rank, color=global_rank // n_spcomms)
    cylinder_comm = fullcomm.Split(key=global_rank, color=global_rank % n_spcomms)
    return strata_comm, cylinder_comm
