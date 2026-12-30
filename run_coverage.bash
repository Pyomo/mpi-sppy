#!/bin/bash
###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# Run mpi-sppy tests with code coverage collection.
#
# This mirrors all the test jobs from .github/workflows/test_pr_and_main.yml.
#
# Usage:  bash run_coverage.bash [SOLVER]
#
#   SOLVER defaults to "cplex" (matches CI). Use e.g. "xpress" or "gurobi".
#
# Tests that require unavailable optional dependencies (amplpy, parapint, mip)
# are either skipped automatically via has_module checks or fail gracefully
# through run_phase (which continues to the next phase on error).
#
# Results are written to htmlcov/index.html

set -e

SOLVER="${1:-cplex}"
SOLVER_PERSISTENT="${SOLVER}_persistent"
SOLVER_DIRECT="${SOLVER}_direct"

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ_DIR"

# Clean previous coverage data
rm -f .coverage .coverage.*

# --- Environment for automatic subprocess coverage ---
export COVERAGE_PROCESS_START="$PROJ_DIR/.coveragerc"
# Put our sitecustomize on the path so every python process auto-starts coverage
export PYTHONPATH="$PROJ_DIR:${PYTHONPATH:-}"

# Helper: run a phase, continue on failure
phase=0
run_phase() {
    phase=$((phase + 1))
    echo ""
    echo "=== Phase $phase: $1 ==="
    shift
    "$@" 2>&1 || echo "  (phase $phase finished with non-zero exit)"
}

# Helper: check if a python module is importable
has_module() {
    python -c "import $1" 2>/dev/null
}

# -oversubscribe is OpenMPI-only (MPICH rejects it). Some flexible-rank tests
# need more ranks than the host has cores, so add the flag only under OpenMPI.
# Ask mpi4py which library it is linked against rather than parsing the mpiexec
# banner: OpenMPI 5 launches through PRRTE and its banner no longer reliably
# says "Open MPI"/"OpenRTE".
OVERSUBSCRIBE=""
if python -c "import sys; from mpi4py import MPI; sys.exit(0 if 'open mpi' in MPI.Get_library_version().lower() else 1)" 2>/dev/null; then
    OVERSUBSCRIBE="-oversubscribe"
fi

# ---------- Serial pytest / unittest tests ----------

run_phase "test_ef_ph (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_ef_ph.py -v

run_phase "test_maximization (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_maximization.py -v

run_phase "test_lshaped_standard_l1 (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_lshaped_standard_l1.py -v
    
run_phase "test_solver_log_dir (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_solver_log_dir.py -v
run_phase "test_lshaped_cuts_highs (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_lshaped_cuts_highs.py -v

run_phase "test_cvar (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_cvar.py -v

run_phase "test_entry_points (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_entry_points.py -v

run_phase "test_mpi_abort (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_mpi_abort.py -v

run_phase "test_outer_bound_only (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_outer_bound_only.py -v

run_phase "test_chance_constraint (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_chance_constraint.py -v

run_phase "test_cross_scenario_buffer_sizing (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_cross_scenario_buffer_sizing.py -v

run_phase "test_component_map_usage (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_component_map_usage.py -v

run_phase "test_solver_options_layers (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_solver_options_layers.py -v

run_phase "test_options_reach_solver (serial; gurobi-only)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_options_reach_solver.py -v

run_phase "test_nonant_validation (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_nonant_validation.py -v

run_phase "test_linear_surrogate (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_linear_surrogate.py -v

run_phase "test_rho_enforcement (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_rho_enforcement.py -v

run_phase "test_prox_solver_compat (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_prox_solver_compat.py -v

run_phase "test_ph_main (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_ph_main.py

run_phase "test_ph_prep_once (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_ph_prep_once.py

run_phase "test_ph_extensions (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_ph_extensions.py

run_phase "test_admmWrapper (serial, spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_admmWrapper.py

run_phase "test_stoch_admmWrapper (serial, spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_stoch_admmWrapper.py

run_phase "test_admm_bundler (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_admm_bundler.py -v

run_phase "test_proper_bundler (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_proper_bundler.py -v

run_phase "test_prox_approx_e2e (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_prox_approx_e2e.py -v

run_phase "test_aph (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_aph.py

run_phase "test_pickle_bundle (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_pickle_bundle.py

run_phase "test_mps (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_mps.py

run_phase "test_smps (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_smps.py -v

run_phase "test_generic_cylinders (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_generic_cylinders.py -v

run_phase "test_w_oscillation (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_w_oscillation.py -v

run_phase "test_out_of_the_box (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_out_of_the_box.py -v

run_phase "test_ootb_validate (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_ootb_validate.py -v

run_phase "test_ootb_calibrate (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_ootb_calibrate.py -v

run_phase "test_ootb_policy_packaged (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_ootb_policy_packaged.py -v

run_phase "test_jensens (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_jensens.py -v

run_phase "test_vss (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_vss.py -v

run_phase "test_feasible_xhat (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_feasible_xhat.py -v

run_phase "test_grad_rho_bundles (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_grad_rho_bundles.py -v

run_phase "test_sensi_rho_bundles (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_sensi_rho_bundles.py -v

run_phase "test_reduced_costs_rho_bundles (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_reduced_costs_rho_bundles.py -v

run_phase "test_bound_generators (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_bound_generators.py -v

run_phase "test_spoke_constructors (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_spoke_constructors.py -v

run_phase "test_cylinder_hub_formatting (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_cylinder_hub_formatting.py -v

run_phase "test_rho_deprecations (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_rho_deprecations.py -v

run_phase "test_rank_apportionment (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_rank_apportionment.py -v

run_phase "test_overlap_map (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_overlap_map.py -v

run_phase "test_spwindow_partial_get (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_spwindow_partial_get.py -v

run_phase "test_flexible_rank_ratios (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_flexible_rank_ratios.py -v

run_phase "test_flex_coherence_policy (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_flex_coherence_policy.py -v

run_phase "test_flexible_rank_cli (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_flexible_rank_cli.py -v

run_phase "test_flex_xhat_assembly (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_flex_xhat_assembly.py -v

run_phase "test_xhat_from_file (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_xhat_from_file.py -v

run_phase "test_xhat_feasibility_cuts (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_xhat_feasibility_cuts.py -v

run_phase "test_incumbent_writing (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_incumbent_writing.py -v

run_phase "test_checkpoint (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint.py -v

run_phase "test_checkpoint_pyfory_rebuild (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_pyfory_rebuild.py -v

run_phase "test_checkpoint_extensions (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_extensions.py -v

run_phase "test_checkpoint_spoke_cursor (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_spoke_cursor.py -v

# The cylinders and multi-rank checkpoint harnesses spawn their own mpiexec
# jobs (one per A/B leg, in a fresh process, as the design's acceptance gate
# asks), so they are launched serially here rather than under mpiexec.
run_phase "test_checkpoint_cylinders (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_cylinders.py -v

run_phase "test_checkpoint_multirank (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_multirank.py -v

run_phase "test_checkpoint_profile (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_checkpoint_profile.py -v

run_phase "test_iis_on_infeasible (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_iis_on_infeasible.py -v

# Pure-logic serial unit tests (no MPI, no solver). The CI "run unit tests"
# job (.github/workflows/test_pr_and_main.yml) runs these under coverage; keep
# this list in sync with that job so local and CI coverage numbers match.
run_phase "serial unit tests (serial)" \
    coverage run --rcfile=.coveragerc -m pytest -v \
        mpisppy/tests/test_sputils.py \
        mpisppy/tests/test_config.py \
        mpisppy/tests/test_slurm_time_limit.py \
        mpisppy/tests/test_log.py \
        mpisppy/tests/test_listener_util.py \
        mpisppy/tests/test_scenario_tree.py \
        mpisppy/tests/test_nice_join.py \
        mpisppy/tests/test_solver_spec.py \
        mpisppy/tests/test_extensions.py \
        mpisppy/tests/test_xhat_eval_solve_loop.py \
        mpisppy/tests/test_xhatxbar.py \
        mpisppy/tests/test_final_xhat.py \
        mpisppy/tests/test_aph_hub.py \
        mpisppy/tests/test_async_dual_spoke.py \
        mpisppy/tests/test_extension_hooks.py \
        mpisppy/tests/test_buffer_inspect.py \
        mpisppy/tests/test_comm_lor_check.py \
        mpisppy/tests/test_ciutils.py \
        mpisppy/tests/test_lshaped_cuts.py \
        mpisppy/tests/test_mpi_progress.py \
        mpisppy/tests/test_prox_approx.py \
        mpisppy/tests/test_sep_rho.py \
        mpisppy/tests/test_reduced_costs_fixer.py \
        mpisppy/tests/test_slammer.py \
        mpisppy/tests/test_dual_certificate.py \
        mpisppy/tests/test_certified_outer_bound.py \
        mpisppy/tests/test_mvapich_rma_guard.py \
        mpisppy/tests/test_window_distribution.py

# Exercise the opt-in worker in one MPI process so mpi_progress.py contributes
# executed lines to the local report. CI also tests the installed C worker.
run_phase "test_mpi_progress (single-process enabled worker)" \
    env -u MVAPICH_ASYNC_PROGRESS MPISPPY_MPI_PROGRESS_THREAD=1 \
        coverage run --rcfile="$PROJ_DIR/.coveragerc" -m pytest mpisppy/tests/test_mpi_progress.py -v

run_phase "test_certified_outer_bound (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py -m pytest mpisppy/tests/test_certified_outer_bound.py -v

run_phase "test_certified_outer_bound_persistent (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py -m pytest mpisppy/tests/test_certified_outer_bound_persistent.py -v

# The CI ipopt-tests job also smoke-tests the documented command line, and
# without the same run here local and CI coverage disagree on that path.
# Not in a subshell: run_phase increments a global counter, which a subshell
# would discard and the phase numbering would repeat.
# --data-file is not optional here: .coveragerc sets parallel=true but no
# data_file, so coverage writes .coverage.<host>.<pid>.<rnd> into the CURRENT
# directory. Without it this phase's data lands in examples/farmer, the
# `coverage combine` back in $PROJ_DIR never sees it, and the files pile up
# across runs where the script's `rm -f .coverage.*` does not reach. CI is
# unaffected because COV_ARGS carries --data-file, so the mismatch is silent.
# The example-based phases below pass it for the same reason; see EX_COV.
cd examples/farmer
run_phase "generic_cylinders --certified-outer-bound (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --data-file="$PROJ_DIR/.coverage" \
        --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py \
        "$PROJ_DIR/mpisppy/generic_cylinders.py" \
        --module-name farmer --num-scens 3 --solver-name ipopt \
        --max-iterations 5 --default-rho 1.0 --certified-outer-bound
cd "$PROJ_DIR"

run_phase "test_conf_int_farmer (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_conf_int_farmer.py

run_phase "test_conf_int_aircond (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_conf_int_aircond.py

run_phase "test_mrp_generic (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_mrp_generic.py -v

run_phase "farmer_mrp_generic.bash (spawns mpiexec)" \
    bash -c "cd '$PROJ_DIR/examples/farmer/CI' && bash farmer_mrp_generic.bash '$SOLVER'"

run_phase "test_boot_sp (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_boot_sp.py

run_phase "test_boot_sp_simulate (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_boot_sp_simulate.py

run_phase "test_boot_sp_smoothed (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_boot_sp_smoothed.py

run_phase "test_gradient_rho (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_gradient_rho.py

run_phase "test_xbar_w_reader_writer (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_xbar_w_reader_writer.py

run_phase "test_pysp_model (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_pysp_model.py

run_phase "pysp_model pytest (serial)" \
    coverage run --rcfile=.coveragerc -m pytest mpisppy/utils/pysp_model/ -v

# ---------- MPI tests (direct launch) ----------

run_phase "test_with_cylinders (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_with_cylinders.py

run_phase "test_boot_sp (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_boot_sp.py

run_phase "test_boot_sp_simulate (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_boot_sp_simulate.py

run_phase "test_boot_sp_smoothed (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_boot_sp_smoothed.py

run_phase "test_cg_main (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_cg_main.py

run_phase "test_cg_with_cylinders (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_cg_with_cylinders.py

# Exercise the enabled worker while another rank performs passive-target RMA.
run_phase "mpi_one_sided_test (mpiexec -np 2, progress enabled)" \
    timeout 90s env -u MVAPICH_ASYNC_PROGRESS MPISPPY_MPI_PROGRESS_THREAD=1 \
        mpiexec -np 2 $OVERSUBSCRIBE coverage run \
        --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py -m mpi_one_sided_test

# A CG hub spanning two ranks (one hub + one spoke at np=4) covers the
# convergence-path broadcast that used to deadlock a multi-rank hub (#729).
run_phase "test_cg_multirank_hub (mpiexec -np 4)" \
    mpiexec -np 4 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_cg_multirank_hub.py

# Multi-stage xhat-file round trip: at np=4 the writing cylinder spans two
# ranks, so gather_nonant_tree_to_rank0 must merge subtrees across ranks.
run_phase "test_xhat_file_multistage (mpiexec -np 4)" \
    mpiexec -np 4 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_xhat_file_multistage.py

run_phase "test_dualcg_main (serial)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/test_dualcg_main.py

run_phase "test_dualcg_with_cylinders (mpiexec -np 2)" \
    mpiexec -np 2 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_dualcg_with_cylinders.py

# Flexible (unequal) rank assignments: both need 6 ranks (4-rank + 2-rank
# cylinders); $OVERSUBSCRIBE (set above, OpenMPI only) lets them run on hosts
# with fewer than 6 cores.
run_phase "test_spwindow_multisource (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_spwindow_multisource.py

run_phase "test_flexible_rank_cylinders (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_cylinders.py

run_phase "test_flexible_rank_duals (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_duals.py

run_phase "test_flexible_rank_async_duals (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_async_duals.py

run_phase "test_flexible_rank_xhat (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_xhat.py

run_phase "test_flexible_rank_xfeas (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_xfeas.py

run_phase "test_flexible_rank_xhat_multistage (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_xhat_multistage.py

run_phase "test_flexible_rank_extension_fields (mpiexec -np 6)" \
    mpiexec -np 6 $OVERSUBSCRIBE coverage run --rcfile="$PROJ_DIR/.coveragerc" -m mpi4py mpisppy/tests/test_flexible_rank_extension_fields.py

# ---------- Tests that spawn mpiexec internally ----------

PYARGS="-m coverage run --parallel-mode --rcfile=$PROJ_DIR/.coveragerc --data-file=$PROJ_DIR/.coverage"

run_phase "straight_tests.py (spawns mpiexec)" \
    coverage run --rcfile=.coveragerc mpisppy/tests/straight_tests.py --python-args="$PYARGS"

# ---------- Example-based tests ----------
# Use --source with absolute paths so both mpisppy and the example test
# harnesses (generic_tester.py, run_all.py, afew.py) are tracked.
EX_SRC="--source=$PROJ_DIR/mpisppy,$PROJ_DIR/examples"
EX_COV="coverage run $EX_SRC --data-file=$PROJ_DIR/.coverage --rcfile=$PROJ_DIR/.coveragerc"

run_phase "examples/afew.py $SOLVER_PERSISTENT" \
    bash -c "cd '$PROJ_DIR/examples' && $EX_COV afew.py '$SOLVER_PERSISTENT' '' --python-args='$PYARGS'"

run_phase "examples/run_all.py $SOLVER_PERSISTENT nouc" \
    bash -c "cd '$PROJ_DIR/examples' && $EX_COV run_all.py '$SOLVER_PERSISTENT' '' nouc --python-args='$PYARGS'"

run_phase "examples/run_all.py $SOLVER_DIRECT nouc" \
    bash -c "cd '$PROJ_DIR/examples' && $EX_COV run_all.py '$SOLVER_DIRECT' '' nouc --python-args='$PYARGS'"

run_phase "examples/generic_tester.py ${SOLVER}_direct nouc" \
    bash -c "cd '$PROJ_DIR/examples' && $EX_COV generic_tester.py '${SOLVER}_direct' '' nouc --python-args='$PYARGS'"

if has_module egret; then
    run_phase "examples/run_uc.py $SOLVER_PERSISTENT" \
        bash -c "cd '$PROJ_DIR/examples' && $EX_COV run_uc.py '$SOLVER_PERSISTENT' '' --python-args='$PYARGS'"

    run_phase "examples/run_uc_pr.py $SOLVER_PERSISTENT" \
        bash -c "cd '$PROJ_DIR/examples' && $EX_COV run_uc_pr.py '$SOLVER_PERSISTENT' '' --python-args='$PYARGS'"
else
    echo ""
    echo "=== skipping run_uc.py and run_uc_pr.py: egret not importable ==="
fi

# ---------- Optional tests (skip if deps missing) ----------

if has_module amplpy; then
    run_phase "test_agnostic (serial)" \
        coverage run --rcfile=.coveragerc mpisppy/tests/test_agnostic.py

    run_phase "afew_agnostic.py" \
        bash -c "cd '$PROJ_DIR/mpisppy/agnostic/examples' && coverage run --rcfile='$PROJ_DIR/.coveragerc' afew_agnostic.py --python-args='$PYARGS'"
else
    echo ""
    echo "=== SKIPPED: agnostic tests (amplpy not installed) ==="
fi

if has_module parapint; then
    run_phase "test_sc (serial)" \
        coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_sc.py -v

    run_phase "test_sc (mpiexec -np 3)" \
        mpiexec -np 3 coverage run --rcfile="$PROJ_DIR/.coveragerc" -m pytest mpisppy/tests/test_sc.py -v
else
    echo ""
    echo "=== SKIPPED: schur-complement tests (parapint not installed) ==="
fi

# ---------- FW-APH hub (--aphfw-hub) ----------
# CI's aphfw-highs job builds aphfw_cpp for HiGHS and runs this with
# MPISPPY_APHFW_TEST_SOLVER=appsi_highs.  Here it runs against whatever
# aphfw_cpp is installed (built for any solver), with $SOLVER on the Python
# side unless MPISPPY_APHFW_TEST_SOLVER is already set.
if has_module aphfw_cpp; then
    run_phase "test_aphfw_hub (spawns mpiexec)" \
        env MPISPPY_APHFW_TEST_SOLVER="${MPISPPY_APHFW_TEST_SOLVER:-$SOLVER}" \
        coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_aphfw_hub.py -v
else
    echo ""
    echo "=== SKIPPED: FW-APH hub tests (aphfw_cpp not built) ==="
fi

# ---------- Lagrangian spoke that solves in C++ (--lagrangian-dispatch) ----------
# Also in CI's aphfw-highs job.  The solver must be the one that
# mpisppy_dispatch was built for.
if has_module mpisppy_dispatch; then
    run_phase "test_dispatch_lagrangian (spawns mpiexec)" \
        env MPISPPY_APHFW_TEST_SOLVER="${MPISPPY_APHFW_TEST_SOLVER:-$SOLVER}" \
        coverage run --rcfile=.coveragerc -m pytest mpisppy/tests/test_dispatch_lagrangian.py -v
else
    echo ""
    echo "=== SKIPPED: Lagrangian dispatch tests (mpisppy_dispatch not built) ==="
fi

# ---------- Combine and report ----------

echo ""
echo "=== Combining and reporting ==="
coverage combine --rcfile=.coveragerc
coverage report --rcfile=.coveragerc --include='mpisppy/*,examples/*.py' --show-missing | head -150
coverage html --rcfile=.coveragerc --include='mpisppy/*,examples/*.py'

echo ""
echo "HTML report: file://$PROJ_DIR/htmlcov/index.html"
