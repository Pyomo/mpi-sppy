###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# Tests of the dispatcher with stand-in models.  Every test runs on all the
# ranks of one mpiexec, so ctest sees each rank count as one test; a failure
# on any rank makes mpiexec fail.
add_executable(dispatcher_test test_dispatcher.cpp)
target_link_libraries(dispatcher_test PRIVATE dispatch_core GTest::gtest)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "The dispatcher's tests need mpiexec")
endif()

# For containers that run as root and runners with fewer slots than ranks; see
# diag_nperp_multirank_no_deadlock in aphfw/tests/CMakeLists.txt.
set(_mpi_env "OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")

foreach(_ranks 1 4 8)
    add_test(
        NAME dispatcher_${_ranks}_ranks
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:dispatcher_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dispatcher_${_ranks}_ranks PROPERTIES
        TIMEOUT 120 PROCESSORS ${_ranks} ENVIRONMENT "${_mpi_env}")
endforeach()

# The solver models, without the dispatcher.
add_executable(solver_slot_test test_solver_slot.cpp)
target_link_libraries(solver_slot_test PRIVATE dispatch_solver GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(solver_slot_test DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 120)

add_test(
    NAME dispatcher_bindings
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=$<TARGET_FILE_DIR:mpisppy_dispatch>
            ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
            ${Python3_EXECUTABLE} -m mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/bindings_dispatch.py)
set_tests_properties(dispatcher_bindings PROPERTIES
    TIMEOUT 120 PROCESSORS 4 ENVIRONMENT "${_mpi_env}")
