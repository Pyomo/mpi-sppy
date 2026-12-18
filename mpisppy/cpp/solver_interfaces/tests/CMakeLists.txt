###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# Tests of the solver layer itself, for the solver this build is for.
# Added by ../CMakeLists.txt with -DAPHFW_BUILD_TESTS=ON; GoogleTest comes
# from the top-level CMakeLists.txt.

foreach(_solver GUROBI CPLEX XPRESS HIGHS)
    if(USE_${_solver})
        string(TOLOWER ${_solver} _lower)
        set(_solver_target solver_${_lower})
    endif()
endforeach()

add_executable(solver_layer_test test_solver_layer.cpp)
target_link_libraries(solver_layer_test PRIVATE ${_solver_target} GTest::gtest_main)

include(GoogleTest)
# The tests read data/ and any debug file would be written here.
gtest_discover_tests(
    solver_layer_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
    DISCOVERY_TIMEOUT 60
)
