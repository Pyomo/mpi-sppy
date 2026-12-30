###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# Standalone build of mpi-sppy's compiled Python modules: aphfw_cpp (the FW-APH
# hub) and mpisppy_dispatch (a dispatcher for cylinders other than that hub).
#
# By default it builds just the modules and the static libraries they link,
# which is what pip builds. With -DAPHFW_BUILD_TESTS=ON it also builds the
# standalone driver main_aph_<solver> and the C++ tests (the tests/
# directories), which ctest then runs:
#
#   cmake -S mpisppy/cpp -B build -DUSE_GUROBI=ON -DGUROBI_HOME=... \
#         -DCMAKE_CXX_COMPILER=mpicxx -Dpybind11_DIR=... -DAPHFW_BUILD_TESTS=ON
#   cmake --build build --parallel
#   ctest --test-dir build --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(aphfw_cpp LANGUAGES CXX)

# AphfwSettings.cmake turns USE_GUROBI on by default, which suits aph-fw's own
# build but would make a pip build of this directory quietly assume Gurobi.
# Here the solver has to be named: at least one USE_* given, and any not given
# is turned off, so -DUSE_CPLEX=ON alone is enough.
set(_named_solvers "")
foreach(_solver GUROBI CPLEX XPRESS HIGHS)
    if(DEFINED CACHE{USE_${_solver}})
        if(USE_${_solver})
            list(APPEND _named_solvers ${_solver})
        endif()
    else()
        set(USE_${_solver} OFF CACHE BOOL "Build the ${_solver}-backed module")
    endif()
endforeach()
if(NOT _named_solvers)
    message(FATAL_ERROR
        "Name the solver to build for: one of -DUSE_GUROBI=ON, -DUSE_CPLEX=ON, "
        "-DUSE_XPRESS=ON or -DUSE_HIGHS=ON (with pip: -C cmake.define.USE_GUROBI=ON, "
        "etc.), together with its home (GUROBI_HOME, CPLEX_ROOT, XPRESS_HOME or "
        "HIGHS_HOME).  "
        "Or let python -m mpisppy.cpp.build choose and check it.")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/AphfwSettings.cmake)

option(APHFW_BUILD_TESTS "Build the standalone driver and the C++ tests" OFF)
if(APHFW_BUILD_TESTS)
    # here, not in aphfw/: ctest looks for its test file in the build root
    enable_testing()
    # GoogleTest, for the tests in the tests/ directories
    include(FetchContent)
    FetchContent_Declare(
      googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG        v1.15.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

add_subdirectory(utils)
add_subdirectory(solver_interfaces)
add_subdirectory(aphfw)
add_subdirectory(dispatch)
