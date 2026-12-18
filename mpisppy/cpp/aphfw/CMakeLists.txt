###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# FW-APH: the controller library (FWAPH/), the aphfw_cpp module (python/),
# and, with -DAPHFW_BUILD_TESTS=ON, the standalone driver main_aph_<solver>
# and the C++ tests (tests/).
add_subdirectory(FWAPH)
add_subdirectory(python)

if(APHFW_BUILD_TESTS)
    foreach(_solver GUROBI CPLEX XPRESS HIGHS)
        if(USE_${_solver})
            string(TOLOWER ${_solver} _lower)
            set(APHFW_CORE_TARGET aph_core_${_lower})
            set(APHFW_MAIN_TARGET main_aph_${_lower})
            add_executable(${APHFW_MAIN_TARGET} FWAPH/FWAPH_main.cpp)
            target_compile_definitions(${APHFW_MAIN_TARGET} PRIVATE USE_${_solver})
            if(NODEBUGPRINT)
                target_compile_definitions(${APHFW_MAIN_TARGET} PRIVATE NODEBUGPRINT)
            endif()
            target_link_libraries(${APHFW_MAIN_TARGET} PRIVATE
                ${APHFW_CORE_TARGET} solver_${_lower})
        endif()
    endforeach()
    if(TARGET GUROBI::cxx AND TARGET GUROBI::core)
        target_link_options(${APHFW_MAIN_TARGET} PRIVATE -Wl,--no-as-needed)
        target_link_libraries(${APHFW_MAIN_TARGET} PRIVATE GUROBI::cxx GUROBI::core)
    endif()
    if(TARGET MPI::MPI_CXX)
        target_link_libraries(${APHFW_MAIN_TARGET} PRIVATE MPI::MPI_CXX)
    endif()
    add_subdirectory(tests)
endif()
