///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef MPI4PY_COMM_HPP
#define MPI4PY_COMM_HPP

// For the pybind11 modules: take a communicator from mpi4py.

#include <mpi.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <type_traits>

// Convert a Python mpi4py communicator handle to MPI_Comm.
// mpi4py._handleof(comm) returns an integer: the address of the
// ompi_communicator_t for Open MPI, where MPI_Comm is a pointer, or the
// integer handle itself for MPICH and its derivatives, where MPI_Comm is an
// int.  The cast has to match.
template <typename Comm>
inline Comm handle_to_comm(std::uintptr_t handle)
{
    if constexpr (std::is_pointer_v<Comm>)
        return reinterpret_cast<Comm>(handle);
    else
        return static_cast<Comm>(handle);
}

inline MPI_Comm py_comm_to_mpi(pybind11::handle py_comm)
{
    pybind11::module_ mpi4py = pybind11::module_::import("mpi4py.MPI");
    pybind11::object handle = mpi4py.attr("_handleof")(py_comm);
    return handle_to_comm<MPI_Comm>(handle.cast<std::uintptr_t>());
}

#endif  // MPI4PY_COMM_HPP
