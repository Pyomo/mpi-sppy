///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef DISPATCH_PASS_KIND_HPP
#define DISPATCH_PASS_KIND_HPP

// What differs between passes that compute different things.  Claims, steals,
// windows, threads and the kill signal are the same for all of them.

#include <cmath>
#include <optional>
#include <string>

#include "model_slot.hpp"

namespace dispatch {

struct PassKind {
  std::string name;
  bool usesW = false;
  // What a solve adds to the pass's value (before its probability), or
  // nothing if the solve has no usable value.  Called only for solves that
  // finished or were stopped by a limit.
  std::optional<double> (*contribution)(const SolveOutcome&) = nullptr;
};

// The Lagrangian bound: W on, and each solve adds its best bound, with or
// without an incumbent.
inline const PassKind lagrangianPass{
    "lagrangian", true, [](const SolveOutcome& outcome) -> std::optional<double> {
      if (!std::isfinite(outcome.bound)) return std::nullopt;
      return outcome.bound;
    }};

}  // namespace dispatch

#endif  // DISPATCH_PASS_KIND_HPP
