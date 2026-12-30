///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef DISPATCH_SOLVER_SLOT_HPP
#define DISPATCH_SOLVER_SLOT_HPP

// Slots that hold a model of the solver this build is for, read from MPS and
// nonant JSON files.

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "model_slot.hpp"

namespace dispatch {

extern const char* const solverName;  // "gurobi", "cplex", "xpress" or "highs"

// Solver options by the solver's own names.  Changed only between passes; a
// loaded model takes a change at its next solve.
class SolverOptions {
public:
  // An option set before and left out now keeps its value, as it does in the
  // models already loaded.
  void set(std::map<std::string, std::string> values) {
    values.merge(values_);  // adds only the names that values does not have
    values_ = std::move(values);
    ++version_;
  }
  const std::map<std::string, std::string>& values() const { return values_; }
  int version() const { return version_; }
  // Warn that the solver layer cannot pass this option on, once for each rank
  // and option.  Called by the worker threads.
  void warnNotTaken(const std::string& name) const;

private:
  mutable std::mutex mutex_;
  mutable std::set<std::string> warned_;
  std::map<std::string, std::string> values_;
  int version_ = 0;
};

class SolverBackend : public Backend {
public:
  explicit SolverBackend(std::shared_ptr<const SolverOptions> options)
      : options_(std::move(options)) {}
  std::unique_ptr<ModelSlot> makeSlot() override;

private:
  std::shared_ptr<const SolverOptions> options_;
};

}  // namespace dispatch

#endif  // DISPATCH_SOLVER_SLOT_HPP
