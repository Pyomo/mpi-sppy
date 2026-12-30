///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef DISPATCH_MODEL_SLOT_HPP
#define DISPATCH_MODEL_SLOT_HPP

// What the dispatcher needs from whatever solves a subproblem.  The
// dispatcher has a fixed set of slots, made once; a slot holds one model at a
// time and can be loaded with another.  In a real run a slot is a solver
// model (and its environment); in the tests it is a stand-in that sleeps.

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace dispatch {

// Read from a subproblem's files when it is loaded.
struct ModelInfo {
  int nonants = 0;
  int vars = 0;
  double probability = 0.0;
};

enum class SolveStatus {
  finished,     // solved to the solver's gap
  stopped,      // stopped by a solver limit, with or without an incumbent
  interrupted,  // stopped by the abort flag; nothing in the outcome is used
  failed        // no usable result; message says why
};

struct SolveInput {
  long long writeId = 0;
  bool useW = false;
  std::vector<double> W, lb, ub;             // in the order of the nonants
  std::vector<std::vector<double>> starts;   // earlier incumbents, newest first
};

struct SolveOutcome {
  SolveStatus status = SolveStatus::failed;
  double bound = 0.0;             // infinite if the solver has none
  double objective = 0.0;         // of the incumbent, if there is one
  std::vector<double> incumbent;  // all variables; empty if there is none
  std::string message;
};

// load() and solve() are called by one worker thread at a time, not always the
// same one.  interrupt() is called by the dispatching thread while they run,
// perhaps many times, and perhaps just before or just after a solve; abort is
// set before it is called, and solve() must return soon after that.
class ModelSlot {
public:
  virtual ~ModelSlot() = default;
  virtual ModelInfo load(const std::string& filePrefix, const std::string& name) = 0;
  virtual SolveOutcome solve(const SolveInput& input, const std::atomic<bool>& abort) = 0;
  virtual void interrupt() = 0;
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual std::unique_ptr<ModelSlot> makeSlot() = 0;
};

}  // namespace dispatch

#endif  // DISPATCH_MODEL_SLOT_HPP
