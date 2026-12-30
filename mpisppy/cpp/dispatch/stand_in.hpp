///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef DISPATCH_STAND_IN_HPP
#define DISPATCH_STAND_IN_HPP

// For tests of the dispatcher: models that need no files and no solver.  A
// solve sleeps for a given time, and its bound depends on everything the
// dispatcher is supposed to bring to it, so a wrong W or a lost record shows
// in the value of the pass.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "model_slot.hpp"

namespace dispatch {

struct StandInOptions {
  int nonants = 2;
  int vars = 3;
  int mipStartsKept = 1;     // what the dispatcher was told
  double probability = 1.0;   // of every subproblem
  // Sizes, probability and bound depend on the number at the end of the name.
  bool varied = false;
  double loadSeconds = 0.0;
  double solveSeconds = 0.0;  // for a subproblem that is not in secondsOf
  // solve times of a subproblem by write_id, starting over at the end
  std::map<std::string, std::vector<double>> secondsOf;
  std::set<std::string> fails;      // solve() throws
  std::set<std::string> stopsWithNoBound;
  bool stopsOnlyByInterrupt = false;  // a solve does not look at the abort flag

  int number(const std::string& name) const {
    return varied ? std::stoi(name.substr(name.find_first_of("0123456789"))) : 0;
  }
  int nonantsOf(const std::string& name) const { return nonants + number(name) % 3; }
  int varsOf(const std::string& name) const {
    return nonantsOf(name) + vars - nonants + number(name) % 2;
  }
  double probabilityOf(const std::string& name) const {
    return probability * (1 + number(name) % 4);
  }
  double boundOf(const std::string& name) const { return 7.0 * number(name); }
};

class StandInSlot : public ModelSlot {
public:
  explicit StandInSlot(std::shared_ptr<const StandInOptions> options)
      : options_(std::move(options)) {}

  ModelInfo load(const std::string&, const std::string& name) override {
    std::this_thread::sleep_for(std::chrono::duration<double>(options_->loadSeconds));
    name_ = name;
    return {options_->nonantsOf(name), options_->varsOf(name), options_->probabilityOf(name)};
  }

  // The bound is boundOf(name) + sum(W) + sum(lb) + 2 sum(ub) + the number of solves of this
  // subproblem before this one, which is what its last incumbent says.
  SolveOutcome solve(const SolveInput& input, const std::atomic<bool>& abort) override {
    using clock = std::chrono::steady_clock;
    interrupted_.store(false);
    const auto end = clock::now() + std::chrono::duration_cast<clock::duration>(
                                        std::chrono::duration<double>(seconds(input.writeId)));
    SolveOutcome outcome;
    while (true) {
      if (options_->stopsOnlyByInterrupt ? interrupted_.load() : abort.load()) {
        outcome.status = SolveStatus::interrupted;
        return outcome;
      }
      const auto left = end - clock::now();
      if (left <= clock::duration::zero()) break;
      std::this_thread::sleep_for(
          std::min<clock::duration>(left, std::chrono::milliseconds(1)));
    }
    if (options_->fails.count(name_)) throw std::runtime_error("told to fail");
    if (options_->stopsWithNoBound.count(name_)) {
      outcome.status = SolveStatus::stopped;
      outcome.bound = -std::numeric_limits<double>::infinity();
      return outcome;
    }
    double before = 0.0;
    if (!input.starts.empty()) before = input.starts[0].at(0);
    const int expected = std::min(static_cast<int>(before), options_->mipStartsKept);
    if (static_cast<int>(input.starts.size()) != expected) {
      throw std::runtime_error("wrong number of earlier incumbents");
    }
    for (size_t k = 0; k < input.starts.size(); ++k) {
      const std::vector<double>& x = input.starts[k];
      if (static_cast<int>(x.size()) != options_->varsOf(name_) ||
          !std::all_of(x.begin(), x.end(),
                       [&](double v) { return v == before - static_cast<double>(k); })) {
        throw std::runtime_error("wrong earlier incumbent");
      }
    }
    outcome.status = SolveStatus::finished;
    outcome.bound = before + options_->boundOf(name_);
    for (int i = 0; i < options_->nonantsOf(name_); ++i) {
      outcome.bound += input.W.at(i) + input.lb.at(i) + 2.0 * input.ub.at(i);
    }
    outcome.incumbent.assign(options_->varsOf(name_), before + 1.0);
    return outcome;
  }

  void interrupt() override { interrupted_.store(true); }

private:
  double seconds(long long writeId) const {
    auto it = options_->secondsOf.find(name_);
    if (it == options_->secondsOf.end() || it->second.empty()) return options_->solveSeconds;
    return it->second[static_cast<size_t>(writeId) % it->second.size()];
  }

  std::shared_ptr<const StandInOptions> options_;
  std::string name_;
  std::atomic<bool> interrupted_{false};
};

class StandInBackend : public Backend {
public:
  explicit StandInBackend(StandInOptions options)
      : options_(std::make_shared<const StandInOptions>(std::move(options))) {}
  std::unique_ptr<ModelSlot> makeSlot() override {
    return std::make_unique<StandInSlot>(options_);
  }

private:
  std::shared_ptr<const StandInOptions> options_;
};

}  // namespace dispatch

#endif  // DISPATCH_STAND_IN_HPP
