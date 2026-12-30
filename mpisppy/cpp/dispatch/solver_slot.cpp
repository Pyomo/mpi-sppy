///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#include "solver_slot.hpp"

#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>

#if (defined(USE_GUROBI) + defined(USE_CPLEX) + defined(USE_XPRESS) + defined(USE_HIGHS)) != 1
#error "Exactly one of USE_GUROBI, USE_CPLEX, USE_XPRESS or USE_HIGHS must be defined."
#endif

#if defined(USE_GUROBI)
#include "solver_interfaces/gurobi/gurobi_interface.hpp"
#elif defined(USE_CPLEX)
#include "solver_interfaces/cplex/cplex_interface.hpp"
#elif defined(USE_XPRESS)
#include "solver_interfaces/xpress/xpress_interface.hpp"
#else
#include "solver_interfaces/highs/highs_interface.hpp"
#endif

namespace dispatch {

#if defined(USE_GUROBI)
const char* const solverName = "gurobi";
#elif defined(USE_CPLEX)
const char* const solverName = "cplex";
#elif defined(USE_XPRESS)
const char* const solverName = "xpress";
#else
const char* const solverName = "highs";
#endif

void SolverOptions::warnNotTaken(const std::string& name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (warned_.insert(name).second) {
    std::cerr << "WARNING: --lagrangian-dispatch ignores the " << solverName << " option '"
              << name << "'" << std::endl;
  }
}

namespace {

// The Gurobi and CPLEX exceptions are not std::exceptions.
template <typename F>
auto withStdExceptions(F&& f) {
#if defined(USE_GUROBI)
  try {
    return f();
  } catch (const GRBException& e) {
    throw std::runtime_error("Gurobi: " + e.getMessage());
  }
#elif defined(USE_CPLEX)
  try {
    return f();
  } catch (const IloException& e) {
    throw std::runtime_error(std::string("CPLEX: ") + e.getMessage());
  }
#else
  return f();
#endif
}

#if defined(USE_GUROBI)
// The environment of one slot, made once and used by each model it loads.
class ModelMaker {
public:
  ModelMaker() : env_(true) {
    env_.set(GRB_IntParam_OutputFlag, 0);
    env_.start();
  }
  std::unique_ptr<SolverInterface> operator()(const std::string& filePrefix) {
    return std::make_unique<GurobiInterface>(filePrefix, env_);
  }

private:
  GRBEnv env_;
};
#else
class ModelMaker {
public:
  std::unique_ptr<SolverInterface> operator()(const std::string& filePrefix) {
    const std::string noLog = "/dev/null";
#if defined(USE_CPLEX)
    return std::make_unique<CPLEXInterface>(filePrefix, noLog);
#elif defined(USE_XPRESS)
    return std::make_unique<XpressInterface>(filePrefix, noLog);
#else
    return std::make_unique<HiGHSInterface>(filePrefix, noLog);
#endif
  }
};
#endif

#if defined(USE_CPLEX)
// A CPLEX model keeps all its earlier solutions as starts, which on sslp was
// better than one saved solution, so it is given saved ones only if they are
// not its own.
constexpr bool keepsItsSolutions = true;
#else
constexpr bool keepsItsSolutions = false;
#endif

class SolverSlot : public ModelSlot {
public:
  explicit SolverSlot(std::shared_ptr<const SolverOptions> options)
      : options_(std::move(options)) {}

  ModelInfo load(const std::string& filePrefix, const std::string&) override {
    return withStdExceptions([&] { return loadModel(filePrefix); });
  }

  SolveOutcome solve(const SolveInput& input, const std::atomic<bool>& abort) override {
    return withStdExceptions([&] { return solveModel(input, abort); });
  }

  // During a load there is nothing to stop; the solve after it sees the flag.
  void interrupt() override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (model_) model_->interruptSolve();
  }

private:
  ModelInfo loadModel(const std::string& filePrefix) {
    replaceModel(nullptr);  // first, so two models are never in memory
    auto model = makeModel_(filePrefix);
    model->setAcceptLimitStops(true);
    model->setWriteDebugFiles(false);
    model->captureInitialBounds();
    fileLb_ = model->getNonantLowerBounds();
    fileUb_ = model->getNonantUpperBounds();
    W_ = model->createZerosToMatchNonants();
    model->attach_W(W_);
    model->set_WOn(true);
    model->fullObjectiveRebuild();
    lastIncumbent_.clear();
    const ModelInfo info{model->getTotalNonantCount(),
                         static_cast<int>(model->get_fullC_const().size()),
                         model->getProbability()};
    applyOptions(*model);
    replaceModel(std::move(model));
    return info;
  }

  SolveOutcome solveModel(const SolveInput& input, const std::atomic<bool>& abort) {
    SolverInterface& model = *model_;
    if (!input.useW) {
      throw std::logic_error("a pass with W off is not implemented for solver models");
    }
    if (optionsVersion_ != options_->version()) applyOptions(model);
    if (input.W.size() != W_.size()) throw std::invalid_argument("wrong size of W");
    std::copy(input.W.begin(), input.W.end(), W_.begin());
    model.updateNonantLinearObjective();

    // The caller may know tighter bounds than the file has, and may not know
    // the file's.
    std::vector<double> lb(fileLb_), ub(fileUb_);
    for (size_t i = 0; i < lb.size(); ++i) {
      lb[i] = std::max(lb[i], input.lb.at(i));
      ub[i] = std::min(ub[i], input.ub.at(i));
    }
    model.setNonantBounds(lb, ub);
    if (!input.starts.empty() &&
        !(keepsItsSolutions && input.starts[0] == lastIncumbent_)) {
      model.setStarts(input.starts);
    }

    model.attachAbortFlag(&abort);
    const objAndBnd result = model.solve();
    SolveOutcome outcome;
    switch (model.lastSolveEnd()) {
      case SolveEnd::optimal:
        outcome.status = SolveStatus::finished;
        break;
      case SolveEnd::limit:
        outcome.status = SolveStatus::stopped;
        break;
      case SolveEnd::interrupted:
        outcome.status = SolveStatus::interrupted;
        return outcome;
      default:
        outcome.status = SolveStatus::failed;
        outcome.message = "the solver stopped with neither an optimum nor a limit";
        return outcome;
    }
    outcome.bound = result.bnd;
    outcome.objective = result.obj;
    if (model.lastSolveHasIncumbent()) {
      outcome.incumbent = model.copyEntireSolution();
      if constexpr (keepsItsSolutions) lastIncumbent_ = outcome.incumbent;
    }
    return outcome;
  }

  void replaceModel(std::unique_ptr<SolverInterface> model) {
    std::lock_guard<std::mutex> lock(mutex_);
    model_ = std::move(model);
  }
  void applyOptions(SolverInterface& model) {
    for (const auto& [name, value] : options_->values()) {
      if (!model.setOptionByName(name, value)) options_->warnNotTaken(name);
    }
    optionsVersion_ = options_->version();
  }

  std::shared_ptr<const SolverOptions> options_;
  ModelMaker makeModel_;                    // outlives model_
  std::vector<double> W_;                   // the model keeps a pointer to it
  std::mutex mutex_;                        // of the pointer, against interrupt()
  std::unique_ptr<SolverInterface> model_;
  int optionsVersion_ = -1;
  std::vector<double> fileLb_, fileUb_, lastIncumbent_;
};

}  // namespace

std::unique_ptr<ModelSlot> SolverBackend::makeSlot() {
  return withStdExceptions([&]() -> std::unique_ptr<ModelSlot> {
    return std::make_unique<SolverSlot>(options_);
  });
}

}  // namespace dispatch
