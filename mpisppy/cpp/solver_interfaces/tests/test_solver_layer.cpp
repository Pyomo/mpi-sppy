///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
// The solver-layer options a caller other than FW-APH asks for, in whichever
// solver this build is for: solves stopped by a limit (setAcceptLimitStops),
// how a solve ended (lastSolveEnd), the W-only objective update
// (updateNonantLinearObjective), no debug files (setWriteDebugFiles), and,
// for Gurobi, an environment the caller supplies.
//
// Fixtures, in data/:
//   knapsack    a strongly correlated binary knapsack, optimum -1022
//   split       a market split instance (three equality rows over 20
//               binaries, with a planted solution), optimum 144, made by
//               make_split.py 20 3 1: no trivial point and no rounding of
//               the root LP is feasible, so a solve stopped after the root
//               with heuristics off has a bound and no incumbent
//   scen0       min X1 + 4 X2 + 9 X3 s.t. X1 + X2 + X3 >= 1, all binary,
//               optimum 1; X1, X2, X3 are the nonants
//   infeasible  X1 + X2 >= 3 with both at most 1

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(USE_GUROBI)
#include "solver_interfaces/gurobi/gurobi_interface.hpp"
#elif defined(USE_CPLEX)
#include "solver_interfaces/cplex/cplex_interface.hpp"
#elif defined(USE_XPRESS)
#include <xprs.h>
#include "solver_interfaces/xpress/xpress_interface.hpp"
#elif defined(USE_HIGHS)
#include "solver_interfaces/highs/highs_interface.hpp"
#endif

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kKnapsackOptimum = -1022.0;
const double kSplitOptimum = 144.0;

// The interface for this build, with the settings the tests need: a stop at
// the root with no heuristics (so no incumbent), and a time limit of zero.
#if defined(USE_GUROBI)
class Probe : public GurobiInterface {
public:
  using GurobiInterface::GurobiInterface;
  void quiet() { model->set(GRB_IntParam_OutputFlag, 0); }
  void stopAtRoot() {
    model->set(GRB_IntParam_Presolve, 0);
    model->set(GRB_DoubleParam_Heuristics, 0.0);
    model->set(GRB_IntParam_Cuts, 0);
    model->set(GRB_DoubleParam_NodeLimit, 0.0);
  }
  void stopAtOnce() {
    model->set(GRB_IntParam_Presolve, 0);
    model->set(GRB_DoubleParam_Heuristics, 0.0);
    model->set(GRB_DoubleParam_TimeLimit, 0.0);
  }
  const GRBEnv& modelEnv() const { return *env_; }
  int modelSeed() { return model->getEnv().get(GRB_IntParam_Seed); }
};
#elif defined(USE_CPLEX)
class Probe : public CPLEXInterface {
public:
  Probe(const std::string& name, const std::string& log) : CPLEXInterface(name, log) {}
  void quiet() {}
  void noHeuristics() {
    cplex.setParam(IloCplex::Param::Preprocessing::Presolve, IloFalse);
    cplex.setParam(IloCplex::Param::MIP::Strategy::HeuristicFreq, -1);
    cplex.setParam(IloCplex::Param::MIP::Strategy::FPHeur, -1);
    cplex.setParam(IloCplex::Param::MIP::Strategy::RINSHeur, -1);
    cplex.setParam(IloCplex::Param::MIP::Strategy::HeuristicEffort, 0.0);
    cplex.setParam(IloCplex::Param::MIP::Limits::CutPasses, -1);
  }
  void stopAtRoot() {
    noHeuristics();
    cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 0);
  }
  void stopAtOnce() {
    noHeuristics();
    cplex.setParam(IloCplex::Param::TimeLimit, 0.0);
  }
};
#elif defined(USE_XPRESS)
class Probe : public XpressInterface {
public:
  using XpressInterface::XpressInterface;
  void quiet() {}
  void noHeuristics() {
    setXpressIntControl(XPRS_PRESOLVE, 0);
    setXpressIntControl(XPRS_HEUREMPHASIS, 0);
    setXpressIntControl(XPRS_CUTSTRATEGY, 0);
  }
  void stopAtRoot() {
    noHeuristics();
    setXpressIntControl(XPRS_MAXNODE, 0);
  }
  void stopAtOnce() {
    noHeuristics();
    setXpressDblControl(XPRS_TIMELIMIT, 1e-9);
  }
};
#elif defined(USE_HIGHS)
class Probe : public HiGHSInterface {
public:
  using HiGHSInterface::HiGHSInterface;
  void quiet() {}
  void noHeuristics() {
    highs_->setOptionValue("presolve", std::string("off"));
    highs_->setOptionValue("mip_heuristic_effort", 0.0);
  }
  // a node limit of 0 stops HiGHS before its root LP
  void stopAtRoot() {
    noHeuristics();
    highs_->setOptionValue("mip_max_nodes", 1);
  }
  void stopAtOnce() {
    noHeuristics();
    highs_->setOptionValue("time_limit", 1e-9);
  }
};
#endif

std::unique_ptr<Probe> load(const std::string& name) {
  auto solver = std::make_unique<Probe>("data/" + name, "");
  solver->quiet();
  return solver;
}

std::string solveError(SolverInterface& solver) {
  try {
    solver.solve();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

}  // namespace

// ---------------------------------------------------------------- limit stops

TEST(SolverLayer, OptimalSolveSaysSo) {
  auto solver = load("knapsack");
  const objAndBnd r = solver->solve();
  EXPECT_NEAR(r.obj, kKnapsackOptimum, 1e-6);
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::optimal);
  EXPECT_TRUE(solver->lastSolveHasIncumbent());
}

// Without the option a MIP stopped with no incumbent is an error, as before.
TEST(SolverLayer, StopWithoutIncumbentThrowsByDefault) {
  auto solver = load("split");
  solver->stopAtRoot();
  EXPECT_FALSE(solver->acceptsLimitStops());
  EXPECT_NE(solveError(*solver), "");
}

// With the option, a MIP stopped at the root with no incumbent gives the
// root's bound: finite and no better than the optimum.
TEST(SolverLayer, StopWithoutIncumbentGivesBoundWhenAsked) {
  auto solver = load("split");
  solver->stopAtRoot();
  solver->setAcceptLimitStops(true);
  const objAndBnd r = solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
  EXPECT_FALSE(solver->lastSolveHasIncumbent());
  EXPECT_EQ(r.obj, kInf);
  EXPECT_TRUE(std::isfinite(r.bnd)) << r.bnd;
  EXPECT_LE(r.bnd, kSplitOptimum + 1e-6);
}

// Stopped before it has anything: no incumbent, and a bound that is either
// minus infinity or valid; never a solver's stand-in for infinity.
TEST(SolverLayer, StopAtOnceGivesNoFalseBound) {
  auto solver = load("split");
  solver->stopAtOnce();
  solver->setAcceptLimitStops(true);
  const objAndBnd r = solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
  if (!solver->lastSolveHasIncumbent()) {
    EXPECT_EQ(r.obj, kInf);
  }
  EXPECT_TRUE(r.bnd == -kInf || (std::isfinite(r.bnd) && r.bnd > -1e19 &&
                                 r.bnd <= kSplitOptimum + 1e-6))
      << r.bnd;
}

// The option does not make an infeasible model a result.
TEST(SolverLayer, InfeasibleStillThrowsWhenAsked) {
  auto solver = load("infeasible");
  solver->setAcceptLimitStops(true);
  solver->setWriteDebugFiles(false);
  EXPECT_NE(solveError(*solver), "");
}

// ---------------------------------------------------------------- debug files

TEST(SolverLayer, NoDebugFilesWhenAskedNot) {
  namespace fs = std::filesystem;
  for (const char* f : {"model.ilp", "numeric_debug.lp", "xpress_unsolved_infeasible.lp"}) {
    fs::remove(f);
  }
  auto solver = load("infeasible");
  EXPECT_TRUE(solver->writesDebugFiles());
  solver->setWriteDebugFiles(false);
  EXPECT_NE(solveError(*solver), "");
  EXPECT_FALSE(fs::exists("model.ilp"));
  EXPECT_FALSE(fs::exists("numeric_debug.lp"));
  EXPECT_FALSE(fs::exists("xpress_unsolved_infeasible.lp"));
}

// ---------------------------------------------------------- W-only update

class LinearUpdate : public ::testing::Test {
protected:
  LinearUpdate() : W(3, 0.0), z(3, 0.0) {}
  // A model with W attached and on, and the objective built for W.
  std::unique_ptr<Probe> built(const std::vector<double>& w) {
    auto solver = load("scen0");
    W = w;
    solver->attach_W(W);
    solver->attach_z(z);
    solver->set_rho(std::vector<double>(3, 1.0));
    solver->set_WOn(true);
    solver->fullObjectiveRebuild();
    return solver;
  }
  std::vector<double> W, z;
};

// Changing W and calling the update gives what a full rebuild at that W
// gives.  W = (10, 0, 0) makes X2 the cheapest choice, (10, 10, 0) X3.
TEST_F(LinearUpdate, MatchesFullRebuild) {
  auto solver = built({0.0, 0.0, 0.0});
  EXPECT_NEAR(solver->solve().obj, 1.0, 1e-9);

  for (const std::vector<double>& w : {std::vector<double>{10.0, 0.0, 0.0},
                                       std::vector<double>{10.0, 10.0, 0.0},
                                       std::vector<double>{-2.0, 0.5, 0.0}}) {
    W = w;  // solver holds a pointer to W
    solver->updateNonantLinearObjective();
    const objAndBnd updated = solver->solve();

    auto fresh = built(w);
    const objAndBnd rebuilt = fresh->solve();

    EXPECT_NEAR(updated.obj, rebuilt.obj, 1e-9) << "W = " << w[0] << "," << w[1];
    std::vector<double> xu(3), xr(3);
    solver->extractNonantSolution(xu);
    fresh->extractNonantSolution(xr);
    EXPECT_EQ(xu, xr);
  }
}

TEST_F(LinearUpdate, RefusedBeforeTheObjectiveIsBuilt) {
  auto solver = load("scen0");
  solver->attach_W(W);
  solver->set_WOn(true);
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
}

TEST_F(LinearUpdate, RefusedAfterRhoChanges) {
  auto solver = built({0.0, 0.0, 0.0});
  solver->set_rho(std::vector<double>(3, 2.0));
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
  solver->fullObjectiveRebuild();
  EXPECT_NO_THROW(solver->updateNonantLinearObjective());
}

TEST_F(LinearUpdate, RefusedAfterProxIsTurnedOn) {
  auto solver = built({0.0, 0.0, 0.0});
  solver->set_proxOn(true);
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
}

// ------------------------------------------------- Gurobi: shared environment

#if defined(USE_GUROBI)
// Two models loaded one after the other into one environment the caller
// owns: each lives in that environment, takes its settings, and solves.
TEST(GurobiSharedEnv, ModelsLoadedInTurnUseTheCallersEnvironment) {
  GRBEnv env(true);
  env.set(GRB_IntParam_OutputFlag, 0);
  env.set(GRB_IntParam_Seed, 7);
  env.start();
  {
    Probe first("data/knapsack", env);
    EXPECT_EQ(&first.modelEnv(), &env);
    EXPECT_EQ(first.modelSeed(), 7);
    EXPECT_NEAR(first.solve().obj, kKnapsackOptimum, 1e-6);
  }
  {
    Probe second("data/scen0", env);
    EXPECT_EQ(&second.modelEnv(), &env);
    EXPECT_NEAR(second.solve().obj, 1.0, 1e-9);
  }
  // the environment is still the caller's, and still usable
  Probe third("data/scen0", env);
  EXPECT_NEAR(third.solve().obj, 1.0, 1e-9);
}
#endif
