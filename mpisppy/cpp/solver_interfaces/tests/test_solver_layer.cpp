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
//   cover_lp    a covering LP (no integers) of four rows and six columns,
//               which takes more than one simplex iteration

#include <gtest/gtest.h>

#include <chrono>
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
#include "solver_interfaces/xpress/nl_xpress.hpp"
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
  // a continuous model stopped after one iteration
  void stopLP() {
    model->set(GRB_IntParam_Presolve, 0);
    model->set(GRB_IntParam_Method, GRB_METHOD_DUAL);
    model->set(GRB_DoubleParam_IterationLimit, 1.0);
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
  void stopLP() {
    cplex.setParam(IloCplex::Param::Preprocessing::Presolve, IloFalse);
    cplex.setParam(IloCplex::Param::RootAlgorithm, IloCplex::Dual);
    cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 1);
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
  // the same, with presolve left on
  void stopAtRootPresolved() {
    setXpressIntControl(XPRS_HEUREMPHASIS, 0);
    setXpressIntControl(XPRS_CUTSTRATEGY, 0);
    setXpressIntControl(XPRS_MAXNODE, 0);
  }
  void stopLP(int iterations = 1) {
    setXpressIntControl(XPRS_PRESOLVE, 0);
    setXpressIntControl(XPRS_LPITERLIMIT, iterations);
  }
#ifdef XPRS_STOP_WORKLIMIT
  void stopOnWork() {
    noHeuristics();
    setXpressDblControl(XPRS_WORKLIMIT, 1e-9);
  }
#endif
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
  void stopLP() {
    highs_->setOptionValue("presolve", std::string("off"));
    highs_->setOptionValue("simplex_iteration_limit", 1);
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

// A continuous solve stopped early has no bound: its objective is only that
// of the iterate it stopped at.
TEST(SolverLayer, StoppedContinuousSolveHasNoBound) {
  auto solver = load("cover_lp");
  solver->stopLP();
  solver->setAcceptLimitStops(true);
  const objAndBnd r = solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
  EXPECT_EQ(r.bnd, -kInf);
}

// A solver's stand-in for infinity is never returned as a bound, with or
// without an incumbent; without the option, what the solver says is returned.
TEST(SolverLayer, StandInForInfinityIsNotABound) {
  struct Open : Probe {
    using Probe::Probe;
    using Probe::endSolve;
  } solver("data/scen0", "");
  for (const double none : {-1e20, -1e40, -1e75, -1e100}) {
    solver.setAcceptLimitStops(false);
    EXPECT_EQ(solver.endSolve(SolveEnd::limit, true, 5.0, none).bnd, none);
    solver.setAcceptLimitStops(true);
    EXPECT_EQ(solver.endSolve(SolveEnd::limit, true, 5.0, none).bnd, -kInf);
  }
  EXPECT_EQ(solver.endSolve(SolveEnd::limit, true, 5.0, -1e9).bnd, -1e9);
}

// The end of a solve that worked is not left behind by one that throws.
TEST(SolverLayer, SolveThatThrowsLeavesNoResult) {
  auto solver = load("scen0");
  solver->setWriteDebugFiles(false);
  solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::optimal);
  solver->setNonantBounds(std::vector<double>(3, 0.0), std::vector<double>(3, 0.0));
  EXPECT_NE(solveError(*solver), "");
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::other);
  EXPECT_FALSE(solver->lastSolveHasIncumbent());
}

#if defined(USE_XPRESS) && defined(XPRS_STOP_WORKLIMIT)
TEST(SolverLayer, WorkLimitIsALimit) {
  auto solver = load("split");
  solver->stopOnWork();
  solver->setAcceptLimitStops(true);
  solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
}
#endif

#if defined(USE_XPRESS)
// Without the option, a continuous solve stopped before it has a solution is
// an error, as with HiGHS, and leaves neither zeros nor the last solve's point to be read.
TEST(SolverLayer, XpressStoppedLPWithNoSolutionThrows) {
  auto first = load("cover_lp");
  first->stopLP();
  EXPECT_NE(solveError(*first).find("no solution"), std::string::npos);
  EXPECT_FALSE(first->lastSolveHasIncumbent());
  EXPECT_THROW(first->copyEntireSolution(), std::runtime_error);
  EXPECT_FALSE(first->setStartAtCurrent());

  auto second = load("cover_lp");
  second->solve();
  EXPECT_NO_THROW(second->copyEntireSolution());
  // a new objective, so that the last basis is not already optimal
  const size_t n = second->getNonantDenseIndexesConst().size();
  std::vector<double> W(n), z(n, 0.0);
  for (size_t i = 0; i < n; ++i) W[i] = i % 2 ? 50.0 : -0.5;
  second->attach_W(W);
  second->attach_z(z);
  second->set_rho(std::vector<double>(n, 1.0));
  second->set_WOn(true);
  second->fullObjectiveRebuild();
  second->stopLP(0);
  EXPECT_NE(solveError(*second).find("no solution"), std::string::npos);
  EXPECT_THROW(second->copyEntireSolution(), std::runtime_error);
}

// A MIP stopped by a limit is still presolved, with fewer columns than the
// model, when its incumbent is read.  Fixing the nonants makes presolve drop
// columns; the start is the incumbent, so the whole point is known.
TEST(SolverLayer, XpressStoppedMIPGivesEveryColumn) {
  auto solver = load("split");
  solver->solve();
  const std::vector<double> x = solver->copyEntireSolution();
  std::vector<double> nonants(solver->getNonantDenseIndexesConst().size());
  solver->extractNonantSolution(nonants);
  EXPECT_TRUE(solver->setStartAtCurrent());
  solver->setNonantBounds(nonants, nonants);
  solver->stopAtRootPresolved();
  const objAndBnd r = solver->solve();
  ASSERT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
  EXPECT_NEAR(r.obj, kSplitOptimum, 1e-6);
  const std::vector<double> stopped = solver->copyEntireSolution();
  ASSERT_EQ(stopped.size(), x.size());
  for (size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(stopped[i], x[i], 1e-6) << i;
}

TEST(SolverLayer, XpressNLHasNoSolutionBeforeASolve) {
  XpressNL nl("data/scen0", "");
  EXPECT_THROW(nl.copyEntireSolution(), std::runtime_error);
  EXPECT_FALSE(nl.setStartAtCurrent());
}
#endif

// The option does not make an infeasible model a result.
TEST(SolverLayer, InfeasibleStillThrowsWhenAsked) {
  auto solver = load("infeasible");
  solver->setAcceptLimitStops(true);
  solver->setWriteDebugFiles(false);
  EXPECT_NE(solveError(*solver), "");
}

// ---------------------------------------------------------------- debug files

// One test, not two, because both halves use the same file: ctest may run
// tests at the same time.
TEST(SolverLayer, DebugFilesOnlyWhenWanted) {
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
#if defined(USE_GUROBI)
  // FW-APH relies on the files, so they are written unless asked not to.
  EXPECT_NE(solveError(*load("infeasible")), "");
  EXPECT_TRUE(fs::exists("model.ilp"));
  fs::remove("model.ilp");
#endif
}

// ---------------------------------------------------------- W-only update

class LinearUpdate : public ::testing::Test {
protected:
  LinearUpdate() : W(3, 0.0), z(3, 0.0) {}
  // A model with W attached and on, and the objective built for W.
  std::unique_ptr<Probe> built(const std::vector<double>& w,
                               const std::string& name = "scen0", bool prox = false) {
    auto solver = load(name);
    W = w;
    z.resize(w.size(), 0.0);
    solver->attach_W(W);
    solver->attach_z(z);
    solver->set_rho(std::vector<double>(w.size(), 1.0));
    solver->set_WOn(true);
    if (prox) solver->set_proxOn(true);
    solver->fullObjectiveRebuild();
    return solver;
  }
  std::vector<double> W, z;
};

// The start set from the last solution reaches the MIP search, though the
// objective changes in between: stopped at the root with no heuristics, where
// a first solve has no incumbent (above), this one has the start.  Gurobi and
// CPLEX reuse their last solution unasked, so for them this does not show that
// setStartAtCurrent did it.
TEST_F(LinearUpdate, StartAtCurrentGivesTheMIPAnIncumbent) {
  auto solver = built({0.0, 0.0}, "split");
  EXPECT_FALSE(solver->setStartAtCurrent());  // nothing solved yet
  solver->solve();
  EXPECT_TRUE(solver->setStartAtCurrent());
  W[0] = 1.0;
  solver->fullObjectiveRebuild();
  solver->stopAtRoot();
  solver->setAcceptLimitStops(true);
  const objAndBnd r = solver->solve();
  EXPECT_TRUE(solver->lastSolveHasIncumbent());
  EXPECT_TRUE(std::isfinite(r.obj)) << r.obj;
}

// The same, with the start taken from another object's solution, as for a model
// that was read again: here only setStarts can have given it.
TEST_F(LinearUpdate, StartsFromSavedSolutionsGiveTheMIPAnIncumbent) {
  auto first = built({0.0, 0.0}, "split");
  first->solve();
  const std::vector<double> saved = first->copyEntireSolution();

  W[0] = 1.0;
  auto second = load("split");
  second->attach_W(W);
  second->set_WOn(true);
  second->fullObjectiveRebuild();
  second->stopAtRoot();
  second->setAcceptLimitStops(true);
  second->setStarts({});  // none is no error
  second->setStarts({saved, saved});
  const objAndBnd r = second->solve();
  EXPECT_TRUE(second->lastSolveHasIncumbent());
  EXPECT_TRUE(std::isfinite(r.obj)) << r.obj;
  EXPECT_THROW(second->setStarts({{1.0}}), std::invalid_argument);
}

// A time limit is for each solve, not for all those of one object together.
TEST_F(LinearUpdate, TimeLimitStartsOverAtEachSolve) {
  auto solver = built({0.0, 0.0, 0.0}, "cover_lp");
#if defined(USE_GUROBI)
  solver->setOptionByName("TimeLimit", "1");
#elif defined(USE_HIGHS)
  solver->setOptionByName("time_limit", "0.05");
#else
  solver->setOptionByName("timelimit", "1");
#endif
  solver->setAcceptLimitStops(true);
  const auto start = std::chrono::steady_clock::now();
  for (int k = 0; std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500);
       ++k) {
    W[0] = k % 5;
    solver->updateNonantLinearObjective();
    solver->solve();
    ASSERT_EQ(solver->lastSolveEnd(), SolveEnd::optimal) << "solve " << k;
  }
}

TEST(SolverLayer, OptionsByName) {
  auto solver = load("knapsack");
#if defined(USE_GUROBI)
  const char *gap = "MIPGap", *limit = "TimeLimit", *threads = "Threads";
#elif defined(USE_CPLEX)
  const char *gap = "mip_tolerances_mipgap", *limit = "timelimit", *threads = "threads";
#elif defined(USE_XPRESS)
  const char *gap = "miprelstop", *limit = "timelimit", *threads = "threads";
#else
  const char *gap = "mip_rel_gap", *limit = "time_limit", *threads = "threads";
#endif
  EXPECT_TRUE(solver->setOptionByName(gap, "0.01"));
  EXPECT_TRUE(solver->setOptionByName(threads, "1"));
#if defined(USE_CPLEX)
  EXPECT_FALSE(solver->setOptionByName("no_such_option", "1"));
#else
  EXPECT_THROW(solver->setOptionByName("no_such_option", "1"), std::invalid_argument);
#endif
  EXPECT_THROW(solver->setOptionByName(gap, "abc"), std::exception);
#if defined(USE_XPRESS)
  // what mpi-sppy's mipgap and time_limit become for Xpress
  for (const char* name : {"miprelcutoff", "mipaddcutoff", "maxtime"}) {
    EXPECT_TRUE(solver->setOptionByName(name, "0.0")) << name;
  }
#endif
  // That a limit takes effect is tested in dispatch/tests/test_solver_slot.cpp.
  EXPECT_TRUE(solver->setOptionByName(limit, "100"));
  solver->solve();
  EXPECT_EQ(solver->lastSolveEnd(), SolveEnd::optimal);
}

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

// The same with prox on, where the coefficient also has -rho * z.
TEST_F(LinearUpdate, MatchesFullRebuildWithProx) {
  z = {1.0, 1.0, 1.0};
  auto solver = built({0.0, 0.0, 0.0}, "cover_lp", true);
  solver->solve();
  for (const double zval : {0.0, 2.0, 5.0}) {
    W = {1.0, -2.0, 0.5};
    z = {zval, 3.0, 0.5 * zval};
    solver->updateNonantLinearObjective();
    const double updated = solver->solve().obj;
    const double rebuilt = built(W, "cover_lp", true)->solve().obj;
    EXPECT_NEAR(updated, rebuilt, 1e-5) << "z = " << zval;
  }
}

// The dispatcher's use: one model, stopped by a limit at every pass, with a
// new W each time.  The stop must not get in the way of the new objective, by
// either route, and each bound must be valid for its own W.
class AfterStop : public LinearUpdate, public ::testing::WithParamInterface<bool> {};

TEST_P(AfterStop, NextWGetsItsOwnValidBound) {
  const bool fullRebuild = GetParam();
  const size_t n = load("knapsack")->getNonantDenseIndexesConst().size();
  W.assign(n, 0.0);
  z.assign(n, 0.0);
  auto with = [&](Probe& solver) {
    solver.attach_W(W);
    solver.attach_z(z);
    solver.set_rho(std::vector<double>(n, 1.0));
    solver.set_WOn(true);
    solver.fullObjectiveRebuild();
  };
  auto solver = load("knapsack");
  with(*solver);
  solver->stopAtRoot();
  solver->setAcceptLimitStops(true);
  int stops = 0;
  for (int pass = 0; pass < 12; ++pass) {
    for (size_t i = 0; i < n; ++i) {
      W[i] = 30.0 * std::sin(1.0 + 7.0 * pass + 3.0 * static_cast<double>(i));
    }
    if (fullRebuild) {
      solver->fullObjectiveRebuild();
    } else {
      ASSERT_NO_THROW(solver->updateNonantLinearObjective()) << "pass " << pass;
    }
    ASSERT_FALSE(solver->hasNumericalBailout()) << "pass " << pass;
    const objAndBnd r = solver->solve();
    stops += solver->lastSolveEnd() == SolveEnd::limit;

    auto fresh = load("knapsack");
    with(*fresh);
    const double optimum = fresh->solve().obj;
    const double tol = 1e-4 * std::abs(optimum) + 1e-6;
    EXPECT_LE(r.bnd, optimum + tol) << "pass " << pass;
    EXPECT_GE(r.obj, optimum - tol) << "pass " << pass;
  }
#if !defined(USE_HIGHS)  // HiGHS solves the knapsack at the root
  EXPECT_GT(stops, 0);
#endif
}
INSTANTIATE_TEST_SUITE_P(Routes, AfterStop, ::testing::Bool(),
                         [](const auto& i) { return i.param ? "Rebuild" : "Update"; });

// Likewise for bounds changed after a stop: fixing the nonants at one must
// take effect in the next solve.
TEST(SolverLayer, BoundsChangedAfterAStopTakeEffect) {
  auto solver = load("split");
  solver->stopAtRoot();
  solver->setAcceptLimitStops(true);
  solver->setWriteDebugFiles(false);
  solver->solve();
  ASSERT_EQ(solver->lastSolveEnd(), SolveEnd::limit);
  const size_t n = solver->getNonantDenseIndexesConst().size();
  solver->setNonantBounds(std::vector<double>(n, 1.0), std::vector<double>(n, 1.0));
  const double bound = solver->solve().bnd;

  auto fresh = load("split");
  fresh->stopAtRoot();
  fresh->setAcceptLimitStops(true);
  fresh->setNonantBounds(std::vector<double>(n, 1.0), std::vector<double>(n, 1.0));
  EXPECT_NEAR(bound, fresh->solve().bnd, 1e-4);
}

// The caller owns W and z; resizing one must not become an out-of-bounds read.
TEST_F(LinearUpdate, RefusedAfterWOrZIsResized) {
  auto solver = built({0.0, 0.0, 0.0}, "cover_lp", true);
  W.resize(2);
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
  W.resize(3);
  z.resize(2);
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
  z.resize(3);
  EXPECT_NO_THROW(solver->updateNonantLinearObjective());
}

TEST_F(LinearUpdate, RefusedAfterScaling) {
  auto solver = built({0.0, 0.0, 0.0});
  solver->scaleObjective(2.0);
  EXPECT_THROW(solver->updateNonantLinearObjective(), std::logic_error);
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
