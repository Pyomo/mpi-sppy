///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
// The slots that hold real solver models (solver_slot.cpp), one at a time,
// with no dispatcher and no MPI.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "dispatch/solver_slot.hpp"

using namespace dispatch;

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

// Files of a model made here, removed at the end.
class Files {
public:
  explicit Files(const std::string& name)
      : dir_(std::filesystem::temp_directory_path() /
             ("solver_slot_test_" + std::to_string(std::random_device{}()))),
        prefix_((dir_ / name).string()) {
    std::filesystem::create_directory(dir_);
  }
  ~Files() { std::filesystem::remove_all(dir_); }
  const std::string& prefix() const { return prefix_; }

  // Market split: rows equality constraints on binaries, each with slacks whose
  // sum is the cost.  With 5 rows and 40 binaries no solver is done in seconds.
  // X1 and X2 are the nonants.
  void marketSplit(int rows, int binaries) {
    std::mt19937 random(7);
    std::vector<std::vector<int>> a(rows, std::vector<int>(binaries));
    std::vector<int> b(rows, 0);
    for (int i = 0; i < rows; ++i) {
      for (int& v : a[i]) {
        v = static_cast<int>(random() % 100);
        b[i] += v;
      }
      b[i] /= 2;
    }
    std::ofstream f(prefix_ + ".mps");
    f << "NAME          MARKET\nROWS\n N  OBJ\n";
    for (int i = 0; i < rows; ++i) f << " E  R" << i << "\n";
    f << "COLUMNS\n    MARK0     'MARKER'                 'INTORG'\n";
    for (int j = 0; j < binaries; ++j) {
      for (int i = 0; i < rows; ++i) {
        f << "    X" << j + 1 << "  R" << i << "  " << a[i][j] << "\n";
      }
    }
    f << "    MARK1     'MARKER'                 'INTEND'\n";
    for (int i = 0; i < rows; ++i) {
      f << "    P" << i << "  OBJ  1\n    P" << i << "  R" << i << "  1\n";
      f << "    M" << i << "  OBJ  1\n    M" << i << "  R" << i << "  -1\n";
    }
    f << "RHS\n";
    for (int i = 0; i < rows; ++i) f << "    RHS1  R" << i << "  " << b[i] << "\n";
    f << "BOUNDS\n";
    for (int j = 0; j < binaries; ++j) f << " UP BND1  X" << j + 1 << "  1\n";
    f << "ENDATA\n";
    nonants("\"X1\", \"X2\"");
  }

  // min/max X1 + 2 X2 + 3 X3, 1 <= X <= 5, X1 + X2 + X3 >= 6; all nonants
  void small(const std::string& sense) {
    std::ofstream f(prefix_ + ".mps");
    f << "NAME          SMALL\n" << sense << "ROWS\n N  OBJ\n G  R0\nCOLUMNS\n"
      << "    MARK0     'MARKER'                 'INTORG'\n";
    for (int j = 1; j <= 3; ++j) {
      f << "    X" << j << "  OBJ  " << j << "\n    X" << j << "  R0  1\n";
    }
    f << "    MARK1     'MARKER'                 'INTEND'\nRHS\n    RHS1  R0  6\nBOUNDS\n";
    for (int j = 1; j <= 3; ++j) f << " LO BND1  X" << j << "  1\n UP BND1  X" << j << "  5\n";
    f << "ENDATA\n";
    nonants("\"X1\", \"X2\", \"X3\"");
  }

private:
  void nonants(const std::string& names) {
    std::ofstream f(prefix_ + "_nonants.json");
    f << R"({"scenarioData": {"name": "s0", "scenProb": 0.25}, "treeData":
            {"globalNodeCount": 1, "nodes": {"ROOT": {"serialNumber": 0,
             "condProb": 1.0, "nonAnts": [)" << names << "]}}}}\n";
  }
  std::filesystem::path dir_;
  std::string prefix_;
};

std::unique_ptr<ModelSlot> slotWith(std::map<std::string, std::string> options) {
  auto all = std::make_shared<SolverOptions>();
  all->set(std::move(options));
  return SolverBackend(all).makeSlot();
}

SolveInput input(size_t nonants) {
  SolveInput in;
  in.useW = true;
  in.W.assign(nonants, 0.0);
  in.lb.assign(nonants, -inf);
  in.ub.assign(nonants, inf);
  return in;
}

const std::atomic<bool> neverAbort{false};

#if defined(USE_GUROBI)
const char* const kTimeLimit = "TimeLimit";
const char* const kMipGap = "MIPGap";
#elif defined(USE_HIGHS)
const char* const kTimeLimit = "time_limit";
const char* const kMipGap = "mip_rel_gap";
#elif defined(USE_CPLEX)
const char* const kTimeLimit = "timelimit";
const char* const kMipGap = "mip_tolerances_mipgap";
#else
const char* const kTimeLimit = "timelimit";
const char* const kMipGap = "miprelstop";
#endif

}  // namespace

// One held model, with W and both kinds of bounds changed from solve to solve.
TEST(SolverSlot, EachSolveUsesItsOwnInput) {
  Files files("s0");
  files.small("");
  auto slot = slotWith({});
  const ModelInfo info = slot->load(files.prefix(), "s0");
  EXPECT_EQ(info.nonants, 3);
  EXPECT_EQ(info.vars, 3);
  EXPECT_EQ(info.probability, 0.25);

  auto expect = [&](double value, const std::function<void(SolveInput&)>& change) {
    SolveInput in = input(3);
    change(in);
    const SolveOutcome r = slot->solve(in, neverAbort);
    EXPECT_EQ(r.status, SolveStatus::finished) << r.message;
    EXPECT_NEAR(r.bound, value, 1e-5);
    EXPECT_NEAR(r.objective, value, 1e-5);
    EXPECT_EQ(r.incumbent.size(), 3u);
  };
  const auto nothing = [](SolveInput&) {};
  expect(4 + 2 + 3, nothing);
  expect(2 * 3 + 3 * 2 + 3, [](SolveInput& in) { in.lb[0] = 2; in.W[0] = 2; });  // 2 3 1
  expect(1 + 4 * 2 + 3, [](SolveInput& in) { in.W = {0, 0, 0}; in.ub[0] = 1; });  // 1 4 1
  expect(3 + 2 + 2 * 3, [](SolveInput& in) { in.lb[2] = 2; });               // 3 1 2
  expect(4 + 2 + 3, nothing);  // bounds that were tighter are loose again
  // looser than the file's: the file's hold
  expect(4 + 2 + 3, [](SolveInput& in) { in.lb = {0, 0, 0}; in.ub = {9, 9, 9}; });
  expect(5 * -9 + 2 + 3, [](SolveInput& in) { in.W[0] = -10; in.ub[0] = 9; });  // 5 1 1
}

TEST(SolverSlot, InterruptStopsASolve) {
  Files files("s0");
  files.marketSplit(5, 40);
  auto slot = slotWith({});
  slot->load(files.prefix(), "s0");
  std::atomic<bool> abort{false};
  const auto start = std::chrono::steady_clock::now();
  auto solve = std::async(std::launch::async, [&] { return slot->solve(input(2), abort); });
  EXPECT_EQ(solve.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout);
  abort.store(true);
  // as the dispatcher does: again and again, until the solve is over
  do {
    slot->interrupt();
  } while (solve.wait_for(std::chrono::milliseconds(5)) != std::future_status::ready &&
           std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
  ASSERT_EQ(solve.wait_for(std::chrono::seconds(30)), std::future_status::ready);
  EXPECT_EQ(solve.get().status, SolveStatus::interrupted);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(15));
}

TEST(SolverSlot, ATimeLimitStopsASolveWithAValidBound) {
  Files files("s0");
  files.marketSplit(5, 40);
  // Xpress's and some others' limits may be whole seconds
  auto slot = slotWith({{kTimeLimit, "1"}});
  slot->load(files.prefix(), "s0");
  const auto start = std::chrono::steady_clock::now();
  const SolveOutcome r = slot->solve(input(2), neverAbort);
  EXPECT_EQ(r.status, SolveStatus::stopped) << r.message;
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(15));
  if (!r.incumbent.empty()) EXPECT_LE(r.bound, r.objective + 1e-6);
}

// An option that a later set() leaves out holds for a model loaded after it.
TEST(SolverSlot, AnOptionLeftOutKeepsItsValueInAReloadedModel) {
  auto options = std::make_shared<SolverOptions>();
  options->set({{kTimeLimit, "1"}, {kMipGap, "0.5"}});
  options->set({{kMipGap, "0.0001"}});
  // asserted first: without its time limit the solve below could take hours
  const std::map<std::string, std::string> both = {{kTimeLimit, "1"}, {kMipGap, "0.0001"}};
  ASSERT_EQ(options->values(), both);

  Files files("s0");
  files.marketSplit(5, 40);
  auto slot = SolverBackend(options).makeSlot();
  slot->load(files.prefix(), "s0");
  EXPECT_EQ(slot->solve(input(2), neverAbort).status, SolveStatus::stopped);
  options->set({{kMipGap, "0.001"}});
  slot->load(files.prefix(), "s0");
  EXPECT_EQ(slot->solve(input(2), neverAbort).status, SolveStatus::stopped);
}

TEST(SolverSlot, MaximizationIsRefused) {
  for (const std::string sense : {"OBJSENSE\n    MAX\n", "OBJSENSE\n    MAXIMIZE\n"}) {
    Files files("s0");
    files.small(sense);
    auto slot = slotWith({});
    EXPECT_THROW(slot->load(files.prefix(), "s0"), std::runtime_error) << sense;
  }
}

#if !defined(USE_CPLEX)  // which takes too few options by name for this
// Stopped at the root with no heuristics, a solve has an incumbent only if it
// is given one.
TEST(SolverSlot, StartsReachTheSolver) {
  Files files("s0");
  files.marketSplit(3, 20);
#if defined(USE_GUROBI)
  const std::map<std::string, std::string> stop = {
      {"NodeLimit", "0"}, {"Heuristics", "0"}, {"Cuts", "0"}, {"Presolve", "0"}};
#elif defined(USE_XPRESS)
  const std::map<std::string, std::string> stop = {
      {"maxnode", "0"}, {"heuremphasis", "0"}, {"cutstrategy", "0"}, {"presolve", "0"}};
#else
  const std::map<std::string, std::string> stop = {
      {"mip_max_nodes", "1"}, {"mip_heuristic_effort", "0"}, {"presolve", "off"}};
#endif
  auto whole = slotWith({});
  whole->load(files.prefix(), "s0");
  const SolveOutcome best = whole->solve(input(2), neverAbort);
  ASSERT_EQ(best.status, SolveStatus::finished) << best.message;

  auto slot = slotWith(stop);
  slot->load(files.prefix(), "s0");
  const SolveOutcome without = slot->solve(input(2), neverAbort);
  EXPECT_TRUE(without.incumbent.empty() || without.objective > best.objective + 1e-6);
  slot->load(files.prefix(), "s0");
  SolveInput in = input(2);
  in.starts = {best.incumbent};
  const SolveOutcome with = slot->solve(in, neverAbort);
  ASSERT_FALSE(with.incumbent.empty());
  EXPECT_NEAR(with.objective, best.objective, 1e-6);
}
#endif
