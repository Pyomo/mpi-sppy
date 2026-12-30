///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
// The dispatcher with stand-in models (stand_in.hpp), on every rank of
// mpiexec.  All ranks run the same tests in the same order.

#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dispatch/dispatcher.hpp"
#include "dispatch/stand_in.hpp"

using namespace dispatch;

namespace {

int worldRank() {
  int r;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}
int worldSize() {
  int n;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  return n;
}
double sumOverRanks(double x) {
  MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return x;
}

// The dispatcher with homes[r] subproblems at home on rank r, named
// s0, s1, ... over all ranks.
struct TestRun {
  std::vector<std::string> names;  // this rank's
  int first = 0, total = 0;
  Dispatcher dispatcher;
  StandInOptions fake;

  TestRun(const std::vector<int>& homes, Options options, StandInOptions standIn)
      : fake(std::move(standIn)) {
    for (int r = 0; r < worldSize(); ++r) {
      if (r == worldRank()) {
        first = total;
        for (int k = 0; k < homes[r]; ++k) names.push_back("s" + std::to_string(total + k));
      }
      total += homes[r];
    }
    fake.mipStartsKept = options.mipStartsKept;
    fake.varied = true;
    dispatcher.init(MPI_COMM_WORLD, std::make_unique<StandInBackend>(fake), "unused", names,
                    options);
  }
  ~TestRun() { dispatcher.finalize(); }

  // Inputs that are different for every subproblem and pass.
  static double w(int s, int pass, int i) { return 1000.0 * s + 10.0 * pass + i; }
  PassResult pass(int p) {
    std::vector<std::vector<double>> W, lb, ub;
    for (size_t h = 0; h < names.size(); ++h) {
      const int s = first + static_cast<int>(h);
      const int nonants = fake.nonantsOf(names[h]);
      W.emplace_back();
      for (int i = 0; i < nonants; ++i) W.back().push_back(w(s, p, i));
      lb.emplace_back(nonants, 0.25 * s);
      ub.emplace_back(nonants, 0.5 * p);
    }
    return dispatcher.runPass(lagrangianPass, p, W, lb, ub);
  }
  // What pass p is worth if every subproblem was solved once in every pass,
  // always with its own inputs and incumbents (StandInSlot::solve).
  double expected(int p) const {
    double value = 0.0;
    for (int s = 0; s < total; ++s) {
      const std::string name = "s" + std::to_string(s);
      double bound = fake.boundOf(name);
      if (fake.mipStartsKept > 0) bound += p;  // solves before this one
      for (int i = 0; i < fake.nonantsOf(name); ++i) {
        bound += w(s, p, i) + 0.25 * s + 2.0 * 0.5 * p;
      }
      value += fake.probabilityOf(name) * bound;
    }
    return value;
  }
  // How often each subproblem was solved in a pass, over all ranks.
  std::vector<int> timesSolved(const PassResult& r) const {
    std::vector<int> times(total, 0);
    for (const SolveRow& row : r.solves) ++times[std::stoi(row.name.substr(1))];
    MPI_Allreduce(MPI_IN_PLACE, times.data(), total, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return times;
  }
};

std::vector<int> evenHomes(int each) { return std::vector<int>(worldSize(), each); }

long long solvesFrom(const PassResult& r, const std::string& source) {
  const auto mine = std::count_if(r.solves.begin(), r.solves.end(),
                                  [&](const SolveRow& row) { return row.source == source; });
  return std::llround(sumOverRanks(static_cast<double>(mine)));
}

}  // namespace

// ------------------------------------------------- every subproblem, once

struct Shape {
  int podSize, K, M, kept;
};

class EveryPass : public ::testing::TestWithParam<Shape> {};

TEST_P(EveryPass, SolvesEachSubproblemOnceWithItsOwnInput) {
  const Shape shape = GetParam();
  Options options;
  options.podSize = shape.podSize;
  options.simultaneousSolves = shape.K;
  options.modelsInMemory = shape.M;
  options.mipStartsKept = shape.kept;
  // Rank r is home to 3 r subproblems, so rank 0 has none.  On one rank: 5.
  std::vector<int> homes;
  for (int r = 0; r < worldSize(); ++r) homes.push_back(worldSize() == 1 ? 5 : 3 * r);
  StandInOptions fake;
  fake.probability = 0.125;
  for (int s = 0; s < 18; ++s) {
    fake.secondsOf["s" + std::to_string(s)] = {0.0, 0.0005 * (s % 4), 0.002 * (s % 3)};
  }
  TestRun run(homes, options, fake);
  for (int p = 0; p < 40; ++p) {
    const PassResult r = run.pass(p);
    ASSERT_TRUE(r.complete) << "pass " << p << (r.failures.empty() ? "" : r.failures[0]);
    EXPECT_FALSE(r.killed);
    EXPECT_NEAR(r.value, run.expected(p), 1e-9 * (1.0 + run.expected(p))) << "pass " << p;
    EXPECT_EQ(run.timesSolved(r), std::vector<int>(run.total, 1)) << "pass " << p;
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, EveryPass,
                         ::testing::Values(Shape{0, 1, 0, 1}, Shape{4, 2, 0, 1},
                                           Shape{4, 2, 4, 3}, Shape{2, 1, 1, 1},
                                           Shape{2, 3, 4, 2}, Shape{1, 1, 0, 1},
                                           Shape{1, 2, 2, 2}, Shape{1, 2, 3, 0}),
                         [](const auto& info) {
                           const Shape& s = info.param;
                           return "Pod" + std::to_string(s.podSize) + "K" +
                                  std::to_string(s.K) + "M" + std::to_string(s.M) + "Kept" +
                                  std::to_string(s.kept);
                         });

// ------------------------------------------------------- pods and steals

TEST(Pods, AreMadeAsAsked) {
  for (const int size : {1, 2, 4}) {
    Options options;
    options.podSize = size;
    TestRun run(evenHomes(1), options, {});
    EXPECT_EQ(run.dispatcher.numPods(), (worldSize() + size - 1) / size);
  }
  TestRun byNode(evenHomes(1), {}, {});
  EXPECT_EQ(byNode.dispatcher.numPods(), 1);  // the test runs on one node
}

// All the work is at home on rank 0, and every pod is one rank.
TEST(Steals, HappenWhenOnePodHasTheWork) {
  std::vector<int> homes(worldSize(), 0);
  homes[0] = 12;
  Options options;
  options.podSize = 1;
  StandInOptions fake;
  fake.solveSeconds = 0.02;
  TestRun run(homes, options, fake);
  const PassResult r = run.pass(0);
  EXPECT_TRUE(r.complete);
  EXPECT_EQ(run.timesSolved(r), std::vector<int>(12, 1));
  if (worldSize() > 1) {
    EXPECT_GT(solvesFrom(r, "stolen"), 0);
  } else {
    EXPECT_EQ(solvesFrom(r, "stolen"), 0);
  }
  // Stolen solves wrote their incumbents home, or this pass would fail.
  EXPECT_TRUE(run.pass(1).complete);
}

// One pod has much more work than the others, which run out at once.  Every
// rank finds it, however many empty pods it tries first.
TEST(Steals, FindTheOnePodThatHasWork) {
  if (worldSize() == 1) return;
  std::vector<int> homes(worldSize(), 1);
  homes[0] = 80;
  Options options;
  options.podSize = 1;
  StandInOptions fake;
  fake.solveSeconds = 0.02;
  for (int r = 1; r < worldSize(); ++r) fake.secondsOf["s" + std::to_string(79 + r)] = {0.0};
  TestRun run(homes, options, fake);
  for (int p = 0; p < 3; ++p) {
    const PassResult r = run.pass(p);
    EXPECT_TRUE(r.complete);
    if (worldRank() > 0) {
      EXPECT_TRUE(std::any_of(r.solves.begin(), r.solves.end(), [](const SolveRow& row) {
        return row.source == "stolen" && std::stoi(row.name.substr(1)) < 80;
      }));
    }
  }
}

// In one pod nothing is a steal, whoever solves it.
TEST(Steals, DoNotHappenInsideAPod) {
  std::vector<int> homes(worldSize(), 0);
  homes[0] = 12;
  Options options;
  options.podSize = worldSize();
  StandInOptions fake;
  fake.solveSeconds = 0.01;
  TestRun run(homes, options, fake);
  const PassResult r = run.pass(0);
  EXPECT_TRUE(r.complete);
  EXPECT_EQ(solvesFrom(r, "stolen"), 0);
  if (worldSize() > 1) {
    EXPECT_LT(solvesFrom(r, "held"), 12);  // others loaded some of them
  }
}

// ------------------------------------------------- order, and held models

// After a pass, a pod's subproblems are claimed longest first.  All of them are
// in rank 0's pod, so what any one rank solves is in that order.
TEST(Order, IsLongestFirstOnceTimesAreKnown) {
  std::vector<int> homes(worldSize(), 0);
  homes[0] = 4;
  Options options;
  options.podSize = 1;
  StandInOptions fake;
  fake.secondsOf = {{"s0", {0.01}}, {"s1", {0.04}}, {"s2", {0.02}}, {"s3", {0.03}}};
  TestRun run(homes, options, fake);
  run.pass(0);
  const PassResult r = run.pass(1);
  std::vector<double> times;
  for (const SolveRow& row : r.solves) times.push_back(fake.secondsOf.at(row.name)[0]);
  if (worldSize() == 1) {
    EXPECT_EQ(times, (std::vector<double>{0.04, 0.03, 0.02, 0.01}));
  }
  EXPECT_TRUE(std::is_sorted(times.rbegin(), times.rend()));
}

// With every home model held and no reason to move, nothing is loaded again.
TEST(HeldModels, AreNotLoadedAgain) {
  if (worldSize() > 1) return;  // elsewhere another rank may take one
  TestRun run({5}, {}, {});
  for (int p = 0; p < 3; ++p) EXPECT_EQ(solvesFrom(run.pass(p), "held"), 5);
}

// Two held models of five, one worker: the rest go through one slot.  Loads
// take equally long, so the two with the shortest solves are the ones to hold.
TEST(HeldModels, AreTheOnesWhoseLoadCostsMostAgainstTheirSolve) {
  if (worldSize() > 1) return;
  Options options;
  options.modelsInMemory = 3;
  StandInOptions fake;
  fake.loadSeconds = 0.005;
  fake.secondsOf = {{"s0", {0.04}}, {"s1", {0.03}}, {"s2", {0.002}},
                    {"s3", {0.05}}, {"s4", {0.001}}};
  TestRun run({5}, options, fake);
  run.pass(0);
  run.pass(1);  // loads the two that are now to be held
  const PassResult r = run.pass(2);
  std::vector<std::string> held;
  for (const SolveRow& row : r.solves) {
    if (row.source == "held") held.push_back(row.name);
  }
  std::sort(held.begin(), held.end());
  EXPECT_EQ(held, (std::vector<std::string>{"s2", "s4"}));
}

// ---------------------------------------------- solves that give nothing

TEST(Failures, AreCountedAndNamedAndThePassEnds) {
  StandInOptions fake;
  fake.fails = {"s1"};
  TestRun run(evenHomes(2), {}, fake);
  for (int p = 0; p < 2; ++p) {
    const PassResult r = run.pass(p);
    EXPECT_FALSE(r.complete);
    EXPECT_FALSE(r.killed);
    EXPECT_EQ(r.failed, 1);
    EXPECT_EQ(sumOverRanks(static_cast<double>(r.failures.size())), 1.0);
    for (const std::string& f : r.failures) EXPECT_EQ(f, "s1: told to fail");
  }
}

TEST(Failures, ASolveWithNoBoundIsNotAFailureButThePassHasNoValue) {
  StandInOptions fake;
  fake.stopsWithNoBound = {"s0"};
  TestRun run(evenHomes(2), {}, fake);
  const PassResult r = run.pass(0);
  EXPECT_FALSE(r.complete);
  EXPECT_EQ(r.failed, 0);
  EXPECT_EQ(r.withoutValue, 1);
}

// --------------------------------------------------------------- kills

// Ranks see the signal at different times; the solves would take 30 s.
TEST(Kill, EndsThePassOnEveryRank) {
  StandInOptions fake;
  fake.stopsOnlyByInterrupt = true;
  fake.solveSeconds = 30.0;
  Options options;
  options.simultaneousSolves = 2;
  TestRun run(evenHomes(3), options, fake);
  const double start = MPI_Wtime();
  const double seen = start + 0.1 + 0.05 * worldRank();
  run.dispatcher.setKillCheck([seen] { return MPI_Wtime() > seen; }, 0.01);
  const PassResult r = run.pass(0);
  EXPECT_TRUE(r.killed);
  EXPECT_FALSE(r.complete);
  EXPECT_LT(MPI_Wtime() - start, 10.0);
}

// One rank alone sees it: the others finish the work that is left.
TEST(Kill, SeenByOneRankMarksThePassOnAll) {
  StandInOptions fake;
  fake.solveSeconds = 0.01;
  TestRun run(evenHomes(3), {}, fake);
  const bool me = worldRank() == worldSize() - 1;
  run.dispatcher.setKillCheck([me] { return me; }, 0.001);
  EXPECT_TRUE(run.pass(0).killed);
}

TEST(Kill, ThatThrowsLeavesNoSolveRunning) {
  if (worldSize() > 1) return;  // the other ranks would wait for this one
  StandInOptions fake;
  fake.solveSeconds = 30.0;
  fake.stopsOnlyByInterrupt = true;
  TestRun run({3}, {}, fake);
  run.dispatcher.setKillCheck([]() -> bool { throw std::runtime_error("from the check"); },
                              0.01);
  EXPECT_THROW(run.pass(0), std::runtime_error);
  run.dispatcher.setKillCheck(nullptr, 1.0);
  EXPECT_THROW(run.pass(1), std::logic_error);  // the others might still be in pass 0
}

// ------------------------------------------------- statistics and mistakes

TEST(Statistics, AddUp) {
  StandInOptions fake;
  fake.solveSeconds = 0.002;
  Options options;
  options.podSize = 1;
  TestRun run(evenHomes(4), options, fake);
  for (int p = 0; p < 5; ++p) run.pass(p);
  auto stats = run.dispatcher.finalStatistics();
  const double solves = 5.0 * run.total;
  EXPECT_EQ(stats.at("passes").sum, 5.0);
  EXPECT_EQ(stats.at("finished").sum, solves);
  EXPECT_EQ(stats.at("solves_held").sum + stats.at("solves_loaded").sum +
                stats.at("solves_stolen").sum,
            solves);
  EXPECT_GE(stats.at("solve_seconds").sum, 0.002 * solves);
  EXPECT_GE(stats.at("claims").sum, solves);
  EXPECT_GT(stats.at("utilization").max, 0.0);
  EXPECT_LE(stats.at("utilization").max, 1.0);
  EXPECT_GE(stats.at("tail_seconds").min, 0.0);
  EXPECT_LE(stats.at("tail_seconds").max, stats.at("pass_seconds").max);
}

TEST(Mistakes, AreRefused) {
  Dispatcher d;
  auto init = [&](const Options& options) {
    d.init(MPI_COMM_WORLD, std::make_unique<StandInBackend>(StandInOptions{}), "", {}, options);
  };
  Options none, fewModels;
  none.simultaneousSolves = 0;
  fewModels.simultaneousSolves = 3;
  fewModels.modelsInMemory = 2;
  EXPECT_THROW(init(none), std::invalid_argument);
  EXPECT_THROW(init(fewModels), std::invalid_argument);
  EXPECT_THROW(d.runPass(lagrangianPass, 0, {}, {}, {}), std::logic_error);

  TestRun run(evenHomes(1), {}, {});
  const std::vector<std::vector<double>> good{
      std::vector<double>(run.fake.nonantsOf(run.names[0]), 0.0)}, shortOne{{0.0}};
  EXPECT_THROW(run.dispatcher.runPass(lagrangianPass, 0, {}, good, good), std::invalid_argument);
  EXPECT_THROW(run.dispatcher.runPass(lagrangianPass, 0, good, shortOne, good),
               std::invalid_argument);
}

TEST(Mistakes, ASubproblemWithTwoHomesIsRefused) {
  if (worldSize() == 1) return;
  Dispatcher d;
  EXPECT_THROW(d.init(MPI_COMM_WORLD, std::make_unique<StandInBackend>(StandInOptions{}), "",
                      {"same"}, {}),
               std::invalid_argument);
}

// What one rank does differently from the others is an error on all of them.
TEST(Mistakes, RanksThatDisagreeAreRefused) {
  if (worldSize() == 1) return;
  const bool me = worldRank() == 1;
  for (const bool pods : {true, false}) {
    Options options;
    options.podSize = pods && me ? 2 : 0;
    options.mipStartsKept = !pods && me ? 3 : 1;
    Dispatcher d;
    EXPECT_THROW(d.init(MPI_COMM_WORLD, std::make_unique<StandInBackend>(StandInOptions{}), "",
                        {"s" + std::to_string(worldRank())}, options),
                 std::invalid_argument);
  }
  TestRun run(evenHomes(1), {}, {});
  EXPECT_THROW(run.pass(me ? 1 : 0), std::invalid_argument);
  EXPECT_TRUE(run.pass(0).complete);  // nothing had been claimed
}

TEST(Mistakes, ASecondInitIsRefused) {
  auto init = [](Dispatcher& d, const std::vector<std::string>& names, StandInOptions fake) {
    d.init(MPI_COMM_WORLD, std::make_unique<StandInBackend>(std::move(fake)), "", names, {});
  };
  const std::vector<std::string> mine{"s" + std::to_string(worldRank())};
  Dispatcher good;
  init(good, mine, {});
  EXPECT_THROW(init(good, mine, {}), std::logic_error);
  good.finalize();
  EXPECT_THROW(init(good, mine, {}), std::logic_error);

  Dispatcher bad;
  EXPECT_THROW(init(bad, {}, {}), std::invalid_argument);  // no subproblems at all
  EXPECT_THROW(init(bad, mine, {}), std::logic_error);

  for (const double p : {std::numeric_limits<double>::quiet_NaN(), -0.5}) {
    StandInOptions fake;
    fake.probability = p;
    Dispatcher d;
    EXPECT_THROW(init(d, mine, fake), std::invalid_argument);
  }
}

int main(int argc, char** argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  ::testing::InitGoogleTest(&argc, argv);
  const int rc = RUN_ALL_TESTS();
  MPI_Finalize();
  return rc;
}
