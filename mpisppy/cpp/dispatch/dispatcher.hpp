///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#ifndef DISPATCH_DISPATCHER_HPP
#define DISPATCH_DISPATCHER_HPP

/*
Solves every subproblem of a cylinder once per pass, on whichever rank is free.

- Each subproblem has a home rank, which keeps its input for the pass (W and
  nonant bounds) and its record (incumbents, solve time) in MPI windows.
- Ranks are grouped into pods.  A pod has a list of its subproblems, longest
  expected solve first, and a counter; a claim is one atomic fetch-and-add on
  the counter.  A rank whose own pod has nothing left tries other pods, at
  random.
- One thread, the caller's, makes every MPI call (MPI_THREAD_FUNNELED is
  enough).  Worker threads load and solve models and never call MPI.

init(), runPass(), finalStatistics() and finalize() are collective over the
communicator given to init().  After runPass throws on a rank, no more passes can
be run; if it throws on only some of the ranks the others may wait forever, so
the caller must end the job.
*/

#include <mpi.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "model_slot.hpp"
#include "pass_kind.hpp"

namespace dispatch {

struct Options {
  int simultaneousSolves = 1;  // worker threads on this rank (K)
  // Models kept in memory on this rank (M), at least simultaneousSolves.  All
  // but simultaneousSolves of them are home subproblems that stay loaded; the
  // rest are loaded as subproblems are claimed.  0: every home subproblem
  // stays loaded.
  int modelsInMemory = 0;
  int podSize = 0;             // ranks in a pod; 0: the ranks on one compute node
  int mipStartsKept = 1;      // per subproblem, in its record
  // A directory that each compute node has to itself.  If given, each rank
  // copies its home subproblems' files to a new directory in it at startup, and
  // the ranks of the node load them from there; finalize() removes the copies.
  // Other subproblems are loaded from filesDir.
  std::string nodeLocalDir;
};

// One solve done by this rank.
struct SolveRow {
  std::string name;
  std::string source;  // "held", "loaded" or "stolen"
  double loadSeconds = 0.0;
  double solveSeconds = 0.0;
};

// value, complete, killed, failed and withoutValue are the same on every
// rank; solves and failures are this rank's own.
struct PassResult {
  double value = 0.0;         // sum of probability * contribution
  bool complete = false;      // every subproblem contributed
  bool killed = false;        // ended early by the kill check
  long long failed = 0;       // solves that failed
  long long withoutValue = 0; // solves that ended with nothing to contribute
  std::vector<SolveRow> solves;
  std::vector<std::string> failures;  // "name: message"
};

struct Statistic {
  double sum = 0.0, min = 0.0, max = 0.0;  // over ranks
};

class Dispatcher {
public:
  Dispatcher() = default;
  ~Dispatcher();
  Dispatcher(const Dispatcher&) = delete;
  Dispatcher& operator=(const Dispatcher&) = delete;

  // homeNames: the subproblems this rank is home to; may be empty.  A
  // subproblem's files are filesDir/name.mps and so on.  Once for each object,
  // even if it throws.
  void init(MPI_Comm comm, std::unique_ptr<Backend> backend, const std::string& filesDir,
            const std::vector<std::string>& homeNames, const Options& options);

  // writeId must be the same on every rank.  One vector per home subproblem, in the order of homeNames.  W is not read
  // for a kind that does not use it.
  PassResult runPass(const PassKind& kind, long long writeId,
                     const std::vector<std::vector<double>>& W,
                     const std::vector<std::vector<double>>& lb,
                     const std::vector<std::vector<double>>& ub);

  // check is called on the thread that called runPass, about every `seconds`
  // during a pass.  Once it returns true this rank stops its solves and claims
  // nothing more, and the pass ends, with killed set on every rank, when every
  // rank has either seen the same or run out of work.
  void setKillCheck(std::function<bool()> check, double seconds);

  std::map<std::string, Statistic> finalStatistics();
  void finalize();

  int numSubproblems() const { return static_cast<int>(table_.size()); }
  int numPods() const { return static_cast<int>(pods_.size()); }

private:
  struct Entry {  // one subproblem, as every rank knows it
    std::string name;
    int home = 0;
    int pod = 0;
    bool onNode = false;    // its home is on this rank's compute node
    int nonants = 0;
    int vars = 0;
    double probability = 0.0;
    MPI_Aint inputAt = 0;   // offsets in the home rank's windows, in doubles
    MPI_Aint recordAt = 0;
  };
  struct Pod {
    int host = 0;  // the rank that has its counter and list
    int count = 0;
  };
  struct RecordHeader {  // followed by mipStartsKept * vars doubles
    std::int64_t kept = 0;
    std::int64_t next = 0;  // where the next incumbent goes
    std::int64_t solves = 0;
    std::int64_t lastWriteId = 0;
    double lastValue = 0.0;
    double meanSeconds = 0.0;  // exponentially weighted
  };
  static constexpr int kHeaderDoubles = sizeof(RecordHeader) / sizeof(double);
  struct Slot {
    std::unique_ptr<ModelSlot> model;
    int current = -1;   // the subproblem loaded, if any
    int reserved = -1;  // for a held slot, the subproblem it is for
  };
  struct Job {
    int subproblem = -1;
    Slot* slot = nullptr;
    bool load = false;
    SolveInput input;
    RecordHeader header;
    std::vector<double> newIncumbent;  // keeps the MPI_Put buffer alive
    SolveOutcome outcome;
    double loadSeconds = 0.0;
    double solveSeconds = 0.0;
  };
  struct PassState;

  void exchangeTable(const std::vector<std::string>& names,
                     const std::vector<ModelInfo>& infos);
  void copyFiles(const std::vector<std::string>& names);
  void makeWindows();
  void requireSame(const std::vector<long long>& values, const std::string& what);
  void startPass(const PassKind& kind, long long writeId,
                 const std::vector<std::vector<double>>& W,
                 const std::vector<std::vector<double>>& lb,
                 const std::vector<std::vector<double>>& ub);
  void chooseHeld(const std::vector<double>& meanSeconds);
  int claim(int pod);
  int claimNext(PassState& state);
  std::unique_ptr<Job> makeJob(int subproblem, const PassKind& kind, long long writeId);
  void finishJob(Job& job, const PassKind& kind, long long writeId, PassState& state,
                 PassResult& result);
  void runJobs(const PassKind& kind, long long writeId, PassState& state, PassResult& result);
  void putHeader(const Entry& e, const RecordHeader& header);
  bool killed();
  void progress();
  std::string filePrefix(int subproblem) const;
  std::uintmax_t fileBytes(const std::string& prefix) const;

  void startWorkers();
  void stopWorkers();
  void work();
  void submit(std::unique_ptr<Job> job);
  std::unique_ptr<Job> takeDone(double waitSeconds);

  Options options_;
  std::unique_ptr<Backend> backend_;
  std::string filesDir_, localDir_;   // localDir_: this node's copies, if any
  bool used_ = false, ready_ = false, broken_ = false;

  MPI_Comm comm_ = MPI_COMM_NULL;     // a duplicate of the caller's
  MPI_Comm podComm_ = MPI_COMM_NULL;
  MPI_Comm nodeComm_ = MPI_COMM_NULL;  // the ranks on this compute node
  int rank_ = 0, size_ = 1, podRank_ = 0, podSize_ = 1, myPod_ = 0;
  std::vector<Entry> table_;          // by home rank, then by home order
  std::vector<Pod> pods_;
  int firstHome_ = 0, numHome_ = 0;   // this rank's part of table_

  MPI_Win claimWin_ = MPI_WIN_NULL;   // int64: the counter, then the list
  MPI_Win inputWin_ = MPI_WIN_NULL;   // double: W, lb, ub per home subproblem
  MPI_Win recordWin_ = MPI_WIN_NULL;  // double: header and incumbents

  std::vector<Slot> held_, streaming_;
  std::vector<Slot*> freeStreaming_;
  std::vector<double> homeLoadSeconds_;
  bool heldChosen_ = false;

  std::function<bool()> killCheck_;
  double killCheckSeconds_ = 1.0;
  double lastKillCheck_ = 0.0;
  std::mt19937_64 random_;

  // Shared with the workers
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable toDo_, done_;
  std::deque<std::unique_ptr<Job>> todoJobs_, doneJobs_;
  bool stopping_ = false;
  std::atomic<bool> abort_{false};

  // Statistics: counters of this rank, and one entry per pass
  std::map<std::string, double> counters_;
  double maxClaimSeconds_ = 0.0;
  std::vector<double> passSeconds_, outOfWorkSeconds_;
};

}  // namespace dispatch

#endif  // DISPATCH_DISPATCHER_HPP
