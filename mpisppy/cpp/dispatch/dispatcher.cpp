///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
#include "dispatcher.hpp"

#include <stdlib.h>  // mkdtemp

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace dispatch {

namespace {

// Weight of the newest solve in the moving average of a subproblem's solve
// times, which orders the claims.
constexpr double kNewestSolveWeight = 0.3;
// While its workers solve, the dispatching thread calls MPI about this often,
// so that other ranks' claims on this rank's window can proceed.
constexpr double kPollSeconds = 1e-3;

double now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// The counters, so that every rank reduces the same list.
const char* const kCounters[] = {
    "solves_held", "solves_loaded", "solves_stolen",
    "finished", "stopped_with_incumbent", "stopped_without_incumbent",
    "without_value", "interrupted", "failed",
    "solve_seconds", "load_seconds", "stolen_load_seconds",
    "steal_attempts", "claims", "claim_seconds",
    "stolen_bytes", "slots", "slot_seconds", "startup_load_seconds",
    "copy_seconds", "copy_bytes"};

// A subproblem's files are its name with these added.
const char* const kFileEndings[] = {".mps", "_nonants.json"};

}  // namespace

struct Dispatcher::PassState {
  double start = 0.0;
  bool ownPodEmpty = false;
  std::vector<int> victims;  // other pods that may still have work
  double outOfWork = -1.0;   // when this rank first found nothing to claim
  bool killed = false;
  std::vector<Job*> running;
  long long solved = 0;
};

Dispatcher::~Dispatcher() {
  // Windows and communicators are freed only by finalize(), which is
  // collective; a destructor may run on one rank alone, or after MPI_Finalize.
  stopWorkers();
}

// ---------------------------------------------------------------------- setup

void Dispatcher::init(MPI_Comm comm, std::unique_ptr<Backend> backend,
                      const std::string& filesDir,
                      const std::vector<std::string>& homeNames, const Options& options) {
  if (used_) throw std::logic_error("a Dispatcher can be given to init only once");
  if (options.simultaneousSolves < 1) {
    throw std::invalid_argument("dispatcher: simultaneous solves must be at least 1");
  }
  if (options.modelsInMemory != 0 && options.modelsInMemory < options.simultaneousSolves) {
    throw std::invalid_argument(
        "dispatcher: models in memory must be at least the number of simultaneous solves");
  }
  if (options.podSize < 0 || options.mipStartsKept < 0) {
    throw std::invalid_argument(
        "dispatcher: pod size and MIP starts kept cannot be negative");
  }
  int provided = MPI_THREAD_SINGLE, isMain = 0;
  MPI_Query_thread(&provided);
  MPI_Is_thread_main(&isMain);
  if (provided < MPI_THREAD_FUNNELED) {
    throw std::runtime_error("dispatcher: MPI must provide at least MPI_THREAD_FUNNELED");
  }
  if (provided == MPI_THREAD_FUNNELED && !isMain) {
    throw std::runtime_error(
        "dispatcher: with MPI_THREAD_FUNNELED it must be called from the main thread");
  }

  used_ = true;  // even if what follows throws
  options_ = options;
  backend_ = std::move(backend);
  filesDir_ = filesDir;
  for (const char* name : kCounters) counters_[name] = 0.0;

  // No return code is looked at below, and mpi4py's communicators only return
  // them.  Communicators made from this one inherit the handler.
  MPI_Comm_dup(comm, &comm_);
  MPI_Comm_set_errhandler(comm_, MPI_ERRORS_ARE_FATAL);
  MPI_Comm_rank(comm_, &rank_);
  MPI_Comm_size(comm_, &size_);
  requireSame({options_.podSize, options_.mipStartsKept},
              "the pod size and the number of MIP starts kept");
  random_.seed(static_cast<std::uint64_t>(rank_) + 1);
  if (options_.podSize > 0) {
    MPI_Comm_split(comm_, rank_ / options_.podSize, rank_, &podComm_);
  } else {
    MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &podComm_);
  }
  MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &nodeComm_);
  MPI_Comm_rank(podComm_, &podRank_);
  MPI_Comm_size(podComm_, &podSize_);

  // Slots, made once: the held ones, then one per worker for the rest.
  numHome_ = static_cast<int>(homeNames.size());
  const int K = options_.simultaneousSolves;
  const int numHeld = options_.modelsInMemory == 0
                          ? numHome_
                          : std::min(numHome_, options_.modelsInMemory - K);
  const double slotStart = now();
  held_.resize(numHeld);
  streaming_.resize(K);
  for (Slot& slot : held_) slot.model = backend_->makeSlot();
  for (Slot& slot : streaming_) slot.model = backend_->makeSlot();
  for (Slot& slot : streaming_) freeStreaming_.push_back(&slot);
  counters_["slots"] = numHeld + K;
  counters_["slot_seconds"] = now() - slotStart;

  // Load every home subproblem once: its sizes go into the table, and the time
  // it takes decides which ones are worth keeping loaded (chooseHeld).  Until
  // then the first ones are kept.
  std::vector<ModelInfo> infos;
  homeLoadSeconds_.assign(numHome_, 0.0);
  for (int h = 0; h < numHome_; ++h) {
    // After the first load, which shows mistakes in the files and options:
    // a run that ends by an exception leaves the copies behind.
    if (h == 1 && !options_.nodeLocalDir.empty()) copyFiles(homeNames);
    Slot& slot = h < numHeld ? held_[h] : streaming_[0];
    const double t = now();
    infos.push_back(slot.model->load((localDir_.empty() ? filesDir_ : localDir_) + "/" +
                                         homeNames[h], homeNames[h]));
    homeLoadSeconds_[h] = now() - t;
    counters_["startup_load_seconds"] += homeLoadSeconds_[h];
    slot.current = h;  // made global below
  }
  if (numHome_ < 2 && !options_.nodeLocalDir.empty()) copyFiles(homeNames);  // collective

  exchangeTable(homeNames, infos);
  for (int h = 0; h < numHeld; ++h) held_[h].reserved = held_[h].current = firstHome_ + h;
  if (streaming_[0].current >= 0) streaming_[0].current += firstHome_;
  makeWindows();
  startWorkers();
  ready_ = true;
}

// Throw, on every rank, unless every rank gives the same values.  No rank
// returns before all have called.
void Dispatcher::requireSame(const std::vector<long long>& values, const std::string& what) {
  std::vector<long long> low(values);
  for (long long v : values) low.push_back(-v);
  MPI_Allreduce(MPI_IN_PLACE, low.data(), static_cast<int>(low.size()), MPI_LONG_LONG, MPI_MIN,
                comm_);
  for (size_t k = 0; k < values.size(); ++k) {
    if (low[k] != -low[values.size() + k]) {
      throw std::invalid_argument("dispatcher: " + what + " must be the same on every rank");
    }
  }
}

// Copy this rank's files to a directory made for this run on its compute node.
void Dispatcher::copyFiles(const std::vector<std::string>& names) {
  namespace fs = std::filesystem;
  const double start = now();
  int nodeRank = 0;
  MPI_Comm_rank(nodeComm_, &nodeRank);
  std::string path = options_.nodeLocalDir + "/mpisppy_dispatch_XXXXXX";
  int error = 0;
  if (nodeRank == 0 && mkdtemp(path.data()) == nullptr) error = errno;
  MPI_Bcast(&error, 1, MPI_INT, 0, nodeComm_);
  if (error != 0) {
    throw std::runtime_error("dispatcher: cannot make a directory in " +
                             options_.nodeLocalDir + ": " + std::strerror(error));
  }
  MPI_Bcast(path.data(), static_cast<int>(path.size()), MPI_CHAR, 0, nodeComm_);
  localDir_ = path;
  for (const std::string& name : names) {
    for (const char* ending : kFileEndings) {
      fs::copy_file(filesDir_ + "/" + name + ending, localDir_ + "/" + name + ending);
    }
    counters_["copy_bytes"] += static_cast<double>(fileBytes(localDir_ + "/" + name));
  }
  counters_["copy_seconds"] = now() - start;
}

std::uintmax_t Dispatcher::fileBytes(const std::string& prefix) const {
  std::uintmax_t bytes = 0;
  for (const char* ending : kFileEndings) {
    std::error_code error;  // stand-in models have no files
    const std::uintmax_t size = std::filesystem::file_size(prefix + ending, error);
    if (!error) bytes += size;
  }
  return bytes;
}

// Tell every rank about every subproblem and every pod.
void Dispatcher::exchangeTable(const std::vector<std::string>& names,
                               const std::vector<ModelInfo>& infos) {
  // Pods, numbered by the rank of their host, which is their lowest rank.
  int host = rank_;
  MPI_Bcast(&host, 1, MPI_INT, 0, podComm_);
  std::vector<int> hostOf(size_);
  MPI_Allgather(&host, 1, MPI_INT, hostOf.data(), 1, MPI_INT, comm_);
  std::map<int, int> podOfHost;
  for (int h : std::set<int>(hostOf.begin(), hostOf.end())) {
    podOfHost[h] = static_cast<int>(pods_.size());
    pods_.push_back(Pod{h, 0});
  }
  myPod_ = podOfHost[host];

  int node = rank_;
  MPI_Bcast(&node, 1, MPI_INT, 0, nodeComm_);
  std::vector<int> nodeOf(size_);
  MPI_Allgather(&node, 1, MPI_INT, nodeOf.data(), 1, MPI_INT, comm_);

  auto gatherCounts = [&](int mine, std::vector<int>& counts, std::vector<int>& starts) {
    counts.resize(size_);
    starts.assign(size_, 0);
    MPI_Allgather(&mine, 1, MPI_INT, counts.data(), 1, MPI_INT, comm_);
    std::partial_sum(counts.begin(), counts.end() - 1, starts.begin() + 1);
    return starts.back() + counts.back();
  };

  std::string chars;  // names, each ended by a zero
  std::vector<int> sizes;
  std::vector<double> probabilities;
  for (size_t h = 0; h < names.size(); ++h) {
    chars += names[h];
    chars += '\0';
    sizes.push_back(infos[h].nonants);
    sizes.push_back(infos[h].vars);
    probabilities.push_back(infos[h].probability);
  }
  std::vector<int> counts, starts, charCounts, charStarts;
  const int total = gatherCounts(numHome_, counts, starts);
  if (total == 0) throw std::invalid_argument("dispatcher: there are no subproblems");
  const int totalChars = gatherCounts(static_cast<int>(chars.size()), charCounts, charStarts);
  std::string allChars(totalChars, '\0');
  MPI_Allgatherv(chars.data(), static_cast<int>(chars.size()), MPI_CHAR, allChars.data(),
                 charCounts.data(), charStarts.data(), MPI_CHAR, comm_);
  std::vector<double> allProbabilities(total);
  MPI_Allgatherv(probabilities.data(), numHome_, MPI_DOUBLE, allProbabilities.data(),
                 counts.data(), starts.data(), MPI_DOUBLE, comm_);
  firstHome_ = starts[rank_];
  std::vector<int> counts2(size_), starts2(size_);
  for (int r = 0; r < size_; ++r) {
    counts2[r] = 2 * counts[r];
    starts2[r] = 2 * starts[r];
  }
  std::vector<int> allSizes(2 * static_cast<size_t>(total));
  MPI_Allgatherv(sizes.data(), 2 * numHome_, MPI_INT, allSizes.data(), counts2.data(),
                 starts2.data(), MPI_INT, comm_);

  table_.resize(total);
  std::set<std::string> seen;
  size_t at = 0;
  for (int r = 0, s = 0; r < size_; ++r) {
    MPI_Aint inputAt = 0, recordAt = 0;
    for (int h = 0; h < counts[r]; ++h, ++s) {
      Entry& e = table_[s];
      e.name = allChars.c_str() + at;
      at += e.name.size() + 1;
      e.home = r;
      e.pod = podOfHost[hostOf[r]];
      e.onNode = nodeOf[r] == node;
      e.nonants = allSizes[2 * static_cast<size_t>(s)];
      e.vars = allSizes[2 * static_cast<size_t>(s) + 1];
      e.probability = allProbabilities[s];
      e.inputAt = inputAt;
      e.recordAt = recordAt;
      inputAt += 3 * static_cast<MPI_Aint>(e.nonants);
      recordAt += kHeaderDoubles + static_cast<MPI_Aint>(options_.mipStartsKept) * e.vars;
      ++pods_[e.pod].count;
      if (!seen.insert(e.name).second) {
        throw std::invalid_argument("dispatcher: subproblem '" + e.name +
                                    "' has more than one home");
      }
      if (!std::isfinite(e.probability) || e.probability < 0.0) {
        throw std::invalid_argument("dispatcher: the probability of subproblem '" + e.name +
                                    "' is " + std::to_string(e.probability));
      }
    }
  }
}

void Dispatcher::makeWindows() {
  MPI_Aint claims = rank_ == pods_[myPod_].host ? 1 + pods_[myPod_].count : 0;
  MPI_Aint inputs = 0, records = 0;
  if (numHome_ > 0) {
    const Entry& last = table_[firstHome_ + numHome_ - 1];
    inputs = last.inputAt + 3 * static_cast<MPI_Aint>(last.nonants);
    records = last.recordAt + kHeaderDoubles +
              static_cast<MPI_Aint>(options_.mipStartsKept) * last.vars;
  }
  // Every element is 8 bytes, so offsets are in elements.  All bits zero is
  // an empty record.
  auto make = [&](MPI_Aint count, MPI_Win* win) {
    void* memory = nullptr;
    MPI_Win_allocate(count * 8, 8, MPI_INFO_NULL, comm_, &memory, win);
    if (count > 0) std::memset(memory, 0, static_cast<size_t>(count) * 8);
    MPI_Win_lock_all(0, *win);
    MPI_Win_sync(*win);
  };
  make(claims, &claimWin_);
  make(inputs, &inputWin_);
  make(records, &recordWin_);
  MPI_Barrier(comm_);
}

std::string Dispatcher::filePrefix(int subproblem) const {
  const Entry& e = table_[subproblem];
  return (localDir_.empty() || !e.onNode ? filesDir_ : localDir_) + "/" + e.name;
}

void Dispatcher::setKillCheck(std::function<bool()> check, double seconds) {
  if (!(seconds > 0.0)) {
    throw std::invalid_argument("dispatcher: the kill check period must be positive");
  }
  killCheck_ = std::move(check);
  killCheckSeconds_ = seconds;
}

// --------------------------------------------------------------------- a pass

PassResult Dispatcher::runPass(const PassKind& kind, long long writeId,
                               const std::vector<std::vector<double>>& W,
                               const std::vector<std::vector<double>>& lb,
                               const std::vector<std::vector<double>>& ub) {
  if (!ready_) throw std::logic_error("Dispatcher::runPass called before init");
  if (broken_) {
    throw std::logic_error("Dispatcher::runPass called after a pass that threw an exception");
  }
  auto check = [&](const char* what, const std::vector<std::vector<double>>& v) {
    if (static_cast<int>(v.size()) != numHome_) {
      throw std::invalid_argument(std::string("dispatcher: ") + what + " has " +
                                  std::to_string(v.size()) + " entries for " +
                                  std::to_string(numHome_) + " subproblems");
    }
    for (int h = 0; h < numHome_; ++h) {
      const Entry& e = table_[firstHome_ + h];
      if (static_cast<int>(v[h].size()) != e.nonants) {
        throw std::invalid_argument(std::string("dispatcher: ") + what + " of '" + e.name +
                                    "' has " + std::to_string(v[h].size()) +
                                    " values for " + std::to_string(e.nonants) + " nonants");
      }
    }
  };
  if (kind.usesW) check("W", W);
  check("lb", lb);
  check("ub", ub);

  abort_.store(false);
  startPass(kind, writeId, W, lb, ub);

  PassState state;
  state.start = now();
  for (int p = 0; p < numPods(); ++p) {
    if (p != myPod_ && pods_[p].count > 0) state.victims.push_back(p);
  }
  lastKillCheck_ = -std::numeric_limits<double>::infinity();

  PassResult result;
  try {
    runJobs(kind, writeId, state, result);
  } catch (...) {
    // For example, the kill check threw.  No worker may outlive this call with
    // a job in its hands.  Other ranks may still be in this pass, so there
    // can be no next one.
    broken_ = true;
    abort_.store(true);
    while (!state.running.empty()) {
      for (Job* job : state.running) job->slot->model->interrupt();
      if (auto job = takeDone(kPollSeconds)) {
        job->slot->current = -1;  // its load may have failed
        std::erase(state.running, job.get());
      }
    }
    freeStreaming_.clear();
    for (Slot& slot : streaming_) freeStreaming_.push_back(&slot);
    throw;
  }

  // Other ranks may still claim from this rank's window, so keep calling MPI
  // until all have come this far.
  double mine[5] = {result.value, state.killed ? 1.0 : 0.0,
                    static_cast<double>(result.failed),
                    static_cast<double>(result.withoutValue),
                    static_cast<double>(state.solved)};
  double all[5];
  MPI_Request request;
  MPI_Iallreduce(mine, all, 5, MPI_DOUBLE, MPI_SUM, comm_, &request);
  for (int finished = 0;;) {
    MPI_Test(&request, &finished, MPI_STATUS_IGNORE);
    if (finished) break;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  result.value = all[0];
  result.killed = all[1] > 0.0;
  result.failed = std::llround(all[2]);
  result.withoutValue = std::llround(all[3]);
  if (!result.killed && std::llround(all[4]) != numSubproblems()) {
    throw std::logic_error("dispatcher: a pass ended with " +
                           std::to_string(std::llround(all[4])) + " solves of " +
                           std::to_string(numSubproblems()) + " subproblems");
  }
  result.complete = !result.killed && result.failed == 0 && result.withoutValue == 0 &&
                    std::isfinite(result.value);

  const double end = now();
  passSeconds_.push_back(end - state.start);
  outOfWorkSeconds_.push_back(
      (state.outOfWork < 0.0 ? end : state.outOfWork) - state.start);
  return result;
}

// Publish this rank's inputs, and let each pod's host order the pod's claims.
// Nothing can be claimed until every rank has done both.
void Dispatcher::startPass(const PassKind& kind, long long writeId,
                           const std::vector<std::vector<double>>& W,
                           const std::vector<std::vector<double>>& lb,
                           const std::vector<std::vector<double>>& ub) {
  std::vector<double> inputs, means(numHome_);
  std::vector<RecordHeader> headers(numHome_);
  for (int h = 0; h < numHome_; ++h) {
    const Entry& e = table_[firstHome_ + h];
    if (kind.usesW) {
      inputs.insert(inputs.end(), W[h].begin(), W[h].end());
    } else {
      inputs.insert(inputs.end(), e.nonants, 0.0);
    }
    inputs.insert(inputs.end(), lb[h].begin(), lb[h].end());
    inputs.insert(inputs.end(), ub[h].begin(), ub[h].end());
    MPI_Get(&headers[h], kHeaderDoubles, MPI_DOUBLE, rank_, e.recordAt, kHeaderDoubles,
            MPI_DOUBLE, recordWin_);
  }
  if (numHome_ > 0) {
    MPI_Put(inputs.data(), static_cast<int>(inputs.size()), MPI_DOUBLE, rank_, 0,
            static_cast<int>(inputs.size()), MPI_DOUBLE, inputWin_);
    MPI_Win_flush(rank_, inputWin_);
    MPI_Win_flush(rank_, recordWin_);
  }
  // A subproblem never solved yet goes first: it might be the longest.
  for (int h = 0; h < numHome_; ++h) {
    means[h] = headers[h].solves > 0 ? headers[h].meanSeconds
                                     : std::numeric_limits<double>::infinity();
  }
  chooseHeld(means);

  std::vector<int> counts(podSize_), starts(podSize_, 0);
  MPI_Gather(&numHome_, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, podComm_);
  if (podRank_ == 0) {
    std::partial_sum(counts.begin(), counts.end() - 1, starts.begin() + 1);
  }
  std::vector<double> podMeans(podRank_ == 0 ? pods_[myPod_].count : 0);
  MPI_Gatherv(means.data(), numHome_, MPI_DOUBLE, podMeans.data(), counts.data(),
              starts.data(), MPI_DOUBLE, 0, podComm_);
  if (podRank_ == 0) {
    // Ranks have the same order in the pod as in the cylinder, so the gathered
    // order is the order of table_.
    std::vector<int> members;
    for (int s = 0; s < numSubproblems(); ++s) {
      if (table_[s].pod == myPod_) members.push_back(s);
    }
    std::vector<int> order(members.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return podMeans[a] > podMeans[b]; });
    std::vector<std::int64_t> list{0};  // the counter
    for (int k : order) list.push_back(members[k]);
    MPI_Put(list.data(), static_cast<int>(list.size()), MPI_INT64_T, rank_, 0,
            static_cast<int>(list.size()), MPI_INT64_T, claimWin_);
    MPI_Win_flush(rank_, claimWin_);
  }
  requireSame({writeId, kind.usesW}, "the write id of a pass");  // and a barrier
}

// Once, when every home subproblem has been solved: keep loaded the ones whose
// load is the largest share of their solve time.
void Dispatcher::chooseHeld(const std::vector<double>& meanSeconds) {
  if (heldChosen_ || static_cast<int>(held_.size()) == numHome_) return;
  if (std::any_of(meanSeconds.begin(), meanSeconds.end(),
                  [](double m) { return std::isinf(m); })) {
    return;
  }
  std::vector<int> order(numHome_);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return homeLoadSeconds_[a] * meanSeconds[b] > homeLoadSeconds_[b] * meanSeconds[a];
  });
  std::set<int> chosen;
  for (size_t k = 0; k < held_.size(); ++k) chosen.insert(firstHome_ + order[k]);
  // Slots that already have a chosen one keep it.
  for (Slot& slot : held_) {
    if (chosen.erase(slot.reserved) == 0) slot.reserved = -1;
  }
  for (Slot& slot : held_) {
    if (slot.reserved < 0) {
      slot.reserved = *chosen.begin();
      chosen.erase(chosen.begin());
    }
  }
  heldChosen_ = true;
}

// Take the next subproblem of a pod's list: its number, or -1 if none is left.
int Dispatcher::claim(int pod) {
  const double start = now();
  const std::int64_t one = 1;
  std::int64_t ticket = 0, subproblem = -1;
  const int host = pods_[pod].host;
  MPI_Fetch_and_op(&one, &ticket, MPI_INT64_T, host, 0, MPI_SUM, claimWin_);
  MPI_Win_flush(host, claimWin_);
  const double seconds = now() - start;
  counters_["claims"] += 1;
  counters_["claim_seconds"] += seconds;
  maxClaimSeconds_ = std::max(maxClaimSeconds_, seconds);
  if (ticket >= pods_[pod].count) return -1;
  MPI_Get(&subproblem, 1, MPI_INT64_T, host, 1 + static_cast<MPI_Aint>(ticket), 1,
          MPI_INT64_T, claimWin_);
  MPI_Win_flush(host, claimWin_);
  return static_cast<int>(subproblem);
}

// From this rank's pod if it can, else from others at random.  There is no work
// left for this rank once it has found every pod empty; a pod found empty is
// not tried again in the same pass.
int Dispatcher::claimNext(PassState& state) {
  if (!state.ownPodEmpty) {
    const int s = pods_[myPod_].count > 0 ? claim(myPod_) : -1;
    if (s >= 0) return s;
    state.ownPodEmpty = true;
  }
  while (!state.victims.empty()) {
    std::uniform_int_distribution<size_t> pick(0, state.victims.size() - 1);
    const size_t v = pick(random_);
    counters_["steal_attempts"] += 1;
    const int s = claim(state.victims[v]);
    if (s >= 0) return s;
    state.victims[v] = state.victims.back();
    state.victims.pop_back();
  }
  return -1;
}

// Fetch what a solve needs from the subproblem's home, and pick a slot.
std::unique_ptr<Dispatcher::Job> Dispatcher::makeJob(int subproblem, const PassKind& kind,
                                                     long long writeId) {
  const Entry& e = table_[subproblem];
  auto job = std::make_unique<Job>();
  job->subproblem = subproblem;
  std::vector<double> input(3 * static_cast<size_t>(e.nonants));
  std::vector<double> record(kHeaderDoubles +
                             static_cast<size_t>(options_.mipStartsKept) * e.vars);
  MPI_Get(input.data(), static_cast<int>(input.size()), MPI_DOUBLE, e.home, e.inputAt,
          static_cast<int>(input.size()), MPI_DOUBLE, inputWin_);
  MPI_Get(record.data(), static_cast<int>(record.size()), MPI_DOUBLE, e.home, e.recordAt,
          static_cast<int>(record.size()), MPI_DOUBLE, recordWin_);
  MPI_Win_flush(e.home, inputWin_);
  MPI_Win_flush(e.home, recordWin_);

  const auto n = static_cast<std::ptrdiff_t>(e.nonants);
  job->input.writeId = writeId;
  job->input.useW = kind.usesW;
  job->input.W.assign(input.begin(), input.begin() + n);
  job->input.lb.assign(input.begin() + n, input.begin() + 2 * n);
  job->input.ub.assign(input.begin() + 2 * n, input.end());
  std::memcpy(&job->header, record.data(), sizeof(RecordHeader));
  for (std::int64_t k = 1; k <= job->header.kept; ++k) {
    const std::int64_t where =
        (job->header.next - k + options_.mipStartsKept) % options_.mipStartsKept;
    const auto first = record.begin() + kHeaderDoubles + where * e.vars;
    job->input.starts.emplace_back(first, first + e.vars);
  }

  for (Slot& slot : held_) {
    if (slot.reserved == subproblem) job->slot = &slot;
  }
  if (job->slot == nullptr) {
    // There is one streaming slot per worker, and a worker is free.
    auto it = std::find_if(freeStreaming_.begin(), freeStreaming_.end(),
                           [&](Slot* slot) { return slot->current == subproblem; });
    if (it == freeStreaming_.end()) it = freeStreaming_.begin();
    job->slot = *it;
    freeStreaming_.erase(it);
  }
  job->load = job->slot->current != subproblem;
  job->slot->current = subproblem;
  return job;
}

// Count a finished solve, and write its record back to the home rank.
void Dispatcher::finishJob(Job& job, const PassKind& kind, long long writeId,
                           PassState& state, PassResult& result) {
  const Entry& e = table_[job.subproblem];
  const SolveOutcome& outcome = job.outcome;
  const bool stolen = e.pod != myPod_;
  if (job.slot->reserved < 0) freeStreaming_.push_back(job.slot);
  if (job.load) {
    counters_[stolen ? "stolen_load_seconds" : "load_seconds"] += job.loadSeconds;
    if (stolen) {
      counters_["stolen_bytes"] += static_cast<double>(fileBytes(filePrefix(job.subproblem)));
    }
  }
  counters_["solve_seconds"] += job.solveSeconds;

  if (outcome.status == SolveStatus::interrupted) {
    counters_["interrupted"] += 1;
    return;
  }
  ++state.solved;
  const char* source = stolen ? "stolen" : job.load ? "loaded" : "held";
  counters_[std::string("solves_") + source] += 1;
  result.solves.push_back(SolveRow{e.name, source, job.loadSeconds, job.solveSeconds});

  // The time counts in any case, so that a subproblem that always fails is not
  // forever taken for one never solved.
  RecordHeader& header = job.header;
  header.meanSeconds = header.solves == 0
                           ? job.solveSeconds
                           : kNewestSolveWeight * job.solveSeconds +
                                 (1.0 - kNewestSolveWeight) * header.meanSeconds;
  ++header.solves;

  if (outcome.status == SolveStatus::failed) {
    putHeader(e, header);
    counters_["failed"] += 1;
    ++result.failed;
    result.failures.push_back(e.name + ": " + outcome.message);
    job.slot->current = -1;  // load it afresh next time
    return;
  }
  const bool hasIncumbent = !outcome.incumbent.empty();
  counters_[outcome.status == SolveStatus::finished ? "finished"
            : hasIncumbent                          ? "stopped_with_incumbent"
                                                    : "stopped_without_incumbent"] += 1;

  const auto value = kind.contribution(outcome);
  if (value) {
    result.value += e.probability * *value;
    header.lastValue = *value;
    header.lastWriteId = writeId;
  } else {
    ++result.withoutValue;
    counters_["without_value"] += 1;
  }
  if (hasIncumbent && options_.mipStartsKept > 0) {
    if (static_cast<int>(outcome.incumbent.size()) != e.vars) {
      throw std::logic_error("dispatcher: the incumbent of '" + e.name + "' has " +
                             std::to_string(outcome.incumbent.size()) + " values for " +
                             std::to_string(e.vars) + " variables");
    }
    MPI_Put(outcome.incumbent.data(), e.vars, MPI_DOUBLE, e.home,
            e.recordAt + kHeaderDoubles + static_cast<MPI_Aint>(header.next) * e.vars, e.vars,
            MPI_DOUBLE, recordWin_);
    header.next = (header.next + 1) % options_.mipStartsKept;
    header.kept = std::min<std::int64_t>(header.kept + 1, options_.mipStartsKept);
  }
  putHeader(e, header);
}

// Also completes the puts of the record made before this one.
void Dispatcher::putHeader(const Entry& e, const RecordHeader& header) {
  MPI_Put(&header, kHeaderDoubles, MPI_DOUBLE, e.home, e.recordAt, kHeaderDoubles,
          MPI_DOUBLE, recordWin_);
  MPI_Win_flush(e.home, recordWin_);
}

void Dispatcher::runJobs(const PassKind& kind, long long writeId, PassState& state,
                         PassResult& result) {
  bool moreToClaim = true;
  while (true) {
    if (!state.killed && killed()) {
      state.killed = true;
      abort_.store(true);
    }
    if (state.killed) moreToClaim = false;
    while (moreToClaim &&
           static_cast<int>(state.running.size()) < options_.simultaneousSolves) {
      const int s = claimNext(state);
      if (s < 0) {
        moreToClaim = false;
        state.outOfWork = now();
        break;
      }
      auto job = makeJob(s, kind, writeId);
      state.running.push_back(job.get());
      submit(std::move(job));
    }
    if (state.running.empty()) return;
    if (state.killed) {
      // Again on every turn: a solve that had not begun would miss one.
      for (Job* job : state.running) job->slot->model->interrupt();
    }
    progress();
    if (auto job = takeDone(kPollSeconds)) {
      std::erase(state.running, job.get());
      finishJob(*job, kind, writeId, state, result);
    }
  }
}

bool Dispatcher::killed() {
  if (!killCheck_) return false;
  const double t = now();
  if (t - lastKillCheck_ < killCheckSeconds_) return false;
  lastKillCheck_ = t;
  return killCheck_();
}

// Any MPI call will do; this one lets the library serve the other ranks.
void Dispatcher::progress() {
  int flag = 0;
  MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, comm_, &flag, MPI_STATUS_IGNORE);
}

// -------------------------------------------------------------------- workers

void Dispatcher::startWorkers() {
  stopping_ = false;
  for (int k = 0; k < options_.simultaneousSolves; ++k) {
    workers_.emplace_back([this] { work(); });
  }
}

void Dispatcher::stopWorkers() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  toDo_.notify_all();
  for (std::thread& worker : workers_) worker.join();
  workers_.clear();
}

void Dispatcher::work() {
  while (true) {
    std::unique_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      toDo_.wait(lock, [this] { return stopping_ || !todoJobs_.empty(); });
      if (stopping_) return;
      job = std::move(todoJobs_.front());
      todoJobs_.pop_front();
    }
    const Entry& e = table_[job->subproblem];
    double start = now();
    bool solving = false;
    try {
      if (job->load) {
        job->slot->model->load(filePrefix(job->subproblem), e.name);
        job->loadSeconds = now() - start;
        start = now();
      }
      solving = true;
      job->outcome = job->slot->model->solve(job->input, abort_);
    } catch (const std::exception& error) {
      job->outcome = SolveOutcome{};
      job->outcome.message = error.what();
    } catch (...) {
      job->outcome = SolveOutcome{};
      job->outcome.message = "unknown exception";
    }
    (solving ? job->solveSeconds : job->loadSeconds) = now() - start;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      doneJobs_.push_back(std::move(job));
    }
    done_.notify_one();
  }
}

void Dispatcher::submit(std::unique_ptr<Job> job) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    todoJobs_.push_back(std::move(job));
  }
  toDo_.notify_one();
}

std::unique_ptr<Dispatcher::Job> Dispatcher::takeDone(double waitSeconds) {
  std::unique_lock<std::mutex> lock(mutex_);
  done_.wait_for(lock, std::chrono::duration<double>(waitSeconds),
                 [this] { return !doneJobs_.empty(); });
  if (doneJobs_.empty()) return nullptr;
  auto job = std::move(doneJobs_.front());
  doneJobs_.pop_front();
  return job;
}

// ------------------------------------------------------------- end of the run

std::map<std::string, Statistic> Dispatcher::finalStatistics() {
  if (!ready_) throw std::logic_error("Dispatcher::finalStatistics called before init");
  std::map<std::string, Statistic> stats;
  auto reduce = [&](const std::string& name, double mine) {
    double low[2] = {mine, -mine}, both[2];
    Statistic& s = stats[name];
    MPI_Allreduce(&mine, &s.sum, 1, MPI_DOUBLE, MPI_SUM, comm_);
    MPI_Allreduce(low, both, 2, MPI_DOUBLE, MPI_MIN, comm_);
    s.min = both[0];
    s.max = -both[1];
  };
  for (const char* name : kCounters) reduce(name, counters_[name]);
  reduce("max_claim_seconds", maxClaimSeconds_);

  // Per pass: its length, and its tail, from the first rank that found nothing
  // to claim to the end.  Here min, max and sum are over passes.
  const int passes = static_cast<int>(passSeconds_.size());
  std::vector<double> length(passes), firstOut(passes);
  MPI_Allreduce(passSeconds_.data(), length.data(), passes, MPI_DOUBLE, MPI_MAX, comm_);
  MPI_Allreduce(outOfWorkSeconds_.data(), firstOut.data(), passes, MPI_DOUBLE, MPI_MIN, comm_);
  std::vector<double> tail(passes);
  for (int p = 0; p < passes; ++p) tail[p] = length[p] - firstOut[p];
  auto overPasses = [&](const std::string& name, const std::vector<double>& v) {
    Statistic& s = stats[name];
    if (v.empty()) return;
    s.sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.min = *std::min_element(v.begin(), v.end());
    s.max = *std::max_element(v.begin(), v.end());
  };
  overPasses("pass_seconds", length);
  overPasses("tail_seconds", tail);
  stats["passes"] = Statistic{double(passes), double(passes), double(passes)};
  double workers = options_.simultaneousSolves;
  MPI_Allreduce(MPI_IN_PLACE, &workers, 1, MPI_DOUBLE, MPI_SUM, comm_);
  const double capacity = workers * stats["pass_seconds"].sum;
  const double used = capacity > 0.0 ? stats["solve_seconds"].sum / capacity : 0.0;
  stats["utilization"] = Statistic{used, used, used};
  return stats;
}

void Dispatcher::finalize() {
  if (!ready_) return;
  stopWorkers();
  held_.clear();
  streaming_.clear();
  freeStreaming_.clear();
  for (MPI_Win* win : {&claimWin_, &inputWin_, &recordWin_}) {
    MPI_Win_unlock_all(*win);
    MPI_Win_free(win);
  }
  if (!localDir_.empty()) {
    int nodeRank = 0;
    MPI_Comm_rank(nodeComm_, &nodeRank);
    MPI_Barrier(nodeComm_);
    std::error_code error;  // leaving the copies behind is no reason to fail
    if (nodeRank == 0) std::filesystem::remove_all(localDir_, error);
  }
  MPI_Comm_free(&nodeComm_);
  MPI_Comm_free(&podComm_);
  MPI_Comm_free(&comm_);
  ready_ = false;
}

}  // namespace dispatch
