///////////////////////////////////////////////////////////////////////////////
// mpi-sppy: MPI-based Stochastic Programming in PYthon
//
// Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
// Sustainable Energy, LLC, The Regents of the University of California, et al.
// All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
// full copyright and license information.
///////////////////////////////////////////////////////////////////////////////
// The mpisppy_dispatch module.

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dispatch/dispatcher.hpp"
#include "dispatch/solver_slot.hpp"
#include "dispatch/stand_in.hpp"
#include "utils/mpi4py_comm.hpp"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<std::vector<double>> toVectors(const std::vector<Array>& arrays) {
  std::vector<std::vector<double>> vectors;
  vectors.reserve(arrays.size());
  for (const Array& a : arrays) vectors.emplace_back(a.data(), a.data() + a.size());
  return vectors;
}

// Takes options out of a dict by name, so that one left over is a mistake.
class DictReader {
public:
  DictReader(const py::dict& options, std::string what)
      : options_(py::reinterpret_steal<py::dict>(PyDict_Copy(options.ptr()))),
        what_(std::move(what)) {}
  template <typename T>
  void take(const char* name, T& value) {
    if (options_.contains(name)) value = options_.attr("pop")(name).template cast<T>();
  }
  py::object takeObject(const char* name) {
    return options_.contains(name) ? py::object(options_.attr("pop")(name)) : py::none();
  }
  void finish() const {
    if (options_.empty()) return;
    throw std::invalid_argument("unknown " + what_ + " option: " +
                                py::str(options_).cast<std::string>());
  }

private:
  py::dict options_;
  std::string what_;
};

class PyDispatcher {
public:
  void init(py::handle comm, const std::string& filesDir,
            const std::vector<std::string>& homeNames, const py::dict& optionsDict) {
    dispatch::Options options;
    DictReader reader(optionsDict, "dispatcher");
    reader.take("simultaneous_solves", options.simultaneousSolves);
    reader.take("models_in_memory", options.modelsInMemory);
    reader.take("pod_size", options.podSize);
    reader.take("mip_starts_kept", options.mipStartsKept);
    reader.take("node_local_dir", options.nodeLocalDir);
    std::map<std::string, std::string> solverOptions;
    reader.take("solver_options", solverOptions);
    const py::object standIn = reader.takeObject("stand_in");
    reader.finish();
    std::unique_ptr<dispatch::Backend> backend;
    if (standIn.is_none()) {
      solverOptions_->set(std::move(solverOptions));
      backend = std::make_unique<dispatch::SolverBackend>(solverOptions_);
    } else {
      backend = standInBackend(standIn.cast<py::dict>(), options.mipStartsKept);
    }
    MPI_Comm c = py_comm_to_mpi(comm);
    py::gil_scoped_release release;
    dispatcher_.init(c, std::move(backend), filesDir, homeNames, options);
  }

  static std::unique_ptr<dispatch::Backend> standInBackend(const py::dict& optionsDict,
                                                           int mipStartsKept) {
    dispatch::StandInOptions fake;
    fake.mipStartsKept = mipStartsKept;
    DictReader fakeReader(optionsDict, "stand_in");
    fakeReader.take("nonants", fake.nonants);
    fakeReader.take("vars", fake.vars);
    fakeReader.take("probability", fake.probability);
    fakeReader.take("load_seconds", fake.loadSeconds);
    fakeReader.take("solve_seconds", fake.solveSeconds);
    fakeReader.take("seconds_of", fake.secondsOf);
    fakeReader.take("fails", fake.fails);
    fakeReader.take("stops_with_no_bound", fake.stopsWithNoBound);
    fakeReader.finish();
    return std::make_unique<dispatch::StandInBackend>(std::move(fake));
  }

  void setSolverOptions(std::map<std::string, std::string> options) {
    solverOptions_->set(std::move(options));
  }

  py::dict runPass(const std::string& kind, long long writeId,
                   const std::optional<std::vector<Array>>& W, const std::vector<Array>& lb,
                   const std::vector<Array>& ub) {
    if (kind != dispatch::lagrangianPass.name) {
      throw std::invalid_argument("unknown pass kind: " + kind);
    }
    if (!W) throw std::invalid_argument("a " + kind + " pass needs W");
    const auto w = toVectors(*W), l = toVectors(lb), u = toVectors(ub);
    dispatch::PassResult r;
    {
      py::gil_scoped_release release;
      r = dispatcher_.runPass(dispatch::lagrangianPass, writeId, w, l, u);
    }
    py::list solves;
    for (const dispatch::SolveRow& row : r.solves) {
      py::dict d;
      d["name"] = row.name;
      d["source"] = row.source;
      d["load_seconds"] = row.loadSeconds;
      d["solve_seconds"] = row.solveSeconds;
      solves.append(d);
    }
    py::dict result;
    result["value"] = r.value;
    result["complete"] = r.complete;
    result["killed"] = r.killed;
    result["failed"] = r.failed;
    result["without_value"] = r.withoutValue;
    result["solves"] = solves;
    result["failures"] = r.failures;
    return result;
  }

  void setKillCheck(py::function check, double seconds) {
    // Called by the dispatching thread, which has given up the GIL; the last
    // copy may also be destroyed without it.
    std::shared_ptr<py::function> held(new py::function(std::move(check)),
                                       [](py::function* f) {
                                         py::gil_scoped_acquire acquire;
                                         delete f;
                                       });
    dispatcher_.setKillCheck(
        [held] {
          py::gil_scoped_acquire acquire;
          return (*held)().cast<bool>();
        },
        seconds);
  }

  py::dict finalStatistics() {
    std::map<std::string, dispatch::Statistic> stats;
    {
      py::gil_scoped_release release;
      stats = dispatcher_.finalStatistics();
    }
    py::dict result;
    for (const auto& [name, s] : stats) {
      py::dict d;
      d["sum"] = s.sum;
      d["min"] = s.min;
      d["max"] = s.max;
      result[name.c_str()] = d;
    }
    return result;
  }

  void finalize() {
    py::gil_scoped_release release;
    dispatcher_.finalize();
  }

private:
  std::shared_ptr<dispatch::SolverOptions> solverOptions_ =
      std::make_shared<dispatch::SolverOptions>();
  dispatch::Dispatcher dispatcher_;
};

}  // namespace

PYBIND11_MODULE(mpisppy_dispatch, m) {
  m.doc() = "Dispatches the subproblems of a cylinder to its ranks and their threads";
  m.attr("solver_name") = dispatch::solverName;
  py::class_<PyDispatcher>(m, "Dispatcher")
      .def(py::init<>())
      .def("init", &PyDispatcher::init, py::arg("comm"), py::arg("files_dir"),
           py::arg("home_names"), py::arg("options"),
           "Collective over comm, an mpi4py communicator.  home_names are the "
           "subproblems this rank is home to.")
      .def("set_solver_options", &PyDispatcher::setSolverOptions, py::arg("options"),
           "Solver options, by the solver's own names, for the solves from now on.  "
           "Give every rank the same ones; one set before and left out now keeps its "
           "value.")
      .def("run_pass", &PyDispatcher::runPass, py::arg("kind"), py::arg("write_id"),
           py::arg("W"), py::arg("lb"), py::arg("ub"),
           "Solve every subproblem once, on whichever rank is free.  W, lb and ub "
           "hold one array per home subproblem.  Collective.")
      .def("set_kill_check", &PyDispatcher::setKillCheck, py::arg("check"),
           py::arg("seconds"),
           "check() is called about every `seconds` during a pass; once it returns "
           "True the pass ends early.  It must not make collective MPI calls.")
      .def("final_statistics", &PyDispatcher::finalStatistics,
           "Counters and times of the run, reduced over the ranks.  Collective.")
      .def("finalize", &PyDispatcher::finalize, "Collective.");
}
