###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Tests for pyfory-rebuild checkpoint cloning, NL digests, and resume."""

import copy
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from collections import namedtuple
from unittest import mock

import numpy as np
import pyomo

if pyomo.__version__ == "6.11.0":
    from pyomo.common.collections.component_map import ComponentMap
    from pyomo.core.base.set import FiniteScalarRangeSet, InfiniteScalarRangeSet

    # Pyomo 6.11.0 inherits a base-class hash rule without checking concrete
    # class hashability as in 6.10.1 - this is a temporary test workaround.
    ComponentMap.hasher.hashable(FiniteScalarRangeSet, False)
    ComponentMap.hasher.hashable(InfiniteScalarRangeSet, False)

import mpisppy.utils.checkpointing as checkpointing
from mpisppy.extensions.checkpointer import Checkpointer
from mpisppy.extensions.extension import Extension, RebuildSafeNoModelChanges
from mpisppy.tests.test_checkpoint import (
    SCENARIO_NAMES,
    CheckpointPayloadExtension,
    _flat_snapshot,
    _make_ph,
    _options,
    solver_available,
)
from mpisppy.tests.utils import subprocess_env


def _prox_integrality_scenario(sname, binary):
    import pyomo.environ as pyo

    from mpisppy.utils.sputils import attach_root_node

    model = pyo.ConcreteModel(name=sname)
    model.x = pyo.Var(domain=pyo.Binary if binary else pyo.Integers,
                      bounds=(0, 5))
    model.minimum = pyo.Constraint(expr=model.x >= 0.25 + int(sname[-1]) / 10)
    model.obj = pyo.Objective(expr=model.x)
    model._mpisppy_probability = "uniform"
    attach_root_node(model, model.obj.expr, [model.x])
    return model


def _prox_formulation(ph):
    """Compare expressions independently of the checkpoint snapshot codec."""
    import pyomo.environ as pyo
    from pyomo.repn import generate_standard_repn

    def expression(expr):
        repn = generate_standard_repn(expr)
        return (repn.constant,
                sorted((var.name, coef) for var, coef in
                       zip(repn.linear_vars, repn.linear_coefs)),
                sorted((tuple(var.name for var in pair), coef)
                       for pair, coef in
                       zip(repn.quadratic_vars, repn.quadratic_coefs)))

    result = {}
    for sname, scenario in ph.local_scenarios.items():
        managers = scenario._mpisppy_data.xsqvar_prox_approx or {}
        cuts = getattr(scenario._mpisppy_model, "xsqvar_cuts", {})
        result[sname] = (
            {manager.xvar.name: type(manager).__name__
             for manager in managers.values()},
            [(cut.name, expression(cut.body), pyo.value(cut.lower),
              pyo.value(cut.upper), cut.active) for cut in cuts.values()],
            expression(scenario.obj.expr),
        )
    return result


def _domain_suffix_scenario(sname, domain_kind):
    import pyomo.environ as pyo

    model = _prox_integrality_scenario(sname, binary=False)
    if domain_kind == "range":
        model.x.domain = pyo.RangeSet(0, 5)
    elif domain_kind == "boolean":
        model.x.domain = pyo.Boolean
    else:
        model.x.domain = pyo.Reals
        model.dual = pyo.Suffix(direction=(
            pyo.Suffix.IMPORT_EXPORT if domain_kind == "dual_both"
            else pyo.Suffix.IMPORT))
    return model


class _SeedDualSuffixes(RebuildSafeNoModelChanges):
    """Give suffix checkpoint tests stable values across solver interfaces."""

    def enditer(self):
        for scenario in self.opt.local_scenarios.values():
            dual = getattr(scenario, "dual", None)
            if dual is None:
                continue
            dual[scenario.minimum] = -123.0
            cuts = scenario._mpisppy_model.xsqvar_cuts
            cut = next(iter(cuts.values()), None)
            if cut is not None:
                dual[cut] = -456.0

    def checkpoint_state(self):
        return None

    def restore_state(self, state):
        if state is not None:
            raise ValueError("_SeedDualSuffixes has no extension state")


@unittest.skipUnless(checkpointing.pyfory_available and solver_available,
                     "pyfory and a solver are required")
class TestRebuildProximalIntegrality(unittest.TestCase):
    def test_relaxed_attachment_survives_enforcement_and_resume(self):
        from mpisppy.extensions.extension import MultiExtension
        from mpisppy.extensions.integer_relax_then_enforce import (
            IntegerRelaxThenEnforce,
        )
        from mpisppy.opt.ph import PH

        for binary, linearize in ((False, True), (True, True), (True, False)):
            for stop in (1, 4):
                with self.subTest(binary=binary, linearize=linearize, stop=stop), \
                        tempfile.TemporaryDirectory() as ckpt_dir:
                    def make(iters, write=False, resume=False):
                        options = _options(
                            iters, ckpt_dir=ckpt_dir if write else None,
                            resume_from=ckpt_dir if resume else None,
                            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
                            checkpoint_structural_cfg={
                                "model": "prox-integrality", "binary": binary},
                            linearize_proximal_terms=linearize,
                            linearize_binary_proximal_terms=True,
                            stop_at_iteration_number=6,
                            integer_relax_then_enforce_options={"ratio": 0.25})
                        classes = [IntegerRelaxThenEnforce]
                        if write:
                            classes.insert(0, Checkpointer)
                        return PH(
                            options, SCENARIO_NAMES, _prox_integrality_scenario,
                            scenario_creator_kwargs={"binary": binary},
                            extensions=MultiExtension,
                            extension_kwargs={"ext_classes": classes})

                    reference = make(6)
                    reference.ph_main(finalize=False)
                    writer = make(stop, write=True)
                    writer.ph_main(finalize=False)
                    self.assertEqual(
                        writer.extobject.extdict[
                            "IntegerRelaxThenEnforce"]._integers_relaxed,
                        stop == 1)
                    if linearize:
                        states = [
                            state for scenario in writer.local_scenarios.values()
                            for state in checkpointing._prox_approx_snapshot(
                                scenario).values()]
                        self.assertTrue(states)
                        self.assertTrue(all(
                            state["kind"] == "continuous" for state in states))
                        if stop == 4:
                            self.assertTrue(any(state["cut_records"]
                                                for state in states))
                    before = _prox_formulation(writer)
                    resumed = make(6 - stop, resume=True)
                    resumed.PH_Prep()
                    resumed.Iter0()
                    self.assertEqual(_prox_formulation(resumed), before)
                    resumed.iterk_loop()
                    resumed_values = _flat_snapshot(resumed)
                    for key, value in _flat_snapshot(reference).items():
                        self.assertAlmostEqual(
                            value, resumed_values[key], places=7)

                    if linearize:
                        scenario = next(iter(resumed.local_scenarios.values()))
                        snapshot = checkpointing._snapshot_rebuild_model(scenario)
                        snapshot["prox_approx"]["x"]["kind"] = "discrete"
                        with self.assertRaisesRegex(
                                checkpointing.CheckpointMismatch,
                                "does not match saved kind"):
                            checkpointing._replay_prox_approx(
                                resumed, scenario, snapshot)


class TestGenerationCopySelection(unittest.TestCase):
    def test_rebuild_sweep_requires_an_unambiguous_write_identity(self):
        with tempfile.TemporaryDirectory() as ckpt_dir:
            hub = os.path.join(ckpt_dir, "hub")
            for suffix, write_id in (("", "new"), (".retiring", "old")):
                path = os.path.join(hub, "gen_0001" + suffix)
                os.makedirs(path)
                with open(os.path.join(path, "hub_rank_0000.pkl"), "wb") as stream:
                    pickle.dump({"backend": "pyfory-rebuild",
                                 "write_id": write_id}, stream)
            self.assertEqual(
                checkpointing._generation_copy_for_manifest(
                    hub, 1, "pyfory-rebuild", "old"),
                os.path.join(hub, "gen_0001.retiring"))
            for write_id in (None, "missing"):
                with self.subTest(write_id=write_id):
                    checkpointing._publish_manifest(ckpt_dir, {
                        "generation": 1, "backend": "pyfory-rebuild",
                        "write_id": write_id})
                    with self.assertRaises(checkpointing.CheckpointMismatch):
                        checkpointing._sweep_uncommitted_generations(ckpt_dir, hub)
                    self.assertEqual(sorted(os.listdir(hub)),
                                     ["gen_0001", "gen_0001.retiring"])

    def test_dill_sweep_preserves_unreadable_candidates(self):
        for retiring in (False, True):
            with self.subTest(retiring=retiring), \
                    tempfile.TemporaryDirectory() as ckpt_dir:
                hub = os.path.join(ckpt_dir, "hub")
                final = os.path.join(hub, "gen_0001")
                os.makedirs(final)
                with open(os.path.join(final, "hub_rank_0000.pkl"), "wb"):
                    pass
                if retiring:
                    os.makedirs(final + ".retiring")
                    with open(os.path.join(final + ".retiring",
                                           "hub_rank_0000.pkl"), "wb") as stream:
                        pickle.dump({"backend": "dill-reload"}, stream)
                checkpointing._publish_manifest(ckpt_dir, {
                    "generation": 1, "backend": "dill-reload"})
                before = sorted(os.listdir(hub))
                checkpointing._sweep_uncommitted_generations(ckpt_dir, hub)
                self.assertEqual(sorted(os.listdir(hub)), before)
                with self.assertRaises(checkpointing.CheckpointMismatch):
                    checkpointing._generation_copy_for_manifest(
                        hub, 1, "dill-reload", None)

    def test_damaged_rank_leaf_does_not_select_a_different_copy(self):
        with tempfile.TemporaryDirectory() as ckpt_dir:
            opt = types.SimpleNamespace(
                options={"checkpoint_structural_cfg": {"model": "test"}},
                n_proc=2, cylinder_rank=1, local_scenarios={})
            manifest = {
                "generation": 1, "backend": "dill-reload", "n_proc": 2,
                "format_version": checkpointing.FORMAT_VERSION,
                "structural_fingerprint": checkpointing.structural_fingerprint(
                    opt.options),
            }
            checkpointing._publish_manifest(ckpt_dir, manifest)
            hub = os.path.join(ckpt_dir, "hub")
            for suffix in ("", ".retiring"):
                path = os.path.join(hub, "gen_0001" + suffix)
                os.makedirs(path)
                for rank in (0, 1):
                    with open(os.path.join(path, checkpointing._leaf_filename(rank)),
                              "wb") as stream:
                        if rank == 1 and not suffix:
                            continue
                        pickle.dump({"backend": "dill-reload"}, stream)
            # Simulate rank 1 serially. Its unreadable final leaf must be read
            # and fail, even though its retiring leaf is readable.
            with mock.patch.object(checkpointing, "require_backend_dependency"):
                with self.assertRaises(EOFError):
                    checkpointing.load_checkpoint(opt, ckpt_dir)


# A named tuple survives pickle, but is not registered with the pyfory codec.
RebuildModelMarker = namedtuple("RebuildModelMarker", "value lower_bound")


class RebuildSafeStateExtension(Extension):
    """Add late model structure that pyfory-rebuild must recreate."""

    checkpoint_rebuild_safe = True

    def checkpoint_state(self):
        return None

    def restore_state(self, state):
        pass

    @staticmethod
    def _install(scenario, state):
        import pyomo.environ as pyo

        var_name = state["variable_name"]
        constraint_name = state["constraint_name"]
        if scenario.find_component(var_name) is not None:
            return
        marker = pyo.Var(initialize=-5.0)
        scenario.add_component(var_name, marker)
        # A scalar Var is not constructed until it is attached to the
        # concrete scenario model. Fix it after add_component has constructed
        # it, so this extension accurately models a late-added Pyomo variable.
        marker.fix(-5.0)
        scenario.add_component(
            constraint_name,
            pyo.Constraint(expr=marker >= state["lower_bound"]))

    def enditer(self):
        state = self.checkpoint_model_state()
        for index, scenario in enumerate(self.opt.local_scenarios.values()):
            self._install(scenario, state)
            scenario.find_component(state["variable_name"]).set_value(
                73.0 + index)

    def checkpoint_model_state(self):
        return {
            "scenario_names": sorted(self.opt.local_scenarios),
            "variable_name": "rebuild_extension_marker",
            "constraint_name": "rebuild_extension_marker_lb",
            "lower_bound": -2.0,
            "marker": RebuildModelMarker(73.0, -2.0),
        }

    def restore_checkpoint_model_state(self, state):
        if (not isinstance(state, dict)
                or state.get("scenario_names")
                != sorted(self.opt.local_scenarios)):
            raise ValueError(
                "RebuildSafeStateExtension state does not match its local "
                "scenarios.")
        for scenario in self.opt.local_scenarios.values():
            self._install(scenario, state)
        self.restored_model_state = state


class RebuildMissingModelStateHooksExtension(Extension):
    """Declare rebuild support without implementing its model-state hooks."""

    checkpoint_rebuild_safe = True

    def checkpoint_state(self):
        return None

    def restore_state(self, state):
        pass


class RebuildUnencodableModelStateExtension(Extension):
    """Return model state that cannot be stored in the pickle leaf."""

    checkpoint_rebuild_safe = True

    def checkpoint_state(self):
        return None

    def restore_state(self, state):
        pass

    def checkpoint_model_state(self):
        return lambda: None

    def restore_checkpoint_model_state(self, state):
        pass


def _resume_rebuild_extension_and_dump(ckpt_dir, out_path):
    """Resume extension-added structure in a clean interpreter and report it."""
    options = _options(
        0, ckpt_dir=ckpt_dir, resume_from=ckpt_dir,
        checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND)
    ph = _make_ph(options, extension_name="rebuild_safe")
    ph.PH_Prep()
    ph.Iter0()
    scenarios = {}
    for sname, scenario in ph.local_scenarios.items():
        marker = scenario.find_component("rebuild_extension_marker")
        constraint = scenario.find_component(
            "rebuild_extension_marker_lb")
        scenarios[sname] = {
            "marker_value": float(marker.value),
            "constraint_present": constraint is not None,
            "component_layout": checkpointing._component_layout(scenario),
        }
    with open(out_path, "w") as stream:
        json.dump({
            "resumed": bool(getattr(ph, "_resumed_from_checkpoint", False)),
            "resume_iteration": int(getattr(ph, "_resume_iteration", 0)),
            "scenarios": scenarios,
        }, stream)


class TestPyforyRebuildProbeClone(unittest.TestCase):
    def test_dict_keys_set_initializers_survive_probe_clone(self):
        import pyomo.core.base.component as pyomo_component
        import pyomo.environ as pyo

        model = pyo.ConcreteModel()
        model.empty = pyo.Set(initialize={}.keys())
        model.nested = pyo.Block()
        model.nested.choices = pyo.Set(
            initialize={"first": 1, "second": 2}.keys())
        original = {
            name: model.find_component(name)._init_values
            for name in ("empty", "nested.choices")
        }

        with mock.patch.object(pyomo_component.logger, "error") as log_error:
            clone = checkpointing._clone_rebuild_probe_model(model)
        log_error.assert_not_called()

        for name, initializer in original.items():
            source = model.find_component(name)
            copied = clone.find_component(name)
            self.assertIs(source._init_values, initializer)
            self.assertIsNotNone(copied._init_values)
            self.assertEqual(tuple(source), tuple(copied))
            self.assertIsInstance(copied._init_values._init.val, tuple)

    def test_rebuild_helpers_reject_malformed_values_and_backends(self):
        with self.subTest(helper="model filename"):
            with self.assertRaises(ValueError):
                checkpointing._model_filename(0, "scenario", "unknown")

        with self.subTest(helper="rebuild codec"):
            with self.assertRaises(ValueError):
                checkpointing._new_rebuild_codec("unknown")

        with self.subTest(helper="codec version"):
            with self.assertRaises(ValueError):
                checkpointing._codec_version(
                    checkpointing.DILL_RELOAD_BACKEND)

        self.assertIs(type(checkpointing._safe_index(np.int64(3))), int)
        with self.assertRaises(TypeError):
            checkpointing._safe_index(object())

        tag = checkpointing._CHECKPOINT_SCALAR_TAG
        with self.assertRaises(checkpointing.CheckpointMismatch):
            checkpointing._restore_plain_checkpoint_value(
                {tag: "unknown", "value": "1"})
        with self.assertRaises(checkpointing.CheckpointMismatch):
            checkpointing._restore_plain_checkpoint_value(
                {tag: "decimal", "value": "not-a-decimal"})

        with self.assertRaises(checkpointing.CheckpointMismatch):
            checkpointing._unpack_checkpoint_value({"kinds": []}, 0)
        with self.assertRaises(checkpointing.CheckpointMismatch):
            checkpointing._unpack_checkpoint_value({"kinds": [255]}, 0)

    def test_packed_values_preserve_boolean_and_large_integer_types(self):
        values = [True, 2**70]
        packed = checkpointing._pack_checkpoint_values(values)
        restored = [checkpointing._unpack_checkpoint_value(packed, index)
                    for index in range(len(values))]

        self.assertIs(type(restored[0]), bool)
        self.assertIs(type(restored[1]), int)
        self.assertEqual(restored, values)

    def test_hashing_text_stream_rejects_non_text_and_is_non_seekable(self):
        stream = checkpointing._HashingTextStream()

        with self.assertRaises(TypeError):
            stream.write(b"NL output")
        with self.assertRaises(io.UnsupportedOperation):
            stream.tell()
        self.assertTrue(stream.writable())


class TestRebuildSnapshotOrdering(unittest.TestCase):
    @staticmethod
    def scenario(names, indices):
        import pyomo.environ as pyo

        model = pyo.ConcreteModel(name="scenario")
        model._mpisppy_data = types.SimpleNamespace(
            inner_bound=None, outer_bound=None)
        values = {1: 11, "1": 22, ("tag", 2): 33}
        for name in names:
            block = pyo.Block()
            model.add_component(name, block)
            block.x = pyo.Var(pyo.Any, dense=False)
            block.p = pyo.Param(pyo.Any, mutable=True)
            for index in indices:
                value = values[index] + (100 if name == "alpha" else 200)
                block.x[index] = value
                block.p[index] = value + 1
        return model

    def test_component_and_mixed_index_order_do_not_change_snapshot(self):
        import pyomo.environ as pyo

        indices = [1, "1", ("tag", 2)]
        writer = self.scenario(["alpha", "beta"], indices)
        rebuilt = self.scenario(["beta", "alpha"], list(reversed(indices)))
        snapshot = checkpointing._snapshot_rebuild_model(writer)
        self.assertTrue(checkpointing._checkpoint_state_equal(
            snapshot, checkpointing._snapshot_rebuild_model(rebuilt)))

        for var in rebuilt.component_data_objects(pyo.Var):
            var.set_value(-1)
        for param in rebuilt.component_data_objects(pyo.Param):
            param.set_value(-2)
        checkpointing._restore_rebuild_model_values(rebuilt, snapshot)
        opt = types.SimpleNamespace(local_scenarios={"scenario": rebuilt})
        checkpointing.validate_rebuild_model_state(opt, {"scenario": snapshot})
        for component_type in (pyo.Var, pyo.Param):
            for datum in writer.component_data_objects(component_type):
                self.assertEqual(pyo.value(rebuilt.find_component(datum.name)),
                                 pyo.value(datum))

    @unittest.skipUnless(checkpointing.pyfory_available, "pyfory is required")
    def test_snapshot_restores_across_hash_seeds(self):
        script = """
import json
import sys
from types import SimpleNamespace
from mpisppy.tests.test_checkpoint_pyfory_rebuild import TestRebuildSnapshotOrdering
from mpisppy.utils import checkpointing as cp

names = list({"alpha", "beta"})
indices = list({1, "1", ("tag", 2)})
model = TestRebuildSnapshotOrdering.scenario(names, indices)
if sys.argv[1] == "write":
    with open(sys.argv[2], "wb") as stream:
        stream.write(cp._new_fory().serialize(cp._snapshot_rebuild_model(model)))
else:
    with open(sys.argv[2], "rb") as stream:
        snapshot = cp._new_fory().deserialize(stream.read())
    cp._restore_rebuild_model_values(model, snapshot)
    cp.validate_rebuild_model_state(
        SimpleNamespace(local_scenarios={"scenario": model}),
        {"scenario": snapshot})
print(json.dumps([names, indices]))
"""
        with tempfile.TemporaryDirectory() as ckpt_dir:
            path = os.path.join(ckpt_dir, "snapshot.fory")
            orders = []
            for mode, seed in (("write", "1"), ("read", "2")):
                with mock.patch.dict(os.environ, {"PYTHONHASHSEED": seed}):
                    result = subprocess.run(
                        [sys.executable, "-c", script, mode, path],
                        capture_output=True, text=True, timeout=120, check=False,
                        env=subprocess_env())
                self.assertEqual(result.returncode, 0, msg=result.stderr)
                orders.append(json.loads(result.stdout.splitlines()[-1]))
            self.assertNotEqual(orders[0], orders[1])


class TestRebuildNonantMapping(unittest.TestCase):
    @staticmethod
    def make_ph(reverse=False):
        from mpisppy.opt.ph import PH
        from mpisppy.tests.examples.farmer import scenario_creator

        def creator(sname):
            model = scenario_creator(sname, use_integer=False,
                                     crops_multiplier=1)
            if reverse:
                for node in model._mpisppy_node_list:
                    node.nonant_vardata_list.reverse()
            return model

        ph = PH(_options(1), SCENARIO_NAMES, creator)
        ph.PH_Prep(defer_attach=False)
        return ph

    def test_reordered_nonants_are_rejected_before_state_overlay(self):
        writer = self.make_ph()
        rebuilt = self.make_ph(reverse=True)
        for sname, scenario in writer.local_scenarios.items():
            for i, key in enumerate(scenario._mpisppy_data.nonant_indices):
                scenario._mpisppy_model.W[key] = 10.0 * (i + 1)
            snapshot = checkpointing._snapshot_rebuild_model(scenario)
            target = rebuilt.local_scenarios[sname]
            before = checkpointing._snapshot_rebuild_model(target)
            with self.assertRaisesRegex(
                    checkpointing.CheckpointMismatch,
                    "different nonant variable mapping"):
                checkpointing._restore_rebuild_model_values(target, snapshot)
            self.assertTrue(checkpointing._checkpoint_state_equal(
                before, checkpointing._snapshot_rebuild_model(target)))

    def test_matching_mapping_restores_weights_by_variable(self):
        import pyomo.environ as pyo

        writer = self.make_ph()
        snapshots = {}
        for sname, scenario in writer.local_scenarios.items():
            for i, key in enumerate(scenario._mpisppy_data.nonant_indices):
                scenario._mpisppy_model.W[key] = 10.0 * (i + 1)
            snapshots[sname] = checkpointing._snapshot_rebuild_model(scenario)
        backends = [None]
        if checkpointing.pyfory_available:
            backends.append(checkpointing.PYFORY_REBUILD_BACKEND)
        for backend in backends:
            with self.subTest(backend=backend):
                rebuilt = self.make_ph()
                decoded = copy.deepcopy(snapshots)
                if backend is not None:
                    codec = checkpointing._new_rebuild_codec(backend)
                    decoded = codec.deserialize(codec.serialize(snapshots))
                # Dictionary insertion order does not change index meanings.
                for snapshot in decoded.values():
                    snapshot["nonant_names"] = dict(reversed(
                        list(snapshot["nonant_names"].items())))
                pending = checkpointing.prepare_rebuild_model_state(
                    rebuilt, decoded, {})
                checkpointing.restore_rebuild_model_state(
                    rebuilt, decoded, pending)
                checkpointing.restore_rebuild_solve_state(rebuilt, decoded)
                checkpointing.finalize_and_validate_rebuild_model_state(
                    rebuilt, decoded)
                for sname, scenario in rebuilt.local_scenarios.items():
                    source = writer.local_scenarios[sname]
                    expected = {
                        var.name: pyo.value(source._mpisppy_model.W[key])
                        for key, var in source._mpisppy_data.nonant_indices.items()}
                    actual = {
                        var.name: pyo.value(scenario._mpisppy_model.W[key])
                        for key, var in scenario._mpisppy_data.nonant_indices.items()}
                    self.assertEqual(expected, actual)


class TestRebuildProbabilities(unittest.TestCase):
    def test_changed_probability_metadata_is_rejected_before_overlay(self):
        model = TestRebuildSnapshotOrdering.scenario(["alpha"], [1])
        model._mpisppy_probability = 0.25
        model._mpisppy_node_list = [
            types.SimpleNamespace(name="ROOT", cond_prob=1., uncond_prob=1.),
            types.SimpleNamespace(name="ROOT_0", cond_prob=0.5, uncond_prob=0.5)]
        data = model._mpisppy_data
        data.has_variable_probability = True
        data.prob_coeff = {"ROOT": 0.25, "ROOT_0": np.array([0.5, 0.])}
        data.prob0_mask = {"ROOT": 1., "ROOT_0": np.array([1., 0.])}
        snapshot = checkpointing._snapshot_rebuild_model(model)
        if checkpointing.pyfory_available:
            codec = checkpointing._new_fory()
            snapshot = codec.deserialize(codec.serialize(snapshot))

        rebuilt = model.clone()
        rebuilt._mpisppy_node_list.reverse()
        checkpointing._restore_rebuild_model_values(rebuilt, snapshot)
        checkpointing.validate_rebuild_model_state(
            types.SimpleNamespace(local_scenarios={"scenario": rebuilt}),
            {"scenario": snapshot})

        for field in ("scenario", "cond_prob", "uncond_prob",
                      "prob_coeff", "prob0_mask", "has_variable_probability"):
            with self.subTest(field=field):
                rebuilt = model.clone()
                if field == "scenario":
                    rebuilt._mpisppy_probability = 0.3
                elif field in ("cond_prob", "uncond_prob"):
                    setattr(rebuilt._mpisppy_node_list[1], field, 0.6)
                elif field == "has_variable_probability":
                    rebuilt._mpisppy_data.has_variable_probability = False
                else:
                    getattr(rebuilt._mpisppy_data, field)["ROOT_0"][1] = 0.1
                rebuilt.alpha.x[1] = -1
                with self.assertRaisesRegex(
                        checkpointing.CheckpointMismatch,
                        "scenario 'scenario'.*different probabilities"):
                    checkpointing._restore_rebuild_model_values(rebuilt, snapshot)
                self.assertEqual(rebuilt.alpha.x[1].value, -1)
                rebuilt.alpha.x[1] = model.alpha.x[1].value
                with self.assertRaisesRegex(
                        checkpointing.CheckpointMismatch,
                        r"checkpoint snapshot \(probabilities\)"):
                    checkpointing.validate_rebuild_model_state(
                        types.SimpleNamespace(local_scenarios={"scenario": rebuilt}),
                        {"scenario": snapshot})

        data.prob_coeff["ROOT_0"][0] = 0.9
        self.assertEqual(snapshot["probabilities"]["prob_coeff"]["ROOT_0"][0], 0.5)


class TestRebuildSuffixLayout(unittest.TestCase):
    def test_import_entries_are_not_structure_but_declarations_are(self):
        import pyomo.environ as pyo

        model = pyo.ConcreteModel(name="scenario")
        model.x = pyo.Var()
        model.row = pyo.Constraint(expr=model.x >= 1)
        model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        model._mpisppy_data = types.SimpleNamespace(
            inner_bound=None, outer_bound=None)
        rebuilt = model.clone()
        model.dual[model.row] = 2.5
        snapshot = checkpointing._snapshot_rebuild_model(model)
        opt = types.SimpleNamespace(local_scenarios={"scenario": rebuilt})
        checkpointing.restore_rebuild_model_state(opt, {"scenario": snapshot})
        checkpointing.validate_rebuild_model_state(opt, {"scenario": snapshot})

        for direction in (pyo.Suffix.LOCAL, pyo.Suffix.EXPORT,
                          pyo.Suffix.IMPORT_EXPORT):
            with self.subTest(direction=direction):
                rebuilt.dual.direction = direction
                self.assertNotEqual(checkpointing._component_layout(rebuilt),
                                    snapshot["component_layout"])
        rebuilt.dual.direction = pyo.Suffix.IMPORT
        rebuilt.dual.datatype = pyo.Suffix.INT
        self.assertNotEqual(checkpointing._component_layout(rebuilt),
                            snapshot["component_layout"])

    def test_local_and_export_suffix_entry_counts_still_matter(self):
        import pyomo.environ as pyo

        for direction in (pyo.Suffix.LOCAL, pyo.Suffix.EXPORT,
                          pyo.Suffix.IMPORT_EXPORT):
            with self.subTest(direction=direction):
                model = pyo.ConcreteModel()
                model.x = pyo.Var()
                model.state = pyo.Suffix(direction=direction)
                before = checkpointing._component_layout(model)
                model.state[model.x] = 1
                self.assertNotEqual(checkpointing._component_layout(model), before)


@unittest.skipUnless(checkpointing.pyfory_available, "pyfory is required")
class TestRebuildSuffixState(unittest.TestCase):
    @staticmethod
    def scenario(direction):
        import pyomo.environ as pyo

        model = pyo.ConcreteModel(name="scenario")
        model.x = pyo.Var([1, 2], initialize=0)
        model.block = pyo.Block()
        model.block.row = pyo.Constraint(expr=model.x[1] >= 0)
        model.block.state = pyo.Suffix(direction=direction)
        model._mpisppy_data = types.SimpleNamespace(
            inner_bound=None, outer_bound=None)
        return model

    def test_exportable_entries_restore_keys_values_and_remove_stale_entries(self):
        import pyomo.environ as pyo

        for direction in (pyo.Suffix.EXPORT, pyo.Suffix.IMPORT_EXPORT):
            with self.subTest(direction=direction):
                model = self.scenario(direction)
                rebuilt = model.clone()
                suffix = model.block.state
                suffix[None] = 0.5
                suffix[model] = 1
                suffix[model.x] = 2
                suffix[model.x[1]] = 3.5
                suffix[model.block.row] = -4.5
                snapshot = checkpointing._snapshot_rebuild_model(model)
                snapshot = checkpointing._new_fory().deserialize(
                    checkpointing._new_fory().serialize(snapshot))
                rebuilt.block.state[rebuilt.x[2]] = 99
                checkpointing._restore_rebuild_model_values(rebuilt, snapshot)
                self.assertEqual(len(rebuilt.block.state), 5)
                for key, value in ((None, 0.5), (rebuilt, 1), (rebuilt.x, 2),
                                   (rebuilt.x[1], 3.5),
                                   (rebuilt.block.row, -4.5)):
                    self.assertEqual(rebuilt.block.state[key], value)
                self.assertNotIn(rebuilt.x[2], rebuilt.block.state)
                opt = types.SimpleNamespace(local_scenarios={"scenario": rebuilt})
                checkpointing.validate_rebuild_model_state(
                    opt, {"scenario": snapshot})
                # Equal entry counts must not hide a changed solver input.
                rebuilt.block.state[rebuilt.block.row] = 9
                with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                            "suffixes"):
                    checkpointing.validate_rebuild_model_state(
                        opt, {"scenario": snapshot})

    def test_probe_rejects_unsupported_suffix_keys_and_values(self):
        import pyomo.environ as pyo

        foreign = self.scenario(pyo.Suffix.EXPORT)
        for key_kind, value in (("foreign", 1), ("object", 1),
                                ("local", [1, 2])):
            with self.subTest(key=key_kind, value=value):
                model = self.scenario(pyo.Suffix.IMPORT_EXPORT)
                key = {"foreign": foreign.x[1], "object": object(),
                       "local": model.x[1]}[key_kind]
                model.block.state[key] = value
                opt = types.SimpleNamespace(
                    options={}, cylinder_rank=0, n_proc=1,
                    local_scenarios={"scenario": model})
                with self.assertRaisesRegex(RuntimeError, "[Ss]uffix.*block.state"):
                    checkpointing.probe_model_checkpointable(
                        opt, checkpointing.PYFORY_REBUILD_BACKEND)

    def test_deferred_ph_keys_must_exist_after_replay(self):
        import pyomo.environ as pyo

        model = self.scenario(pyo.Suffix.IMPORT_EXPORT)
        model._mpisppy_model = pyo.Block()
        snapshot = checkpointing._snapshot_rebuild_model(model)
        key = "_mpisppy_model.xsqvar_cuts[ROOT,0,1]"
        snapshot["suffixes"]["block.state"] = [(key, 2.5)]
        checkpointing._restore_rebuild_model_values(model, snapshot)
        self.assertEqual(len(model.block.state), 0)
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "required by suffix 'block.state'"):
            checkpointing._restore_rebuild_suffixes(model, snapshot)
        model._mpisppy_model.xsqvar_cuts = pyo.Constraint(pyo.Any)
        model._mpisppy_model.xsqvar_cuts["ROOT", 0, 1] = \
            model.x[1] >= 0
        checkpointing._restore_rebuild_suffixes(model, snapshot)
        self.assertEqual(model.block.state[model.find_component(key)], 2.5)
        snapshot["suffixes"]["block.state"] = [("missing_component", 1)]
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "missing_component"):
            checkpointing._restore_rebuild_model_values(model, snapshot)


@unittest.skipUnless(checkpointing.pyfory_available, "pyfory is required")
class TestRebuildVariableDomains(unittest.TestCase):
    @staticmethod
    def scenario(domain):
        import pyomo.environ as pyo

        model = pyo.ConcreteModel(name="scenario")
        model.choices = pyo.Set(initialize=[1, 3, 7])
        model.indexed_choices = pyo.Set([1], initialize={1: [2, 4]})
        model.x = pyo.Var(domain=domain(model))
        model._mpisppy_data = types.SimpleNamespace(
            inner_bound=None, outer_bound=None)
        return model

    def test_domain_round_trips_preserve_membership_and_named_references(self):
        import pyomo.environ as pyo
        from pyomo.core.base.range import NumericRange

        domains = {
            "boolean": lambda m: pyo.Boolean,
            "range": lambda m: pyo.RangeSet(0, 5),
            "stepped": lambda m: pyo.RangeSet(1, 7, 2),
            "fractional_step": lambda m: pyo.RangeSet(0, 2, 0.5),
            "open": lambda m: pyo.RangeSet(ranges=[
                NumericRange(0, 1, 0, closed=(False, True))]),
            "unbounded": lambda m: pyo.RangeSet(2, None, 2),
            "union": lambda m: pyo.RangeSet(ranges=[
                NumericRange(-5, -1, 2), NumericRange(2, 4, 0)]),
            "named": lambda m: m.choices,
            "indexed": lambda m: m.indexed_choices[1],
        }
        for label, factory in domains.items():
            with self.subTest(domain=label):
                saved = self.scenario(factory)
                snapshot = checkpointing._snapshot_rebuild_model(saved)
                decoded = checkpointing._new_fory().deserialize(
                    checkpointing._new_fory().serialize(snapshot))
                rebuilt = self.scenario(lambda m: pyo.Reals)
                checkpointing._restore_rebuild_model_values(rebuilt, decoded)
                opt = types.SimpleNamespace(local_scenarios={"scenario": rebuilt})
                checkpointing.validate_rebuild_model_state(opt, {"scenario": decoded})
                for point in (-7, -5, -3, -1, 0, 0.25, 0.5, 1, 2, 3, 4, 5, 7, 100):
                    self.assertEqual(point in saved.x.domain,
                                     point in rebuilt.x.domain)
                if label == "boolean":
                    self.assertIs(rebuilt.x.domain, pyo.Boolean)
                elif label == "named":
                    self.assertIs(rebuilt.x.domain, rebuilt.choices)
                elif label == "indexed":
                    self.assertIs(rebuilt.x.domain, rebuilt.indexed_choices[1])

    def test_probe_rejects_unsupported_domain_without_nl_fingerprinting(self):
        import pyomo.environ as pyo

        model = self.scenario(lambda m: pyo.Set(initialize=[1, 3]))
        opt = types.SimpleNamespace(
            options={"disable_checkpoint_nl_fingerprint": True}, cylinder_rank=0,
            n_proc=1, local_scenarios={"scenario": model})
        with self.assertRaisesRegex(RuntimeError, "unsupported anonymous domain"):
            checkpointing.probe_model_checkpointable(
                opt, checkpointing.PYFORY_REBUILD_BACKEND)

    def test_probe_checks_overlay_without_nl_fingerprinting(self):
        import pyomo.environ as pyo

        model = self.scenario(lambda m: pyo.RangeSet(0, 5))
        opt = types.SimpleNamespace(
            options={"disable_checkpoint_nl_fingerprint": True}, cylinder_rank=0,
            n_proc=1, local_scenarios={"scenario": model})
        checkpointing.probe_model_checkpointable(
            opt, checkpointing.PYFORY_REBUILD_BACKEND)
        with mock.patch.object(checkpointing, "_restore_rebuild_model_values",
                               side_effect=ValueError("injected overlay failure")):
            with self.assertRaisesRegex(RuntimeError, "injected overlay failure"):
                checkpointing.probe_model_checkpointable(
                    opt, checkpointing.PYFORY_REBUILD_BACKEND)


class TestRebuildConstraintActivity(unittest.TestCase):
    def test_changed_indexed_constraint_activity_refuses_resume(self):
        import pyomo.environ as pyo

        def scenario():
            model = pyo.ConcreteModel(name="scenario")
            model.x = pyo.Var()
            model.rows = pyo.Constraint(
                [1, 2], rule=lambda m, index: m.x >= index)
            model._mpisppy_data = types.SimpleNamespace(
                inner_bound=None, outer_bound=None)
            return model

        saved = scenario()
        saved.rows[2].deactivate()
        snapshot = checkpointing._snapshot_rebuild_model(saved)
        rebuilt = scenario()
        opt = types.SimpleNamespace(local_scenarios={"scenario": rebuilt})

        self.assertTrue(saved.rows.active)
        self.assertTrue(rebuilt.rows.active)
        with self.assertRaisesRegex(
                checkpointing.CheckpointMismatch,
                "does not have the same component structure"):
            checkpointing.restore_rebuild_model_state(
                opt, {"scenario": snapshot})

        rebuilt.rows[2].deactivate()
        checkpointing.restore_rebuild_model_state(
            opt, {"scenario": snapshot})


class TestRebuildProbeFailureAgreement(unittest.TestCase):
    def test_extension_state_hook_failure_reaches_rank_agreement(self):
        class RecordingComm:
            agreed = False

            def Allreduce(self, send, receive, op=None):
                self.agreed = True
                receive[:] = send

        comm = RecordingComm()
        opt = types.SimpleNamespace(
            options={}, cylinder_rank=0, n_proc=2, mpicomm=comm,
            local_scenarios={}, extobject=None)
        with mock.patch.object(checkpointing, "require_backend_dependency"):
            with mock.patch.object(
                    checkpointing, "gather_extension_model_state",
                    side_effect=ValueError("injected hook failure")):
                with self.assertRaisesRegex(
                        RuntimeError,
                        "cannot gather extension model state.*injected hook failure"):
                    checkpointing.probe_model_checkpointable(
                        opt, checkpointing.PYFORY_REBUILD_BACKEND)
        self.assertTrue(comm.agreed)


@unittest.skipUnless(checkpointing.pyfory_available,
                     "pyfory is an optional checkpoint dependency")
@unittest.skipUnless(solver_available,
                     "no solver is available for checkpoint resume tests")
class TestPyforyRebuildBackend(unittest.TestCase):
    """The pyfory codec round trips plain state and rebuilds PH models."""

    N = 4
    STOP = 2

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ckpt_dir = os.path.join(self._tmp.name, "ckpt")

    def tearDown(self):
        self._tmp.cleanup()

    def _options(self, max_iters, **overrides):
        return _options(
            max_iters,
            ckpt_dir=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
            **overrides,
        )

    def test_changed_scenario_probabilities_refuse_resume_without_nl_hashing(self):
        writer = _make_ph(self._options(
            1, disable_checkpoint_nl_fingerprint=True))
        writer.ph_main()
        reader = _make_ph(self._options(
            0, resume_from=self.ckpt_dir, disable_checkpoint_nl_fingerprint=True))
        for scenario, probability in zip(
                reader.local_scenarios.values(), (0.1, 0.2, 0.7)):
            scenario._mpisppy_probability = probability
        reader._compute_unconditional_node_probabilities(force=True)
        reader.PH_Prep()
        with mock.patch.object(reader, "_create_solvers") as create_solvers:
            with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                        "different probabilities"):
                reader.Iter0()
        create_solvers.assert_not_called()

    def test_invalid_proximal_type_reaches_attachment_agreement(self):
        writer = _make_ph(self._options(1, linearize_proximal_terms=True))
        writer.ph_main()
        original_load = checkpointing.load_checkpoint
        original_agreed = checkpointing.run_agreed

        def invalid_type(*args, **kwargs):
            leaf, snapshots = original_load(*args, **kwargs)
            terms = next(iter(snapshots.values()))["proximal_term_types"]
            terms[next(iter(terms))] = "invalid"
            return leaf, snapshots

        for early in (False, True):
            with self.subTest(early=early):
                reader = _make_ph(self._options(
                    0, resume_from=self.ckpt_dir, linearize_proximal_terms=True))
                reader.PH_Prep()
                if early:
                    reader.request_PH_attach_before_iter0_solve()
                failures = []

                def observe_agreement(opt, work, what):
                    def observe_work():
                        try:
                            return work()
                        except checkpointing.CheckpointMismatch as exc:
                            failures.append((what, str(exc)))
                            raise
                    return original_agreed(opt, observe_work, what)

                with mock.patch.object(checkpointing, "load_checkpoint", invalid_type), \
                        mock.patch.object(checkpointing, "run_agreed", observe_agreement), \
                        mock.patch.object(checkpointing, "restore_rebuild_model_state") as replay:
                    with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                                "Cannot rebuild proximal term 'invalid'"):
                        reader.Iter0()
                replay.assert_not_called()
                self.assertEqual(len(failures), 1)
                self.assertIn("Cannot rebuild proximal term 'invalid'", failures[0][1])
                self.assertIn("before solver creation" if early else "proximal state",
                              failures[0][0])

    def test_import_suffix_and_anonymous_domains_resume_after_solving(self):
        from mpisppy.extensions.extension import MultiExtension
        from mpisppy.opt.ph import PH
        from mpisppy.tests.test_checkpoint import solver_name

        for domain_kind in ("range", "boolean", "dual", "dual_both"):
            with self.subTest(domain=domain_kind), \
                    tempfile.TemporaryDirectory() as ckpt_dir:
                def make(resume=False):
                    options = _options(
                        0 if resume else 2,
                        ckpt_dir=None if resume else ckpt_dir,
                        resume_from=ckpt_dir if resume else None,
                        checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
                        checkpoint_structural_cfg={
                            "model": "domain-suffix", "domain": domain_kind},
                        disable_checkpoint_nl_fingerprint=domain_kind != "dual_both",
                        # Keep CPLEX's Python API; CI has no CPLEX executable.
                        solver_name=(solver_name if solver_name == "cplex_persistent"
                                     else solver_name.replace("_persistent", "")),
                        linearize_proximal_terms=True)
                    ext_classes = [_SeedDualSuffixes]
                    if not resume:
                        ext_classes.insert(0, Checkpointer)
                    return PH(
                        options, SCENARIO_NAMES, _domain_suffix_scenario,
                        scenario_creator_kwargs={"domain_kind": domain_kind},
                        extensions=MultiExtension,
                        extension_kwargs={"ext_classes": ext_classes})

                writer = make()
                writer.ph_main(finalize=False)
                if domain_kind in ("dual", "dual_both"):
                    self.assertTrue(all(len(s.dual) > 0
                                        for s in writer.local_scenarios.values()))
                resumed = make(resume=True)
                resumed.PH_Prep()
                resumed.Iter0()
                self.assertEqual(_flat_snapshot(resumed), _flat_snapshot(writer))
                if domain_kind == "dual":
                    self.assertTrue(all(len(s.dual) == 0
                                        for s in resumed.local_scenarios.values()))
                elif domain_kind == "dual_both":
                    for sname, model in resumed.local_scenarios.items():
                        saved = writer.local_scenarios[sname].dual
                        self.assertEqual(
                            {key.name: value for key, value in model.dual.items()},
                            {key.name: value for key, value in saved.items()})
                        self.assertTrue(any(key.name.startswith(
                            "_mpisppy_model.xsqvar_cuts[") for key in model.dual))
                        for key in model.dual:
                            self.assertIs(model.find_component(key.name), key)
                # A subsequent solve must accept the restored domains/suffixes.
                resumed.options["PHIterLimit"] = 1
                resumed.iterk_loop()

    def test_round_trip_and_resume_in_a_fresh_process(self):
        reference = _make_ph(_options(self.N))
        reference.ph_main()

        stopped = _make_ph(self._options(self.STOP))
        stopped.ph_main()
        snapshot = checkpointing._snapshot_rebuild_model(
            next(iter(stopped.local_scenarios.values())))
        self.assertIsInstance(snapshot["variable_values"]["reals"],
                              np.ndarray)
        self.assertIsInstance(snapshot["mutable_param_values"]["reals"],
                              np.ndarray)
        decoded = checkpointing._new_fory().deserialize(
            checkpointing._new_fory().serialize(snapshot))
        self.assertTrue(checkpointing._checkpoint_state_equal(
            snapshot, decoded))
        with open(os.path.join(self.ckpt_dir, "manifest.json")) as stream:
            manifest = json.load(stream)
        self.assertEqual(manifest["backend"],
                         checkpointing.PYFORY_REBUILD_BACKEND)
        self.assertEqual(manifest["codec_version"],
                         checkpointing._pyfory_version())
        self.assertTrue(manifest["write_id"])
        generation_dir = os.path.join(
            self.ckpt_dir, "hub", f"gen_{self.STOP:04d}")
        with open(os.path.join(generation_dir, "hub_rank_0000.pkl"),
                  "rb") as stream:
            leaf = pickle.load(stream)
        self.assertEqual(leaf["write_id"], manifest["write_id"])
        self.assertEqual(set(leaf["nl_fingerprint_files"]), set(SCENARIO_NAMES))
        self.assertTrue(all(name.endswith(".fory")
                            for name in leaf["model_files"].values()))

        out_path = os.path.join(self._tmp.name, "resumed.json")
        call_args = json.dumps([
            self.ckpt_dir, self.N - self.STOP, out_path,
            checkpointing.PYFORY_REBUILD_BACKEND,
        ])
        result = subprocess.run(
            [sys.executable, "-c",
             "import json, mpisppy.tests.test_checkpoint as t; "
             f"t._resume_and_dump(*json.loads({call_args!r}))"],
            capture_output=True, text=True, timeout=900, check=False,
            env=subprocess_env(),
        )
        self.assertEqual(
            result.returncode, 0,
            msg=f"fresh-process pyfory resume failed:\n{result.stderr}")
        with open(out_path) as stream:
            resumed = json.load(stream)
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["resume_iteration"], self.STOP)
        self.assertEqual(resumed["state"], _flat_snapshot(reference))

    def test_cross_backend_writes_decode_from_the_manifest(self):
        dill_run = _make_ph(_options(
            2, ckpt_dir=self.ckpt_dir,
            checkpoint_backend=checkpointing.DILL_RELOAD_BACKEND))
        dill_run.ph_main()

        # The command-line backend selects the next write. The manifest still
        # selects the existing checkpoint's decoder.
        pyfory_run = _make_ph(_options(
            1, ckpt_dir=self.ckpt_dir, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND))
        pyfory_run.ph_main()
        with open(os.path.join(self.ckpt_dir, "manifest.json")) as stream:
            manifest = json.load(stream)
        self.assertEqual(manifest["backend"],
                         checkpointing.PYFORY_REBUILD_BACKEND)

        dill_again = _make_ph(_options(
            1, ckpt_dir=self.ckpt_dir, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.DILL_RELOAD_BACKEND))
        dill_again.ph_main()
        with open(os.path.join(self.ckpt_dir, "manifest.json")) as stream:
            manifest = json.load(stream)
        self.assertEqual(manifest["backend"],
                         checkpointing.DILL_RELOAD_BACKEND)
        self.assertEqual(set(manifest), {
            "format_version", "backend", "generation", "n_proc",
            "structural_fingerprint",
        })
        generation_dir = os.path.join(
            self.ckpt_dir, "hub", f"gen_{manifest['generation']:04d}")
        with open(os.path.join(generation_dir, "hub_rank_0000.pkl"),
                  "rb") as stream:
            leaf = pickle.load(stream)
        self.assertNotIn("write_id", leaf)
        self.assertEqual(set(leaf), {
            "format_version", "backend", "generation", "geometry",
            "structural_fingerprint", "model_files",
            "initially_fixed_nonants", "extension_state", "trivial_bound",
            "best_bound_obj_val", "best_solution_obj_val",
            "best_outer_bound",
        })
        self.assertTrue(all(name.endswith(".dill")
                            for name in leaf["model_files"].values()))

    def test_interrupted_cross_backend_replacements_keep_the_manifest_copy(self):
        opt = _make_ph(_options(
            1, ckpt_dir=self.ckpt_dir,
            checkpoint_backend=checkpointing.DILL_RELOAD_BACKEND))
        opt.ph_main()
        generation = 1

        def interrupt_before_flip(new_backend):
            with mock.patch.object(
                    checkpointing, "_publish_manifest",
                    side_effect=OSError("injected before manifest flip")), \
                    mock.patch.object(
                        checkpointing, "_sweep_uncommitted_generations"):
                with self.assertRaisesRegex(OSError,
                                            "before manifest flip"):
                    checkpointing.write_checkpoint(
                        opt, self.ckpt_dir, generation,
                        backend=new_backend)

        def interrupt_after_flip(new_backend):
            with mock.patch.object(
                    checkpointing, "_sweep_uncommitted_generations"):
                checkpointing.write_checkpoint(
                    opt, self.ckpt_dir, generation, backend=new_backend)

        # Old dill remains selected while the new pyfory directory is already
        # in place but the manifest still points at dill.
        interrupt_before_flip(checkpointing.PYFORY_REBUILD_BACKEND)
        leaf, _ = checkpointing.load_checkpoint(opt, self.ckpt_dir)
        self.assertEqual(leaf["backend"], checkpointing.DILL_RELOAD_BACKEND)
        checkpointing._sweep_uncommitted_generations(
            self.ckpt_dir, os.path.join(self.ckpt_dir, "hub"))
        self.assertEqual(os.listdir(os.path.join(self.ckpt_dir, "hub")),
                         ["gen_0001.retiring"])

        # The pyfory write commits but cleanup has not run. Its write_id picks
        # the final directory while the retired dill copy is still present.
        interrupt_after_flip(checkpointing.PYFORY_REBUILD_BACKEND)
        leaf, _ = checkpointing.load_checkpoint(opt, self.ckpt_dir)
        self.assertEqual(leaf["backend"],
                         checkpointing.PYFORY_REBUILD_BACKEND)
        checkpointing._sweep_uncommitted_generations(
            self.ckpt_dir, os.path.join(self.ckpt_dir, "hub"))
        self.assertEqual(os.listdir(os.path.join(self.ckpt_dir, "hub")),
                         ["gen_0001"])

        # Reverse direction before the manifest flip: the pyfory copy is
        # selected by its write identity from .retiring.
        interrupt_before_flip(checkpointing.DILL_RELOAD_BACKEND)
        leaf, _ = checkpointing.load_checkpoint(opt, self.ckpt_dir)
        self.assertEqual(leaf["backend"],
                         checkpointing.PYFORY_REBUILD_BACKEND)
        checkpointing._sweep_uncommitted_generations(
            self.ckpt_dir, os.path.join(self.ckpt_dir, "hub"))
        self.assertEqual(os.listdir(os.path.join(self.ckpt_dir, "hub")),
                         ["gen_0001.retiring"])

        # And after the flip: the new dill copy is selected and the retired
        # pyfory generation is safe to reclaim.
        interrupt_after_flip(checkpointing.DILL_RELOAD_BACKEND)
        leaf, _ = checkpointing.load_checkpoint(opt, self.ckpt_dir)
        self.assertEqual(leaf["backend"], checkpointing.DILL_RELOAD_BACKEND)
        checkpointing._sweep_uncommitted_generations(
            self.ckpt_dir, os.path.join(self.ckpt_dir, "hub"))
        self.assertEqual(os.listdir(os.path.join(self.ckpt_dir, "hub")),
                         ["gen_0001"])

    def test_dill_can_write_after_a_committed_leaf_is_damaged(self):
        opt = _make_ph(_options(1, ckpt_dir=self.ckpt_dir))
        opt.ph_main()
        path = os.path.join(self.ckpt_dir, "hub", "gen_0001",
                            "hub_rank_0000.pkl")
        with open(path, "wb"):
            pass
        checkpointing.write_checkpoint(opt, self.ckpt_dir, 2)
        leaf, _ = checkpointing.load_checkpoint(opt, self.ckpt_dir)
        self.assertEqual(leaf["generation"], 2)

    def test_cleanup_failure_preserves_the_publish_error(self):
        opt = _make_ph(self._options(1))
        opt.ph_main()
        publish_error = OSError("injected publication failure")
        cleanup_error = checkpointing.CheckpointMismatch("injected cleanup failure")
        with mock.patch.object(checkpointing, "_publish_generation",
                               side_effect=publish_error), \
                mock.patch.object(checkpointing, "_sweep_uncommitted_generations",
                                  side_effect=[None, cleanup_error]):
            with self.assertRaises(OSError) as caught:
                checkpointing.write_checkpoint(
                    opt, self.ckpt_dir, 2,
                    backend=checkpointing.PYFORY_REBUILD_BACKEND)
        self.assertIs(caught.exception, publish_error)
        self.assertIs(caught.exception.__cause__, cleanup_error)

    def test_linearized_prox_cuts_and_manager_state_are_replayed(self):
        options = self._options(2, linearize_proximal_terms=True)
        writer = _make_ph(options)
        writer.ph_main()

        def cut_state(ph):
            result = {}
            for sname, scenario in ph.local_scenarios.items():
                managers = scenario._mpisppy_data.xsqvar_prox_approx
                result[sname] = {}
                for manager in managers.values():
                    keys = []
                    for key in scenario._mpisppy_model.xsqvar_cuts.keys():
                        if isinstance(key, tuple) and (
                                key[0] == manager.var_index
                                or tuple(key[:-1])
                                == tuple(manager.var_index)):
                            keys.append(key)
                    result[sname][manager.xvar.name] = (
                        tuple(float(value) for value in manager.cut_values),
                        tuple(sorted(map(repr, keys))),
                    )
            return result

        before = cut_state(writer)
        self.assertTrue(any(
            len(keys) > 0
            for scenario in before.values() for keys in scenario.values()),
            "the test run did not generate any proximal cut managers")

        resumed = _make_ph(_options(
            1, ckpt_dir=self.ckpt_dir, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
            linearize_proximal_terms=True))
        resumed.PH_Prep()
        resumed.Iter0()
        self.assertEqual(cut_state(resumed), before)

    def test_discrete_prox_cuts_are_replayed(self):
        creator_kwargs = {"use_integer": True, "crops_multiplier": 1}
        structural_cfg = {
            "model": "test-farmer",
            "creator_kwargs": dict(creator_kwargs),
        }
        writer = _make_ph(
            self._options(
                2, linearize_proximal_terms=True,
                checkpoint_structural_cfg=structural_cfg),
            scenario_creator_kwargs=creator_kwargs)
        writer.ph_main()

        before = {
            sname: checkpointing._prox_approx_snapshot(scenario)
            for sname, scenario in writer.local_scenarios.items()
        }
        self.assertTrue(any(
            state["kind"] == "discrete" and state["cut_indices"]
            for scenario in before.values()
            for state in scenario.values()),
            "the integer test run did not generate any discrete proximal cuts")

        resumed = _make_ph(_options(
            0, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
            linearize_proximal_terms=True,
            checkpoint_structural_cfg=structural_cfg),
            scenario_creator_kwargs=creator_kwargs)
        resumed.PH_Prep()
        resumed.Iter0()
        after = {
            sname: checkpointing._prox_approx_snapshot(scenario)
            for sname, scenario in resumed.local_scenarios.items()
        }
        self.assertEqual(after, before)

    def test_extension_must_opt_in_and_restore_model_state(self):
        unsafe = _make_ph(
            self._options(1), extension_name="recorder")
        with self.assertRaisesRegex(RuntimeError,
                                    "has not declared support"):
            unsafe.ph_main()

        writer = _make_ph(self._options(1),
                          extension_name="rebuild_safe")
        writer.ph_main()
        resumed = _make_ph(_options(
            1, ckpt_dir=self.ckpt_dir, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND),
            extension_name="rebuild_safe")
        resumed.PH_Prep()
        resumed.Iter0()
        extension = dict(checkpointing._extension_objects(resumed))[
            "RebuildSafeStateExtension"]
        self.assertEqual(
            extension.restored_model_state["scenario_names"],
            SCENARIO_NAMES)
        self.assertEqual(
            extension.restored_model_state["variable_name"],
            "rebuild_extension_marker")
        self.assertIs(type(extension.restored_model_state["marker"]),
                      RebuildModelMarker)
        self.assertEqual(extension.restored_model_state["marker"],
                         RebuildModelMarker(73.0, -2.0))

    def test_extension_rebuild_opt_in_requires_both_model_state_hooks(self):
        unsafe = _make_ph(
            self._options(1),
            extension_name="rebuild_missing_model_state_hooks")
        with self.assertRaisesRegex(
                RuntimeError,
                "does not implement both checkpoint model-state hooks"):
            unsafe.ph_main()

    def test_extension_model_state_must_be_encodable_by_pickle(self):
        unencodable = _make_ph(
            self._options(1),
            extension_name="rebuild_unencodable_model_state")
        with self.assertRaisesRegex(
                RuntimeError,
                "cannot encode model state from extension '"):
            unencodable.ph_main()

    def test_late_extension_structure_and_values_restore_in_a_fresh_process(
            self):
        writer = _make_ph(self._options(1), extension_name="rebuild_safe")
        writer.ph_main()
        expected_values = {
            sname: float(scenario.rebuild_extension_marker.value)
            for sname, scenario in writer.local_scenarios.items()
        }
        expected_layouts = {
            sname: json.loads(json.dumps(
                checkpointing._component_layout(scenario)))
            for sname, scenario in writer.local_scenarios.items()
        }

        out_path = os.path.join(self._tmp.name, "rebuild-extension.json")
        call_args = json.dumps([self.ckpt_dir, out_path])
        result = subprocess.run(
            [sys.executable, "-c",
             "import json, mpisppy.tests.test_checkpoint_pyfory_rebuild as t; "
             f"t._resume_rebuild_extension_and_dump(*json.loads({call_args!r}))"],
            capture_output=True, text=True, timeout=900, check=False,
            env=subprocess_env(),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out_path) as stream:
            resumed = json.load(stream)
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["resume_iteration"], 1)
        for sname, saved_value in expected_values.items():
            self.assertEqual(
                resumed["scenarios"][sname]["marker_value"], saved_value)
            self.assertTrue(
                resumed["scenarios"][sname]["constraint_present"])
            self.assertEqual(
                resumed["scenarios"][sname]["component_layout"],
                expected_layouts[sname])

    def test_decimal_snapshot_values_keep_type_and_report_context(self):
        from decimal import Decimal

        import pyomo.environ as pyo

        ph = _make_ph(_options(1))
        ph.PH_Prep()
        scenario = next(iter(ph.local_scenarios.values()))
        scenario.checkpoint_decimal = pyo.Param(
            mutable=True, initialize=Decimal("1.234500"))
        snapshot = checkpointing._snapshot_rebuild_model(scenario)
        encoded = checkpointing._new_fory().serialize(snapshot)
        decoded = checkpointing._new_fory().deserialize(encoded)
        restored = scenario.clone()
        checkpointing._restore_rebuild_model_values(restored, decoded)
        self.assertIsInstance(restored.checkpoint_decimal.value, Decimal)
        self.assertEqual(restored.checkpoint_decimal.value,
                         Decimal("1.234500"))
        self.assertTrue(checkpointing._checkpoint_state_equal(
            checkpointing._snapshot_rebuild_model(restored), decoded))

        scenario.checkpoint_unsupported = pyo.Param(
            mutable=True, within=pyo.Any, initialize=object())
        with self.assertRaisesRegex(
                TypeError,
                f"scenario '{scenario.name}'.*mutable Param "
                "'checkpoint_unsupported' index None.*builtins.object"):
            checkpointing._snapshot_rebuild_model(scenario)

    def test_malformed_rebuild_snapshots_are_rejected(self):
        ph = _make_ph(self._options(1))
        ph.PH_Prep()
        scenario = next(iter(ph.local_scenarios.values()))
        snapshot = checkpointing._snapshot_rebuild_model(scenario)

        bad_version = copy.deepcopy(snapshot)
        bad_version["state_version"] += 1
        with self.assertRaisesRegex(
                checkpointing.CheckpointMismatch, "state version"):
            checkpointing._restore_rebuild_model_values(
                scenario, bad_version)

        bad_values = copy.deepcopy(snapshot)
        bad_values["variable_values"]["kinds"] = []
        with self.assertRaisesRegex(
                checkpointing.CheckpointMismatch,
                "inconsistent variable state"):
            checkpointing._restore_rebuild_model_values(
                scenario, bad_values)

    def test_extension_object_payload_is_restored(self):
        writer = _make_ph(
            self._options(1), extension_name="checkpoint_payload")
        writer.ph_main()
        expected = CheckpointPayloadExtension(writer).payload

        resumed = _make_ph(_options(
            0, ckpt_dir=self.ckpt_dir, resume_from=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND),
            extension_name="checkpoint_payload")
        resumed.PH_Prep()
        resumed.Iter0()
        extension = dict(checkpointing._extension_objects(resumed))[
            "CheckpointPayloadExtension"]
        self.assertEqual(extension.restored_payload, expected)

    def test_shipped_snapshot_safe_extensions_opt_in(self):
        from mpisppy.extensions.coeff_rho import CoeffRho
        from mpisppy.extensions.dyn_rho_base import Dyn_Rho_extension_base
        from mpisppy.extensions.fixer import Fixer
        from mpisppy.extensions.grad_rho import GradRho
        from mpisppy.extensions.integer_relax_then_enforce import (
            IntegerRelaxThenEnforce,
        )
        from mpisppy.extensions.mult_rho_updater import MultRhoUpdater
        from mpisppy.extensions.norm_rho_updater import NormRhoUpdater
        from mpisppy.extensions.primal_dual_rho import PrimalDualRho
        from mpisppy.extensions.reduced_costs_fixer import ReducedCostsFixer
        from mpisppy.extensions.relaxed_ph_fixer import RelaxedPHFixer
        from mpisppy.extensions.sensi_rho import SensiRho
        from mpisppy.extensions.sep_rho import SepRho
        from mpisppy.extensions.slammer import Slammer

        for extension_cls in (
                CoeffRho, Dyn_Rho_extension_base, Fixer, GradRho,
                IntegerRelaxThenEnforce, MultRhoUpdater, NormRhoUpdater,
                PrimalDualRho, ReducedCostsFixer, RelaxedPHFixer, SepRho,
                SensiRho, Slammer):
            with self.subTest(extension=extension_cls.__name__):
                self.assertTrue(extension_cls.checkpoint_rebuild_safe)

        scenario = types.SimpleNamespace(
            _mpisppy_data=types.SimpleNamespace(
                conv_iter_count={("ROOT", 0): 3, ("ROOT", 1): 1}))
        fixer = Fixer.__new__(Fixer)
        fixer.ph = types.SimpleNamespace(local_scenarios={"scen0": scenario})
        saved_counts = fixer.checkpoint_model_state()
        scenario._mpisppy_data.conv_iter_count = {}
        fixer.restore_checkpoint_model_state(saved_counts)
        self.assertEqual(
            scenario._mpisppy_data.conv_iter_count,
            {("ROOT", 0): 3, ("ROOT", 1): 1})

        scenario = types.SimpleNamespace(_relaxed_integer_vars=object())
        opt = types.SimpleNamespace(local_scenarios={"scen0": scenario})
        relaxer = IntegerRelaxThenEnforce.__new__(IntegerRelaxThenEnforce)
        relaxer.opt = opt
        saved_relaxation = relaxer.checkpoint_model_state()
        relaxer.restore_checkpoint_model_state(saved_relaxation)
        self.assertTrue(relaxer._integers_relaxed)


class TestRebuildNLFingerprint(unittest.TestCase):
    def test_streamed_digest_matches_pinned_nl_writer_output(self):
        import hashlib
        import io

        import pyomo.environ as pyo
        from pyomo.repn.plugins.nl_writer import NLWriter
        from pyomo.repn.util import FileDeterminism

        model = pyo.ConcreteModel(name="nl-fingerprint-model")
        model.x = pyo.Var(bounds=(0, 10))
        model.c = pyo.Constraint(expr=model.x >= 1)
        model.obj = pyo.Objective(expr=2 * model.x)
        writer_options = {
            "file_determinism": FileDeterminism.SORT_SYMBOLS,
            "symbolic_solver_labels": True,
            "linear_presolve": False,
            "skip_trivial_constraints": False,
            "show_section_timing": False,
            "scale_model": True,
            "export_nonlinear_variables": None,
            "row_order": None,
            "column_order": None,
            "export_defined_variables": True,
        }

        stream = io.StringIO()
        NLWriter().write(model, stream, **writer_options)
        expected = hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()
        digest = checkpointing._rebuild_model_nl_fingerprint(model)
        self.assertEqual(digest, expected)
        self.assertEqual(
            digest,
            checkpointing._rebuild_model_nl_fingerprint(model.clone()))

        model.x.setub(9)
        self.assertNotEqual(
            digest, checkpointing._rebuild_model_nl_fingerprint(model))
        model.x.setub(10)
        model.c.set_value(2 * model.x >= 2)
        self.assertNotEqual(
            digest, checkpointing._rebuild_model_nl_fingerprint(model))
        model.c.set_value(model.x >= 1)
        model.obj.set_value(3 * model.x)
        self.assertNotEqual(
            digest, checkpointing._rebuild_model_nl_fingerprint(model))

    def test_default_validation_does_not_require_rebuild_backend(self):
        options = {
            "checkpoint_structural_cfg": {},
            "checkpoint_backend": checkpointing.PYFORY_REBUILD_BACKEND,
        }
        checkpointing.require_checkpoint_structural_cfg(options)

        options["checkpoint_backend"] = checkpointing.DILL_RELOAD_BACKEND
        checkpointing.require_checkpoint_structural_cfg(options)



@unittest.skipIf(not solver_available,
                 "no solver is available for checkpoint resume tests")
@unittest.skipUnless(checkpointing.pyfory_available,
                     "pyfory is an optional checkpoint dependency")
class TestPyforyRebuildNLFingerprint(unittest.TestCase):
    """Exercise NL digest publication and validation through a PH resume."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ckpt_dir = os.path.join(self._tmp.name, "ckpt")

    def tearDown(self):
        self._tmp.cleanup()

    def _options(self, max_iters, **overrides):
        return _options(
            max_iters,
            ckpt_dir=self.ckpt_dir,
            checkpoint_backend=checkpointing.PYFORY_REBUILD_BACKEND,
            **overrides,
        )

    def _write_checkpoint(self, include_unused_state=False):
        writer = _make_ph(self._options(1))
        if include_unused_state:
            import pyomo.environ as pyo

            for scenario in writer.local_scenarios.values():
                scenario.nl_unused_checkpoint_state = pyo.Param(
                    mutable=True, initialize=1.0)
        writer.ph_main()
        return writer

    def _read_leaf(self, generation=1):
        generation_dir = os.path.join(
            self.ckpt_dir, "hub", f"gen_{generation:04d}")
        with open(os.path.join(generation_dir, "hub_rank_0000.pkl"),
                  "rb") as stream:
            return generation_dir, pickle.load(stream)

    def test_hash_files_are_published_and_validated_by_default_on_fresh_resume(self):
        writer = self._write_checkpoint()
        generation_dir, leaf = self._read_leaf()
        expected_files = {
            sname: checkpointing._nl_fingerprint_filename(0, sname)
            for sname in writer.local_scenarios
        }
        self.assertEqual(leaf["model_fingerprint_method"],
                         checkpointing.NL_FINGERPRINT_METHOD)
        self.assertEqual(leaf["nl_fingerprint_files"], expected_files)
        self.assertEqual(
            sum(name.endswith(".nl.sha256")
                for name in os.listdir(generation_dir)),
            len(writer.local_scenarios))
        for sname, filename in expected_files.items():
            with open(os.path.join(generation_dir, filename), "rb") as stream:
                contents = stream.read()
            self.assertRegex(contents.decode("ascii"), r"^[0-9a-f]{64}\n$")

        loaded_leaf, snapshots = checkpointing.load_checkpoint(
            writer, self.ckpt_dir)
        expected_digests = {}
        for sname, filename in expected_files.items():
            with open(os.path.join(generation_dir, filename), "rb") as stream:
                expected_digests[sname] = stream.read()[:-1].decode("ascii")
        self.assertEqual(loaded_leaf["nl_fingerprints"], expected_digests)
        self.assertEqual(set(snapshots), set(writer.local_scenarios))

        # No validation flag is needed in either the writer or the child.
        out_path = os.path.join(self._tmp.name, "nl-resumed.json")
        call_args = json.dumps([
            self.ckpt_dir, 0, out_path,
            checkpointing.PYFORY_REBUILD_BACKEND,
            {},
        ])
        result = subprocess.run(
            [sys.executable, "-c",
             "import json, mpisppy.tests.test_checkpoint as t; "
             f"t._resume_and_dump(*json.loads({call_args!r}))"],
            capture_output=True, text=True, timeout=900, check=False,
            env=subprocess_env(),
        )
        self.assertEqual(result.returncode, 0,
                         msg=f"fresh-process NL resume failed:\n{result.stderr}")
        with open(out_path) as stream:
            resumed = json.load(stream)
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["resume_iteration"], 1)

    def test_opt_out_skips_hash_writes_and_requires_opt_out_on_resume(self):
        writer = _make_ph(self._options(
            1, disable_checkpoint_nl_fingerprint=True))
        with mock.patch.object(checkpointing, "_rebuild_model_nl_fingerprint",
                               side_effect=AssertionError("NL hashing disabled")):
            writer.ph_main()
        generation_dir, leaf = self._read_leaf()
        self.assertNotIn("model_fingerprint_method", leaf)
        self.assertNotIn("nl_fingerprint_files", leaf)
        self.assertFalse(any(name.endswith(".nl.sha256")
                             for name in os.listdir(generation_dir)))
        reader = _make_ph(self._options(0, resume_from=self.ckpt_dir))
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "has no NL fingerprint"):
            checkpointing.load_checkpoint(reader, self.ckpt_dir)
        reader.options["disable_checkpoint_nl_fingerprint"] = True
        with mock.patch.object(checkpointing, "_rebuild_model_nl_fingerprint",
                               side_effect=AssertionError("NL hashing disabled")):
            reader.PH_Prep()
            reader.Iter0()
        self.assertEqual(_flat_snapshot(reader), _flat_snapshot(writer))

    def test_opt_out_skips_saved_hash_files_on_resume(self):
        writer = self._write_checkpoint()
        generation_dir, leaf = self._read_leaf()
        for filename in leaf["nl_fingerprint_files"].values():
            os.unlink(os.path.join(generation_dir, filename))
        reader = _make_ph(self._options(
            0, resume_from=self.ckpt_dir,
            disable_checkpoint_nl_fingerprint=True))
        with mock.patch.object(checkpointing, "_rebuild_model_nl_fingerprint",
                               side_effect=AssertionError("NL hashing disabled")):
            reader.PH_Prep()
            reader.Iter0()
        self.assertEqual(_flat_snapshot(reader), _flat_snapshot(writer))

    def test_missing_malformed_and_misnamed_hash_files_are_refused(self):
        writer = self._write_checkpoint()
        generation_dir, leaf = self._read_leaf()
        filename = leaf["nl_fingerprint_files"][SCENARIO_NAMES[0]]
        path = os.path.join(generation_dir, filename)
        with open(path, "rb") as stream:
            valid_contents = stream.read()

        os.unlink(path)
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "NL fingerprint file"):
            checkpointing.load_checkpoint(writer, self.ckpt_dir)

        with open(path, "wb") as stream:
            stream.write(b"not-a-digest\n")
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "exactly one lowercase"):
            checkpointing.load_checkpoint(writer, self.ckpt_dir)

        with open(path, "wb") as stream:
            stream.write(valid_contents)
        leaf["nl_fingerprint_files"][SCENARIO_NAMES[0]] = "unexpected.sha256"
        with open(os.path.join(generation_dir, "hub_rank_0000.pkl"),
                  "wb") as stream:
            pickle.dump(leaf, stream)
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "exactly the NL fingerprint files"):
            checkpointing.load_checkpoint(writer, self.ckpt_dir)

    def test_final_validation_checks_nl_formulation_and_snapshot_values(self):
        import pyomo.environ as pyo

        writer = self._write_checkpoint(include_unused_state=True)
        leaf, snapshots = checkpointing.load_checkpoint(
            writer, self.ckpt_dir)
        scenario = writer.local_scenarios[SCENARIO_NAMES[0]]
        objective = next(scenario.component_data_objects(
            pyo.Objective, active=True))
        objective_expr = objective.expr
        objective.set_value(objective_expr + 1)
        with self.assertRaisesRegex(checkpointing.CheckpointMismatch,
                                    "NL formulation.*does not match"):
            checkpointing.validate_rebuild_model_state(
                writer, snapshots,
                fingerprint_method=leaf["model_fingerprint_method"],
                nl_fingerprints=leaf["nl_fingerprints"])

        writer.options["disable_checkpoint_nl_fingerprint"] = True
        with mock.patch.object(checkpointing, "_rebuild_model_nl_fingerprint",
                               side_effect=AssertionError("NL hashing disabled")):
            checkpointing.validate_rebuild_model_state(
                writer, snapshots,
                fingerprint_method=leaf["model_fingerprint_method"],
                nl_fingerprints=leaf["nl_fingerprints"])

        objective.set_value(objective_expr)
        unused_param = scenario.nl_unused_checkpoint_state
        saved_digest = leaf["nl_fingerprints"][SCENARIO_NAMES[0]]
        unused_param.set_value(2.0)
        self.assertEqual(
            checkpointing._rebuild_model_nl_fingerprint(scenario),
            saved_digest,
            "an unused mutable Param should not affect the NL formulation")
        with self.assertRaisesRegex(
                checkpointing.CheckpointMismatch,
                r"checkpoint snapshot \(mutable_param_values\)"):
            checkpointing.validate_rebuild_model_state(
                writer, snapshots,
                fingerprint_method=leaf["model_fingerprint_method"],
                nl_fingerprints=leaf["nl_fingerprints"])

    def test_failed_hash_write_keeps_the_previous_generation(self):
        writer = self._write_checkpoint()
        original_manifest = checkpointing._read_manifest(self.ckpt_dir)
        original_atomic_write = checkpointing._atomic_write_bytes

        def fail_nl_hash(path, callback):
            if path.endswith(".nl.sha256"):
                raise OSError("injected NL hash write failure")
            return original_atomic_write(path, callback)

        with mock.patch.object(checkpointing, "_atomic_write_bytes",
                               side_effect=fail_nl_hash):
            with self.assertRaisesRegex(
                    (OSError, RuntimeError), "injected NL hash write failure"):
                checkpointing.write_checkpoint(
                    writer, self.ckpt_dir, 2,
                    backend=checkpointing.PYFORY_REBUILD_BACKEND)

        self.assertEqual(checkpointing._read_manifest(self.ckpt_dir),
                         original_manifest)
        self.assertTrue(os.path.isdir(os.path.join(
            self.ckpt_dir, "hub", "gen_0001")))
        self.assertFalse(os.path.exists(os.path.join(
            self.ckpt_dir, "hub", "gen_0002.tmp")))


class TestPyforyRebuildDependency(unittest.TestCase):
    def test_missing_dill_and_unknown_backend_are_refused(self):
        with mock.patch.object(checkpointing, "dill_available", False):
            with self.assertRaisesRegex(RuntimeError, "requires dill"):
                checkpointing.require_backend_dependency(
                    checkpointing.DILL_RELOAD_BACKEND)

        with self.assertRaisesRegex(RuntimeError, "not implemented"):
            checkpointing.require_backend_dependency("unknown")

    def test_pyfory_minimum_version_is_accepted(self):
        with mock.patch.object(checkpointing, "pyfory_available", True):
            for version in ("1.7.7", "1.7.8", "2.0.0"):
                with self.subTest(version=version), mock.patch.object(
                        checkpointing, "_pyfory_version", return_value=version):
                    checkpointing.require_backend_dependency(
                        checkpointing.PYFORY_REBUILD_BACKEND)

    def test_older_or_unrecognized_pyfory_version_is_refused(self):
        with mock.patch.object(checkpointing, "pyfory_available", True):
            for version in ("1.7.6", "1.7.7rc1", "unknown"):
                with self.subTest(version=version), mock.patch.object(
                        checkpointing, "_pyfory_version", return_value=version):
                    with self.assertRaises(RuntimeError):
                        checkpointing.require_backend_dependency(
                            checkpointing.PYFORY_REBUILD_BACKEND)

    def test_pyfory_backend_is_refused_at_setup_when_dependency_is_missing(self):
        opt = _make_ph(_options(1))
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            opt.options["checkpoint_dir"] = checkpoint_dir
            opt.options["checkpoint_backend"] = (
                checkpointing.PYFORY_REBUILD_BACKEND)
            with mock.patch.object(checkpointing, "pyfory_available", False):
                with self.assertRaisesRegex(RuntimeError, "requires pyfory"):
                    Checkpointer(opt)

    def test_missing_pyfory_is_a_setup_error_for_its_backend(self):
        with mock.patch.object(checkpointing, "pyfory_available", False):
            with self.assertRaisesRegex(RuntimeError, "requires pyfory"):
                checkpointing.require_backend_dependency(
                    checkpointing.PYFORY_REBUILD_BACKEND)
