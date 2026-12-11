###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Every cylinder class hands `communicators` and `options` to
SPCommunicator under the right names (#826)."""

import importlib
import inspect
import pkgutil
import types
import unittest
from unittest import mock

import mpisppy.cylinders
from mpisppy.cylinders.ph_dual_spoke import PHDualSpoke
from mpisppy.cylinders.ph_xfeas_spoke import PHXFeasSpoke
from mpisppy.cylinders.spcommunicator import SPCommunicator


def _cylinder_classes():
    classes = set()
    for info in pkgutil.iter_modules(mpisppy.cylinders.__path__):
        module = importlib.import_module(f"mpisppy.cylinders.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, SPCommunicator) and cls is not SPCommunicator:
                classes.add(cls)
    return sorted(classes, key=lambda c: (c.__module__, c.__name__))


class TestConstructorsForwardCommunicatorsAndOptions(unittest.TestCase):

    def test_every_cylinder_class(self):
        received = {}

        def fake_init(self, spbase_object, fullcomm, strata_comm,
                      cylinder_comm, communicators, options=None):
            received["communicators"] = communicators
            received["options"] = options
            self.opt = spbase_object
            self.options = {} if options is None else options
            self.communicators = communicators
            self.cylinder_rank = 1
            self.BestOuterBound = 0.0
            self.BestInnerBound = 0.0

        opt = types.SimpleNamespace(
            options={"rc_bound_tol": 1e-6, "trace_prefix": None},
            is_minimizing=True,
            start_time=0.0,
        )
        communicators = [{"hub": None}, {"spoke": None}]
        options = {"some_option": 1}

        classes = _cylinder_classes()
        self.assertGreater(len(classes), 20)
        with mock.patch.object(SPCommunicator, "__init__", fake_init):
            for cls in classes:
                with self.subTest(cls=f"{cls.__module__}.{cls.__name__}"):
                    received.clear()
                    # Same call WheelSpinner makes, plus options by name.
                    cls(opt, mock.MagicMock(), mock.MagicMock(),
                        mock.MagicMock(), communicators, options=options)
                    self.assertIs(received["communicators"], communicators)
                    self.assertIs(received["options"], options)


class TestSmoothedIsReadFromOpt(unittest.TestCase):
    """cfg_vanilla puts cylinder settings in opt.options, so that is where
    the PH-based spokes must look for `smoothed`."""

    def _attach_smooth(self, cls):
        spoke = cls.__new__(cls)
        spoke.options = {}
        spoke.opt = mock.MagicMock()
        spoke.opt.options = {"smoothed": 2}
        spoke.opt.Iter0.return_value = 0.0
        spoke.main()
        return spoke.opt.PH_Prep.call_args.kwargs["attach_smooth"]

    def test_ph_xfeas_spoke(self):
        self.assertEqual(self._attach_smooth(PHXFeasSpoke), 2)

    def test_ph_dual_spoke(self):
        self.assertEqual(self._attach_smooth(PHDualSpoke), 2)


if __name__ == "__main__":
    unittest.main()
