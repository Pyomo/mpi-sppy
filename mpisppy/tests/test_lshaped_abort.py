"""Fatal L-shaped errors escape to the mpi4py runner, which ends every rank.

Run these tests in a serial pytest process: each launches its own MPI job.
The mpi-sppy abort hook is disabled in children to test the runner itself.
"""

import unittest

from mpisppy import MPI
from mpisppy.tests.test_mpi_abort import _run, have_mpi4py, mpiexec_available


@unittest.skipUnless(have_mpi4py and mpiexec_available and MPI.COMM_WORLD.size == 1,
                     'requires a serial test process with MPI launcher available')
class TestLShapedAbort(unittest.TestCase):
    def assert_job_aborts(self, script, marker, ranks=3):
        result = _run(script, np=ranks, python_args=('-m', 'mpi4py'),
                      env_extra={'MPISPPY_NO_ABORT_HOOK': '1'})
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn(marker, output)
        self.assertIn('Traceback (most recent call last)', output)

    def test_transport_faults(self):
        for fault, marker in (
                ('worker', 'ArithmeticError: injected worker numerical failure'),
                ('master', 'ArithmeticError: injected master numerical failure'),
                ('schema', 'configuration differs between cylinder ranks')):
            with self.subTest(fault=fault):
                self.assert_job_aborts(f'''
from mpisppy.tests.test_lshaped_transport_mpi import TestLShapedTransportMPI
TestLShapedTransportMPI().run_wheel(fault={fault!r})
''', marker, ranks=4)

    def test_startup_faults(self):
        # Reuse the scenario/solver fixtures, invoking the fault paths directly
        # so unittest/pytest cannot catch the exception in the child process.
        cases = (
            ('solution', 'TestLShapedSolutionMPI', 'abort_incomplete_embedded_mapping_on_output',
             'must cover all original variables', 3),
            ('incumbent_mpi', 'TestImportedIncumbents', 'abort_malformed_import', 'mapping', 3),
            ('mpi', 'TestSynchronousLShaped', 'abort_explicit_embedded_mapping_missing',
             'scenario_solution_variables', 3),
            ('mpi', 'TestSynchronousLShaped', 'abort_startup_failure',
             'RuntimeError: injected startup numerical failure', 3),
            ('extensions_mpi', 'TestLShapedExtensions', 'abort_extension_failure',
             'application separation failed', 3),
            ('presolve', 'TestPresolveMPI', 'abort_local_presolve_failure',
             'ArithmeticError: presolve application failure', 3),
            ('neighborhood', 'TestNeighborhoodMPI', 'abort_bootstrap_decode_failure',
             'MemoryError: injected auxiliary bootstrap decode failure', 3),
            ('neighborhood', 'TestNeighborhoodMPI', 'abort_bootstrap_allocation_failure',
             'MemoryError: injected auxiliary bootstrap allocation failure', 3),
            ('multiple_neighborhoods', 'TestMultipleNeighborhoodMPI',
             'abort_bootstrap_failure_on_extra_master', 'extra-master bootstrap decode failure', 4),
            ('grouping', 'TestSolutionGroupingMPI', 'abort_mid_block_distance_failure',
             'RuntimeError: injected distance failure', 3),
            ('mpi', 'TestSynchronousLShaped', 'abort_incomplete_recourse',
             'complete_recourse=True', 3),
        )
        for module, cls, method, marker, ranks in cases:
            with self.subTest(method=method):
                self.assert_job_aborts(f'''
from mpisppy.tests.test_lshaped_{module} import {cls}
{cls}().{method}()
''', marker, ranks)

    def test_presolve_constructor_failure(self):
        for with_infeasibility in (False, True):
            with self.subTest(with_infeasibility=with_infeasibility):
                self.assert_job_aborts(f"""
from mpisppy.tests.test_presolve_distributed import TestPresolveMPI
TestPresolveMPI().abort_constructor_failure(with_infeasibility={with_infeasibility})
""", 'ArithmeticError: test interval backend failure')

    def test_legacy_complete_recourse_failure(self):
        self.assert_job_aborts("""
from mpisppy.tests.test_lshaped_mpi import TestSynchronousLShaped
TestSynchronousLShaped().abort_legacy_complete_recourse()
""", "complete_recourse=True: recourse for scenario 's'")

    def test_neighborhood_preparation_subgroup_error(self):
        self.assert_job_aborts("""
from mpisppy.tests.test_lshaped_neighborhood import TestNeighborhoodMPI
TestNeighborhoodMPI().run_case(abs_gap=float('inf'))
""", 'abs_gap must be finite')

    def test_receive_allocation_and_leader_errors(self):
        for fault, marker in (('allocation', 'MemoryError: worker receive allocation'),
                              ('leader', 'RuntimeError: leader transport failure'),
                              ('decode', 'ValueError: worker reference decode')):
            with self.subTest(fault=fault):
                self.assert_job_aborts(f'''
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from mpisppy import MPI
from mpisppy.cylinders.lshaped_transport import LShapedTransportMixin
from mpisppy.cylinders.spwindow import Field
comm = MPI.COMM_WORLD
protocol = LShapedTransportMixin()
protocol.cylinder_comm = comm
protocol.cylinder_rank = comm.rank
protocol._controls = []
protocol.evaluation_sender = protocol.evaluation_receiver = None
protocol._evaluation_busy = False
packet = np.arange(8., dtype='d')
def progress():
    if {fault!r} == 'leader':
        raise RuntimeError('leader transport failure')
    return {{Field.LSHAPED_REFERENCE: (packet, 1)}}, False
protocol.endpoint = SimpleNamespace(progress=progress)
def decode(*args, **kwargs):
    if comm.rank == 1:
        raise ValueError('worker reference decode')
    return (None, None, None, None)
protocol.codec = SimpleNamespace(unpack_reference=decode)
protocol.reference_version = 0
original = np.empty
def allocate(*args, **kwargs):
    if {fault!r} == 'allocation' and comm.rank == 1:
        raise MemoryError('worker receive allocation')
    return original(*args, **kwargs)
with patch('mpisppy.cylinders.lshaped_transport.np.empty', allocate):
    protocol.progress()
comm.Barrier()
''', marker)

    def test_aggregation_allocation(self):
        self.assert_job_aborts('''
from unittest.mock import patch
import numpy as np
from mpisppy import MPI
from mpisppy.tests.test_lshaped_aggregation import context, cut
from mpisppy.utils.lshaped.aggregation import AggregationSelection, FixedAggregation
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.protocol import MasterCandidate
comm = MPI.COMM_WORLD
names = ('a', 'b', 'c')
ctx = context(names, n=2, groups=tuple((name, (name,)) for name in names))
local_names = ('a',) if comm.rank == 0 else () if comm.rank == 1 else ('b', 'c')
pools = make_cut_pools(ctx, local_names)
for name in local_names:
    pools[name].add(cut(name, name, 1., -.25))
selection = AggregationSelection((), {name: (name,) for name in local_names})
candidate = MasterCandidate(1, (0., 0.), (0., 0., 0.))
original = np.empty
def allocate(shape, *args, **kwargs):
    if comm.rank == 0 and shape == (2, 3):
        raise MemoryError('batch allocation failure')
    return original(shape, *args, **kwargs)
with patch('mpisppy.utils.lshaped.aggregation.np.empty', allocate):
    FixedAggregation(ctx, pools, batch_size=2).combine(
        candidate, selection, comm, 1, reserve=False)
''', 'MemoryError: batch allocation failure')
