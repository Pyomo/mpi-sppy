###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Scenario-owned, compact L-shaped cut pools with exact row deduplication.

Rows retain their original provenance. Selection is independent of recourse
certification; delivery history is not an asynchronous installation ACK.
"""

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, exact_id


class PoolCoordinates:
    """One coordinate dictionary shared by every scenario pool on a rank."""

    def __init__(self, context, options=None):
        self.recipient = 0
        self.grouped = bool(getattr(context, 'aggregation_groups', ()))
        self.variables = tuple(context.variable_ids)
        self.variable_index = {name: i for i, name in enumerate(self.variables)}
        embedded = set(context.embedded_scenarios)
        self.scenarios = tuple(s for s in context.scenario_names if s not in embedded)
        self.scenario_index = {name: i for i, name in enumerate(self.scenarios)}
        # Only the globally valid scenario-bound intersection belongs here.
        # Never use a recipient master's temporary RENS/RINS restrictions.
        bounds = getattr(context, 'first_stage_bounds', ())
        options = options or {}
        self.iteration = 0
        self.pool_age_limit = exact_id(options.get('cut_pool_age_limit', DEFAULTS['cut_pool_age_limit']),
                                       'cut pool age limit')
        self.hash_digits = exact_id(options.get('cut_pool_hash_digits', DEFAULTS['cut_pool_hash_digits']),
                                   'cut pool hash digits')
        if self.hash_digits > 15:
            raise ValueError('cut_pool_hash_digits must be between 0 and 15')
        self.eviction_stats = dict(evicted=0, bytes_freed=0, regenerated_protected=0,
                                   rounded_regenerations=0)
        self.cleanup_abs_tol = float(options.get('cut_cleanup_abs_tol', DEFAULTS['cut_cleanup_abs_tol']))
        self.cleanup_max_loss = float(options.get('cut_cleanup_max_loss', DEFAULTS['cut_cleanup_max_loss']))
        if any(not math.isfinite(value) or value < 0
               for value in (self.cleanup_abs_tol, self.cleanup_max_loss)):
            raise ValueError('Cut cleanup tolerances must be finite and nonnegative')
        self.bounds = None
        self.cleanup_stats = dict(rows_cleaned=0, fixed_terms_removed=0,
                                  tiny_terms_removed=0, max_weakening=0.)
        if bounds and self.cleanup_max_loss:
            if len(bounds) != len(self.variables):
                raise ValueError('First-stage bounds must match cut coordinates')
            values = np.asarray([(lo if lo is not None else -np.inf,
                                  hi if hi is not None else np.inf) for lo, hi in bounds], dtype='d')
            if np.isnan(values).any():
                raise ValueError('Invalid global cut-cleanup bounds')
            # Contradictory bounds are handled by normal master infeasibility;
            # cleanup must not turn that result into a preparation exception.
            if not np.any(values[:, 0] > values[:, 1]):
                values.flags.writeable = False
                self.bounds = values


def _compensated_constant(constant, coefficients, values):
    """Enclose the substituted constant using directed floating-point margins.

    Multiplication by 0 or +/-1 is exact. Otherwise bracket each product;
    bracket fsum as well. The lower endpoint preserves a lower-bounding cut,
    and the interval width bounds the additional weakening from compensation.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        products = coefficients*values
    if not np.isfinite(products).all():
        return None
    if np.all((values == 0.) | (coefficients == 0.)):
        return constant, 0.
    exact = (values == 0.) | (np.abs(values) == 1.)
    with np.errstate(over='ignore'):
        lower = np.where(exact, products, np.nextafter(products, -np.inf))
        upper = np.where(exact, products, np.nextafter(products, np.inf))
    try:
        lo = math.nextafter(math.fsum((constant, *lower)), -math.inf)
        hi = math.nextafter(math.fsum((constant, *upper)), math.inf)
    except (OverflowError, ValueError):
        return None
    loss = math.nextafter(hi-lo, math.inf)
    return (lo, loss) if math.isfinite(lo) and math.isfinite(loss) else None


def _clean_support(constant, coefficients, indices, support, coordinates):
    """Remove fixed/tiny terms only within a total global box-loss budget.

    For constant + g*x - eta <= 0, replace a removed term with its minimum
    over GLOBAL bounds. Endpoint-dependent or neighborhood bounds are unsafe.
    Unbounded terms are retained. No solver/model scans or cut normalization.
    """
    unchanged = (constant, support, 0, 0, 0.)
    if coordinates.bounds is None or not support.size:
        return unchanged
    lower, upper = coordinates.bounds[indices[support]].T
    finite = np.isfinite(lower) & np.isfinite(upper)
    fixed = finite & (lower == upper)
    tiny = finite & ~fixed & (np.abs(coefficients[support]) <= coordinates.cleanup_abs_tol)
    # Try all tiny terms together; if they exceed the total budget, retain
    # them and still attempt fixed-term substitution. Avoid sorting full rows.
    for remove in (fixed | tiny, fixed):
        if not remove.any():
            return unchanged
        dropped = coefficients[support[remove]]
        lo, hi = lower[remove], upper[remove]
        compensation = _compensated_constant(constant, dropped, np.where(dropped > 0., lo, hi))
        if compensation is None:
            continue
        adjusted, roundoff = compensation
        # Upper bounds on |g|*(u-l), including subtraction/multiplication
        # rounding. Fixed terms have exactly zero mathematical box loss.
        with np.errstate(over='ignore', invalid='ignore'):
            widths = np.where(lo == hi, 0., np.nextafter(hi-lo, np.inf))
            losses = np.where(widths == 0., 0., np.nextafter(np.abs(dropped)*widths, np.inf))
        try:
            loss = math.fsum((roundoff, *losses))
        except OverflowError:
            continue
        loss = math.nextafter(loss, math.inf) if loss else 0.
        if math.isfinite(loss) and loss <= coordinates.cleanup_max_loss:
            return (adjusted, support[~remove], int(np.count_nonzero(fixed & remove)),
                    int(np.count_nonzero(tiny & remove)), loss)
        if not tiny.any():
            break
    return unchanged


@dataclass
class _PoolRow:
    cut_id: str
    candidate_id: int
    constant: float
    indices: np.ndarray
    coefficients: np.ndarray
    eta_indices: np.ndarray
    eta_coefficients: np.ndarray
    point: np.ndarray | None
    anchor_version: int | None
    _delivery: str = 'available'
    signature: bytes = b''
    coordinates: object = None
    deliveries: dict = field(default_factory=dict)
    last_selected: int = 0
    eviction_protected: bool = False
    eviction_fingerprint: bytes | None = None

    @property
    def delivery(self):
        recipient = self.coordinates.recipient if self.coordinates is not None else 0
        return self._delivery if recipient == 0 else self.deliveries.get(recipient, 'available')

    @delivery.setter
    def delivery(self, value):
        recipient = self.coordinates.recipient if self.coordinates is not None else 0
        if recipient == 0:
            self._delivery = value
        else:
            self.deliveries[recipient] = value



def _digest(row):
    digest = hashlib.sha256()
    digest.update(np.asarray((row.indices.size, row.eta_indices.size), dtype=np.int64).tobytes())
    digest.update(np.asarray((row.constant,), dtype='d').tobytes())
    for array in (row.indices, row.coefficients, row.eta_indices, row.eta_coefficients):
        digest.update(memoryview(array).cast('B'))
    return digest.digest()


def _same_row(left, right):
    return left.constant == right.constant and all(np.array_equal(a, b) for a, b in (
        (left.indices, right.indices), (left.coefficients, right.coefficients),
        (left.eta_indices, right.eta_indices), (left.eta_coefficients, right.eta_coefficients)))


def _rounded_fingerprint(row, digits):
    """Approximate history only: never used to deduplicate or alter a cut.

    Encode decimal exponent + signed integer mantissa. Split the decimal
    scaling to avoid overflow/underflow even for subnormal or huge coefficients.
    Index support, constant and eta ownership are all part of the fingerprint.
    """
    if digits == 0:
        return row.signature
    digest = hashlib.sha256(b'lshaped-pool-rounded-v1')
    digest.update(np.asarray((digits, row.indices.size, row.eta_indices.size), dtype=np.int64).tobytes())
    for indices in (row.indices, row.eta_indices):
        digest.update(memoryview(indices).cast('B'))
    for values in (np.asarray((row.constant,)), row.coefficients, row.eta_coefficients):
        nonzero = values != 0.
        exponent = np.zeros(values.size, dtype=np.int16)
        mantissa = np.zeros(values.size, dtype=np.int64)
        absolute = np.abs(values[nonzero])
        powers = np.floor(np.log10(absolute)).astype(np.int16)
        half = powers // 2
        normalized = (absolute / np.power(10., half)) / np.power(10., powers-half)
        rounded = np.rint(normalized * 10**(digits-1)).astype(np.int64)
        carry = rounded == 10**digits
        rounded[carry] //= 10
        powers[carry] += 1
        exponent[nonzero] = powers
        mantissa[nonzero] = rounded * np.where(values[nonzero] < 0., -1, 1)
        digest.update(exponent.tobytes())
        digest.update(mantissa.tobytes())
    return digest.digest()


class ScenarioCutPool:
    """Store canonical numeric rows; materialize records only for selected cuts."""

    def __init__(self, scenario, coordinates):
        if scenario not in coordinates.scenario_index:
            raise LShapedProtocolError('A cut pool must belong to a decomposed scenario')
        self.scenario = scenario
        self.coordinates = coordinates
        self._rows = []
        self._by_id = {}
        self._buckets = {}
        self._aggregation_histories = {0: {}}
        self.baseline_source_id = None
        # Evaluation membership is independent of canonical row provenance:
        # repeated evaluations may all map to the same deduplicated row.
        self.evaluation_rows = {}
        self._anchor_version = None
        self._anchor_values = {}
        self._evicted_exact = set()
        self._evicted_fingerprints = set()

    @property
    def aggregation_history(self):
        return self._aggregation_histories.setdefault(self.coordinates.recipient, {})

    def affine_value(self, cut_id, values):
        row = self.numeric_row(cut_id)
        result = float(row.constant + np.dot(row.coefficients, values[row.indices]))
        if not np.isfinite(result):
            raise LShapedProtocolError('Nonfinite cut-pool value')
        return result

    def anchor_value(self, cut_id, anchor):
        """Cache scalar affine values, not dense vectors, until the anchor changes."""
        if self._anchor_version != anchor.version:
            self._anchor_values.clear()
            self._anchor_version = anchor.version
        if cut_id not in self._anchor_values:
            self._anchor_values[cut_id] = self.affine_value(cut_id, anchor.values)
        return self._anchor_values[cut_id]

    def __len__(self):
        return len(self._rows)

    def add(self, cut):
        """Return the first canonical row ID; provenance is not part of equality."""
        if (cut.scenario_id != self.scenario or cut.aggregation_group is not None
                or not isinstance(cut.cut_id, str) or not cut.cut_id):
            raise LShapedProtocolError('Cut does not belong to this scenario pool')
        exact_id(cut.candidate_id, 'cut candidate ID')
        if cut.anchor_version is not None:
            exact_id(cut.anchor_version, 'anchor version')
        try:
            indices = np.fromiter((self.coordinates.variable_index[v] for v in cut.variable_ids),
                                  dtype=np.intp, count=len(cut.variable_ids))
            eta_indices = np.fromiter((self.coordinates.scenario_index[s] for s, _ in cut.eta_coefficients),
                                      dtype=np.intp, count=len(cut.eta_coefficients))
        except KeyError as exc:
            raise LShapedProtocolError('Invalid pooled cut coordinate') from exc
        coefficients = np.asarray(cut.coefficients, dtype='d')
        eta_coefficients = np.asarray([c for _, c in cut.eta_coefficients], dtype='d')
        support = np.flatnonzero(coefficients != 0)
        constant, support, fixed_removed, tiny_removed, weakening = _clean_support(
            float(cut.constant), coefficients, indices, support, self.coordinates)
        support = support[np.argsort(indices[support])]
        eta_support = np.flatnonzero(eta_coefficients != 0)
        eta_support = eta_support[np.argsort(eta_indices[eta_support])]
        point = np.asarray(cut.generating_point, dtype='d')[support] if cut.generating_point else None
        row = _PoolRow(cut.cut_id, cut.candidate_id, constant or 0.,
                       indices[support], coefficients[support], eta_indices[eta_support],
                       eta_coefficients[eta_support], point, cut.anchor_version)
        row.coordinates = self.coordinates
        for array in (row.indices, row.coefficients, row.eta_indices, row.eta_coefficients, row.point):
            if array is not None:
                array.flags.writeable = False
        prior = self._by_id.get(cut.cut_id)
        if prior is not None:
            if not _same_row(self._rows[prior], row):
                raise LShapedProtocolError('A retained cut ID was reused for a different row')
            return self._rows[prior].cut_id
        if self.coordinates.grouped and row.eta_indices.size and not (
                row.eta_indices.size == 1 and row.eta_indices[0] == self.coordinates.scenario_index[self.scenario]
                and row.eta_coefficients[0] == -1.):
            raise LShapedProtocolError('Aggregation requires canonical scenario optimality rows')
        digest = _digest(row)
        row.signature = digest
        for index in self._buckets.get(digest, ()):
            if _same_row(self._rows[index], row):
                return self._rows[index].cut_id
        row.last_selected = self.coordinates.iteration
        if self._evicted_fingerprints:
            row.eviction_fingerprint = _rounded_fingerprint(row, self.coordinates.hash_digits)
            exact = row.signature in self._evicted_exact
            if exact or row.eviction_fingerprint in self._evicted_fingerprints:
                row.eviction_protected = True
                stats = self.coordinates.eviction_stats
                stats['regenerated_protected'] += 1
                stats['rounded_regenerations'] += int(not exact)
        index = len(self._rows)
        self._rows.append(row)
        self._by_id[row.cut_id] = index
        self._buckets.setdefault(digest, []).append(index)
        if fixed_removed or tiny_removed:
            stats = self.coordinates.cleanup_stats
            stats['rows_cleaned'] += 1
            stats['fixed_terms_removed'] += fixed_removed
            stats['tiny_terms_removed'] += tiny_removed
            stats['max_weakening'] = max(stats['max_weakening'], weakening)
        return row.cut_id

    def record(self, cut_id):
        row = self._rows[self._by_id[cut_id]]
        return CutRecord(row.cut_id, self.scenario, row.candidate_id, row.constant,
            tuple(self.coordinates.variables[i] for i in row.indices), tuple(row.coefficients),
            tuple((self.coordinates.scenarios[i], float(c)) for i, c in
                  zip(row.eta_indices, row.eta_coefficients)),
            tuple(row.point) if row.point is not None else (), row.anchor_version)

    def numeric_row(self, cut_id):
        """Read a retained compact row; its numeric arrays are immutable."""
        return self._rows[self._by_id[cut_id]]

    def touch(self, cut_id):
        """Selection/retirement grants a fresh owner-pool inactivity window."""
        self.numeric_row(cut_id).last_selected = self.coordinates.iteration

    def evict(self, protected=()):
        """Forget old uninstalled optimality rows; retain compact fingerprints."""
        limit = self.coordinates.pool_age_limit
        if not limit:
            return set()
        protected = set(protected)
        removed, retained = set(), []
        stats = self.coordinates.eviction_stats
        for row in self._rows:
            if (row.candidate_id == 0 or not row.eta_indices.size or row.eviction_protected
                    or row.cut_id in protected or row._delivery != 'available'
                    or any(state != 'available' for state in row.deliveries.values())
                    or self.coordinates.iteration-row.last_selected < limit):
                retained.append(row)
                continue
            fingerprint = row.eviction_fingerprint
            if fingerprint is None:
                fingerprint = _rounded_fingerprint(row, self.coordinates.hash_digits)
            self._evicted_exact.add(row.signature)
            self._evicted_fingerprints.add(fingerprint)
            removed.add(row.cut_id)
            stats['evicted'] += 1
            stats['bytes_freed'] += sum(array.nbytes for array in (
                row.indices, row.coefficients, row.eta_indices, row.eta_coefficients, row.point)
                if array is not None)
        if removed:
            self._rows = retained
            self._by_id = {row.cut_id: i for i, row in enumerate(retained)}
            self._buckets = {}
            for i, row in enumerate(retained):
                self._buckets.setdefault(row.signature, []).append(i)
            self._anchor_values = {key: value for key, value in self._anchor_values.items() if key not in removed}
            self.evaluation_rows = {e: key for e, key in self.evaluation_rows.items() if key not in removed}
        return removed

    def select_bootstrap(self, cut_id):
        """Admit one required bootstrap row through its owner's selection rule.

        Wait-and-see coverage and xbar strengthening are separate rounds. Exact
        duplicates already pending/delivered need not be transmitted twice.
        """
        row = self._rows[self._by_id[cut_id]]
        return (self.record(cut_id),) if row.delivery == 'available' else ()

    def mark_pending(self, cut_ids):
        rows = [self._rows[self._by_id[key]] for key in cut_ids]
        if len({id(row) for row in rows}) != len(rows) or any(row.delivery != 'available' for row in rows):
            raise LShapedProtocolError('Cut is already pending or delivered')
        for row in rows:
            row.delivery = 'pending'
            self.touch(row.cut_id)

    def mark_delivered(self, cut_ids):
        for cut_id in cut_ids:
            row = self._rows[self._by_id[cut_id]]
            if row.delivery != 'pending':
                raise LShapedProtocolError('Delivered cut was not pending')
            row.delivery = 'delivered'


def make_cut_pools(context, scenario_names, options=None):
    coordinates = PoolCoordinates(context, options)
    return {name: ScenarioCutPool(name, coordinates) for name in scenario_names}
