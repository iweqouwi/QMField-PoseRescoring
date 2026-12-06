"""Quantum descriptor derivation for one case-view (the 7 model columns).

This is the only piece of the retired ``aiqm_v3_learning`` module that the
delivered model still needs: it turns the ten published raw descriptors of each
pose into the seven feature columns the ranker consumes.

    published raw   E_ESP, X_A, X_W, X_R, V_X_A, V_X_W, V_X_R, Q_A, Q_W, Q_R
    model columns   E_ESP, V_X_A, V_X_W, V_X_R, Q_A, Q_W, Q_R

``Q_k`` is recomputed from ``X_k / V_X_k`` and must agree with the published
value to ``1e-12``; the interval-propagated uncertainty ``epsilon`` sets a
per-case attenuation so a case whose descriptors are numerically unstable
contributes a zeroed column instead of a confident wrong one.  Everything is
label-blind: any key that looks like a label, affinity, RMSD or outcome is
rejected at every nesting depth.

The transformation is frozen.  Changing any constant here changes every tensor
and every reported number, so the constants are named and commented.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

SCHEMA = 'pose_ranker_delta_linear_v1'

RAW_DESCRIPTOR_KEYS = (
    'E_ESP', 'X_A', 'X_W', 'X_R', 'V_X_A', 'V_X_W', 'V_X_R', 'Q_A', 'Q_W', 'Q_R',
)
FEATURE_COLUMNS = ('E_ESP', 'V_X_A', 'V_X_W', 'V_X_R', 'Q_A', 'Q_W', 'Q_R')

ROW_FIELDS = {
    'case_id', 'pose_id', 'view_id', 'vina_kcal_mol_unified', 'feature_status',
    'rawdescriptors', 'declared_tolerances', 'descriptor_identity', 'descriptor_sha256',
}
DECLARED_TOLERANCE_FIELDS = frozenset(
    ('E_ESP', 'X_A', 'X_W', 'X_R', 'V_X_A', 'V_X_W', 'V_X_R'))

Q_VERIFY_RTOL = 1.0e-12
Q_VERIFY_ATOL = 1.0e-12

_LABEL_MARKERS = (
    'label', 'affinity', 'rmsd', 'outcome', 'near_native', 'is_native', 'success',
    'positive', 'oracle', 'binding', 'pki', 'pkd', 'pka', 'hit', 'top1', 'top3',
)
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _normalized_key(value: Any) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(value).lower())


def _reject_label_fields(value: Any, path: str = '$') -> None:
    """Reject label/outcome key names at every nesting depth before parsing."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f'Input keys must be strings at {path}')
            normalized = _normalized_key(key)
            if any((_normalized_key(marker) == normalized if marker == 'hit'
                    else _normalized_key(marker) in normalized)
                   for marker in _LABEL_MARKERS):
                raise ValueError(
                    f'Label, affinity, RMSD, or outcome field is forbidden: {path}.{key}')
            _reject_label_fields(child, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_label_fields(child, f'{path}[{index}]')


def _number_or_none(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{field} must be a numeric scalar or null')
    return float(value)


def _expected_declared_tolerance(name: str) -> tuple[float, float]:
    if name == 'E_ESP':
        return 1.0e-12, 0.0
    if name.startswith('X_'):
        return 1.0e-7, 0.05
    if name.startswith('V_X_'):
        return 1.0e-3, 0.05
    raise ValueError(f'No fixed declared tolerance is defined for {name}')


def _canonical_descriptor_hash(rawdescriptors: Mapping[str, Any]) -> str:
    normalized: dict[str, float | None] = {}
    for name, value in rawdescriptors.items():
        numeric = _number_or_none(value, f'rawdescriptors.{name}')
        if numeric is not None and not math.isfinite(numeric):
            raise ValueError('descriptor_sha256 cannot verify non-finite descriptor values')
        normalized[name] = numeric
    payload = json.dumps(normalized, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _validate_declared_tolerances(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError('declared_tolerances must be an object')
    for name, declared in value.items():
        if name not in DECLARED_TOLERANCE_FIELDS:
            raise ValueError(f'Unrecognized declared tolerance field: {name}')
        if not isinstance(declared, Mapping) or set(declared) != {'atol', 'rtol'}:
            raise ValueError(f'declared_tolerances.{name} must contain exactly atol and rtol')
        atol = _number_or_none(declared['atol'], f'declared_tolerances.{name}.atol')
        rtol = _number_or_none(declared['rtol'], f'declared_tolerances.{name}.rtol')
        if (atol, rtol) != _expected_declared_tolerance(name):
            raise ValueError(f'Declared tolerance mismatch for {name}')


def adapt_no_label_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate strict backend rows and flatten the descriptor math inputs."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError('rows must be a sequence of row objects')
    flattened: list[dict[str, Any]] = []
    identities: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f'rows[{index}] must be an object')
        _reject_label_fields(row, f'rows[{index}]')
        unknown = set(row) - ROW_FIELDS
        if unknown:
            raise ValueError(f'Unknown row fields at rows[{index}]: {sorted(unknown)}')
        for name in ('case_id', 'pose_id', 'view_id'):
            value = row.get(name)
            if not isinstance(value, str) or not value:
                raise ValueError(f'rows[{index}].{name} must be a non-empty string')

        raw = row.get('rawdescriptors', {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f'rows[{index}].rawdescriptors must be an object')
        raw_unknown = set(raw) - set(RAW_DESCRIPTOR_KEYS)
        if raw_unknown:
            raise ValueError(
                f'Unknown raw descriptor fields at rows[{index}]: {sorted(raw_unknown)}')
        flat_raw = {name: _number_or_none(raw.get(name),
                                          f'rows[{index}].rawdescriptors.{name}')
                    for name in RAW_DESCRIPTOR_KEYS}

        if 'declared_tolerances' in row:
            _validate_declared_tolerances(row['declared_tolerances'])
        if 'descriptor_identity' in row:
            identity = row['descriptor_identity']
            if not isinstance(identity, str) or not identity.strip():
                raise ValueError(
                    f'rows[{index}].descriptor_identity must be a non-empty string')
            identities.append(identity)
        if 'descriptor_sha256' in row:
            declared_hash = row['descriptor_sha256']
            if not isinstance(declared_hash, str) or not _SHA256_RE.fullmatch(declared_hash):
                raise ValueError(
                    f'rows[{index}].descriptor_sha256 must be a lowercase SHA-256 hex string')
            if declared_hash != _canonical_descriptor_hash(raw):
                raise ValueError(f'Declared descriptor hash mismatch at rows[{index}]')

        status = row.get('feature_status')
        if status is not None and not isinstance(status, str):
            raise ValueError(f'rows[{index}].feature_status must be a string or null')
        vina = _number_or_none(row.get('vina_kcal_mol_unified'),
                               f'rows[{index}].vina_kcal_mol_unified')
        flat = {
            'case_id': row['case_id'], 'pose_id': row['pose_id'], 'view_id': row['view_id'],
            'vina_kcal_mol_unified': vina if vina is not None and math.isfinite(vina) else None,
            'feature_status': status,
        }
        flat.update(flat_raw)
        flattened.append(flat)

    if identities and (len(identities) != len(rows) or len(set(identities)) != 1):
        raise ValueError('descriptor_identity must be present and identical on every row '
                         'or omitted everywhere')
    return flattened


def _baseline_transform(vina_values: Sequence[float]):
    vina = np.asarray(vina_values, dtype=np.float64)
    if vina.ndim != 1 or not len(vina) or not np.isfinite(vina).all():
        return None
    scale = float(np.max(np.abs(vina)))
    if scale == 0.0:
        t = 1.0
        zvina = np.zeros(len(vina), dtype=np.float64)
    else:
        scaled = vina / scale
        scaled_mean = float(np.mean(scaled, dtype=np.float64))
        scaled_std = float(np.std(scaled, ddof=0, dtype=np.float64))
        spread = scale * scaled_std
        if not math.isfinite(spread):
            return None
        if spread > 0.0:
            t = spread
            zvina = (scaled - scaled_mean) / scaled_std
        else:
            t = 1.0
            zvina = np.zeros(len(vina), dtype=np.float64)
    if not math.isfinite(t) or t <= 0.0 or not np.isfinite(zvina).all():
        return None
    return vina, np.asarray(zvina, dtype=np.float64), t


def _q_from_xv(x: float, v: float) -> tuple[float | None, float | None, bool]:
    """Nominal ``Q = X/V``, its propagated epsilon, and the unresolved flag."""
    if x == 0.0 and v == 0.0:
        return 0.0, 0.0, False
    eps_x = max(1.0e-7, 0.05 * abs(x))
    eps_v = max(1.0e-3, 0.05 * abs(v))
    denominator_low = v - eps_v
    if denominator_low <= 0.0:
        return None, None, True
    nominal = x / v
    low = max(0.0, (x - eps_x) / (v + eps_v))
    high = (x + eps_x) / denominator_low
    epsilon = max(nominal - low, high - nominal)
    if not all(math.isfinite(item) for item in (nominal, low, high, epsilon)):
        return None, None, True
    return nominal, epsilon, False


def _prepare_core(flat_rows: list[dict[str, Any]]):
    failures: list[str] = []
    raw_values: dict[str, list[float]] = {name: [] for name in FEATURE_COLUMNS}
    raw_epsilons: dict[str, list[float]] = {name: [] for name in FEATURE_COLUMNS}
    for row in flat_rows:
        pose = row['pose_id']
        if row['feature_status'] not in ('OK', 'EMPTY_SUPPORT_VALID'):
            failures.append(f"{pose}:FEATURE_STATUS_{row['feature_status'] or 'MISSING'}")

        descriptors = {name: row.get(name) for name in RAW_DESCRIPTOR_KEYS}
        for name, value in descriptors.items():
            if value is None or not math.isfinite(value):
                failures.append(f'{pose}:{name}_MISSING_OR_NONFINITE')
        for name in ('X_A', 'X_W', 'X_R', 'V_X_A', 'V_X_W', 'V_X_R', 'Q_A', 'Q_W', 'Q_R'):
            value = descriptors[name]
            if value is not None and math.isfinite(value) and value < 0.0:
                failures.append(f'{pose}:{name}_NEGATIVE')

        for suffix in ('A', 'W', 'R'):
            x = descriptors[f'X_{suffix}']
            v = descriptors[f'V_X_{suffix}']
            supplied_q = descriptors[f'Q_{suffix}']
            if x is None or v is None or not math.isfinite(x) or not math.isfinite(v):
                continue
            q, eps_q, unresolved = _q_from_xv(x, v)
            if unresolved:
                failures.append(f'{pose}:Q_{suffix}_UNRESOLVED')
                continue
            if supplied_q is not None and math.isfinite(supplied_q) and not math.isclose(
                    supplied_q, float(q), rel_tol=Q_VERIFY_RTOL, abs_tol=Q_VERIFY_ATOL):
                raise ValueError(f'Declared Q_{suffix} does not match '
                                 f'X_{suffix}/V_X_{suffix} at pose {pose}')
            if supplied_q is None or not math.isfinite(supplied_q):
                continue
            raw_values[f'Q_{suffix}'].append(float(q))
            raw_epsilons[f'Q_{suffix}'].append(float(eps_q))

        e = descriptors['E_ESP']
        if e is not None and math.isfinite(e):
            raw_values['E_ESP'].append(float(e))
            raw_epsilons['E_ESP'].append(1.0e-12)
        for suffix in ('A', 'W', 'R'):
            v = descriptors[f'V_X_{suffix}']
            if v is not None and math.isfinite(v):
                raw_values[f'V_X_{suffix}'].append(float(v))
                raw_epsilons[f'V_X_{suffix}'].append(max(1.0e-3, 0.05 * abs(v)))

    # A missing or invalid value leaves a short array; the shared mask then
    # zeros every block, so one bad pose cannot silently shift the others.
    available = not failures and all(
        len(raw_values[name]) == len(flat_rows) for name in FEATURE_COLUMNS)
    values = {name: np.asarray(items, dtype=np.float64) for name, items in raw_values.items()}
    epsilons = {name: np.asarray(items, dtype=np.float64) for name, items in raw_epsilons.items()}
    return available, failures, values, epsilons


def _attenuated_column(values: np.ndarray, epsilon: np.ndarray):
    epsilon_max = float(np.max(epsilon)) if len(epsilon) else 0.0
    scale = float(np.max(np.abs(values))) if len(values) else 0.0
    if not math.isfinite(epsilon_max) or not math.isfinite(scale) or scale == 0.0:
        return np.zeros(len(values), dtype=np.float64), epsilon_max, True
    scaled = values / scale
    scaled_mean = float(np.mean(scaled, dtype=np.float64))
    scaled_std = float(np.std(scaled, ddof=0, dtype=np.float64))
    if not math.isfinite(scaled_std) or scaled_std <= epsilon_max / scale:
        return np.zeros(len(values), dtype=np.float64), epsilon_max, True
    attenuation = 1.0 / math.hypot(1.0, (epsilon_max / scale) / scaled_std)
    transformed = ((scaled - scaled_mean) / scaled_std) * attenuation
    if not np.isfinite(transformed).all():
        return np.zeros(len(values), dtype=np.float64), epsilon_max, True
    return transformed.astype(np.float64, copy=False), epsilon_max, False


def prepare_case(rows: Sequence[Mapping[str, Any]], *, case_id: str | None = None,
                 view_id: str | None = None) -> dict[str, Any]:
    """Prepare one case-view; preserve all members/order and apply shared masking."""
    if (case_id is None) != (view_id is None):
        raise ValueError('case_id and view_id context must be supplied together')
    flat_rows = adapt_no_label_rows(rows)
    if not flat_rows:
        if case_id is not None and (not isinstance(case_id, str) or not case_id):
            raise ValueError('case_id must be a non-empty string')
        if view_id is not None and (not isinstance(view_id, str) or not view_id):
            raise ValueError('view_id must be a non-empty string')
        return {
            'schema': SCHEMA, 'case_id': case_id, 'view_id': view_id, 'pose_ids': [],
            'rows': [], 'vina_values': [], 'baseline_available': False,
            'vina_scale': None, 'zvina': None, 'status': 'EMPTY_SOURCE_POOL',
            'joint_feature_available': False,
            'feature_failure_reasons': ['EMPTY_SOURCE_POOL'],
            'features': {name: [] for name in FEATURE_COLUMNS},
            'feature_epsilon_max': {}, 'zero_columns': {},
        }

    case_ids = {row['case_id'] for row in flat_rows}
    view_ids = {row['view_id'] for row in flat_rows}
    if len(case_ids) != 1:
        raise ValueError('prepare_case accepts exactly one case_id')
    if len(view_ids) != 1:
        raise ValueError('prepare_case accepts exactly one view_id')
    if case_id is not None and case_id != next(iter(case_ids)):
        raise ValueError('case_id context does not match row IDs')
    if view_id is not None and view_id != next(iter(view_ids)):
        raise ValueError('view_id context does not match row IDs')
    pose_ids = [row['pose_id'] for row in flat_rows]
    if len(set(pose_ids)) != len(pose_ids):
        raise ValueError('Duplicate case_id/pose_id in one case-view')

    vina_values = [row['vina_kcal_mol_unified'] for row in flat_rows]
    baseline = (_baseline_transform(vina_values)
                if all(value is not None for value in vina_values) else None)
    baseline_available = baseline is not None
    if baseline_available:
        vina, zvina, vina_scale = baseline
        vina_list: list[float | None] = [float(value) for value in vina]
        zvina_list: list[float] | None = [float(value) for value in zvina]
    else:
        vina_list = vina_values
        zvina_list = None
        vina_scale = None

    feature_available, feature_failures, raw, epsilons = _prepare_core(flat_rows)
    features: dict[str, list[float]] = {}
    epsilon_maxima: dict[str, float] = {}
    zero_columns: dict[str, bool] = {}
    if feature_available and baseline_available:
        for name in FEATURE_COLUMNS:
            transformed, epsilon_max, is_zero = _attenuated_column(raw[name], epsilons[name])
            features[name] = transformed.tolist()
            epsilon_maxima[name] = epsilon_max
            zero_columns[name] = is_zero
    else:
        features = {name: [0.0] * len(flat_rows) for name in FEATURE_COLUMNS}
        epsilon_maxima = {name: float(np.max(epsilons[name])) if len(epsilons[name]) else 0.0
                          for name in FEATURE_COLUMNS}
        zero_columns = {name: True for name in FEATURE_COLUMNS}

    if not baseline_available:
        status = 'VINA_BASELINE_FAIL'
    elif not feature_available:
        status = 'SHARED_FEATURE_UNAVAILABLE'
    else:
        status = 'OK'
    return {
        'schema': SCHEMA, 'case_id': next(iter(case_ids)), 'view_id': next(iter(view_ids)),
        'pose_ids': pose_ids, 'rows': flat_rows, 'vina_values': vina_list,
        'baseline_available': baseline_available, 'vina_scale': vina_scale,
        'zvina': zvina_list, 'status': status,
        'joint_feature_available': feature_available,
        'feature_failure_reasons': feature_failures, 'features': features,
        'feature_epsilon_max': epsilon_maxima, 'zero_columns': zero_columns,
    }
