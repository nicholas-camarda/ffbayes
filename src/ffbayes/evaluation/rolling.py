"""Temporal contracts for rolling or prospective evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping


class TemporalLeakageError(ValueError):
    """Raised when a feature or source was published after an evaluation cutoff."""


def _timestamp(value: Any, field: str) -> datetime:
    try:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str) and re.fullmatch(
            r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}'
            r'(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])',
            value,
        ):
            # Python 3.10 accepts only three or six fractional digits.
            text = re.sub(r'\.([0-9]+)', lambda m: '.' + m[1].ljust(6, '0'), value)
            parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
        else:
            raise ValueError
        if parsed.utcoffset() is None:
            raise ValueError
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise TemporalLeakageError(f'{field} requires a timezone-aware ISO timestamp') from exc


def _positive_integer(value: Any, field: str) -> None:
    if type(value) is not int or value < 1:
        raise TemporalLeakageError(f'{field} must be a positive integer')


def validate_cutoff_aliases(
    record: Mapping[str, Any], cutoff: str | datetime | None, *, top_level: bool = False
) -> None:
    # A feature or provider as_of is its own observation time.
    names = ('evaluation_cutoff', 'cutoff_at', 'as_of' if top_level else 'cutoff')
    for name in names:
        if name in record and _timestamp(record[name], name) != _timestamp(cutoff, 'cutoff'):
            raise TemporalLeakageError(f'conflicting evaluation cutoff in {name}')


def _validate_times(record: Mapping[str, Any], cutoff: datetime, names: Iterable[str], context: str) -> None:
    times = {}
    for name in names:
        instant = _timestamp(record[name], f'{context} {name}')
        if instant > cutoff:
            raise TemporalLeakageError(f'{context} {name} occurs after evaluation cutoff')
        times[name] = instant
    if 'published_at' in times and 'fetched_at' in times and times['fetched_at'] < times['published_at']:
        raise TemporalLeakageError(f'{context} fetched_at precedes published_at')


@dataclass(frozen=True)
class SnapshotManifest:
    """Versioned source snapshot metadata used in an evaluation manifest."""

    source: str
    season: int
    as_of: str
    published_at: str
    fetched_at: str
    sha256: str
    schema_version: str
    row_count: int

    def validate(self, cutoff: str | datetime) -> None:
        for name in ('source', 'schema_version'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TemporalLeakageError(f'{name} must be nonblank text')
        _positive_integer(self.season, 'season')
        _positive_integer(self.row_count, 'row_count')
        if not isinstance(self.sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', self.sha256):
            raise TemporalLeakageError(f'{self.source} invalid sha256 declaration')
        _validate_times(
            vars(self), _timestamp(cutoff, 'evaluation cutoff'),
            ('published_at', 'as_of', 'fetched_at'), self.source,
        )


_DECLARED_TIMES = (
    'as_of', 'published_at', 'available_at', 'projection_as_of',
    'adp_as_of', 'adp_updated_at', 'fetched_at',
)


def validate_as_of_inputs(
    records: Iterable[Mapping[str, Any]],
    cutoff: str | datetime,
    *,
    timestamp_fields: tuple[str, ...] = (),
) -> None:
    """Validate every declared feature time, including additional caller fields."""
    cutoff_value = _timestamp(cutoff, 'evaluation cutoff')
    names = tuple(dict.fromkeys(_DECLARED_TIMES + timestamp_fields))
    for index, record in enumerate(records):
        for required in ('projection_as_of', 'adp_as_of'):
            if required not in record:
                raise TemporalLeakageError(f'input row {index} requires {required}')
        validate_cutoff_aliases(record, cutoff_value)
        _validate_times(record, cutoff_value, (n for n in names if n in record), f'input row {index}')


def evaluation_digest(value: Any) -> str:
    canonical = json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False, default=str
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def evaluation_manifest(
    *,
    cutoff: str | None,
    season: int,
    source_manifests: Iterable[Mapping[str, Any]],
    rows: Iterable[Mapping[str, Any]],
    profile: Mapping[str, Any],
    seed: int,
    version: str,
) -> dict[str, Any]:
    """Create a stable manifest that binds data, rules, and random seed."""
    _positive_integer(season, 'evaluation season')
    source_values = []
    seen = set()
    required = {field.name for field in fields(SnapshotManifest)}
    for source in source_manifests:
        if not isinstance(source, Mapping):
            raise TemporalLeakageError('source manifest must be an object')
        missing = sorted(required.difference(source))
        if missing:
            raise TemporalLeakageError(f'source manifest is missing fields: {missing}')
        validate_cutoff_aliases(source, cutoff)
        declaration = SnapshotManifest(**{key: source[key] for key in required})
        if cutoff is None:
            raise TemporalLeakageError('source declarations require a cutoff')
        cutoff_value = _timestamp(cutoff, 'evaluation cutoff')
        declaration.validate(cutoff_value)
        # The full declaration is retained, including times outside the required schema.
        extra_times = (name for name in _DECLARED_TIMES if name in source and name not in required)
        _validate_times(source, cutoff_value, extra_times, declaration.source)
        identity = declaration.source.strip().casefold()
        if identity in seen:
            raise TemporalLeakageError('duplicate source declaration')
        seen.add(identity)
        if declaration.season != season:
            raise TemporalLeakageError(
                f'{declaration.source} season does not match evaluation season {season}'
            )
        source_values.append(dict(source))
    if cutoff is not None and not source_values:
        raise TemporalLeakageError('as-of evaluation requires at least one source manifest')
    row_values = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TemporalLeakageError('evaluation row must be an object')
        row_values.append(dict(row))
    if cutoff:
        validate_as_of_inputs(row_values, cutoff)
    return {
        'version': version,
        'season': season,
        'cutoff': cutoff,
        'temporal_status': 'declared_timestamps_validated'
        if cutoff
        else 'synthetic_unverified',
        'seed': int(seed),
        'input_sha256': evaluation_digest(
            {'profile': dict(profile), 'rows': row_values, 'sources': source_values}
        ),
        'source_manifests': source_values,
        # Keep the result reproducible.  Wall-clock generation time would make
        # equivalent input/output manifests differ without adding evidence.
        'generated_at': cutoff,
    }
