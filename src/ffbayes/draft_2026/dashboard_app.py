"""One-command, loopback-only draft dashboard service."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import tempfile
import threading
import webbrowser
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

import pandas as pd
import requests

from ffbayes.draft_2026.decision.lineup import optimize_lineup
from ffbayes.draft_2026.draft_state import DraftAction, DraftState
from ffbayes.draft_2026.engine import build_draft_board
from ffbayes.draft_2026.league import LeagueProfile, LeagueProfileError
from ffbayes.draft_2026.pipeline import (
    PROJECT_ROOT,
    SUPPORTED_SEASONS,
    FreshInputs,
    OutputProvenanceError,
    _git_revision,
    _input_evidence,
    _sha256_json,
    build_dashboard_payload,
    default_profile_paths,
    load_fresh_inputs,
    load_input_snapshot,
    player_input_digest,
    project_directory,
    save_input_snapshot,
)
from ffbayes.draft_2026.sources import SemanticInputError
from ffbayes.storage import check_directory, private_directory, publish


class DashboardRequestError(ValueError):
    """Raised when a dashboard request is malformed or unsafe."""


class DashboardBlockedError(RuntimeError):
    """Raised when required source or profile validation has failed."""


class DashboardPersistenceError(DashboardRequestError):
    """Raised when a draft checkpoint cannot be safely saved or restored."""


class DashboardConflictError(DashboardPersistenceError):
    """The displayed draft no longer matches its saved revision."""


CHECKPOINT_SCHEMA_VERSION = 'draft_2026_checkpoint_v2'


def _checkpoint_filename(profile: LeagueProfile) -> str:
    identity = _sha256_json(profile.profile_id)
    return f'draft-{profile.season}-{identity}.json'


def _resolve_checkpoint_path(root: Path, profile: LeagueProfile) -> Path:
    check_directory(root)
    canonical = root / _checkpoint_filename(profile)
    legacy_name = f'{profile.season}-{_safe_filename(profile.profile_id)}.json'
    try:
        names = {canonical.name.casefold(), legacy_name.casefold()}
        matches = [path for path in root.iterdir() if path.name.casefold() in names]
    except FileNotFoundError:
        return canonical
    if len(matches) > 1:
        raise DashboardPersistenceError(
            f'Multiple checkpoints match league {profile.profile_id}. Close the dashboard, '
            'back up the files and move all but the verified save out of the draft directory.'
        )
    path = matches[0] if matches else canonical
    if path.is_symlink():
        raise DashboardPersistenceError(
            f'Checkpoint {path.name} is a symbolic link. Back up its target and restore '
            'a verified regular file before restarting.'
        )
    if matches and not path.is_file():
        raise DashboardPersistenceError(f'Expected a regular checkpoint file at {path}')
    return path


def _open_lock(path: Path):
    return os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'r+')


def _recommendation_digest(
    payload: Mapping[str, Any], recording_id: str | None = None, snapshot_sha256: str | None = None,
) -> str:
    provenance = payload['provenance']
    evidence = {
        'board': provenance['board_sha256'],
        'inputs': provenance['inputs_sha256'],
        'profile': provenance['profile_sha256'],
        'state': provenance['state_sha256'],
        'code_revision': provenance['code_revision'],
        'recommendation': payload['analytics']['recommendation'],
        'next_pick': payload['next_pick'],
        'timing_status': payload['timing_status'],
    }
    if recording_id is not None:
        # Explicit legacy checkpoints predate automatic recording and its byte binding.
        evidence.update(recording_id=recording_id, snapshot_sha256=snapshot_sha256)
    return _sha256_json(evidence)


def _integer_list(value: object, field: str) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise DashboardRequestError(f'{field} must be a JSON list of integers')
    result: list[int] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise DashboardRequestError(f'{field} must contain only integer IDs')
        result.append(raw)
    if len(result) != len(set(result)):
        raise DashboardRequestError(f'{field} contains duplicate IDs')
    return result


def _checkpoint_integer_ids(value: object, field: str) -> list[int]:
    """Parse checkpoint ID lists without accepting booleans or duplicates."""
    if not isinstance(value, list):
        raise DashboardPersistenceError(f'Checkpoint {field} must be a list of integers')
    result: list[int] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw == 0:
            raise DashboardPersistenceError(f'Checkpoint {field} contains an invalid player ID')
        result.append(raw)
    if len(result) != len(set(result)):
        raise DashboardPersistenceError(f'Checkpoint {field} contains duplicate player IDs')
    return result


def _safe_filename(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '-', value).strip('-') or 'snapshot'


def _open_starters(board: pd.DataFrame, profile: LeagueProfile) -> dict[str, int]:
    """Display the optimal starters in dedicated slots before using flexible spots."""
    roster = board.loc[board['roster_status'].eq('mine')]
    lineup = optimize_lineup(roster, profile)
    open_slots = Counter(lineup.unfilled_slots)
    positions = dict(zip(roster['espn_id'], roster['position']))
    # A tied lineup may have put a starter in FLEX while their fixed slot is open.
    # Relabel that assignment only. Never change who starts or any utility.
    for slot, player_id in lineup.assignments:
        if len(profile.eligible_positions(slot)) <= 1:
            continue
        for fixed, _, eligible in profile.slot_groups():
            if open_slots[fixed] and eligible == (positions[player_id],):
                open_slots[fixed] -= 1
                open_slots[slot] += 1
                break
    return {slot: open_slots[slot] for slot in profile.roster_slots if open_slots[slot]}


class DashboardService:
    """Own one validated source snapshot and all independent league state."""

    def __init__(
        self,
        fresh_inputs: FreshInputs | None,
        profiles: Sequence[LeagueProfile],
        *,
        project_root: Path,
        run_root: Path,
        code_revision: str,
        season: int | None = None,
        snapshot_path: Path | None = None,
        recording_id: str | None = None,
        offline: bool = False,
        demo: bool = False,
        can_save_draft: bool = True,
        checkpoint_root: Path | None = None,
        blocked_error: str | None = None,
        blocked_details: Mapping[str, Any] | None = None,
    ) -> None:
        self.season = season if season is not None else (profiles[0].season if profiles else 2026)
        self.snapshot_path = snapshot_path
        self.fresh_inputs = fresh_inputs
        players_sha256 = (
            player_input_digest(fresh_inputs.players) if fresh_inputs is not None else ''
        )
        self._inputs_sha256 = (
            _input_evidence(
                [fresh_inputs.source_manifest, fresh_inputs.roster_manifest],
                fresh_inputs.coverage,
                players_sha256,
            )
            if fresh_inputs is not None else ''
        )
        profile_ids = [profile.profile_id for profile in profiles]
        duplicates = sorted(
            {profile_id for profile_id in profile_ids if profile_ids.count(profile_id) > 1}
        )
        if duplicates:
            raise LeagueProfileError(
                f'duplicate profile_id values are not allowed: {duplicates}'
            )
        self.profiles = {profile.profile_id: profile for profile in profiles}
        self._recordings: dict[str, str | None] = {key: recording_id for key in profile_ids}
        self.project_root = project_root
        self.run_root = run_root
        self.code_revision = code_revision
        self.offline = offline
        self.demo = demo
        self.can_save_draft = can_save_draft
        self.blocked_error = blocked_error
        self.blocked_details = dict(blocked_details or {})
        self._state_lock = threading.RLock()
        self._session_nonce = uuid4().hex
        self.checkpoint_root = checkpoint_root or (
            self.project_root / 'runtime' / 'draft_state'
        )
        self._checkpoint_errors: dict[str, str] = {}
        self._checkpoint_paths: dict[str, Path] = {}
        self._checkpoint_baselines: dict[str, str | None] = {}
        self._persistence_status: dict[str, dict[str, Any]] = {}
        self._state: dict[str, DraftState] = {
            profile.profile_id: DraftState(draft_slot=profile.draft_slot)
            for profile in profiles
        }
        if not self.blocked_error and self.fresh_inputs is not None:
            for profile in profiles:
                try:
                    restored = self._load_checkpoint(profile)
                except DashboardPersistenceError as exc:
                    self._checkpoint_errors[profile.profile_id] = str(exc)
                    self._persistence_status[profile.profile_id] = {
                        'status': 'blocked',
                        'message': str(exc),
                        'can_reset': profile.profile_id in self._checkpoint_baselines,
                    }
                else:
                    if restored is None:
                        self._persistence_status[profile.profile_id] = {
                            'status': 'new',
                            'message': 'No saved draft state',
                        }
                    else:
                        self._state[profile.profile_id] = restored
                        self._persistence_status[profile.profile_id] = {
                            'status': 'recovered',
                            'message': 'Recovered saved draft state',
                        }

    def _checkpoint_path(self, profile: LeagueProfile) -> Path:
        return self._checkpoint_paths.get(
            profile.profile_id, self.checkpoint_root / _checkpoint_filename(profile)
        )

    def _checkpoint_lock_path(self, profile: LeagueProfile) -> Path:
        return self._checkpoint_path(profile).with_suffix('.lock')

    @staticmethod
    def _state_from_runtime(
        profile: LeagueProfile,
        runtime_state: Mapping[str, Any],
        known_ids: set[int],
    ) -> DraftState:
        """Validate checkpoint state before it can affect a live board."""
        if not isinstance(runtime_state, Mapping):
            raise DashboardPersistenceError('Checkpoint runtime_state is missing')
        raw_slot = runtime_state.get('draft_slot')
        if raw_slot is not None:
            if isinstance(raw_slot, bool) or not isinstance(raw_slot, int):
                raise DashboardPersistenceError('Checkpoint draft_slot is invalid')
            try:
                profile.validate_runtime_slot(raw_slot)
            except LeagueProfileError as exc:
                raise DashboardPersistenceError(
                    f'Checkpoint draft_slot is invalid: {exc}'
                ) from exc
        raw_pick = runtime_state.get('current_pick')
        if (
            isinstance(raw_pick, bool)
            or not isinstance(raw_pick, int)
            or not 1 <= raw_pick <= profile.total_draft_picks() + 1
        ):
            raise DashboardPersistenceError('Checkpoint current_pick is outside the configured draft')
        raw_actions = runtime_state.get('actions')
        if not isinstance(raw_actions, list):
            raise DashboardPersistenceError('Checkpoint actions must be a list')
        actions: list[DraftAction] = []
        for raw_action in raw_actions:
            if not isinstance(raw_action, Mapping):
                raise DashboardPersistenceError('Checkpoint action is not an object')
            pick = raw_action.get('pick')
            player_id = raw_action.get('player_id')
            disposition = raw_action.get('disposition')
            if (
                isinstance(pick, bool)
                or not isinstance(pick, int)
                or not 1 <= pick <= profile.total_draft_picks()
                or isinstance(player_id, bool)
                or not isinstance(player_id, int)
                or player_id not in known_ids
                or disposition not in ('taken', 'mine')
            ):
                raise DashboardPersistenceError(
                    'Checkpoint contains an invalid or unresolved selection'
                )
            actions.append(DraftAction(pick, player_id, disposition))
        raw_queue = runtime_state.get('queue_ids', [])
        queue_ids = _checkpoint_integer_ids(raw_queue, 'queue_ids')
        if any(player_id not in known_ids for player_id in queue_ids):
            raise DashboardPersistenceError(
                'Checkpoint contains an invalid or unresolved queued player'
            )
        try:
            state = DraftState(
                draft_slot=raw_slot,
                current_pick=raw_pick,
                actions=tuple(actions),
                queue_ids=tuple(queue_ids),
            )
        except ValueError as exc:
            raise DashboardPersistenceError(f'Invalid checkpoint history. {exc}') from exc
        expected_taken = [action.player_id for action in actions if action.disposition == 'taken']
        expected_your = [action.player_id for action in actions if action.disposition == 'mine']
        for field, expected in (('taken_ids', expected_taken), ('your_ids', expected_your)):
            actual = _checkpoint_integer_ids(runtime_state.get(field, []), field)
            if set(actual) != set(expected):
                raise DashboardPersistenceError(
                    f'Checkpoint {field} disagrees with ordered actions'
                )
        return state

    def _load_checkpoint(self, profile: LeagueProfile, *, reopen: bool = False) -> DraftState | None:
        try:
            path = _resolve_checkpoint_path(self.checkpoint_root, profile)
            if not reopen:
                self._checkpoint_paths[profile.profile_id] = path
        except OSError as exc:
            raise DashboardPersistenceError('Could not locate saved draft files') from exc
        legacy = path.name.casefold() != _checkpoint_filename(profile)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            if reopen or legacy or path.is_symlink():
                raise DashboardPersistenceError('Checkpoint disappeared. Restore the file and restart.')
            self._checkpoint_baselines[profile.profile_id] = None
            return None
        except OSError as exc:
            raise DashboardPersistenceError(f'Could not read checkpoint {path.name}. {exc}') from exc
        digest = hashlib.sha256(raw).hexdigest()
        try:
            value = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if not legacy and not reopen:
                self._checkpoint_baselines[profile.profile_id] = digest
            raise DashboardPersistenceError(
                f'Checkpoint {path.name} is unreadable. Move it aside after backing it up, then restart. {exc}'
            ) from exc
        if not isinstance(value, Mapping) or (
            value.get('season') != profile.season or value.get('profile_id') != profile.profile_id
        ):
            raise DashboardPersistenceError(
                f'Checkpoint {path.name} does not match league {profile.profile_id}. '
                'Back up the file and verify its season and profile ID before reopening.'
            )
        if 'profile_sha256' in value and value['profile_sha256'] != _sha256_json(profile.to_dict()):
            raise DashboardPersistenceError(
                f'Checkpoint {path.name} was created with different league settings. '
                'Back up the file and reopen it with its original profile.'
            )
        # Reset can archive corrupt content after its location or recorded identity
        # establishes ownership. The baseline also detects a later repair.
        if not reopen:
            self._checkpoint_baselines[profile.profile_id] = digest
        if value.get('schema_version') != CHECKPOINT_SCHEMA_VERSION:
            raise DashboardPersistenceError(
                f'Checkpoint {path.name} has unsupported schema version for source-bound replay'
            )
        if 'profile_sha256' not in value:
            raise DashboardPersistenceError(f'Checkpoint {path.name} is missing its profile digest')
        runtime_state = value.get('runtime_state')
        if not isinstance(runtime_state, Mapping):
            raise DashboardPersistenceError(
                f'Checkpoint {path.name} runtime_state is missing or invalid'
            )
        if value.get('inputs_sha256') != self._inputs_sha256:
            raise DashboardPersistenceError(
                'Checkpoint requires its original source snapshot. '
                'Restart with that file using --input-snapshot.'
            )
        recording_id = value.get('recording_id')
        if recording_id is not None and not isinstance(recording_id, str):
            raise DashboardPersistenceError(f'Invalid recording identity at {path}')
        expected = self._recordings[profile.profile_id]
        if expected is not None and recording_id != expected:
            raise DashboardPersistenceError(f'Checkpoint {path} requires the original recording and profile set')
        snapshot_digest = self.fresh_inputs.snapshot_sha256 if self.fresh_inputs else None
        if recording_id is not None or 'snapshot_sha256' in value:
            if not snapshot_digest or value.get('snapshot_sha256') != snapshot_digest:
                raise DashboardPersistenceError(f'Checkpoint {path} requires the exact original source snapshot file')
        if value.get('code_revision') != self.code_revision:
            raise DashboardPersistenceError('Checkpoint requires its original code revision')
        state = self._state_from_runtime(profile, runtime_state, self._known_ids())
        if value.get('state_sha256') != _sha256_json(runtime_state):
            raise DashboardPersistenceError('Checkpoint history digest is inconsistent')
        try:
            payload = self._render(replace(profile, draft_slot=state.draft_slot), state)
        except (OutputProvenanceError, SemanticInputError) as exc:
            raise DashboardPersistenceError(f'Checkpoint replay failed: {exc}') from exc
        if value.get('recommendation_sha256') != _recommendation_digest(payload, recording_id, snapshot_digest):
            raise DashboardPersistenceError('Checkpoint replay disagrees with the saved recommendation')
        # Preserve an automatic binding when its original file was opened explicitly.
        self._recordings[profile.profile_id] = recording_id
        if reopen:
            # Never adopt a missing, foreign or partially written save on retry.
            self._checkpoint_paths[profile.profile_id] = path
            self._checkpoint_baselines[profile.profile_id] = digest
        return state

    def _check_saved_revision(self, profile: LeagueProfile) -> None:
        if self.snapshot_path and self.fresh_inputs:
            try:
                if (self.snapshot_path.is_symlink() or not self.snapshot_path.is_file()
                        or hashlib.sha256(self.snapshot_path.read_bytes()).hexdigest()
                        != self.fresh_inputs.snapshot_sha256):
                    raise DashboardConflictError(f'Restore the original input snapshot at {self.snapshot_path}')
            except OSError as exc:
                raise DashboardConflictError(f'Could not verify {self.snapshot_path}: {exc}') from exc
        path = self._checkpoint_path(profile)
        try:
            if _resolve_checkpoint_path(self.checkpoint_root, profile) != path:
                raise DashboardPersistenceError(
                    'The checkpoint location changed. Restart the dashboard before continuing.'
                )
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            actual = None
        except DashboardPersistenceError as exc:
            raise DashboardConflictError(str(exc)) from exc
        except OSError as exc:
            raise DashboardConflictError(f'Could not verify checkpoint {path.name}. {exc}') from exc
        if profile.profile_id not in self._checkpoint_baselines or (
            actual != self._checkpoint_baselines[profile.profile_id]
        ):
            raise DashboardConflictError(
                f'Checkpoint for {profile.league_name} changed in another dashboard session. '
                'Reload the saved draft. If missing, restore the verified file first.'
            )

    def _persistence_payload(self, profile_id: str) -> dict[str, Any]:
        status = dict(self._persistence_status.get(profile_id) or {'status': 'new'})
        status['revision'] = _sha256_json({
            'session': self._session_nonce,
            'profile': self.profiles[profile_id].to_dict(),
            'checkpoint': self._checkpoint_baselines.get(profile_id),
        })
        return status

    def _require_draft_writes(self) -> None:
        if not self.can_save_draft:
            raise DashboardPersistenceError(
                'Read-only preview. Restart with --record, --save-input-snapshot or --input-snapshot to save.'
            )

    def _write_checkpoint(
        self, profile: LeagueProfile, state: DraftState, payload: Mapping[str, Any], *,
        reset: bool = False,
    ) -> None:
        """Commit exactly one revision, keeping the original readable until replacement."""
        path = self._checkpoint_path(profile)
        lock_path = self._checkpoint_lock_path(profile)
        try:
            private_directory(self.checkpoint_root, allow_legacy=True)
            with _open_lock(lock_path) as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                self._check_saved_revision(profile)
                now = datetime.now(timezone.utc)
                runtime_state = self._runtime_state(state)
                recording_id = self._recordings[profile.profile_id]
                snapshot_digest = self.fresh_inputs.snapshot_sha256 if self.fresh_inputs else None
                checkpoint = {
                    'schema_version': CHECKPOINT_SCHEMA_VERSION,
                    'season': profile.season,
                    'profile_id': profile.profile_id,
                    'profile_sha256': _sha256_json(self.profiles[profile.profile_id].to_dict()),
                    'code_revision': self.code_revision,
                    'inputs_sha256': self._inputs_sha256,
                    'state_sha256': _sha256_json(runtime_state),
                    'recommendation_sha256': _recommendation_digest(payload, recording_id, snapshot_digest),
                    'saved_at': now.isoformat(),
                    'runtime_state': runtime_state,
                }
                if recording_id is not None:
                    checkpoint['recording_id'] = recording_id
                if snapshot_digest:
                    checkpoint['snapshot_sha256'] = snapshot_digest
                raw = (json.dumps(checkpoint, indent=2, sort_keys=True) + '\n').encode('utf-8')
                fd, temporary_name = tempfile.mkstemp(
                    dir=self.checkpoint_root, prefix=f'.{path.name}.', suffix='.tmp'
                )
                try:
                    with os.fdopen(fd, 'wb') as handle:
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                    archived = reset and path.exists()
                    if archived:
                        archive = self.checkpoint_root / 'archive'
                        private_directory(archive)
                        stamp = now.strftime('%Y%m%dT%H%M%S%fZ')
                        # Keep both names until the fully written new file replaces the live one.
                        os.link(path, archive / f'{stamp}-{path.name}')
                    if self._checkpoint_baselines[profile.profile_id] is None:
                        os.link(temporary_name, path)
                    else:
                        os.replace(temporary_name, path)
                finally:
                    if os.path.exists(temporary_name):
                        os.unlink(temporary_name)
        except DashboardConflictError:
            raise
        except (OSError, ValueError) as exc:
            raise DashboardPersistenceError(
                f'Could not save draft state for {profile.league_name}: {exc}'
            ) from exc
        message = 'Draft state saved'
        if reset:
            self._checkpoint_errors.pop(profile.profile_id, None)
            message = 'New draft started; prior state archived' if archived else 'New draft started'
        self._persistence_status[profile.profile_id] = {
            'status': 'saved', 'message': message, 'saved_at': checkpoint['saved_at'],
        }
        self._checkpoint_baselines[profile.profile_id] = hashlib.sha256(raw).hexdigest()

    def status_payload(self) -> dict[str, Any]:
        if self.blocked_error:
            payload = {
                'status': 'blocked',
                'season': self.season,
                'error': self.blocked_error,
                'dependent_features': [
                    'current-player universe',
                    'projections',
                    'ADP',
                    'replacement levels',
                    'draft recommendations',
                ],
                'fallback': False,
            }
            payload.update(self.blocked_details)
            return payload
        if self.fresh_inputs is None:
            return {'status': 'blocked', 'season': self.season, 'error': 'Inputs are unavailable'}
        return {
            'status': 'ready',
            'season': self.season,
            'can_save_draft': self.can_save_draft,
            'coverage': self.fresh_inputs.coverage,
            'source_manifests': [
                self.fresh_inputs.source_manifest,
                self.fresh_inputs.roster_manifest,
            ],
            'persistence': {
                profile_id: self._persistence_payload(profile_id)
                for profile_id in self.profiles
            },
            'fallback': False,
        }

    def leagues_payload(self) -> dict[str, Any]:
        return {
            'leagues': [
                {
                    'profile_id': profile.profile_id,
                    'league_name': profile.league_name,
                    'season': profile.season,
                    'team_count': profile.team_count,
                    'draft_format': profile.draft_format,
                    'scoring_label': profile.scoring_label,
                    'roster_slots': profile.roster_slots,
                    'bench_slots': profile.bench_slots,
                    'ir_slots': profile.ir_slots,
                    'flex_eligible': profile.flex_eligible,
                    'waiver_type': profile.waiver_type,
                    'persistence': self._persistence_payload(profile.profile_id),
                }
                for profile in self.profiles.values()
            ]
        }

    def _known_ids(self) -> set[int]:
        if self.fresh_inputs is None or 'espn_id' not in self.fresh_inputs.players:
            return set()
        values = pd.to_numeric(self.fresh_inputs.players['espn_id'], errors='coerce').dropna()
        return {int(value) for value in values}

    def _request_profile(
        self, request: Mapping[str, Any], *, allow_checkpoint_error: bool = False
    ) -> tuple[LeagueProfile, DraftState]:
        if self.blocked_error or self.fresh_inputs is None:
            raise DashboardBlockedError(self.blocked_error or 'Fresh inputs are unavailable')
        profile_id = request.get('profile_id')
        if not isinstance(profile_id, str) or profile_id not in self.profiles:
            raise DashboardRequestError('Unknown profile_id')
        if any(key in request for key in ('taken_ids', 'your_ids', 'queue_ids', 'actions')):
            raise DashboardRequestError(
                'Client-owned draft arrays are not accepted; use /api/action'
            )
        if 'revision' in request and request['revision'] != self._persistence_payload(profile_id)['revision']:
            raise DashboardConflictError('The draft changed in another tab. Reload before retrying.')
        if profile_id in self._checkpoint_errors and (
            not allow_checkpoint_error or profile_id not in self._checkpoint_baselines
        ):
            raise DashboardBlockedError(self._checkpoint_errors[profile_id])
        if request.get('reopen') is not True:
            self._check_saved_revision(self.profiles[profile_id])
        state = self._state[profile_id]
        if 'draft_slot' in request:
            raw_slot = request.get('draft_slot')
            if raw_slot is not None and (
                isinstance(raw_slot, bool) or not isinstance(raw_slot, int)
            ):
                raise DashboardRequestError('draft_slot must be an integer or null')
            if raw_slot is not None:
                try:
                    self.profiles[profile_id].validate_runtime_slot(raw_slot)
                except LeagueProfileError as exc:
                    raise DashboardRequestError(str(exc)) from exc
            state = replace(state, draft_slot=raw_slot)
        return replace(self.profiles[profile_id], draft_slot=state.draft_slot), state

    def _validate_pick(self, profile: LeagueProfile, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DashboardRequestError('current_pick must be an integer')
        if not 1 <= value <= profile.total_draft_picks() + 1:
            raise DashboardRequestError('current_pick is outside the configured draft')
        return value

    def _sync_clock(self, profile: LeagueProfile, state: DraftState, pick: object) -> DraftState:
        try:
            return state.sync_clock(self._validate_pick(profile, pick))
        except ValueError as exc:
            raise DashboardRequestError(str(exc)) from exc

    def _validate_player_id(self, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value == 0:
            raise DashboardRequestError('player_id must be a nonzero integer')
        if value not in self._known_ids():
            raise DashboardRequestError(f'unknown player espn_id value: {value}')
        return value

    @staticmethod
    def _runtime_state(state: DraftState) -> dict[str, Any]:
        return {
            'draft_slot': state.draft_slot,
            'current_pick': state.current_pick,
            'taken_ids': list(state.taken_ids),
            'your_ids': list(state.your_ids),
            'queue_ids': list(state.queue_ids),
            'actions': [
                {
                    'pick': action.pick,
                    'player_id': action.player_id,
                    'disposition': action.disposition,
                }
                for action in state.actions
            ],
        }

    def _render(self, profile: LeagueProfile, state: DraftState) -> dict[str, Any]:
        fresh_inputs = self.fresh_inputs
        if fresh_inputs is None:
            raise DashboardBlockedError('Fresh inputs are unavailable')
        players_sha256 = player_input_digest(fresh_inputs.players)
        if _input_evidence(
            [fresh_inputs.source_manifest, fresh_inputs.roster_manifest],
            fresh_inputs.coverage,
            players_sha256,
        ) != self._inputs_sha256:
            raise DashboardBlockedError('Loaded source snapshot changed. Restart the dashboard.')
        board = build_draft_board(
            fresh_inputs.players,
            profile,
            current_pick=state.current_pick,
            taken_ids=state.taken_ids,
            your_ids=state.your_ids,
        )
        board.attrs['runtime_state'] = self._runtime_state(state)
        payload = build_dashboard_payload(
            board,
            profile,
            source_manifest=fresh_inputs.source_manifest,
            roster_manifest=fresh_inputs.roster_manifest,
            coverage_report=fresh_inputs.coverage,
            players_sha256=players_sha256,
            code_revision=self.code_revision,
            demo=self.demo,
        )
        payload['open_starters'] = _open_starters(board, profile)
        payload['input_mode'] = 'demo' if self.demo else 'offline' if self.offline else 'fresh'
        payload['persistence'] = self._persistence_payload(profile.profile_id)
        return payload

    def handle_board(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            writes = 'draft_slot' in request or 'current_pick' in request
            if writes:
                self._require_draft_writes()
            reopening = request.get('reopen') is True
            profile, state = self._request_profile(request, allow_checkpoint_error=reopening)
            if 'reopen' in request:
                if not reopening or writes:
                    raise DashboardRequestError('Reopen requires a read-only board request')
                key = profile.profile_id
                restored = self._load_checkpoint(self.profiles[key], reopen=True)
                assert restored is not None
                self._checkpoint_errors.pop(key, None)
                state = restored
                self._state[key] = state
                profile = replace(profile, draft_slot=state.draft_slot)
                self._persistence_status[key] = {
                    'status': 'recovered', 'message': 'Recovered saved draft state',
                }
            if 'current_pick' in request:
                state = self._sync_clock(profile, state, request['current_pick'])
            payload = self._render(profile, state)
            if writes:
                self._write_checkpoint(profile, state, payload)
                payload['persistence'] = self._persistence_payload(profile.profile_id)
                self._state[profile.profile_id] = state
            else:
                self._check_saved_revision(profile)
            return payload

    def handle_action(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            self._require_draft_writes()
            if 'reopen' in request:
                raise DashboardRequestError('Reopen requires a read-only board request')
            action = request.get('action')
            reset_requested = (
                isinstance(action, Mapping)
                and action.get('type') == 'reset'
                and action.get('confirm') is True
            )
            profile, state = self._request_profile(
                request, allow_checkpoint_error=reset_requested
            )
            if not isinstance(action, Mapping):
                raise DashboardRequestError('action must be an object')
            action_type = action.get('type')
            if action_type == 'reset':
                if action.get('confirm') is not True:
                    raise DashboardRequestError(
                        'Starting a new draft requires confirm=true'
                    )
                candidate = DraftState(draft_slot=profile.draft_slot)
                payload = self._render(profile, candidate)
                self._write_checkpoint(profile, candidate, payload, reset=True)
                self._state[profile.profile_id] = candidate
                payload['persistence'] = self._persistence_payload(profile.profile_id)
                return payload
            if action_type == 'record':
                player_id = self._validate_player_id(action.get('player_id'))
                disposition = action.get('disposition')
                if disposition not in ('taken', 'mine'):
                    raise DashboardRequestError("disposition must be 'taken' or 'mine'")
                if state.current_pick > profile.total_draft_picks() and not any(
                    pick.player_id == player_id for pick in state.actions
                ):
                    raise DashboardRequestError('Draft complete. Use Undo last pick to change the final selection.')
                state = state.record(player_id, disposition)
            elif action_type == 'queue':
                state = state.toggle_queue(self._validate_player_id(action.get('player_id')))
            elif action_type == 'undo':
                state = state.undo()
            elif action_type == 'sync':
                state = self._sync_clock(profile, state, action.get('current_pick'))
            else:
                raise DashboardRequestError('Unsupported action type')
            payload = self._render(profile, state)
            self._write_checkpoint(profile, state, payload)
            payload['persistence'] = self._persistence_payload(profile.profile_id)
            self._state[profile.profile_id] = state
            return payload

    def write_snapshot(self, request: Mapping[str, Any]) -> Path:
        with self._state_lock:
            self._require_draft_writes()
            if 'reopen' in request:
                raise DashboardRequestError('Reopen requires a read-only board request')
            payload = self.handle_board(request)
            revision = payload.pop('persistence')['revision']
        snapshot_dir = self.run_root / 'snapshots'
        private_directory(snapshot_dir)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        profile_id = _sha256_json(payload['league_profile']['profile_id'])[:16]
        state_sha = _safe_filename(str(payload['provenance']['state_sha256']))
        destination = snapshot_dir / f'{stamp}-{profile_id}-{state_sha}.json'
        fd, temporary_name = tempfile.mkstemp(
            dir=snapshot_dir, prefix=f'.{destination.name}.', suffix='.tmp'
        )
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            # Keep competing saves out between the final check and publication.
            with self._state_lock:
                key = payload['league_profile']['profile_id']
                private_directory(self.checkpoint_root, allow_legacy=True)
                lock_path = self._checkpoint_lock_path(self.profiles[key])
                with _open_lock(lock_path) as lock_handle:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_SH)
                    self._request_profile({'profile_id': key, 'revision': revision})
                    # Publish the board last. Only a complete export has this JSON file.
                    supporting = destination.with_suffix('')
                    supporting.mkdir(mode=0o700)
                    _export_evidence(
                        supporting, payload, self._recordings[key],
                        self.fresh_inputs.snapshot_sha256 if self.fresh_inputs else None,
                    )
                    os.link(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return destination


def _export_evidence(
    directory: Path, payload: Mapping[str, Any], recording_id: str | None, snapshot_digest: str | None,
) -> None:
    state = payload['runtime_state']
    players = {row['espn_id']: row for row in payload['decision_table']}
    clock = 'Draft complete' if payload['timing_status'] == 'draft_complete' else f"Current pick {payload['current_pick']}"
    lines = [
        f"{payload['league_profile']['league_name']} — {payload['season']} draft",
        f"Generated {payload['generated_at']} ({payload['input_mode']})",
        f"{clock} | Slot {state['draft_slot'] or 'unset'}",
        f"My roster ({len(state['your_ids'])})",
    ]
    for player_id in state['your_ids']:
        row = players[player_id]
        lines.append(f"  {row['position']}  {row['name']}  (ID {player_id})")
    lines.append(f"Recorded picks ({len(state['actions'])})")
    for action in state['actions']:
        player = players[action['player_id']]
        lines.append(f"  {action['pick']}. {player['name']} ({action['player_id']}) — {action['disposition']}")
    publish(directory / 'summary.txt', '\n'.join(lines) + '\n')
    for name, data in (
        ('diagnostics', payload['coverage_report']),
        ('manifest', payload['provenance']),
        ('replay', {'state': state, 'inputs_sha256': payload['provenance']['inputs_sha256'],
                    'recording_id': recording_id, 'snapshot_sha256': snapshot_digest,
                    'recommendation_sha256': _recommendation_digest(payload, recording_id, snapshot_digest)}),
    ):
        publish(directory / f'{name}.json', json.dumps(data, indent=2, sort_keys=True) + '\n')


def _dashboard_html(season: int = 2026, *, demo: bool = False) -> str:
    return r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FFBayes __SEASON__ Draft War Room</title>
<style>
:root{color-scheme:dark;font-family:'Avenir Next','DM Sans',Inter,system-ui,-apple-system,sans-serif;--bg:#07111f;--panel:#0d192b;--panel-strong:#111f34;--line:#263b56;--muted:#8fa3ba;--text:#edf5ff;--accent:#55d6be;--accent-2:#65a7ff;--danger:#ff9b9b}*{box-sizing:border-box}body{margin:0;min-width:320px;background:radial-gradient(circle at 80% -10%,#183657 0,#0b1a2c 36%,var(--bg) 72%);color:var(--text)}main{max-width:1540px;margin:auto;padding:30px 34px 56px}h1,h2,h3{font-family:'Avenir Next','DM Sans',Inter,system-ui,sans-serif;margin:0 0 8px;letter-spacing:-.02em}h1{font-size:clamp(1.9rem,3vw,2.7rem)}h2{font-size:1.1rem}.muted{color:var(--muted)}.eyebrow{font-size:.7rem;letter-spacing:.13em;text-transform:uppercase;color:var(--accent);font-weight:700;margin:0 0 7px}.blocked{background:#451a1a;border:1px solid #ef4444;padding:16px;border-radius:12px}.app-header{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;margin-bottom:24px}.app-header>div:first-child{max-width:780px}.app-header p.muted{margin:7px 0 0;font-size:.94rem}.clock-hero{min-width:210px;padding:15px 18px;border:1px solid #2b5770;border-radius:14px;background:linear-gradient(135deg,#0d2635,#10243d);box-shadow:0 12px 30px #02081266}.clock-hero strong{display:block;font-family:'Avenir Next','DM Sans',Inter,system-ui,sans-serif;font-size:1.9rem;line-height:1.1}.clock-hero span:last-child{display:block;margin-top:5px;font-size:.82rem}.panel{background:linear-gradient(160deg,#102039e8,#0b1729f2);border:1px solid var(--line);border-radius:14px;padding:18px;margin:0;box-shadow:0 10px 26px #0208122b}.control-panel{margin-bottom:18px}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end}.control{display:flex;flex-direction:column;gap:6px;font-size:.78rem;color:#b9c9db;font-weight:600}.control select,.control input{margin-top:0}.control:first-child{min-width:220px}.control:nth-child(2),.control:nth-child(3){min-width:145px}input,select,button{font:inherit;background:#0a1526;color:var(--text);border:1px solid #3a5270;border-radius:8px;padding:9px 11px;min-height:40px}input:focus,select:focus,button:focus{outline:2px solid #55d6be66;outline-offset:1px}button{cursor:pointer;font-weight:600;transition:border-color .15s,background .15s,transform .15s}button:hover{border-color:var(--accent-2);background:#142b45;transform:translateY(-1px)}#sync-clock,#recalculate{background:#165d61;border-color:#2cbba8}#sync-clock:hover,#recalculate:hover{background:#1c7b7b}#undo,#snapshot{background:#101c30}.toolbar-note{margin:12px 0 0}.status-line{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;margin:12px 0 0}.status-line #status{margin:0;font-size:.9rem}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:16px}.primary-grid{grid-template-columns:minmax(0,1.45fr) minmax(220px,.8fr) minmax(220px,.8fr)}.wide{grid-column:span 2}.feature{border-color:#2c6975;background:linear-gradient(145deg,#102d3a,#102039)}.metric{font-family:'Avenir Next','DM Sans',Inter,system-ui,sans-serif;font-size:clamp(1.45rem,2.5vw,2.05rem);font-weight:700;line-height:1.15;color:#fff}.recommendation-copy{max-width:650px;color:#c0d1e3;margin:9px 0 16px}.recommendation-label{font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;color:var(--accent);font-weight:700}.panel-heading{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}.health-badge{display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border:1px solid #2c876e;background:#123d3b;color:#91f0d0;border-radius:999px;font-size:.75rem;font-weight:700;white-space:nowrap}.health-badge::before{content:'';width:7px;height:7px;border-radius:50%;background:currentColor}.health-badge.warn{border-color:#8f4c4c;background:#3b1e27;color:var(--danger)}.health-summary{margin:5px 0 0}.health-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:16px 0}.health-metric{padding:10px 11px;border:1px solid #29415d;border-radius:9px;background:#0b1729}.health-metric strong{display:block;color:#f5fbff;font-size:1.05rem}.health-metric span{display:block;color:var(--muted);font-size:.72rem;margin-top:3px}.source-list{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}.source-chip{border:1px solid #35506f;border-radius:999px;padding:5px 9px;color:#c3d4e6;font-size:.72rem;background:#0a1728}.provenance-details{margin-top:14px;border-top:1px solid #243a55;padding-top:11px}.provenance-details summary{cursor:pointer;color:#99b6d3;font-size:.8rem}.provenance-details[open] summary{color:var(--accent)}pre{white-space:pre-wrap;overflow:auto;max-height:360px;margin:11px 0 0}.notice{color:#fbbf24}.good{color:#86efac}.warn{color:var(--danger)}.table-panel{margin-top:0}.table-heading{display:flex;align-items:baseline;justify-content:space-between;gap:16px}.table-wrap{overflow:auto;max-height:560px;margin-top:12px;border:1px solid #243a55;border-radius:10px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px 10px;border-bottom:1px solid #20344d;text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#0d1d31;color:#a9c1d9;font-size:.72rem;letter-spacing:.05em;text-transform:uppercase;z-index:1}tbody tr:nth-child(even){background:#0b192b99}tbody tr:hover{background:#17324a}.status-taken{color:var(--danger)}.status-mine{color:#9cc4ff}.bar{height:7px;background:#1e3047;border-radius:6px;overflow:hidden;min-width:90px}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--accent-2),var(--accent))}.pill{display:inline-block;border:1px solid #475569;border-radius:999px;padding:3px 8px;margin:2px;font-size:12px}.hidden{display:none}.list{display:grid;gap:8px}.list-item{padding:9px 10px;border:1px solid #29415d;border-radius:9px;background:#0b1729}.small{font-size:12px}.cliff{display:flex;align-items:center;gap:8px;margin:9px 0}.cliff strong{width:40px}.frontier{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}.frontier .list-item{background:#0d2035}#freshness-panel{align-self:start}@media(max-width:980px){main{padding:22px 18px 40px}.app-header{align-items:flex-start;flex-direction:column}.clock-hero{width:100%;min-width:0}.grid,.primary-grid{grid-template-columns:1fr}.wide{grid-column:auto}.health-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:520px){.health-grid{grid-template-columns:1fr}.controls>*{width:100%}.control:first-child,.control:nth-child(2),.control:nth-child(3){min-width:0}.controls button{width:100%}}</style></head>
<style>.full-panel{margin-bottom:16px}.analysis-heading{display:flex;align-items:flex-start;justify-content:space-between;gap:20px}.analysis-heading .eyebrow{margin-bottom:6px}.legend{display:flex;flex-wrap:wrap;gap:10px 16px;color:#a9bfd5;font-size:.75rem;white-space:nowrap}.legend span{display:inline-flex;align-items:center;gap:6px}.legend-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--accent-2)}.legend-dot.vor,.rank-marker.model{background:var(--accent-2)}.legend-dot.survival,.rank-marker.market{background:var(--accent)}.legend-dot.regret{background:#f3a35c}.frontier-chart{margin-top:18px}.frontier-header,.frontier-row{display:grid;grid-template-columns:minmax(230px,1.3fr) repeat(3,minmax(180px,1fr));gap:16px;align-items:center}.frontier-header{padding:0 10px 8px;color:#8fa8c2;font-size:.68rem;letter-spacing:.09em;text-transform:uppercase}.frontier-row{padding:11px 10px;border-top:1px solid #203850}.frontier-row:hover{background:#112a3e}.frontier-player{min-width:0}.frontier-name{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:700;color:#f5fbff}.frontier-subline{display:flex;align-items:center;gap:7px;margin-top:4px;color:var(--muted);font-size:.72rem}.metric-cell{min-width:0}.metric-caption{display:none}.metric-line{display:flex;align-items:center;gap:9px}.metric-track{height:9px;flex:1;min-width:60px;border-radius:99px;background:#1b3047;overflow:hidden}.metric-track i{display:block;height:100%;border-radius:inherit;background:linear-gradient(90deg,#4d8dff,#65a7ff)}.metric-track.survival i{background:linear-gradient(90deg,#36b79f,#65e0be)}.metric-track.regret i{background:linear-gradient(90deg,#c87745,#f3a35c)}.metric-track.unavailable{border:1px dashed #46627b;background:transparent}.metric-value{min-width:43px;text-align:right;color:#dce9f7;font-size:.78rem;font-variant-numeric:tabular-nums}.lane-badge{display:inline-flex;padding:3px 7px;border-radius:999px;border:1px solid #35516d;font-size:.67rem;color:#b9cee1}.lane-badge.pick-now{border-color:#3d7895;color:#a8d7ff;background:#123149}.lane-badge.wait{border-color:#397b70;color:#a4edda;background:#123633}.lane-badge.unavailable{border-color:#6c5360;color:#e6b5bd;background:#30212b}.cliff-chart{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:10px;margin-top:16px}.cliff-card{padding:12px;border:1px solid #29445e;border-radius:10px;background:#0b192b}.cliff-card header{display:flex;justify-content:space-between;align-items:baseline;gap:8px}.cliff-card strong{font-size:1rem}.cliff-card header span{color:#91a9c0;font-size:.7rem}.cliff-bar{height:9px;margin:16px 0 10px;border-radius:99px;background:#1b3047;overflow:hidden}.cliff-bar i{display:block;height:100%;border-radius:inherit;background:linear-gradient(90deg,#4d8dff,#55d6be)}.cliff-card footer{color:#a9bfd5;font-size:.72rem}.comparative-summary{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 3px}.summary-chip{padding:6px 10px;border:1px solid #29445e;border-radius:999px;background:#0b192b;color:#b9cee1;font-size:.74rem}.summary-chip strong{color:#f5fbff}.summary-chip.model{border-color:#38678c}.summary-chip.market{border-color:#397b70}.rank-axis{display:flex;justify-content:space-between;margin:17px 12px 5px 285px;color:#7f99b2;font-size:.67rem;text-transform:uppercase;letter-spacing:.06em}.comparative-chart{display:grid}.comparative-row{display:grid;grid-template-columns:minmax(230px,265px) minmax(0,1fr);gap:20px;align-items:center;padding:12px 10px;border-top:1px solid #203850}.comparative-row:hover{background:#112a3e}.comparative-player strong{display:block;color:#f5fbff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.comparative-player span{display:block;margin-top:5px;color:#a9bfd5;font-size:.73rem}.gap-badge{display:inline-block!important;width:max-content;margin-top:5px;padding:2px 6px;border-radius:999px;border:1px solid #3a607a;color:#abd7ff!important;font-size:.65rem!important}.gap-badge.market-early{border-color:#397b70;color:#a4edda!important}.rank-track{position:relative;height:24px;border-radius:8px;background:repeating-linear-gradient(90deg,#193048 0,#193048 1px,transparent 1px,transparent 10%);border-bottom:1px solid #36516b}.rank-marker{position:absolute;top:50%;width:12px;height:12px;border:2px solid #07111f;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 2px #ffffff18}.rank-marker::after{content:attr(aria-label);position:absolute;top:16px;left:50%;transform:translateX(-50%);font-size:.63rem;color:#c1d4e6;white-space:nowrap}.rank-values{display:flex;gap:18px;margin-top:14px;color:#91a9c0;font-size:.72rem}.rank-values b{font-weight:700;color:#b9cee1}.rank-values .model-value b{color:#83b8ff}.rank-values .market-value b{color:#7de2c2}@media(max-width:980px){.frontier-header{display:none}.frontier-row{grid-template-columns:1fr;gap:8px}.metric-caption{display:block;margin-bottom:4px;color:#8fa8c2;font-size:.68rem;text-transform:uppercase;letter-spacing:.07em}.cliff-chart{grid-template-columns:repeat(3,minmax(130px,1fr))}.rank-axis{margin-left:220px}.comparative-row{grid-template-columns:minmax(180px,220px) minmax(0,1fr)}}@media(max-width:620px){.analysis-heading{display:block}.legend{margin-top:12px}.cliff-chart{grid-template-columns:repeat(2,minmax(130px,1fr))}.rank-axis{margin-left:0}.comparative-row{grid-template-columns:1fr;gap:8px}.rank-values{margin-top:12px}}</style>
<style>.market-guide{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:17px 0 18px}.guide-card{padding:11px 13px;border:1px solid #29445e;border-radius:10px;background:#0b192b}.guide-card strong{display:block;color:#f5fbff;font-size:.84rem}.guide-card p{margin:5px 0 0;color:#a9bfd5;font-size:.75rem;line-height:1.4}.guide-card.model{border-color:#38678c}.guide-card.market{border-color:#397b70}.guide-card.action{border-color:#82633c}.guide-kicker{display:block;margin-bottom:4px;color:#83b8ff;font-size:.66rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase}.guide-card.market .guide-kicker{color:#7de2c2}.guide-card.action .guide-kicker{color:#f3bf78}.explain-callout{display:flex;align-items:flex-start;gap:10px;padding:11px 13px;border:1px solid #31506b;border-radius:10px;background:#10253a;color:#c4d7e9;font-size:.8rem;line-height:1.45}.explain-callout strong{color:#fff;white-space:nowrap}@media(max-width:760px){.market-guide{grid-template-columns:1fr}.explain-callout{display:block}.explain-callout strong{display:block;margin-bottom:4px}}</style>
<style>
/* The selection and clock stay close together. Full analysis follows the board. */
[hidden],#ready[data-loaded="false"]>:not(.control-panel){display:none!important}
:root{--mint:#6ee7ce;--sub:#b6c5d9;--edge:#283c54;--dark:#0a1525}
body{background:#081321;font-variant-numeric:tabular-nums}
main{width:min(1240px,100%);margin:auto;padding:0 24px 32px}
#ready{min-width:0}
button,input,select,summary{font:inherit}
button,select,input{min-height:40px;border:1px solid #3a506a;border-radius:8px;font-weight:600;color:#f2f6fc;background:#101f33;padding:8px 13px}
button:hover,select:hover{background:#203853}
button:disabled{opacity:.52;cursor:default}
:focus-visible{outline:3px solid #ffcf76;outline-offset:3px}
summary{cursor:pointer;font-weight:600;color:var(--sub);font-size:13px}
summary:hover{color:#fff}
.app-header,.wordmark,.draft-strip,.clock-hero,.board-search,.board-caption,.lists{display:flex;align-items:center}
.app-header{gap:12px;padding:17px 0;margin:0;border:0}
.wordmark{gap:10px;margin-right:auto}
.wordmark h1{font-size:26px;letter-spacing:-1.2px;line-height:1.15;margin:0}
.wordmark h1 span{color:var(--mint)}
.year{color:var(--sub);font-size:13px;letter-spacing:1px}
#league{max-width:35%;width:auto;min-width:120px;text-overflow:ellipsis}
#settings-toggle,#undo,#league{font-size:14px}
#settings-panel{padding:14px 0;border-top:1px solid var(--edge)}
#settings-panel .controls{display:flex;align-items:end;gap:10px;flex-wrap:wrap}
.controls label{font-size:13px;color:var(--sub);display:grid;gap:4px;max-width:150px}
#league-settings{margin:12px 0 0}
#new-draft{color:#ffbba8}
#sync-clock,#set-slot{background:var(--mint);color:#052f31;border-color:transparent}
.draft-strip{gap:18px;padding:13px 0;border-top:1px solid var(--edge)}
.clock-hero{gap:18px;min-width:0;width:auto;background:none;padding:0;border:0;box-shadow:none;text-align:left}
.clock-hero strong{display:inline;font-size:26px;letter-spacing:-.7px;line-height:1.1;margin:0}
#next-pick-hero{color:var(--mint);font-size:16px;font-weight:600}
#set-slot{min-height:34px;font-size:13px}
#last-action{font-size:14px;margin-left:auto;color:var(--sub);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#undo{margin-left:0;white-space:nowrap}
#status{margin:0 0 10px;font-size:13px;color:var(--sub);overflow-wrap:anywhere}
#status.notice{color:#ffce7f;padding:10px 0;font-size:15px}
#status.quiet{position:absolute;width:1px;height:1px;margin:0;overflow:hidden;clip-path:inset(50%)}
.decision-strip{display:grid;grid-template-columns:1.26fr 1fr;gap:14px;margin-bottom:14px}
#recommendation-panel,#roster-panel{min-width:0;border:1px solid var(--edge);background:#101f33;padding:18px 20px;border-radius:12px}
#recommendation-panel{display:grid;grid-template-columns:1.35fr 1fr;column-gap:16px;background:linear-gradient(115deg,#0c3238,#102638);border-color:#25545c}
.eyebrow,.recommendation-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1.3px;line-height:1.3;margin:0;color:var(--sub)}
.recommendation-label{color:var(--mint)}
#fit-name,#wait-value{display:block;font-size:23px;color:#f8fbff;letter-spacing:-.5px;line-height:1.15;font-weight:700;margin:6px 0 4px;overflow-wrap:anywhere}
#wait-panel{border-left:1px solid #34525e;padding-left:22px}
#fit-value,#wait-label{color:#c2d7e4;font-size:14px;margin:0;line-height:1.35}
#alternatives{grid-column:1/-1;margin-top:12px}
#alternatives[open]{padding-top:8px;border-top:1px solid #335061}
#recommendation{margin-top:10px;font-size:14px}
#recommendation .list-item{margin-top:5px}
#open-starters{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
#open-starters span{padding:4px 8px;color:#f2f7ff;font-size:13px;font-weight:600;border:1px solid #334961;border-radius:5px}
.lists{align-items:start;gap:16px;flex-wrap:wrap}
.lists details[open]{width:100%}
.lists .list{max-height:245px;overflow:auto;margin-top:8px}
.table-panel{background:#0d1b2e;box-shadow:none;border:1px solid var(--edge);border-radius:12px;padding:14px;margin:0 0 12px}
.board-search{gap:10px}
.search-box{position:relative;flex:1;min-width:0}
#player-search{font-size:16px;width:100%;height:46px;font-weight:500;background:#081523;padding:10px 60px 10px 15px}
#player-search::placeholder{color:#a4b9ce}
#player-search::-webkit-search-cancel-button{display:none}
#clear-search{position:absolute;right:5px;top:4px;min-height:38px;border:0;font-size:13px;color:var(--mint);padding:5px;background:none}
#player-filter{height:46px;min-width:138px;font-size:14px}
.board-caption{justify-content:space-between;padding:9px 2px;font-size:12px;color:var(--sub);gap:10px}
#match-count{font-weight:600;white-space:nowrap}
.skip-results{color:var(--mint);font-size:14px}
.skip-results:not(:focus){position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.table-wrap{max-height:clamp(390px,61vh,800px);border-radius:7px;border-color:#2a3d53;margin:0;overscroll-behavior:contain;scroll-padding:46px 0 8px}
#board-panel table{min-width:0}
#board-panel td,#board-panel th{font-size:14px;padding:9px 10px}
#board-panel th{font-size:11px;letter-spacing:.65px;background:#172941;line-height:1.3}
#board-panel td{vertical-align:middle}
#board .player{min-width:140px;max-width:285px;white-space:normal;overflow-wrap:anywhere;font-size:15px;font-weight:650}
#board .player small{display:block;color:var(--sub);font-size:12px;margin-top:2px}
#board .state{font-size:13px;white-space:normal;color:var(--sub);overflow-wrap:anywhere;max-width:160px}
#board .actions{width:1%;text-align:right;white-space:nowrap}
#board .actions button{font-size:13px;min-height:38px;min-width:57px;padding:6px 10px;margin:0 0 0 5px}
#board button[data-action=taken]{background:#213651;border-color:#425b7c;color:#fff}
#board button[data-action=mine]{background:#1a4a4b;border-color:#327974;color:#9af6df}
#board button[data-action=queue]{background:transparent;color:#c5d5e7;border-color:transparent}
#board button[aria-pressed=true]{border-color:var(--mint);color:var(--mint)}
#board .actions button:hover{filter:brightness(1.32)}
#board tr[data-owned=mine] .state{color:var(--mint)}
#board tr[data-owned=taken]{color:#a6bad0}
#no-matches{margin:0;padding:30px;text-align:center}
#analysis>summary{padding:16px;background:#101e31;font-size:15px;border:1px solid var(--edge);border-radius:10px}
#analysis[open]>summary{margin-bottom:12px}
@media(max-width:1030px){
  main{padding:0 14px 24px}
  #board-panel th,#board-panel td{padding:8px 6px}
  #board .state{max-width:90px}
  #board .actions button{min-width:50px;margin-left:3px;padding:6px}
  #board .player{min-width:105px}
  #recommendation-panel,#roster-panel{padding:14px}
  #fit-name,#wait-value{font-size:20px}
  #wait-panel{padding-left:12px}
}
@media(max-width:820px){
  main{padding:0 12px 24px}
  .app-header{display:flex;flex-direction:row;flex-wrap:nowrap;gap:8px;padding:11px 0}
  .wordmark h1{font-size:21px}.year{display:none}
  #league{max-width:38%;min-width:0;flex:1}
  #settings-toggle,#league,#undo,#set-slot{font-size:13px;padding:7px 9px;width:auto;min-height:40px}
  #settings-panel .controls{display:grid;grid-template-columns:1fr 1fr;align-items:end}
  #settings-panel .controls>*{max-width:none;min-width:0;width:100%;font-size:13px}
  #settings-panel input{min-width:0;width:100%;font-size:16px}
  .draft-strip{padding:10px 0;gap:6px;flex-wrap:wrap}
  .clock-hero{flex:1;gap:11px}
  .clock-hero strong{font-size:21px;white-space:nowrap}
  #next-pick-hero{font-size:13px}
  #last-action{order:3;flex-basis:100%;margin:0;font-size:12px}
  #last-action:empty{display:none}
  .decision-strip{grid-template-columns:1fr;gap:8px;margin-bottom:9px}
  #recommendation-panel,#roster-panel{padding:12px 14px;border-radius:10px}
  #fit-name,#wait-value{font-size:19px;line-height:1.15}
  #fit-value,#wait-label{font-size:13px}
  #alternatives{margin-top:8px}
  .lists{gap:12px}
  #open-starters{gap:5px;margin:7px 0}
  #open-starters span{font-size:12px;padding:2px 6px}
  #board-panel{padding:9px;border-radius:10px}
  .board-search{gap:7px}
  #player-search{padding-left:9px}
  #player-search:placeholder-shown{padding-right:4px}
  #player-search::placeholder{font-size:14px}
  #player-filter{min-width:0;width:106px;padding:7px 6px;font-size:13px}
  #search-help{display:none}
  .table-wrap{max-height:min(66vh,610px);scroll-padding-top:5px;overscroll-behavior:auto}
  #board-panel table,#board{display:block;width:100%}
  #board-panel thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
  #board tr{display:grid;grid-template-columns:1fr auto;gap:7px 8px;padding:12px 9px 9px;border-bottom:1px solid var(--edge);align-items:center}
  #board-panel #board td{display:block;white-space:normal;min-width:0;max-width:none;border:none;padding:0}
  #board-panel #board .rank{grid-column:1;grid-row:1;color:var(--sub);font-size:12px;align-self:start}
  #board-panel #board .player{grid-column:1;grid-row:1;padding-left:29px;line-height:1.26;font-size:15px}
  #board-panel #board .actions{width:auto;grid-row:1;grid-column:2;display:flex;gap:5px;flex-wrap:nowrap;align-self:start}
  #board-panel #board .actions button{min-width:0;min-height:42px;margin:0;padding:6px 8px}
  #board-panel #board .actions [data-action=queue]{position:absolute;right:9px;bottom:4px;min-height:33px;padding:3px 6px;border-color:#3a506a}
  #board tr{position:relative}
  #board-panel #board .state{grid-column:1/-1;padding-right:78px;font-size:12px;overflow-wrap:anywhere}
  #board-panel #board .figure{display:none}
  #board .mobile-metrics{display:block;margin-top:3px;color:var(--sub);font-size:12px;line-height:1.4}
  #analysis>summary{font-size:14px}
}
@media(min-width:821px){.mobile-metrics{display:none}}
@media(max-width:370px){
  main{padding-inline:8px}
  #board-panel #board .actions button{padding-inline:6px;font-size:12px}
  #settings-toggle,#league,#undo,#set-slot{font-size:12px;padding-inline:6px}
  .clock-hero{gap:7px}.clock-hero strong{font-size:18px}
  #next-pick-hero{font-size:12px}
  #player-filter{width:93px}
  #player-search::placeholder{font-size:12px}
}
</style>
<body><main>
<section id="blocked" class="blocked hidden" role="alert"></section>
<section id="ready" class="hidden">
<div class="control-panel">
  <header class="app-header">
    <div class="wordmark"><h1>FF<span>Bayes</span></h1><span class="year">__SEASON__</span></div>
    <select id="league" aria-label="League"></select>
    <button id="settings-toggle" aria-controls="settings-panel" aria-expanded="false">League &amp; clock</button>
  </header>
  __DEMO_NOTICE__
  <p id="preview-note" class="notice" hidden>Read-only preview. Restart with <code>--record</code>, <code>--save-input-snapshot</code> to record a draft.</p>
  <div id="settings-panel" hidden>
    <div class="controls">
      <label>Draft slot<input id="draft-slot" type="number" inputmode="numeric" min="1"></label>
      <label>Current overall pick<input id="current-pick" type="number" inputmode="numeric" min="1"></label>
      <button id="sync-clock">Sync clock</button>
      <button id="recalculate">Recalculate board</button>
      <button id="snapshot">Save private snapshot</button>
      <button id="new-draft">Start new draft</button>
    </div>
    <p id="league-settings" class="muted small"></p>
  </div>
  <div class="draft-strip">
    <div class="clock-hero" hidden>
      <strong id="current-pick-hero">Pick 1</strong>
      <span id="next-pick-hero"></span>
      <button id="set-slot" hidden>Set my slot</button>
    </div>
    <div id="last-action"></div>
    <button id="undo">Undo last pick</button>
  </div>
  <p id="status" role="status" class="toolbar-note"></p>
  <button id="reopen" aria-describedby="status" hidden>Reload saved draft</button>
</div>

<div class="decision-strip">
  <section id="recommendation-panel">
    <div class="fit">
      <div class="recommendation-label">Best fit</div>
      <h2 id="fit-name">Recommendation</h2>
      <p id="fit-value"></p>
    </div>
    <div id="wait-panel">
      <p class="eyebrow">If you wait</p>
      <strong id="wait-value"></strong>
      <span id="wait-label"></span>
    </div>
    <details id="alternatives"><summary>Why this pick &amp; alternatives</summary><div id="recommendation"></div></details>
  </section>
  <section id="roster-panel">
    <div class="eyebrow">Open starter slots</div>
    <div id="open-starters"></div>
    <div class="lists">
      <details id="roster-drawer"><summary id="roster-label">My roster</summary>
        <p id="roster-counts" class="muted small"></p><div id="roster" class="list"></div>
      </details>
      <details id="queue-panel"><summary id="queue-label">Queue</summary><div id="queue" class="list"></div></details>
    </div>
  </section>
</div>
<section class="panel table-panel" id="board-panel" aria-label="Draft board">
  <div class="board-search">
    <div class="search-box">
      <input type="search" id="player-search" autocomplete="off" autocapitalize="none" spellcheck="false"
        placeholder="Player, team or position" aria-label="Find a player, team or position" aria-controls="board" aria-describedby="search-help">
      <button id="clear-search" hidden>Clear</button>
    </div>
    <select id="player-filter" aria-label="Player list">
      <option value="all">All players</option><option value="available">Available</option>
      <option value="mine">Mine</option><option value="taken">Taken</option><option value="queued">Queue</option>
    </select>
  </div>
  <div class="board-caption">
    <span id="match-count" role="status"></span>
    <span id="search-help">Press / to search. For one match, Enter marks Taken and Shift + Enter marks Mine.</span>
  </div>
  <a class="skip-results" href="#analysis-summary">Skip player rows to analysis</a>
  <div class="table-wrap" tabindex="0" role="region" aria-label="Player results">
    <table aria-label="Player ranking and pick actions">
      <thead><tr><th>#</th><th>Player</th><th>Proj</th><th>VOR</th><th>ADP</th>
        <th>At next pick</th><th>State</th><th>Mark pick</th></tr></thead>
      <tbody id="board"></tbody>
    </table>
    <p id="no-matches" hidden>No players match. Try a shorter name or clear the filter.</p>
  </div>
</section>
<details id="analysis"><summary id="analysis-summary">Timing, position depth, market comparison &amp; data health</summary>
<section class="panel full-panel" id="timing-frontier"><div class="analysis-heading"><div><p class="eyebrow">Decision timing</p><h2>Timing frontier</h2><p class="muted small">Compare value, next-pick availability and projection gaps.</p></div><div class="legend"><span><i class="legend-dot vor"></i>VOR</span><span><i class="legend-dot survival"></i>Survival</span><span><i class="legend-dot regret"></i>Regret</span></div></div><div class="frontier-chart"><div class="frontier-header"><span>Player</span><span>Pick-now value</span><span>Next-pick survival</span><span>Projection gap</span></div><div id="frontier"></div></div></section>
<section class="panel full-panel" id="positional-cliffs"><div class="analysis-heading"><div><p class="eyebrow">Roster construction</p><h2>Positional cliffs</h2><p class="muted small">Where the next player at a position costs the most value.</p></div></div><div id="cliffs" class="cliff-chart"></div></section>
<section class="panel full-panel" id="comparative-explainer"><div class="analysis-heading"><div><p class="eyebrow">Market signal</p><h2>Market vs model</h2><p class="muted small">This is a confidence check, not a second recommendation.</p></div><div class="legend"><span><i class="legend-dot model"></i>Our model</span><span><i class="legend-dot market"></i>Draft market</span></div></div><div class="explain-callout"><strong>What is the gap?</strong><span>Blue is what this league’s scoring, roster rules, projections, and scarcity suggest. Green is where the public market is drafting the player. Close markers mean agreement; a wide gap means “investigate,” not “automatically override the recommendation.”</span></div><div class="market-guide"><div class="guide-card model"><span class="guide-kicker">Blue · our model</span><strong>League-aware math</strong><p>Converts projections using your scoring and accounts for replacement value, roster demand, and scarcity.</p></div><div class="guide-card market"><span class="guide-kicker">Green · draft market</span><strong>What other drafters do</strong><p>ADP is the average draft position from the current public market. It reflects consensus, news, and human judgment.</p></div><div class="guide-card action"><span class="guide-kicker">How to use it</span><strong>Use the gap as a question</strong><p>If the markers are close, ignore the panel. If they are far apart, keep the main recommendation unless you have a specific reason to change course.</p></div></div><div id="comparative-summary" class="comparative-summary"></div><div class="rank-axis"><span>1</span><span>Earlier</span><span>Later</span><span>50+</span></div><div id="comparative" class="comparative-chart"></div></section>
<section class="panel full-panel" id="freshness-panel"><div class="panel-heading"><div><p class="eyebrow">Input status</p><h2>Data health</h2><p id="freshness" class="muted small health-summary"></p></div><span id="freshness-status" class="health-badge">Validated</span></div><div id="freshness-metrics" class="health-grid"></div><div id="source-list" class="source-list"></div><details id="provenance-details" class="provenance-details"><summary>View technical provenance</summary><pre id="provenance" class="muted small"></pre></details></section></details></section></main>
<script>
let leagues=[];let currentPayload=null;let pending=false;let clockDirty=false;let canSaveDraft=false;const $=id=>document.getElementById(id);const fmt=(v,d=1)=>v==null?'—':Number(v).toFixed(d);const esc=v=>String(v==null?'—':v);
function showBlocked(message){$('blocked').classList.remove('hidden');$('ready').classList.add('hidden');$('blocked').textContent='Dashboard blocked: '+message;}
function selectedLeague(){return leagues.find(x=>x.profile_id===$('league').value);}
function labelLeagues(){
  const identified=league=>league.profile_id+' · '+league.league_name;
  for(const league of leagues){
    const shared=leagues.some(other=>other!==league && other.league_name===league.league_name);
    league.label=shared?identified(league):league.league_name;
  }
  // Names and IDs can both contain the separator. Compare complete visible labels.
  const labels=leagues.map(league=>league.label.trim().replace(/\s+/g,' ').normalize());
  if(new Set(labels).size!==leagues.length){
    leagues.forEach((league,index)=>{league.label=(index+1)+'. '+identified(league);});
  }
}
const demo=__DEMO__;
function rememberedLeague(){if(demo)return null;try{return localStorage.getItem('ffbayes-profile')}catch(_){return null;}}
function rememberLeague(profileId){if(demo)return;try{localStorage.setItem('ffbayes-profile',profileId)}catch(_){} }
function setSettings(force=false){const league=selectedLeague();if(!league)return;$('draft-slot').max=league.team_count;$('current-pick').max=league.team_count*(Object.values(league.roster_slots).reduce((a,b)=>a+b,0)+league.bench_slots)+1;$('league-settings').textContent=league.label+' · '+league.team_count+' teams · '+league.draft_format+' · '+league.scoring_label+' · FLEX '+league.roster_slots.FLEX+' · bench '+league.bench_slots+' · IR '+league.ir_slots;if(currentPayload&&(force||!clockDirty)){$('draft-slot').value=currentPayload.runtime_state.draft_slot??'';$('current-pick').value=currentPayload.current_pick??1;}}
function requestClock(){return{profile_id:$('league').value,draft_slot:$('draft-slot').value===''?null:Number($('draft-slot').value),current_pick:Number($('current-pick').value||1)};}
const dashboardMode=demo?'demo':'regular';
class ModeMismatch extends Error {
  constructor(){super('Dashboard mode changed. Reload the page and check the league before continuing.');}
}
async function request(path,body){
  const headers={'X-FFBayes-Mode':dashboardMode};
  const options={headers,cache:'no-store'};
  if(body){
    headers['Content-Type']='application/json';
    options.method='POST';
    options.body=JSON.stringify(body);
  }
  const response=await fetch(path,options);
  // Check before handling even a conflict. Reopen can otherwise adopt another mode's revision.
  if(response.headers.get('X-FFBayes-Mode')!==dashboardMode)throw new ModeMismatch();
  const data=await response.json();
  if(!response.ok)throw Object.assign(new Error(data.error||'Request failed'),{conflict:response.status===409});
  if((path==='/api/board'||path==='/api/action') &&
      !(demo?data.input_mode==='demo':['fresh','offline'].includes(data.input_mode)))throw new ModeMismatch();
  return data;
}
function cell(value){const node=document.createElement('td');node.textContent=esc(value);return node;}
function item(row,extra){const node=document.createElement('div');node.className='list-item';node.textContent=row.name+' · '+row.position+' · score '+fmt(row.vor??row.contextual_score)+' · '+(extra||row.recommendation);return node;}
function metric(label,value){const node=document.createElement('div');node.className='health-metric';const strong=document.createElement('strong');strong.textContent=value;const text=document.createElement('span');text.textContent=label;node.append(strong,text);return node;}
function renderHealth(){const report=currentPayload.coverage_report||{};const provenance=currentPayload.provenance||{};const rows=Number(report.rows||currentPayload.decision_table?.length||0);const market=report.market_coverage==null?'—':fmt(Number(report.market_coverage)*100,0)+'%';const projectionCounts=Object.values(report.projection_counts||{}).map(Number);const projectionRows=projectionCounts.length?projectionCounts.reduce((a,b)=>a+b,0):rows;const date=currentPayload.generated_at?new Date(currentPayload.generated_at).toLocaleTimeString([], {hour:'numeric',minute:'2-digit'}):'—';$('freshness').textContent=(demo?'Synthetic demo · ':currentPayload.input_mode==='offline'?'Offline replay · ':'Fresh ')+rows+'-player board · generated '+date+' · season '+esc(report.season||'__SEASON__');const passed=report.status==='passed';$('freshness-status').textContent=passed?'Validated':'Blocked';$('freshness-status').className='health-badge '+(passed?'':'warn');const metrics=$('freshness-metrics');metrics.replaceChildren(metric('Validated players',rows),metric('Market / ADP coverage',market),metric('Projected player rows',projectionRows),metric('Source season',report.season||'—'));const sources=$('source-list');sources.replaceChildren();const manifests=provenance.source_manifests||[];const defaults=['Player pool','Roster status'];for(const [index,manifest] of manifests.entries()){const chip=document.createElement('span');chip.className='source-chip';const name=String(manifest.source||defaults[index]||'Public input').replaceAll('_',' ');chip.textContent=name+(manifest.cache_mode?' · '+manifest.cache_mode:'');sources.appendChild(chip);}if(!manifests.length){const chip=document.createElement('span');chip.className='source-chip';chip.textContent='Public inputs';sources.appendChild(chip);}$('provenance').textContent=JSON.stringify(provenance,null,2);}
function timingLabel(){
  return {back_to_back:'Back-to-back picks', slot_required:'Draft slot required', last_turn:'Your last turn',
    no_later_pick:'No later pick', draft_complete:'Draft complete', active:'Unavailable'}[currentPayload.timing_status];
}
function availabilityLabel(chance){
  if(chance==null)return timingLabel();
  if(chance>0 && chance<0.005)return '<1%';
  if(chance<1 && chance>=0.995)return '>99%';
  return fmt(chance*100,0)+'%';
}
function laneLabel(lane){return lane==='pick_now'?'Draft now':lane==='wait'?'Can wait':timingLabel();}
function metricCell(label,value,max,kind,formatter,unavailable=false){const cellNode=document.createElement('div');cellNode.className='metric-cell';const caption=document.createElement('span');caption.className='metric-caption';caption.textContent=label;const line=document.createElement('div');line.className='metric-line';const track=document.createElement('div');track.className='metric-track '+kind;const fill=document.createElement('i');if(unavailable){track.classList.add('unavailable');}else{fill.style.width=Math.max(0,Math.min(100,(Number(value)/max)*100))+'%';track.appendChild(fill);}const valueNode=document.createElement('span');valueNode.className='metric-value';valueNode.textContent=unavailable?timingLabel():formatter(Number(value));line.append(track,valueNode);cellNode.append(caption,line);return cellNode;}
function renderTiming(rows){const frontier=$('frontier');frontier.replaceChildren();const visible=rows.slice(0,12);const maxVor=Math.max(1,...visible.map(row=>Number(row.vor)||0));const maxRegret=Math.max(1,...visible.map(row=>Number(row.expected_regret)||0));for(const row of visible){const wrap=document.createElement('div');wrap.className='frontier-row';const player=document.createElement('div');player.className='frontier-player';const name=document.createElement('span');name.className='frontier-name';name.textContent='#'+esc(row.board_rank)+' · '+row.name;const subline=document.createElement('span');subline.className='frontier-subline';const pos=document.createElement('span');pos.textContent=row.position;const badge=document.createElement('span');badge.className='lane-badge '+String(row.lane||'unavailable').replace('_','-');badge.textContent=laneLabel(row.lane);subline.append(pos,badge);player.append(name,subline);
    let survival;
    if(row.lane==='back_to_back'){
      survival=document.createElement('div');
      survival.className='metric-cell muted small';
      survival.textContent='No intervening picks';
    }else{
      survival=metricCell('Next-pick survival',row.availability_next_pick,1,'survival',availabilityLabel,row.availability_next_pick==null);
    }
    wrap.append(player,metricCell('Pick-now value',row.vor,maxVor,'vor',value=>fmt(value),false),survival,metricCell('Projection gap',row.expected_regret,maxRegret,'regret',value=>fmt(value)));frontier.appendChild(wrap);}}
function renderCliffs(rows){const cliffs=$('cliffs');cliffs.replaceChildren();const maxCliff=Math.max(1,...rows.map(row=>Number(row.strongest_cliff)||0));for(const row of rows){const card=document.createElement('article');card.className='cliff-card';const header=document.createElement('header');const position=document.createElement('strong');position.textContent=row.position;const available=document.createElement('span');available.textContent=esc(row.players_available)+' available';header.append(position,available);const bar=document.createElement('div');bar.className='cliff-bar';const fill=document.createElement('i');fill.style.width=Math.max(0,Math.min(100,(Number(row.strongest_cliff||0)/maxCliff)*100))+'%';bar.appendChild(fill);const footer=document.createElement('footer');footer.textContent=fmt(row.strongest_cliff)+' pt drop after '+esc(row.cliff_after_rank);card.append(header,bar,footer);cliffs.appendChild(card);}}
function summaryChip(label,count,kind){const chip=document.createElement('span');chip.className='summary-chip '+kind;const strong=document.createElement('strong');strong.textContent=count;chip.append(strong,document.createTextNode(' '+label));return chip;}
function renderComparative(rows){const comparative=$('comparative');comparative.replaceChildren();const outliers=rows.filter(row=>Math.abs(Number(row.rank_gap))>=3).slice(0,8);const modelEarly=outliers.filter(row=>Number(row.rank_gap)>0).length;const marketEarly=outliers.filter(row=>Number(row.rank_gap)<0).length;const summary=$('comparative-summary');summary.replaceChildren(summaryChip('model-early outliers',modelEarly,'model'),summaryChip('market-early outliers',marketEarly,'market'));const maxRank=Math.max(50,...outliers.flatMap(row=>[Number(row.model_rank)||0,Number(row.market_rank)||0]));for(const row of outliers){const wrap=document.createElement('div');wrap.className='comparative-row';const player=document.createElement('div');player.className='comparative-player';const name=document.createElement('strong');name.textContent=row.name;const info=document.createElement('span');info.textContent=row.position;const gap=document.createElement('span');const gapValue=Number(row.rank_gap);gap.className='gap-badge '+(gapValue<0?'market-early':'');gap.textContent=gapValue>0?'Model '+fmt(gapValue,0)+' earlier':'Market '+fmt(Math.abs(gapValue),0)+' earlier';info.append(document.createTextNode(' · '),gap);player.append(name,info);const visual=document.createElement('div');const track=document.createElement('div');track.className='rank-track';const modelMarker=document.createElement('span');modelMarker.className='rank-marker model';modelMarker.style.left=((Number(row.model_rank)-1)/(maxRank-1)*100)+'%';modelMarker.setAttribute('aria-label','Model '+fmt(row.model_rank,0));modelMarker.title='Model rank '+fmt(row.model_rank,0);const marketMarker=document.createElement('span');marketMarker.className='rank-marker market';marketMarker.style.left=((Number(row.market_rank)-1)/(maxRank-1)*100)+'%';marketMarker.setAttribute('aria-label','Market '+fmt(row.market_rank,0));marketMarker.title='Market rank '+fmt(row.market_rank,0);track.append(modelMarker,marketMarker);const values=document.createElement('div');values.className='rank-values';const modelValue=document.createElement('span');modelValue.className='model-value';const modelStrong=document.createElement('b');modelStrong.textContent=fmt(row.model_rank,0);modelValue.append(document.createTextNode('Model '),modelStrong);const marketValue=document.createElement('span');marketValue.className='market-value';const marketStrong=document.createElement('b');marketStrong.textContent=fmt(row.market_rank,0);marketValue.append(document.createTextNode('Market '),marketStrong);values.append(modelValue,marketValue);visual.append(track,values);wrap.append(player,visual);comparative.appendChild(wrap);}}
function renderAnalytics(){
  const a=currentPayload.analytics;
  const rec=$('recommendation');
  rec.replaceChildren();
  const primary=a.recommendation.primary;
  const fit=primary && currentPayload.decision_table.find(row=>row.espn_id===primary.espn_id);
  const complete=currentPayload.timing_status==='draft_complete';
  const finished=complete || currentPayload.timing_status==='no_later_pick';
  document.querySelector('.recommendation-label').textContent=finished?'Draft status':'Best fit';
  $('fit-name').textContent=fit?fit.name:finished?'Your picks are finished':'No available players';
  $('fit-value').textContent=fit?[fit.position, fit.team, fmt(fit.projected_points)+' projected pts'].filter(Boolean).join(' · '):'';
  $('alternatives').hidden=!primary;
  $('wait-panel').hidden=finished;
  if(primary){
    const chance=primary.availability_next_pick;
    $('wait-value').textContent=availabilityLabel(chance);
    $('wait-label').textContent=currentPayload.timing_status==='back_to_back'
      ? 'You pick again at '+currentPayload.next_pick+' before anyone else.'
      : chance==null?'No later estimate':'Est. chance still available at pick '+currentPayload.next_pick;
    const why=document.createElement('p');
    why.textContent=primary.rationale+' VOR '+fmt(primary.vor)+
      (currentPayload.runtime_state.your_ids.length?' · Roster utility '+fmt(primary.marginal_usable_points):'');
    rec.appendChild(why);
    for(const row of a.recommendation.fallbacks){
      rec.appendChild(item(row,'projection gap '+fmt(row.expected_regret)));
    }
  }else{
    $('wait-value').textContent='—';
    $('wait-label').textContent='';
    rec.textContent=complete?'Draft complete. Review your roster or save a snapshot.':
      finished?'Keep marking the remaining selections as Taken.':'No available players.';
    $('fit-value').textContent=rec.textContent;
  }
  $('roster-label').textContent='My roster ('+a.roster.length+')';
  $('queue-label').textContent='Queue ('+a.queue.length+')';
  $('roster').replaceChildren(...a.roster.map(row=>item(row,'mine')));
  $('roster-counts').textContent=Object.entries(a.roster_position_counts).map(([k,v])=>k+' '+v).join(' · ')||'No players recorded';
  $('queue').replaceChildren(...a.queue.map(row=>item(row,'queued')));
  if(!a.queue.length)$('queue').textContent='Use Queue to watch a player.';
  const slots=$('open-starters');
  slots.replaceChildren();
  for(const [slot,count] of Object.entries(currentPayload.open_starters)){
    const tag=document.createElement('span');
    tag.textContent=slot+' '+count;
    slots.appendChild(tag);
  }
  if(!slots.childElementCount)slots.textContent='All starters covered';
  renderTiming(a.timing_frontier);
  renderCliffs(a.positional_cliffs);
  renderComparative(a.comparative);
}
function normalized(value){
  return String(value).normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase()
    .replace(/['’.\/-]/g,'').replace(/\s+/g,' ').trim();
}
let matches=[];
let searchIndex=[];
const filterCodes=new Set();
function indexPlayers(rows){
  filterCodes.clear();
  searchIndex=rows.map(row=>{
    const codes=[row.position,row.team,...(row.team_aliases||[])].filter(Boolean).map(normalized);
    if(row.position==='DST')codes.push('def','defense');
    for(const code of codes)filterCodes.add(code);
    return {row,codes,name:normalized(row.name)};
  });
}
function renderPlayers(){
  const body=$('board');
  body.replaceChildren();
  if(!currentPayload)return;
  const query=normalized($('player-search').value);
  const terms=query.split(' ');
  const filter=$('player-filter').value;
  const queued=new Set(currentPayload.runtime_state.queue_ids);
  const rows=currentPayload.decision_table;
  matches=searchIndex.filter(({row,codes,name})=>{
    if(filter==='queued'?!queued.has(row.espn_id):filter!=='all' && row.roster_status!==filter)return false;
    if(!query || name===query)return true;
    return terms.every(term=>filterCodes.has(term)?codes.includes(term):name.includes(term));
  }).map(entry=>entry.row);
  $('clear-search').hidden=!$('player-search').value;
  $('no-matches').hidden=matches.length!==0;
  $('match-count').textContent=matches.length+' of '+rows.length+' players';
  const fragment=document.createDocumentFragment();
  const complete=currentPayload.timing_status==='draft_complete';
  const advice={draft_now:'Draft now',can_wait:'Can wait',ineligible:'No roster fit'};
  for(const row of matches){
    const tr=document.createElement('tr');
    tr.dataset.playerId=String(row.espn_id);
    const status=row.roster_status;
    tr.dataset.owned=status;
    const rank=cell(row.board_rank);
    rank.className='rank';
    const player=cell(row.name);
    player.className='player';
    const identity=document.createElement('small');
    identity.textContent=[row.position,row.team].filter(Boolean).join(' · ');
    player.appendChild(identity);
    tr.append(rank,player);
    const survival=currentPayload.timing_status==='back_to_back'?'—':availabilityLabel(row.availability_next_pick);
    const values=[fmt(row.projected_points),fmt(row.vor),fmt(row.adp),survival];
    for(const value of values){
      const metric=cell(value);
      metric.className='figure';
      tr.appendChild(metric);
    }
    const label=row.recommendation===currentPayload.timing_status?timingLabel():Object.hasOwn(advice,row.recommendation)?advice[row.recommendation]:row.recommendation;
    const state=cell((queued.has(row.espn_id)?'queued · ':'')+(status==='available'?label:status));
    state.className='state';
    const mobile=document.createElement('span');
    mobile.className='mobile-metrics';
    mobile.textContent='Proj '+values[0]+' · VOR '+values[1]+' · ADP '+values[2]+(currentPayload.timing_status==='back_to_back'?'':' · Next '+values[3]);
    state.appendChild(mobile);
    const actions=document.createElement('td');
    actions.className='actions';
    for(const [type,label] of [['taken','Taken'],['mine','Mine'],['queue',queued.has(row.espn_id)?'Unqueue':'Queue']]){
      const button=document.createElement('button');
      button.type='button';
      button.dataset.type=type;
      button.dataset.action=type;
      button.dataset.id=String(row.espn_id);
      button.textContent=label;
      button.setAttribute('aria-label',label+' · '+row.name+' · '+identity.textContent);
      button.setAttribute('aria-pressed',String(type==='queue'?queued.has(row.espn_id):status===type));
      button.disabled=!canSaveDraft || (complete && status==='available' && type!=='queue');
      actions.appendChild(button);
    }
    tr.append(state,actions);
    fragment.appendChild(tr);
  }
  body.appendChild(fragment);
}
function renderBoard(){
  if(!currentPayload)return;
  const complete=currentPayload.timing_status==='draft_complete';
  const next=currentPayload.next_pick==null?timingLabel():'next pick '+currentPayload.next_pick;
  const last=currentPayload.runtime_state.actions.at(-1);
  const selected=last && currentPayload.decision_table.find(row=>row.espn_id===last.player_id);
  const recent=selected?'#'+last.pick+' · '+selected.name+' · '+(last.disposition==='mine'?'Mine':'Taken'):'';
  $('last-action').textContent=recent;
  $('status').textContent=(complete?'Draft complete':'Current pick '+currentPayload.current_pick+' · '+next)
    +' · '+currentPayload.decision_table.length+' validated players · '+recent+' '+currentPayload.persistence.message;
  $('status').className='quiet';
  if(currentPayload.persistence.status==='recovered')$('last-action').textContent=recent?'Recovered · '+recent:'Draft recovered';
  $('current-pick-hero').textContent=complete?'Draft complete':'Pick '+currentPayload.current_pick;
  $('set-slot').hidden=!canSaveDraft || currentPayload.timing_status!=='slot_required';
  $('next-pick-hero').textContent=complete || !$('set-slot').hidden?'':
    currentPayload.next_pick==null?timingLabel():'Next pick '+currentPayload.next_pick;
  indexPlayers(currentPayload.decision_table);
  renderPlayers();
  renderHealth();
  renderAnalytics();
}
function clearSearch(){
  $('player-search').value='';
  $('player-filter').value='all';
  document.querySelector('.table-wrap').scrollTop=0;
}
function setSettingsOpen(open){
  $('settings-panel').hidden=!open;
  $('settings-toggle').setAttribute('aria-expanded',String(open));
}
$('settings-toggle').addEventListener('click',()=>setSettingsOpen($('settings-panel').hidden));
$('set-slot').addEventListener('click',()=>{setSettingsOpen(true);$('draft-slot').focus();});
function findPlayers(){
  renderPlayers();
  document.querySelector('.table-wrap').scrollTop=0;
}
$('player-search').addEventListener('input',findPlayers);
$('player-filter').addEventListener('change',findPlayers);
$('clear-search').addEventListener('click',()=>{clearSearch();renderPlayers();$('player-search').focus();});
document.addEventListener('keydown',event=>{
  if(pending || !currentPayload || event.isComposing || event.ctrlKey || event.metaKey || event.altKey)return;
  const search=$('player-search');
  if(event.key==='/' && !event.target.matches('input, select, textarea')){
    event.preventDefault();
    search.focus();
    search.select();
  }else if(event.target===search && event.key==='Escape'){
    event.preventDefault();
    clearSearch();
    renderPlayers();
  }else if(canSaveDraft && event.target===search && event.key==='Enter'){
    event.preventDefault();
    if(event.repeat || !normalized(search.value))return;
    if(matches.length!==1 || matches[0].roster_status!=='available' || currentPayload.timing_status==='draft_complete'){
      $('match-count').textContent='Choose a row to mark a pick';
      return;
    }
    perform({type:'record',player_id:matches[0].espn_id,disposition:event.shiftKey?'mine':'taken'});
  }
});

function notice(message){
  $('status').textContent=message;
  $('status').className='notice';
  $('status').scrollIntoView({block:'nearest'});
}
function showLeagueState(){
  const loaded=Boolean(currentPayload);
  $('ready').dataset.loaded=String(loaded);
  document.querySelector('.clock-hero').hidden=!loaded;
  for(const id of ['draft-slot','current-pick','sync-clock','recalculate','undo','snapshot']){
    $(id).disabled=!canSaveDraft || !loaded;
  }
  $('new-draft').disabled=!canSaveDraft || !$('reopen').hidden || (!loaded && !selectedLeague().persistence.can_reset);
}
async function submit(path, body){
  if(pending || !$('blocked').classList.contains('hidden'))return;
  const read=path==='/api/board' && !('current_pick' in body || 'draft_slot' in body);
  if(!read){
    if(!currentPayload && body.action?.type!=='reset'){
      notice('Load the board before making changes.');
      return;
    }
    if(clockDirty && path!=='/api/board' && body.action?.type!=='reset'){
      setSettingsOpen(true);
      notice('Use Sync clock to confirm your settings before continuing.');
      return;
    }
    body.revision=(currentPayload||selectedLeague()).persistence.revision;
  }
  const picking=body.action?.type==='record';
  const focused=document.activeElement;
  const activeSearch=focused===$('player-search');
  const focusKey=focused?.dataset?.id;
  const focusType=focused?.dataset?.type;

  pending=true;
  const committedSummary=$('last-action').textContent;
  if(picking)$('last-action').textContent='Saving pick…';
  const controls=[...$('ready').querySelectorAll('button:enabled, input:enabled, select:enabled')];
  for(const control of controls)control.disabled=true;
  $('ready').setAttribute('aria-busy','true');
  try{
    const result=await request(path, body);
    if(path==='/api/snapshot'){
      $('status').className='toolbar-note';
      $('status').textContent='Snapshot written to '+result.path;
    }else{
      $('reopen').hidden=true;
      currentPayload=result;
      clockDirty=false;
      if(picking || body.action?.type==='reset')clearSearch();
      if(path==='/api/board' && !read)setSettingsOpen(false);
      setSettings(true);
      renderBoard();
      if(picking || body.action?.type==='undo')window.scrollTo(0,0);
    }

  }catch(error){
    if(error instanceof ModeMismatch){
      canSaveDraft=false;
      $('reopen').hidden=true;
      clearBoard();
      showBlocked(error.message);
      return;
    }
    if(currentPayload && path==='/api/board' && !read){
      clockDirty=false;
      setSettings(true);
    }
    if(picking)$('last-action').textContent=committedSummary;
    if(error.conflict){
      clearBoard();
      $('reopen').hidden=false;
    }
    if(!currentPayload)setSettingsOpen(true);
    notice(error.message);
  }finally{
    for(const control of controls)control.disabled=false;
    showLeagueState();
    $('ready').setAttribute('aria-busy','false');
    pending=false;
    if(!$('reopen').hidden){
      $('reopen').focus();
    }else if(body.reopen || activeSearch || picking){
      $('player-search').focus({preventScroll:true});
    }else if(focusKey){
      const previous=$('board').querySelector('button[data-id="'+focusKey+'"][data-type="'+focusType+'"]');
      (previous || $('player-search')).focus({preventScroll:true});
    }else if(focused?.closest('#settings-panel') && $('settings-panel').hidden){
      $('settings-toggle').focus({preventScroll:true});
    }else if(focused && focused.isConnected && focused!==document.body){
      focused.focus({preventScroll:true});
    }
  }
}
function refresh(body=requestClock()){return submit('/api/board',body);}
function perform(action){return submit('/api/action',{profile_id:$('league').value,action});}
$('draft-slot').addEventListener('input',()=>{clockDirty=true;});
$('current-pick').addEventListener('input',()=>{clockDirty=true;});
function clearBoard(){
  clockDirty=false;
  currentPayload=null;
  searchIndex=[];
  matches=[];
  clearSearch();
  $('last-action').textContent='';
  $('board').replaceChildren();
  $('draft-slot').value='';
  $('current-pick').value='';
  for(const id of ['fit-name','fit-value','wait-value','wait-label','recommendation','frontier','cliffs','comparative']){
    $(id).replaceChildren();
  }
  showLeagueState();
}
function loadLeague(){
  if(canSaveDraft)rememberLeague($('league').value);
  $('reopen').hidden=true;
  clearBoard();
  $('status').className='toolbar-note';
  $('status').textContent='Loading league…';
  setSettings();
  return refresh({profile_id:$('league').value});
}
$('league').addEventListener('change',loadLeague);
$('reopen').addEventListener('click',()=>refresh({profile_id:$('league').value,reopen:true}));
$('sync-clock').addEventListener('click',()=>refresh());
$('recalculate').addEventListener('click',()=>refresh());
$('undo').addEventListener('click',event=>{if(event.detail<=1)perform({type:'undo'});});
$('new-draft').addEventListener('click',()=>{
  if(window.confirm('Start a new draft for '+selectedLeague().label+'? The current saved state will be archived.')){
    perform({type:'reset',confirm:true});
  }
});
$('snapshot').addEventListener('click',()=>submit('/api/snapshot',{profile_id:$('league').value}));
$('board').addEventListener('click',event=>{
  const button=event.target.closest('button[data-type]');
  if(!button || button.disabled || event.detail>1)return;
  const type=button.dataset.type;
  perform({type:type==='queue'?'queue':'record',player_id:Number(button.dataset.id),disposition:type==='mine'?'mine':'taken'});
});
(async()=>{try{const status=await request('/api/status');if(status.status!=='ready'){showBlocked(status.error||'source validation failed');return;}canSaveDraft=status.can_save_draft===true;$('preview-note').hidden=canSaveDraft;if(!canSaveDraft)$('search-help').textContent='Press / to search the player board.';leagues=(await request('/api/leagues')).leagues||[];if(!leagues.length){showBlocked('no league profiles are available');return;}labelLeagues();const preferred=rememberedLeague();for(const league of leagues){const option=document.createElement('option');option.value=league.profile_id;option.textContent=league.label;option.selected=preferred===league.profile_id;$('league').appendChild(option);}if(!preferred||!leagues.some(league=>league.profile_id===preferred))$('league').value=leagues[0].profile_id;$('ready').classList.remove('hidden');await loadLeague();}catch(error){showBlocked(error instanceof Error?error.message:String(error));}})();
</script></body></html>""".replace('__SEASON__', str(season)).replace('__DEMO__', json.dumps(demo)).replace(
        '__DEMO_NOTICE__',
        '<p class="notice">Synthetic demo · Ctrl+C in the terminal clears picks and exports.</p>'
        if demo else '',
    )


def create_http_server(service: DashboardService, port: int = 0) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server for the dashboard service."""

    mode = 'demo' if service.demo else 'regular'

    class Handler(BaseHTTPRequestHandler):
        # Bound idle browser connections while demo shutdown waits for active writes.
        timeout = 5 if service.demo else None

        def _send(self, status: int, value: object, content_type: str = 'application/json') -> None:
            if content_type == 'application/json':
                body = json.dumps(value, sort_keys=True).encode('utf-8')
            else:
                body = str(value).encode('utf-8')
            self.send_response(status)
            self.send_header('X-FFBayes-Mode', mode)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Type', f'{content_type}; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _reject_mode_change(self) -> bool:
            # Tabs can outlive a server and reconnect to a reused port. Older
            # browser POSTs have an Origin but no mode. Direct clients omit both.
            page_mode = self.headers.get('X-FFBayes-Mode')
            if (page_mode is not None or 'Origin' in self.headers) and page_mode != mode:
                self._send(409, {'error': 'Dashboard mode changed. Reload the page.'})
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            if self.path == '/':
                self._send(200, _dashboard_html(service.season, demo=service.demo), 'text/html')
            elif self._reject_mode_change():
                return
            elif self.path == '/api/status':
                self._send(200, service.status_payload())
            elif self.path == '/api/leagues':
                self._send(200, service.leagues_payload())
            else:
                self._send(404, {'error': 'Not found'})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in {'/api/board', '/api/action', '/api/snapshot'}:
                self._send(404, {'error': 'Not found'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                request = json.loads(self.rfile.read(length))
                if self._reject_mode_change():
                    return
                if not isinstance(request, dict):
                    raise DashboardRequestError('Request body must be a JSON object')
                read_only = self.path == '/api/board' and not {'current_pick', 'draft_slot'}.intersection(request)
                if not read_only and not isinstance(request.get('revision'), str):
                    raise DashboardRequestError('Missing board revision. Reload before retrying.')
                if self.path == '/api/board':
                    result = service.handle_board(request)
                elif self.path == '/api/action':
                    result = service.handle_action(request)
                else:
                    result = {'path': str(service.write_snapshot(request))}
                self._send(200, result)
            except DashboardConflictError as exc:
                self._send(409, {'status': 'conflict', 'error': str(exc)})
            except (DashboardRequestError, DashboardBlockedError, OutputProvenanceError, ValueError) as exc:
                self._send(400, {'status': 'blocked', 'error': str(exc)})
            except Exception as exc:  # pragma: no cover - final HTTP safety net
                self._send(500, {'status': 'blocked', 'error': f'{type(exc).__name__}: {exc}'})

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    if service.demo:
        # Finish outstanding actions before deleting their temporary files.
        server.daemon_threads = False
    return server


def serve_dashboard(
    service: DashboardService, *, port: int = 0, open_browser: bool = True
) -> int:
    server = create_http_server(service, port)
    address = server.server_address
    host = address[0].decode() if isinstance(address[0], bytes) else address[0]
    url = f'http://{host}:{address[1]}/'
    print(url, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


def _load_profiles(paths: Sequence[Path]) -> tuple[list[LeagueProfile], str | None]:
    profiles: list[LeagueProfile] = []
    for path in paths:
        try:
            profiles.append(LeagueProfile.from_mapping(json.loads(path.read_text(encoding='utf-8'))))
        except (OSError, json.JSONDecodeError, LeagueProfileError) as exc:
            return profiles, f'Profile {path} is blocked: {exc}'
    profile_ids = [profile.profile_id for profile in profiles]
    duplicates = sorted(
        {profile_id for profile_id in profile_ids if profile_ids.count(profile_id) > 1}
    )
    if duplicates:
        return profiles, f'duplicate profile_id values are not allowed: {duplicates}'
    return profiles, None


def _source_failure_details(exc: Exception) -> dict[str, Any]:
    """Describe a blocked fresh-input fetch without inventing a fallback."""
    if isinstance(exc, requests.RequestException):
        status = exc.response.status_code if exc.response is not None else None
        return {
            'source': 'ESPN public current-season fantasy player feed',
            'failure_mode': f'{type(exc).__name__}: {exc}',
            'http_status': status,
            'transience': (
                'possibly transient'
                if status is None or status >= 500
                else 'structural until source access or URL is repaired'
            ),
            'pipeline_dependencies': [
                'player universe',
                'projections',
                'ADP',
                'replacement levels',
                'recommendations',
            ],
            'alternate_source': 'none used; silent fallback is prohibited',
        }
    if isinstance(exc, (ConnectionError, OSError)):
        return {
            'source': 'nflverse current-season roster release',
            'failure_mode': f'{type(exc).__name__}: {exc}',
            'transience': 'possibly transient network or upstream release failure',
            'pipeline_dependencies': [
                'current-player eligibility',
                'inactive-player exclusion',
                'recommendations',
            ],
            'alternate_source': 'none used; silent fallback is prohibited',
        }
    if isinstance(exc, SemanticInputError):
        return {
            'source': 'Current-season public player, projection, ADP, or roster inputs',
            'failure_mode': str(exc),
            'transience': 'unknown; source content is semantically inadequate',
            'pipeline_dependencies': [
                'replacement levels',
                'recommendations',
                'dashboard payload',
            ],
            'alternate_source': 'none used; silent fallback is prohibited',
        }
    return {
        'source': 'Dashboard input orchestration',
        'failure_mode': f'{type(exc).__name__}: {exc}',
        'transience': 'unknown; manual diagnosis required',
        'pipeline_dependencies': [
            'player universe',
            'projections',
            'ADP',
            'replacement levels',
            'recommendations',
        ],
        'alternate_source': 'none used; silent fallback is prohibited',
    }


def _require_private_file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise DashboardBlockedError(f'Missing or unsafe file {path}')
    private_directory(path.parent)
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise DashboardBlockedError(f'Use an owner-only file (mode 600): {path}')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Start the local draft dashboard.')
    parser.add_argument('--year', type=int, help='Required outside the demo')
    parser.add_argument('--project-root', type=Path, help='Data directory (required for installed wheels outside the demo)')
    parser.add_argument('--profile', action='append', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo', action='store_true', help='Practice offline with temporary synthetic picks and exports')
    mode.add_argument('--record', action='store_true', help='Start a new draft with private replay inputs')
    mode.add_argument('--resume', action='store_true', help='Verify and reopen the recorded draft offline')
    mode.add_argument('--input-snapshot', type=Path, help='Use this local input snapshot offline')
    mode.add_argument('--fresh', action='store_true', help='Explicitly fetch inputs for a new draft')
    parser.add_argument(
        '--save-input-snapshot', type=Path, help='Retain permitted fresh source inputs at a new local file'
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.year is not None or args.project_root or args.profile or args.output_root or args.save_input_snapshot:
            parser.error('--demo accepts only --port and --no-browser')
        from .demo import demo_inputs

        inputs, profile = demo_inputs()
        with ExitStack() as session:
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGHUP, signal.SIGTERM):
                    previous = signal.signal(signum, signal.default_int_handler)
                    session.callback(signal.signal, signum, previous)
            root = Path(session.enter_context(tempfile.TemporaryDirectory(prefix='ffbayes-demo-')))
            service = DashboardService(
                inputs, [profile], project_root=root, run_root=root / 'exports',
                code_revision=_git_revision(root), demo=True,
            )
            print('Synthetic demo. Closing the tab keeps the server running. Ctrl+C clears picks and exports.')
            return serve_dashboard(service, port=args.port, open_browser=not args.no_browser)
    if args.year is None:
        parser.error('--year is required outside the demo')
    if args.input_snapshot is not None and args.save_input_snapshot is not None:
        parser.error('--save-input-snapshot requires a fresh run')
    automatic = args.record or args.resume
    if automatic and args.save_input_snapshot:
        parser.error('Choose either automatic or explicit input storage')
    if args.year not in SUPPORTED_SEASONS:
        parser.error(f'Expected one of {SUPPORTED_SEASONS}')
    try:
        root = project_directory(args.project_root, PROJECT_ROOT)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    profile_paths = tuple(args.profile or default_profile_paths(root, args.year))
    profiles, profile_error = _load_profiles(profile_paths)
    if not profiles:
        parser.error(profile_error or 'No league profiles configured')
    checkpoint_root = root / 'runtime' / 'draft_state'
    output_root = (
        args.output_root.absolute() / str(args.year) if args.output_root
        else root / 'runtime' / 'exports' / f'dashboard_{args.year}'
    )
    if automatic:
        identity = _sha256_json(sorted(profile.profile_id for profile in profiles))
        package = root / 'runtime' / 'draft_inputs' / str(args.year) / f'{identity}.json'
        if args.record:
            args.save_input_snapshot = package
        else:
            args.input_snapshot = package
    blocked_error = profile_error
    blocked_details: dict[str, Any] = {}
    fresh_inputs: FreshInputs | None = None
    revision = 'unknown'
    if blocked_error is None:
        mismatched_profiles = [
            profile
            for profile in profiles
            if profile.season != args.year
        ]
        if mismatched_profiles:
            blocked_error = (
                f'Profile season does not match requested year {args.year}: '
                + ', '.join(
                    f'{profile.profile_id} has season {profile.season}'
                    for profile in mismatched_profiles
                )
            )
            blocked_details = {
                'source': 'local league profile configuration',
                'failure_mode': blocked_error,
                'external_dependency': False,
                'pipeline_dependencies': ['dashboard readiness', 'board requests'],
                'resolution': 'use a profile whose season matches the requested year',
            }
        else:
            try:
                revision = _git_revision(root, require_clean=True)
                if automatic:
                    check_directory(package.parent)
                    for profile in profiles:
                        checkpoint = _resolve_checkpoint_path(checkpoint_root, profile)
                        if args.record and checkpoint.exists():
                            raise DashboardBlockedError(f'Saved draft at {checkpoint}. Use --resume.')
                        if args.resume:
                            _require_private_file(checkpoint)
                    if args.record:
                        private_directory(package.parent)
                        private_directory(checkpoint_root)
                    else:
                        _require_private_file(package)
                if args.input_snapshot or args.save_input_snapshot:
                    private_directory(output_root)
                if args.save_input_snapshot:
                    check_directory(args.save_input_snapshot.parent)
                    if args.save_input_snapshot.resolve().is_relative_to(checkpoint_root.resolve()):
                        raise DashboardBlockedError('Keep source snapshots outside the checkpoint directory')
                if args.save_input_snapshot and args.save_input_snapshot.is_symlink():
                    raise DashboardBlockedError(f'Cannot save to symbolic link {args.save_input_snapshot}')
                if args.save_input_snapshot is not None and args.save_input_snapshot.exists():
                    raise DashboardBlockedError('Input snapshot file already exists. Choose a new file.')
                if args.input_snapshot is not None:
                    if not args.input_snapshot.is_file() or args.input_snapshot.is_symlink():
                        raise DashboardBlockedError(f'Expected a regular input file: {args.input_snapshot}')
                    fresh_inputs = load_input_snapshot(args.input_snapshot, args.year)
                elif not args.fresh and any(
                    (path := _resolve_checkpoint_path(checkpoint_root, profile)).exists()
                    or path.is_symlink()
                    for profile in profiles
                ):
                    raise DashboardBlockedError(
                        'A saved draft exists. Use --resume or --input-snapshot to resume offline '
                        'or --fresh to fetch inputs for a new draft.'
                    )
                else:
                    fresh_inputs = load_fresh_inputs(args.year)
            except Exception as exc:
                blocked_error = f'{type(exc).__name__}: {exc}'
                if args.input_snapshot is not None:
                    blocked_details = {'source': 'local input snapshot', 'external_dependency': False}
                else:
                    blocked_details = _source_failure_details(exc)
            else:
                try:
                    for profile in profiles:
                        build_draft_board(fresh_inputs.players, profile)
                except SemanticInputError as exc:
                    blocked_error = f'{type(exc).__name__}: {exc}'
                    blocked_details = {
                        'source': 'local league profile scoring configuration',
                        'failure_mode': str(exc),
                        'external_dependency': False,
                        'pipeline_dependencies': [
                            'replacement levels',
                            'recommendations',
                            'dashboard payload',
                        ],
                        'resolution': (
                            'supply scoring rules compatible with the current '
                            'public projection statistic IDs'
                        ),
                    }
                if blocked_error is None and args.save_input_snapshot is not None:
                    try:
                        fresh_inputs = save_input_snapshot(args.save_input_snapshot, fresh_inputs, args.year)
                    except (OSError, ValueError, SemanticInputError) as exc:
                        blocked_error = f'Could not save local input snapshot: {exc}'
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_root = output_root / f'{timestamp}-{uuid4().hex}'
    service = DashboardService(
        fresh_inputs,
        profiles if profile_error is None else [],
        project_root=root,
        season=args.year,
        snapshot_path=args.input_snapshot or args.save_input_snapshot,
        recording_id=identity if automatic else None,
        run_root=run_root,
        code_revision=revision,
        offline=args.input_snapshot is not None,
        can_save_draft=args.input_snapshot is not None or args.save_input_snapshot is not None,
        checkpoint_root=checkpoint_root,
        blocked_error=blocked_error,
        blocked_details=blocked_details,
    )
    if automatic:
        try:
            if blocked_error:
                raise DashboardBlockedError(blocked_error)
            for profile in profiles:
                key = profile.profile_id
                payload = service.handle_board({'profile_id': key})
                expected = 'new' if args.record else 'recovered'
                if payload['persistence']['status'] != expected:
                    raise DashboardBlockedError(f'Expected {expected} state for {key}')
                if args.record:
                    service._write_checkpoint(profile, service._state[key], payload)
        except (DashboardBlockedError, OSError, ValueError) as exc:
            print(f'Blocked: {exc}. Inputs: {package}. Drafts: {checkpoint_root}. '
                  'Restore the matching inputs, profile, code and checkpoints before --resume. '
                  'Back up interrupted recordings before starting again.')
            return 2
        operation = 'Recording' if args.record else 'Resuming offline'
        print(f'{operation}: {package}')
    if service.can_save_draft:
        print(f'Draft state: {checkpoint_root}. Private exports: {run_root}')
    return serve_dashboard(service, port=args.port, open_browser=not args.no_browser)


if __name__ == '__main__':
    raise SystemExit(main())
