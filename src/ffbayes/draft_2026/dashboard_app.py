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

from ffbayes.draft_2026.browser_assets import load_assets
from ffbayes.draft_2026.browser_assets import render_dashboard as _dashboard_html
from ffbayes.draft_2026.decision.lineup import optimize_lineup
from ffbayes.draft_2026.draft_state import DraftAction, DraftState
from ffbayes.draft_2026.engine import PositionDepthError, build_draft_board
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
from ffbayes.draft_2026.sources import SemanticInputError, adp_summary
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
        browser_assets: Mapping[str, bytes] | None = None,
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
        self.html = _dashboard_html(self.season, demo=demo, assets=browser_assets)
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
            'adp_summary': adp_summary(self.fresh_inputs.players),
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
                self._send(200, service.html, 'text/html')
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

        assets = load_assets()
        inputs, profile = demo_inputs()
        with ExitStack() as session:
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGHUP, signal.SIGTERM):
                    previous = signal.signal(signum, signal.default_int_handler)
                    session.callback(signal.signal, signum, previous)
            root = Path(session.enter_context(tempfile.TemporaryDirectory(prefix='ffbayes-demo-')))
            service = DashboardService(
                inputs, [profile], project_root=root, run_root=root / 'exports',
                code_revision=_git_revision(root, browser_assets=assets), demo=True,
                browser_assets=assets,
            )
            print('Synthetic demo. Closing the tab keeps the server running. Ctrl+C clears picks and exports.')
            return serve_dashboard(service, port=args.port, open_browser=not args.no_browser)
    if args.year is None:
        parser.error('--year is required outside the demo')
    if args.input_snapshot is not None and args.save_input_snapshot is not None:
        parser.error('--save-input-snapshot requires a fresh run')
    assets = load_assets()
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
                revision = _git_revision(root, require_clean=True, browser_assets=assets)
                if automatic:
                    check_directory(package.parent)
                    for profile in profiles:
                        checkpoint = _resolve_checkpoint_path(checkpoint_root, profile)
                        if args.record and checkpoint.exists():
                            raise DashboardBlockedError(f'Saved draft at {checkpoint}. Use --resume.')
                        if args.resume:
                            _require_private_file(checkpoint)
                    if args.resume:
                        _require_private_file(package)
                if args.record:
                    check_directory(output_root)
                elif args.input_snapshot or args.save_input_snapshot:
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
                    depth_error = isinstance(exc, PositionDepthError)
                    blocked_details = {
                        'source': 'position depth and league demand' if depth_error
                        else 'local league profile scoring configuration',
                        'failure_mode': str(exc),
                        'external_dependency': False,
                        'pipeline_dependencies': [
                            'replacement levels',
                            'recommendations',
                            'dashboard payload',
                        ],
                        'resolution': (
                            'check player depth, ADP distribution and configured roster demand'
                            if depth_error else
                            'supply scoring rules compatible with the current '
                            'public projection statistic IDs'
                        ),
                    }
                if blocked_error is None and args.save_input_snapshot is not None:
                    try:
                        if args.record:
                            private_directory(package.parent)
                            private_directory(checkpoint_root)
                            private_directory(output_root)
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
        browser_assets=assets,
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
