# Dashboard operator guide

This is the user-facing guide for a draft-day board. The repository is
league-agnostic: the checked-in example profile is a template, and each user
keeps their own league rules in an ignored local profile.

[Setup](#first-time-setup) · [Rehearsal](#rehearse-before-draft-day) · [Live picks](#draft-day-workflow) · [Recovery](#resume-offline-or-start-with-updated-inputs) · [Export](#run-artifacts)

## First-time setup

1. Copy `config/leagues/example_2026.json` to
   `config/leagues/my-league.local.json`.
2. Edit the copy to match the league: team count, scoring, roster slots,
   FLEX eligibility, bench/IR slots, and snake-draft settings.
3. Leave `draft_slot` as `null` if the draft order is not known yet.
4. Confirm the profile ID and season. Local `*.local.json` profiles are discovered
   automatically. Use `--profile path/to/profile.json` when an explicit profile
   list is preferred.

The `.local.json` suffix is ignored by Git, so private league names and rules
are not part of the public repository.

## Rehearse before draft day

Try the [two-pick walkthrough](DEMO.md#pick-1) first. Then test your own league in read-only preview with both public sources reachable. For an installed wheel, include the project root and profile shown in [installed setup](#installed-setup-and-season-rollover).

Before recording, compare the league on the platform with your profile. The [offline league rules check](LEAGUE_RULES_CHECK.md#read-the-result) reads an authorized local settings file. Exit 0 covers only supported fields. Resolve differences or unverified fields (1) and invalid files (2) before relying on the board. Confirm draft order, scoring overrides, bonuses, FLEX eligibility, bench, IR and waiver rules by hand. The example omits offensive turnover penalties. Check interceptions and lost fumbles.

## Preview and start a draft

```bash
ffbayes dashboard --year 2026 --project-root .
```

The command opens a read-only preview using the public 2026 inputs. You can
inspect the board and switch leagues without writing any files. To record a draft,
use `--record` only if permitted to retain the inputs. Alternatively choose
a new file in an existing local directory with the explicit option below.

```bash
mkdir -p runtime/draft_inputs
ffbayes dashboard --year 2026 --project-root . \
  --profile config/leagues/my-league.local.json \
  --save-input-snapshot runtime/draft_inputs/my-draft.json
```

The dashboard validates the player universe, projections, ADP, replacement depth,
and league profiles before opening. In a source checkout, scoring code must match its Git revision. Keep the input file with the draft for offline
replay.

## Installed setup and season rollover

Outside the demo, a wheel needs an existing writable project directory and your own league
configuration. Put the configured profile at
`config/leagues/my-league.local.json` inside that directory. Run these from
the directory, one session at a time. Omit the last flag for a read-only preview.

```bash
ffbayes dashboard --year 2026 --project-root . --profile config/leagues/my-league.local.json --record
ffbayes dashboard --year 2026 --project-root . --profile config/leagues/my-league.local.json --resume
```

From elsewhere use absolute paths. Relative command-line paths use the working
directory. Without an explicit root, source installs use the main checkout for
configuration and runtime, including when launched from a linked checkout.
A wheel identifies the installed Python source and live dashboard HTML, CSS and
JavaScript by digest. A checkout verifies
the running package against its own Git commit. Preserve the original version
and installation type for replay.

After starting with `--record`, stop the server with Ctrl+C, run the matching `--resume` command and check the league, slot, clock and roster before the first live pick. Replay keeps the original projections.

Use the same profile IDs and files on restart. The automatic input filename
depends on the season and sorted set of profile IDs. Each league gets an
initial checkpoint even before pick one. Automatic recovery checks the
original input bytes and the full profile set against each checkpoint and
the saved recommendation digest. Even a whitespace change blocks replay.
A separate recording for a subset cannot complete an interrupted setup.
Use `--input-snapshot` with the original file and code for older explicit
saves that lack automatic recording metadata. If recording stops midway, close all
sessions and back up the input file and all matching checkpoints. Restore the
complete set before resuming. If no complete set exists, inspect the preserved
files and move the incomplete set aside before recording again. Never substitute
a newer input file. Restore owner-only permissions on private files (600)
and directories (700) if needed.

For 2027, keep the original profile, create a separate profile with season
2027, verify its league rules and select it explicitly with `--profile`.
Use `--year 2027` for preview, recording and resume. The same source and
coverage checks apply. Synthetic tests exercise the season contract. Live
availability depends on both providers. A mixed-season profile list blocks
startup. Use a separate project directory for a second independent draft
with the same season and league IDs.

## Draft-day workflow

1. Select your league. Open **League & clock** to check its settings, or
   choose **Set my slot**. Enter your slot and press **Sync clock**. The
   overall draft always starts at 1 unless you are joining late.
2. Read **Best fit** for the roster recommendation. **If you wait** estimates
   the chance the player is still available at your next pick. This is a
   market-based estimate. **Can wait** starts at 35%, below even odds.
   With **Back-to-back picks** (for example, picks 20 and 21 in slot 1
   of a ten-team snake draft), you pick again before any opponent.
   The board skips the estimate and updates roster fit after you pick.
   Open starter counts show one legal arrangement of your players, filling
   dedicated positions before flexible spots when the same lineup fits both.
3. After a pick on the platform, search by name, team abbreviation or position.
   You can combine terms such as `NE DST`. **Taken** marks an opponent's pick.
   **Mine** adds the player to your roster. **Queue** only changes your watchlist.
   All three controls update the local board. They never send a pick.
4. Press **/** to focus search. If exactly one available player is the only
   match, **Enter** records Taken and **Shift + Enter** records Mine. With
   multiple matches, check team and position and select a row. **Esc** clears
   search and filters. Confirm the last recorded player and clock. To bypass
   the player rows, tab once from the list filter and press Enter.
5. For an ownership correction, find the recorded player and select the
   correct action. To replace the latest selection, choose **Undo last pick**.
   You can move within an unrecorded gap after the latest selection. Moving
   the clock back cannot erase a pick. When out of sync, compare the last
   selection with the platform and enter missing picks in order. Use **Sync clock**
   for the next overall number. Skipping numbers leaves those players available
   until recorded.
6. Expand **Why this pick & alternatives** or the analysis below the board for
   more detail. Open **League & clock** to save a private snapshot or start over.

If another tab changes the draft, reload before trying again. Confirm the
latest pick and roster before repeating an action. A rejected clock change
leaves your saved picks intact. **Draft complete** stops new selections.
You can still correct ownership, undo a pick or save a snapshot.

The board autosaves each clock change, queue update, selection, correction, and
undo. Reloading the browser keeps the running dashboard's saved state.

Each profile has independent draft state. Changing the selected league does not
carry over slot, pick, taken IDs, roster IDs, or queue IDs.

## Resume offline or start with updated inputs

After closing the dashboard, restart with the original input snapshot, local
profile and code revision.

```bash
ffbayes dashboard --year 2026 --project-root . \
  --profile config/leagues/my-league.local.json \
  --input-snapshot runtime/draft_inputs/my-draft.json
```

Offline replay validates both sources and their manifests, reconstructs the
player pool and checks coverage as of the recorded fetch. It applies the saved
ordered picks and verifies the recomputed rankings and recommendation. The
board shows **Offline replay**. If a file is missing or different, restore the
original copy and rerun the command. After an interrupted save, reload the
last committed state, check the latest recorded pick, then retry any change
that the dashboard did not save.

If another dashboard changes the save, the next board request, action or
export hides stale advice. Stop editing in the other dashboard. Choose
**Reload saved draft** and check the clock and latest pick before retrying
anything. A browser refresh alone can still show the conflict. If the save
is missing or damaged, preserve any remaining files and restore a verified
copy before retrying. The dashboard does not poll while idle.

When league names match, the selector and **Start new draft** confirmation
show the profile ID before the name. If labels still match, the dashboard
numbers every option in list order and shows the same number in settings
and confirmation. Check the profile ID before archiving.

To fetch new inputs while a checkpoint exists, start with `--fresh` and
`--save-input-snapshot` pointing to a new file. Then confirm **Start new
draft** to archive the existing checkpoint and begin on the new inputs.
Keep the older input file and profile to replay the archived checkpoint.
To recover an archived draft, close the dashboard, preserve the active
checkpoint separately, and restore the archived file under its original
filename by removing the timestamp prefix. Checkpoints created before source-bound replay remain
on disk. Their picks can be inspected locally in the saved JSON, and they
require their original application version for historical operation.

## What the board checks before it opens

- Current-season, active, fantasy-relevant player IDs and positions.
- Sufficient projection depth for every configured position and replacement
  calculation.
- Fresh, complete ADP for the market universe; missing ADP is an error, not a
  50% availability guess.
- Explicit league settings and valid snake-draft bounds.
- Output/provenance digests that connect the board to the current inputs,
  profile, runtime state, and code revision.

**Data health** separates ADP completeness from concentration. For example,
289 of 290 eligible players at ADP 10.5 (99.7%) leaves little market
differentiation even with 100% coverage. A fully flat feed blocks the board.
Partial ties have no rejection threshold. Tied leaders show their shared
frequency. Blocked reports count only finite positive values toward the
most frequent ADP and keep all eligible players in the denominator.

ESPN `ownership.date` is an update proxy. It cannot establish when ADP was
published. Fresh collection and offline replay require updates at or before
the player fetch, followed by the roster fetch at the same instant or later.
Age is measured at roster fetch, including during replay.

If **Blocked** names ESPN or nflverse, check connectivity, season and the reported
field. Retry fresh preview once the source is available. During a recorded
draft, resume with the matching original package and verify the last pick.
If you lack a verified save, track picks on the platform until the source
recovers, then enter missed picks in order. A new fetch can change rankings.

## Run artifacts

**Save private snapshot** reports the exact board JSON under
`runtime/exports/dashboard_2026/<run>/snapshots/` for 2026. Open
`summary.txt` in the directory beside it with the same base name. The
summary shows the current pick during the draft and **Draft complete** after
the final pick. The JSON keeps the numeric clock for replay. The directory
also contains coverage diagnostics, the provenance manifest and
replay evidence. Only exports with the final board JSON are complete.
Earlier exports under `runtime/runs/dashboard_2026/` stay in place.
Keep source packages separately for offline recovery. Share only synthetic
examples.

New checkpoints use `runtime/draft_state/draft-<season>-<profile ID digest>.json`.
The digest distinguishes IDs that differ only in case or punctuation. Existing
`<season>-<sanitized profile ID>.json` saves stay in place. **Start new draft**
keeps the previous file in `runtime/draft_state/archive/`.

If ownership is unclear or two files match, close the dashboard and back up
the whole directory. Check the season and exact `profile_id` inside each save
against the original profile. Move conflicting files outside the directory
before reopening. If an older file is unreadable, preserve it separately and
restore a verified copy. Reload open tabs after every dashboard restart.

## Related documentation

- [Methods](METRIC_REFERENCE.md#scoring) — definitions and worked examples.
- [Data lineage and paths](DATA_LINEAGE_AND_PATHS.md) — sources and provenance.
- [Output examples](OUTPUT_EXAMPLES.md) — payload fields and snapshot shape.
- [Technical deep dive](TECHNICAL_DEEP_DIVE.md) — implemented calculation flow.
