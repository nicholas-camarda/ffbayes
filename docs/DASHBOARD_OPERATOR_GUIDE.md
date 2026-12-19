# Dashboard operator guide

This is the user-facing guide for a draft-day board. The repository is
league-agnostic: the checked-in example profile is a template, and each user
keeps their own league rules in an ignored local profile.

## Preview and start a draft

```bash
ffbayes dashboard --year 2026
```

The command opens a read-only preview using the public 2026 inputs. You can
inspect the board and switch leagues without writing any files. To record a draft,
explicitly save a local copy of the permitted source inputs. Choose a new file
in an existing local directory.

```bash
mkdir -p runtime/draft_inputs
ffbayes dashboard --year 2026 \
  --profile config/leagues/my-league.local.json \
  --save-input-snapshot runtime/draft_inputs/my-draft.json
```

The dashboard validates the player universe, projections, ADP, replacement depth,
and league profiles before opening. It uses the checked-out scoring code, which
must match its Git revision. Keep the input file with the draft for offline
replay.

## First-time setup

1. Copy `config/leagues/example_2026.json` to
   `config/leagues/my-league.local.json`.
2. Edit the copy to match the league: team count, scoring, roster slots,
   FLEX eligibility, bench/IR slots, and snake-draft settings.
3. Leave `draft_slot` as `null` if the draft order is not known yet.
4. Start the draft using the command above. Local `*.local.json` profiles are discovered
   automatically. Use `--profile path/to/profile.json` when an explicit profile
   list is preferred.

The `.local.json` suffix is ignored by Git, so private league names and rules
are not part of the public repository.

## Draft-day workflow

1. Select your league. Open **League & clock** to check its settings, or
   choose **Set my slot**. Enter your slot and press **Sync clock**. The
   overall draft always starts at 1 unless you are joining late.
2. Read **Best fit** for the roster recommendation. **If you wait** estimates
   the chance the player is still available at your next pick. This is a
   market-based estimate. The board gives no guarantee a player will last.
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
   the clock back cannot erase a pick.
6. Expand **Why this pick & alternatives** or the analysis below the board for
   more detail. Open **League & clock** to save a private snapshot or start over.

If another tab changes the draft, reload before trying again. Confirm the
latest pick and roster before repeating an action. A rejected clock change
leaves your saved picks intact. **Draft complete** stops new selections.
You can still correct ownership, undo a pick or save a snapshot.

The board autosaves each clock change, queue update, selection, correction, and
undo. Reloading the browser keeps the running dashboard's saved state.

Before the draft, compare your local profile with the league settings on the
platform. The [offline league rules check](LEAGUE_RULES_CHECK.md) can compare
supported fields against an authorized local copy. Check scoring weights,
team count, snake order, starter and FLEX slots, bench, IR and waiver rules.
The example has no offensive turnover
penalties. Verify how your league scores interceptions and lost fumbles
before using it. Check injuries and late news separately.

Each profile has independent draft state. Changing the selected league does not
carry over slot, pick, taken IDs, roster IDs, or queue IDs.

## Resume offline or start with updated inputs

After closing the dashboard, restart with the original input snapshot, local
profile and code revision.

```bash
ffbayes dashboard --year 2026 \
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

If a required source or check fails, the page shows a blocked state. Loading an
older source snapshot requires the explicit offline command.

## Run artifacts

**Save private snapshot** writes under
`runtime/runs/dashboard_2026/<timestamp>/snapshots/`. The file includes
league settings, draft state, board results, coverage, source manifests and
digests. Keep it local. The input snapshot lives at the path supplied on the
command line and contains source data and manifests. Keep any sharing to
synthetic examples.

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

- [Metric reference](METRIC_REFERENCE.md) — definitions and equations.
- [Data lineage and paths](DATA_LINEAGE_AND_PATHS.md) — sources and provenance.
- [Output examples](OUTPUT_EXAMPLES.md) — payload fields and snapshot shape.
- [Technical deep dive](TECHNICAL_DEEP_DIVE.md) — implemented calculation flow.
