# Dashboard operator guide

This is the user-facing guide for a draft-day board. The repository is
league-agnostic: the checked-in example profile is a template, and each user
keeps their own league rules in an ignored local profile.

## One command

```bash
ffbayes dashboard --year 2026
```

To load only the profile you copied during setup, run the following command.

```bash
ffbayes dashboard --year 2026 \
  --profile config/leagues/my-league.local.json
```

The command fetches the public 2026 inputs, validates the player universe,
projections, ADP, replacement depth, and league profiles, then opens a local
dashboard. It does not require a fantasy-platform account, password, or
private-league connection.

## First-time setup

1. Copy `config/leagues/example_2026.json` to
   `config/leagues/my-league.local.json`.
2. Edit the copy to match the league: team count, scoring, roster slots,
   FLEX eligibility, bench/IR slots, and snake-draft settings.
3. Leave `draft_slot` as `null` if the draft order is not known yet.
4. Run the command above. Local `*.local.json` profiles are discovered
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
   more detail. Open **League & clock** to export a snapshot or start over.

If another tab changes the draft, reload before trying again. Confirm the
latest pick and roster before repeating an action. A rejected clock change
leaves your saved picks intact. **Draft complete** stops new selections.
You can still correct ownership, undo a pick or save a snapshot.

The board autosaves each clock change, queue update, selection, correction, and
undo to a season/profile checkpoint outside the timestamped run directory. A
browser refresh or Python restart recovers that checkpoint after the fresh
inputs validate. The page shows the recovery/save status. **Start new draft**
requires confirmation and archives the previous checkpoint before creating a
clean one.

Before the draft, compare your local profile with the league settings on the
platform. The [offline league rules check](LEAGUE_RULES_CHECK.md) can compare
supported fields against an authorized local copy. Check scoring weights,
team count, snake order, starter and FLEX slots, bench, IR and waiver rules.
The example has no offensive turnover
penalties. Verify how your league scores interceptions and lost fumbles
before using it. Check injuries and late news separately.

Each profile has independent draft state. Changing the selected league does not
carry over slot, pick, taken IDs, roster IDs, or queue IDs.

## What the board checks before it opens

- Current-season, active, fantasy-relevant player IDs and positions.
- Sufficient projection depth for every configured position and replacement
  calculation.
- Fresh, complete ADP for the market universe; missing ADP is an error, not a
  50% availability guess.
- Explicit league settings and valid snake-draft bounds.
- Output/provenance digests that connect the board to the current inputs,
  profile, runtime state, and code revision.

If a required source or check fails, the page shows a blocked state and does
not present a board from an older run.

## Run artifacts

Run-scoped material is written under
`runtime/runs/dashboard_2026/<timestamp>/`. Exported snapshots are under that
run's `snapshots/` directory and contain the profile, runtime state, board,
coverage report, source manifests, timestamps, and SHA-256 digests.

The active draft checkpoint is stored separately under
`runtime/draft_state/<season>-<profile_id>.json`; prior checkpoints archived by
**Start new draft** are kept in `runtime/draft_state/archive/`.

## Related documentation

- [Metric reference](METRIC_REFERENCE.md) — definitions and equations.
- [Data lineage and paths](DATA_LINEAGE_AND_PATHS.md) — sources and provenance.
- [Output examples](OUTPUT_EXAMPLES.md) — payload fields and snapshot shape.
- [Technical deep dive](TECHNICAL_DEEP_DIVE.md) — implemented calculation flow.
