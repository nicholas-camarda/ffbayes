# Check league rules before the draft

From the project root, run the example against the synthetic ESPN settings.

```bash
ffbayes check-league --profile config/leagues/example_2026.json \
  --rules examples/espn_settings_synthetic.json
```

For your league, supply your local profile and a local ESPN football settings
JSON that you are authorized to use. Keep both files private. The command reads
the two files and prints a comparison. It makes no network requests and writes
no files. The example uses synthetic settings throughout.

## Compared fields

| ESPN JSON field | Comparison |
| --- | --- |
| `seasonId`, `settings.size` | Season and team count |
| `settings.draftSettings.type` | Explicit `SNAKE`. Other values require manual confirmation. |
| `settings.rosterSettings.lineupSlotCounts` | Counts for QB (0), RB (2), WR (4), TE (6), DST (16), K (17), bench (20), IR (21), and RB/WR/TE FLEX (23). Active starter slots include an eligibility check against these slot definitions. |
| `settings.scoringSettings.scoringItems` | Linear base weights from `statId` and `points`. Supported IDs are 3, 4, 20 (passing interceptions), 24, 25, 42, 43, 53, 72 (lost fumbles), 74, 76, 77, 79, 80, 82, 85, 86, 88, 89–99, 101–105, and 121–125. |
| `pointsOverrides` in a scoring item | Optional effective scoring by primary position ID. IDs are QB (1), RB (2), WR (3), TE (4), K (5), and DST (16). A position without an override inherits its base weight. |

The report requires an explicit ESPN count for each supported slot and an
explicit base weight for each supported stat present in either file, including
both turnover stats. An omitted profile weight contributes zero before any
position override, as it does in the draft engine. An explicit ESPN zero
therefore matches an omitted profile weight, and the report shows the omission.
An omitted ESPN weight or count is unverified. A redundant override can match
the same effective weight inherited from the other file's base weight.

## Read the result

- **Exit 0** means the supported fields agree in the supplied files.
- **Exit 1** means a difference or unverified field needs review. Obtain the
  missing settings or confirm the flagged rule on ESPN, then review any
  profile changes before rerunning the check.
- **Exit 2** means invalid input, such as an unreadable file, invalid values,
  malformed JSON, duplicate JSON object keys, or a repeated file flag. Supply
  one valid local file per flag and run the check again. Repeated scoring stat
  IDs are flagged as unverified.

An active slot or stat outside the table requires manual verification. Also
check bonus and threshold points, nonstandard scoring modes, unfamiliar scoring
options, draft pick order, waiver rules, tie-breakers, and other platform
settings. The command recognizes `H2H_POINTS` when a scoring mode is supplied.
The current example establishes the behavior of the comparison with synthetic
settings. Verification against actual league settings is pending an authorized
local copy.
