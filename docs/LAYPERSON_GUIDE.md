# Plain-language guide

FFBayes is a draft-day assistant. It combines current public projections, your
league's scoring and roster rules, and market ADP to answer two practical
questions: who is valuable for this league, and who is likely to still be there
at your next pick?

## Use it

[Try the synthetic demo](DEMO.md#pick-1) or [record a real draft](DASHBOARD_OPERATOR_GUIDE.md#installed-setup-and-season-rollover). Fresh preview is read-only.

Select your local league profile, enter your draft slot and current overall
pick, then update Taken/Mine/Queue as the draft moves. If the slot is unknown,
the board still shows league-adjusted value but waits to make a next-pick
recommendation.

## What the numbers mean

- **Projected points**: the player's expected stat line converted with your
  scoring settings.
- **Replacement level**: the score of the last realistic player needed at that
  position after starters, FLEX slots, and bench demand are counted.
- **VOR**: projected points above that replacement score.
- **Scarcity**: how quickly projected value drops around the roster demand.
- **ADP**: where the current market is drafting the player.
- **Availability**: the modeled chance the player survives to your next pick.
- **Recommendation**: timing advice for an eligible choice or the player’s
  roster status.

## If you do not follow football closely

Use the dashboard in this order:

1. Start with **Best fit**. It is the board's default answer for this
   league and this pick.
2. Use **Timing frontier** to judge the risk of waiting. **Draft now** means
   estimated availability is below 35%. **Can wait** starts at 35%, well
   below even odds. This rule of thumb uses average draft position and
   ignores how long the player has already stayed available.
   **Back-to-back picks** means you own both picks, as at 10 and 11 in
   slot 10 of a ten-team snake draft. If you choose someone else at 10,
   no opponent can take this player before 11. Check roster fit again
   after the first pick.
3. Use **Positional cliffs** to choose between positions. A long bar means a
   large gap separates two remaining players. Check where the drop occurs.
4. Treat **Market vs model** as a question, not a command. The model is this
   league's scoring and roster math. The market is where public drafters are
   currently taking players (ADP, or average draft position). Close markers
   mean the two signals agree. A wide gap means check the recommendation,
   timing, and any real-world news you know about; do not blindly follow one
   side.

If the panel says `Validated`, the required inputs passed the data checks. You
do not need to read the technical provenance during a draft.

## Keep the right expectations

The board is a structured way to make a pick under uncertainty, not a promise
about the season. A high rank is not a causal claim that drafting a player
guarantees a win. A blocked metric means the required input was not reliable
enough to calculate it; it is not a hidden zero.

For equations and validation details, see the [metric reference](METRIC_REFERENCE.md)
and [technical deep dive](TECHNICAL_DEEP_DIVE.md).
