# Rehearse the first two picks

You have slot 2 in a ten-team, half-PPR snake draft. These screenshots follow the built-in synthetic league on the same board you use on draft day. Read along here or [launch the demo](../#install-and-first-run) to try the controls.

## Pick 1

The first manager takes **Ari Vale**, your top-ranked running back. Type his name into search and choose **Taken** on his row. Check the last pick beside **Undo last pick**. The clock moves to 2 and **Best fit** changes to **Bo Birch**.

![Desktop board with Bo Birch and Cal Lake at the top of the player list](demo/desktop.png)

*With Vale gone, the synthetic board puts Birch just ahead of receiver Cal Lake in value over replacement, 166.7 to 166.4.*

## Pick 2

1. **Compare alternatives.** Open **Why this pick & alternatives**. Lake is an option if you prefer a receiver. **Queue** adds a reminder while you decide.
2. **Check the return trip.** The order reverses in round two. You pick again at 19. Birch typically goes around pick 4 in this example, so **If you wait** shows just 1%. **Draft now** flags the risk of waiting for that player. It can appear on several rows.
3. **Record and correct.** Suppose you picked Birch but clicked **Taken** by mistake. Search for Bo Birch again, then select **Mine** on his row. Check that pick 2 says **Mine**, the clock stays at 3 and one starting RB slot is left. For the wrong player entirely, use **Undo last pick** and enter the correct selection.

![Phone view showing Bo Birch recorded as Mine at pick 2, one RB opening and Wes North as best fit](demo/phone.png)

*After the correction, synthetic quarterback Wes North leads on roster fit, but an 80% estimate at pick 19 suggests you may be able to wait.*

## Finish the rehearsal

Open **League & clock** and select **Save private snapshot**. Follow the displayed path to the board JSON and open `summary.txt` in the folder with the same base name. Check the pick order and ownership. Refresh the browser to see that picks survive a reload.

Closing the tab keeps the session alive. Press **Ctrl+C** in the terminal to remove the temporary draft and exports. Relaunching starts at pick 1. For a draft you need to keep, follow the [draft-day guide](DASHBOARD_OPERATOR_GUIDE.md#first-time-setup).
