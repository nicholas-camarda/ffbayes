# FFBayes

FFBayes is a local fantasy football board for snake drafts. When another manager takes your top running back, see who fits your roster next and how risky it is to wait a round.

![Pick 2 with Ari Vale taken, Bo Birch ranked first and Cal Lake second](docs/demo/desktop.png)

*In this synthetic draft, Bo Birch is the best fit at pick 2 and has an estimated 1% chance of lasting to pick 19.*

[Walk through the first two picks on desktop and phone](docs/DEMO.md#pick-1) before installing.

## Requirements

Use Python 3.10 or later, pip and a modern browser on macOS or Linux. The demo runs offline after installation with a built-in league and fictional players. You need no account or league files.

## Install and first run

Open a terminal in a fresh copy of this repository with a virtual environment active.

```bash
python -m pip install .
ffbayes dashboard --demo
```

Within a few seconds of launch, look for **Synthetic demo** and **Pick 1** in your browser. If the tab stays closed, open the local URL printed in the terminal.

Closing the tab leaves the server running. **Press Ctrl+C in the terminal to stop it and erase the demo picks and exports.**

## On the clock

- Search for a player. Choose **Taken** for an opponent or **Mine** for yourself. **Queue** keeps a shortlist without advancing the clock.
- Compare **Best fit** with **If you wait**. A player can lead your rankings and still be likely to reach your next turn.
- For a real draft, [verify your league and rehearse recovery](docs/DASHBOARD_OPERATOR_GUIDE.md#first-time-setup) before recording picks.

## Limits

- Record each selection yourself. FFBayes neither submits picks nor syncs with a fantasy platform.
- A fresh board requires valid ESPN projections and average draft position (ADP) plus the matching nflverse roster. Missing or stale inputs can block startup. Check injuries and late news separately.
- Rankings use projections and roster rules. Timing uses an uncalibrated ADP estimate. **Can wait** starts at 35%, below even odds. See the [worked examples and output map](docs/METRIC_REFERENCE.md#scoring).

## Development and testing

The [test suite on GitHub Actions](https://github.com/nicholas-camarda/ffbayes/actions/workflows/test-suite.yml) runs Python checks and Chromium draft interactions. [Run the checks locally](docs/#development-checks) or explore the [guide map](docs/#guide-map).

## License and contact

[MIT License](LICENSE) · [Questions and bug reports](https://github.com/nicholas-camarda/ffbayes/issues). Use synthetic examples and keep league files private.
