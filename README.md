# Undervisited Radar

![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wandy90/undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wandy90/undervisited-radar/reward.svg)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Thousands of new Roblox games launch every week, and almost all of them stay tiny. A handful do not: they catch on, surge past a hundred thousand visits, and become the titles everyone is suddenly talking about. Undervisited Radar is built to spot those few early. Hand it a weekly snapshot of freshly published games — every one of them still under 25,000 visits — and it returns a ranked shortlist of the titles it judges most likely to cross 100,000 visits within the next 30 days. Just as importantly, when a week looks barren and nothing in it has the shape of a breakout, the program says so and prints an empty list rather than padding its answer with long shots.

## How it works

Each game in the snapshot is first turned into a compact feature profile. The signals that matter are how fast the game is growing, what share of its players favourite it, how long its play sessions run, and how old the game is, together with a set of derived measures built from those raw numbers. No single statistic separates future hits from the crowd, so the ranking itself is learned.

Two gradient-boosted tree ensembles score every candidate. One was trained on a large body of simulated weeks produced by a generative model written for this problem, which gives it broad coverage of the ways a small game can take off or stall. The other was trained directly on the competition's practice snapshots, grounding it in the real examples. Their outputs are blended into a single breakout probability per game.

A separate classifier reads the snapshot as a whole and estimates what kind of week it is — quiet, ordinary, explosive, or empty — because the right number of picks depends heavily on that context. A pick-count policy then decides how far down the ranked list to go: because the contest scoring credits each correct pick by its position but charges for every wrong one, the policy keeps adding titles only while the expected gain from one more pick outweighs that penalty risk, weighing the breakout-count distribution for the predicted week kind. That is what lets quiet weeks end in an honest empty list while busy weeks get a fuller ranking.

The entry was validated at 100/100 on the kit's public examples. It runs on the Python 3 standard library alone, is fully deterministic, and answers each snapshot in a fraction of the allowed time.

## License

MIT
