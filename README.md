# Undervisited Radar

![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wandy90/undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wandy90/undervisited-radar/reward.svg)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): a program that reads one snapshot of game records and ranks the new titles under 25,000 visits most likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

`main.py` (Python 3, standard library only) reads `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`:

- **Per-game breakout probabilities.** Two gradient-boosted tree ensembles
  (their fitted trees are embedded in `main.py` as data) score every eligible
  game: one trained on simulated weeks from a snapshot simulator built to
  mirror the process described in the bounty rules, one trained on the 12
  public practice snapshots; the entry averages the two probabilities
  (0.3 / 0.7). Features come from the game's 14 daily counts (recent level,
  log-growth slope, spike shape, peak position), its favorites share and
  average session length (staying-power proxies), how far it still has to
  climb, growth projections at shrunk rates, and week-level platform features.
- **Week-kind estimate.** A small logistic model reads the platform's drift
  (established games included) and the eligible games' growth breadth to
  estimate whether the week is quiet, normal, viral, or one where nothing
  breaks out.
- **How many picks.** The number of picks maximizes the expected contest
  score: the breakout count is modeled as Poisson-binomial over the games'
  probabilities, reweighted by each week kind's known breakout range. When a
  week looks like a no-breakout week, the maximizing answer is an empty list -
  the only answer that scores on such a week.

The program is deterministic (the grader runs it twice and compares bytes),
uses no network, and runs a snapshot in a fraction of the 2-second cap.
