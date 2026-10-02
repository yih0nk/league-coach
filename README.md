# League Coach

An LLM jungle coach for League of Legends. It reviews **your** game against a
benchmark of what good looks like and returns ranked, timestamped
"fix this next" feedback — cheaper than a human coach, more specific than a
stats dashboard.

**v1 scope:** jungle only, Jax first.

## How it works

A review is a strict pipeline. The analyzer is a **pure function** — no I/O — and
the LLM sees only the structured leak report it produces, never the raw timeline,
so it cannot invent events.

```
Riot Match-V5 ──▶ analyze (pure) ──▶ benchmark diff ──▶ Claude narration
```

## Crates

| Crate | Role |
|-------|------|
| `ingest` | Typed Riot API client + Match-V5 / Account-V1 DTOs |
| `analyzer` | Pure `(match, timeline, benchmark) -> LeakReport` |
| `cli` | Wires fetch → analyze → narrate; prints the review |

## Usage

Set keys in a local `.env` (auto-loaded) or the environment:

```bash
RIOT_API_KEY=RGAPI-...        # required, https://developer.riotgames.com (24h dev key)
ANTHROPIC_API_KEY=sk-ant-...  # optional, enables the coached review
```

```bash
cargo run -p cli -- "GameName#TAG"          # review your most recent game
cargo run -p cli -- "GameName#TAG" 3        # review the 4th most recent
cargo run -p cli -- "GameName#TAG" --list   # list last 20 games with indexes
cargo run -p cli -- "GameName#TAG" 3 --json # print the leak report as JSON
```

## What it analyzes

Jungle-focused extractors over the Match-V5 timeline:

- **Deaths** — timestamped, tagged by map side and whether they happened in a teamfight
- **Gank ledger** — solo/duo picks, separated from teamfights (which need casualties on both teams)
- **Objective control** — dragon/herald/baron taken or lost, and whether you were there to contest (presence-based; wards carry no coordinates in Match-V5)
- **Missed ganks** — enemy laners overextended onto your side while you were near, with no kill following
- **Pathing** — starting side and an approximate early route, confidence-labelled
- **Jax item/skill timing** — Sheen/Trinity timing, boots-before-Sheen, W-max-first
- **Benchmark diffs** — deaths, CS@10, kill participation, wards placed vs a rank×champ bucket (direction-aware `deviation × outcome_weight`)
- **Jungle matchup** — gold differential vs the enemy jungler at 15:00
- **Vision** — wards placed / cleared / control
- **Scorecard** — headline stats (KDA, KP, CS@10, wards, jungle gold diff)

The benchmark is a hand-seeded Bronze-Jax bucket for now; real percentiles come
from the offline builder (M4). The analyzer is a pure function — the LLM sees
only the structured leak report, never the raw timeline.
