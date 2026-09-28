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

```bash
export RIOT_API_KEY=RGAPI-...        # required, https://developer.riotgames.com
export ANTHROPIC_API_KEY=sk-ant-...  # optional, enables the coached review
cargo run -p cli -- "GameName#TAG"   # reviews your most recent game
cargo run -p cli -- "GameName#TAG" 3 # reviews the 4th most recent
```

Day-1 analysis covers deaths, gank participation, and a hand-seeded Bronze-Jax
benchmark diff (deaths, CS@10). Real percentiles and the rest of the extractors
land across the sprint.
