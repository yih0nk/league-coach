//! Pure analysis: `(match, timeline, benchmark) -> LeakReport`.
//!
//! No I/O, no network — deterministic and unit-testable. This same function is
//! reused by the offline benchmark builder, which is what keeps the
//! "you vs benchmark" comparison apples-to-apples.

use ingest::{Match, Position, Timeline};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The structured output handed to the narration layer. The LLM sees only this
/// — never the raw timeline — so it cannot invent events.
#[derive(Debug, Serialize)]
pub struct LeakReport {
    pub champion: String,
    pub role: String,
    pub win: bool,
    pub kda: String,
    /// Findings, sorted by `impact` descending.
    pub findings: Vec<Finding>,
}

#[derive(Debug, Serialize)]
pub struct Finding {
    /// `death` | `gank` | `benchmark`.
    pub category: String,
    /// Higher = costlier. Event notes carry 0.0 (context, not a ranked leak).
    pub impact: f64,
    pub timestamp_ms: Option<i64>,
    pub summary: String,
}

/// Benchmark distribution for one rank × champion bucket. In Day 1 this is a
/// hand-seeded file; the offline builder replaces it with real percentiles.
#[derive(Debug, Deserialize)]
pub struct Benchmark {
    pub champion: String,
    pub rank: String,
    /// Riot `teamPosition` this bucket is for (e.g. `JUNGLE`).
    #[serde(default)]
    pub role: String,
    pub metrics: HashMap<String, MetricBench>,
}

#[derive(Debug, Deserialize)]
pub struct MetricBench {
    pub p50: f64,
    pub iqr: f64,
    pub lower_is_better: bool,
    pub outcome_weight: f64,
}

/// Analyze one game from the perspective of `our_puuid`.
pub fn analyze(
    our_puuid: &str,
    m: &Match,
    tl: &Timeline,
    bench: &Benchmark,
) -> anyhow::Result<LeakReport> {
    let me = m
        .info
        .participants
        .iter()
        .find(|p| p.puuid == our_puuid)
        .ok_or_else(|| anyhow::anyhow!("puuid {our_puuid} not found in match"))?;
    let my_id = me.participant_id;
    let my_team = me.team_id;

    // participantId -> (teamPosition, teamId)
    let by_id: HashMap<i64, (String, i64)> = m
        .info
        .participants
        .iter()
        .map(|p| (p.participant_id, (p.team_position.clone(), p.team_id)))
        .collect();

    let mut findings = Vec::new();
    extract_kills(&mut findings, tl, my_id, my_team, &by_id);

    // Benchmark diffs are only meaningful when the game matches the bucket
    // (champion + role). Otherwise the numbers are apples-to-oranges, so skip
    // them and say so rather than emitting garbage.
    if me.champion_name.eq_ignore_ascii_case(&bench.champion) && me.team_position == bench.role {
        extract_benchmark_diffs(&mut findings, me, tl, my_id, bench);
    } else {
        findings.push(Finding {
            category: "note".into(),
            impact: 0.0,
            timestamp_ms: None,
            summary: format!(
                "No benchmark for {} {} — event analysis only (benchmark bucket is {} {})",
                me.champion_name, me.team_position, bench.champion, bench.role
            ),
        });
    }

    findings.sort_by(|a, b| {
        b.impact
            .partial_cmp(&a.impact)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(LeakReport {
        champion: me.champion_name.clone(),
        role: me.team_position.clone(),
        win: me.win,
        kda: format!("{}/{}/{}", me.kills, me.deaths, me.assists),
        findings,
    })
}

/// Deaths (ground truth) and gank participation, from CHAMPION_KILL events.
fn extract_kills(
    findings: &mut Vec<Finding>,
    tl: &Timeline,
    my_id: i64,
    my_team: i64,
    by_id: &HashMap<i64, (String, i64)>,
) {
    for frame in &tl.info.frames {
        for e in &frame.events {
            if e.kind != "CHAMPION_KILL" {
                continue;
            }
            if e.victim_id == Some(my_id) {
                findings.push(Finding {
                    category: "death".into(),
                    impact: 1.0,
                    timestamp_ms: Some(e.timestamp),
                    summary: format!("Died at {}{}", clock(e.timestamp), pos_str(&e.position)),
                });
            }

            let participated = e.killer_id == Some(my_id)
                || e.assisting_participant_ids
                    .as_ref()
                    .is_some_and(|a| a.contains(&my_id));
            if participated {
                if let Some(vid) = e.victim_id {
                    if let Some((role, team)) = by_id.get(&vid) {
                        if *team != my_team && is_lane(role) {
                            findings.push(Finding {
                                category: "gank".into(),
                                impact: 0.0,
                                timestamp_ms: Some(e.timestamp),
                                summary: format!(
                                    "Gank kill in {} at {}",
                                    lane_name(role),
                                    clock(e.timestamp)
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Diff scalar metrics against the benchmark and emit ranked findings.
fn extract_benchmark_diffs(
    findings: &mut Vec<Finding>,
    me: &ingest::Participant,
    tl: &Timeline,
    my_id: i64,
    bench: &Benchmark,
) {
    diff_metric(
        findings,
        bench,
        "deaths",
        me.deaths as f64,
        format!("{} deaths", me.deaths),
    );
    if let Some(cs10) = cs_at(tl, my_id, 10) {
        diff_metric(
            findings,
            bench,
            "cs_at_10",
            cs10 as f64,
            format!("{cs10} CS at 10:00"),
        );
    }
}

fn diff_metric(
    findings: &mut Vec<Finding>,
    bench: &Benchmark,
    key: &str,
    value: f64,
    label: String,
) {
    let Some(mb) = bench.metrics.get(key) else {
        return;
    };
    // Positive deviation = below benchmark (bad), direction-aware.
    let deviation = if mb.lower_is_better {
        (value - mb.p50) / mb.iqr
    } else {
        (mb.p50 - value) / mb.iqr
    };
    let impact = deviation.max(0.0) * mb.outcome_weight;
    if impact > 0.15 {
        findings.push(Finding {
            category: "benchmark".into(),
            impact,
            timestamp_ms: None,
            summary: format!(
                "{label} — vs Bronze-Jax median {:.0} ({:+.1} IQR)",
                mb.p50,
                (value - mb.p50) / mb.iqr
            ),
        });
    }
}

/// CS (lane + jungle) at approximately `minute`, from the nearest frame.
fn cs_at(tl: &Timeline, id: i64, minute: i64) -> Option<i64> {
    let target = minute * 60_000;
    let frame = tl
        .info
        .frames
        .iter()
        .min_by_key(|f| (f.timestamp - target).abs())?;
    let pf = frame.participant_frames.get(&id.to_string())?;
    Some(pf.minions_killed + pf.jungle_minions_killed)
}

fn is_lane(role: &str) -> bool {
    matches!(role, "TOP" | "MIDDLE" | "BOTTOM" | "UTILITY")
}

fn lane_name(role: &str) -> &str {
    match role {
        "TOP" => "top lane",
        "MIDDLE" => "mid lane",
        "BOTTOM" => "bot lane",
        "UTILITY" => "bot lane (support)",
        _ => "lane",
    }
}

fn clock(ms: i64) -> String {
    format!("{}:{:02}", ms / 60_000, (ms % 60_000) / 1000)
}

fn pos_str(p: &Option<Position>) -> String {
    match p {
        Some(p) => format!(" (map {}, {})", p.x, p.y),
        None => String::new(),
    }
}
