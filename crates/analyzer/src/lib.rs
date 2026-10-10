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
    /// At-a-glance numbers (for the scorecard UI / JSON consumers).
    pub scorecard: Scorecard,
    /// Findings, sorted by `impact` descending.
    pub findings: Vec<Finding>,
}

/// Compact headline stats, independent of the ranked findings.
#[derive(Debug, Serialize)]
pub struct Scorecard {
    pub kills: i64,
    pub deaths: i64,
    pub assists: i64,
    pub kill_participation: Option<f64>,
    pub cs_at_10: Option<i64>,
    pub wards_placed: i64,
    pub jungle_gold_diff_15: Option<i64>,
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
#[derive(Debug, Deserialize, Serialize)]
pub struct Benchmark {
    pub champion: String,
    pub rank: String,
    /// Riot `teamPosition` this bucket is for (e.g. `JUNGLE`).
    #[serde(default)]
    pub role: String,
    pub metrics: HashMap<String, MetricBench>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct MetricBench {
    pub p50: f64,
    pub iqr: f64,
    pub lower_is_better: bool,
    pub outcome_weight: f64,
}

/// Skip a metric whose bucket has fewer than this many samples.
const MIN_METRIC_SAMPLES: usize = 5;

/// Build a benchmark bucket from many games' metrics: real percentiles plus
/// outcome weights learned from how strongly each metric separates wins from
/// losses (Cohen's d). This is M4 — it replaces the hand-seeded numbers.
pub fn build_benchmark(champion: &str, rank: &str, role: &str, samples: &[MetricSet]) -> Benchmark {
    let mut keys = std::collections::BTreeSet::new();
    for s in samples {
        keys.extend(s.values.keys().cloned());
    }

    let mut metrics = HashMap::new();
    for key in keys {
        let paired: Vec<(f64, bool)> = samples
            .iter()
            .filter_map(|s| s.values.get(&key).map(|v| (*v, s.win)))
            .collect();
        if paired.len() < MIN_METRIC_SAMPLES {
            continue;
        }

        let mut xs: Vec<f64> = paired.iter().map(|(v, _)| *v).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = percentile(&xs, 0.50);
        let iqr = (percentile(&xs, 0.75) - percentile(&xs, 0.25)).max(1e-6);

        let wins: Vec<f64> = paired.iter().filter(|(_, w)| *w).map(|(v, _)| *v).collect();
        let losses: Vec<f64> = paired.iter().filter(|(_, w)| !*w).map(|(v, _)| *v).collect();
        let d = cohens_d(&wins, &losses); // winners minus losers

        metrics.insert(
            key,
            MetricBench {
                p50,
                iqr,
                lower_is_better: d < 0.0, // winners sit lower → lower is better
                outcome_weight: d.abs().min(1.0),
            },
        );
    }

    Benchmark {
        champion: champion.into(),
        rank: rank.into(),
        role: role.into(),
        metrics,
    }
}

/// Linear-interpolated percentile of a pre-sorted slice.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = q * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Cohen's d (standardized mean difference) between two groups; 0 when either
/// group is too small or has no spread.
fn cohens_d(a: &[f64], b: &[f64]) -> f64 {
    if a.len() < 2 || b.len() < 2 {
        return 0.0;
    }
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let (ma, mb) = (mean(a), mean(b));
    let var = |x: &[f64], m: f64| x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64;
    let pooled = (((a.len() - 1) as f64 * var(a, ma) + (b.len() - 1) as f64 * var(b, mb))
        / (a.len() + b.len() - 2) as f64)
        .sqrt();
    if pooled < 1e-9 {
        return 0.0;
    }
    (ma - mb) / pooled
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

    // Single source of truth for the benchmarked scalar metrics.
    let metrics = compute_metrics(our_puuid, m, tl)
        .ok_or_else(|| anyhow::anyhow!("puuid {our_puuid} not found in match"))?;

    let mut findings = Vec::new();
    extract_kills(&mut findings, tl, my_id, my_team, &by_id);
    extract_objectives(&mut findings, tl, my_id, my_team, &by_id);
    extract_jax_timing(&mut findings, me, tl, my_id);
    extract_pathing(&mut findings, me, tl, my_id);
    extract_gank_opportunities(&mut findings, m, tl, me, my_id, my_team);
    extract_jungle_gold_diff(&mut findings, m, tl, me, my_id, my_team);
    extract_vision(&mut findings, tl, my_id);

    // Benchmark diffs are only meaningful when the game matches the bucket
    // (champion + role). Otherwise the numbers are apples-to-oranges, so skip
    // them and say so rather than emitting garbage.
    if me.champion_name.eq_ignore_ascii_case(&bench.champion) && me.team_position == bench.role {
        extract_benchmark_diffs(&mut findings, &metrics, bench);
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

    let enemy_jungle_gold = m
        .info
        .participants
        .iter()
        .find(|p| p.team_id != my_team && p.team_position == "JUNGLE")
        .and_then(|e| gold_at(tl, e.participant_id, 15));
    let scorecard = Scorecard {
        kills: me.kills,
        deaths: me.deaths,
        assists: me.assists,
        kill_participation: metrics.values.get("kill_participation").copied(),
        cs_at_10: metrics.values.get("cs_at_10").map(|v| *v as i64),
        wards_placed: metrics.values.get("wards_placed").copied().unwrap_or(0.0) as i64,
        jungle_gold_diff_15: match (gold_at(tl, my_id, 15), enemy_jungle_gold) {
            (Some(mine), Some(theirs)) => Some(mine - theirs),
            _ => None,
        },
    };

    Ok(LeakReport {
        champion: me.champion_name.clone(),
        role: me.team_position.clone(),
        win: me.win,
        kda: format!("{}/{}/{}", me.kills, me.deaths, me.assists),
        scorecard,
        findings,
    })
}

/// Two kills more than this far apart belong to different clusters.
const FIGHT_GAP_MS: i64 = 10_000;
/// A cluster is a teamfight only once it reaches this many total kills.
const FIGHT_MIN_KILLS: usize = 3;

/// A window of clustered kills treated as one teamfight.
struct Fight {
    start: i64,
    end: i64,
    total_kills: usize,
}

impl Fight {
    fn contains(&self, ts: i64) -> bool {
        ts >= self.start && ts <= self.end
    }
}

/// Deaths (ground truth), plus kill participation classified as either genuine
/// solo/duo ganks or teamfights — so a chaotic 5-kill fight reads as one event,
/// not six fake "ganks".
fn extract_kills(
    findings: &mut Vec<Finding>,
    tl: &Timeline,
    my_id: i64,
    my_team: i64,
    by_id: &HashMap<i64, (String, i64)>,
) {
    let kills: Vec<&ingest::Event> = tl
        .info
        .frames
        .iter()
        .flat_map(|f| &f.events)
        .filter(|e| e.kind == "CHAMPION_KILL")
        .collect();

    // A real teamfight has casualties on both teams; a one-sided snowball
    // (you killing three people with no trade) is not a fight.
    let fights: Vec<Fight> = detect_fights(&kills)
        .into_iter()
        .filter(|f| {
            let mut teams = std::collections::HashSet::new();
            for e in &kills {
                if f.contains(e.timestamp) {
                    if let Some(vt) = e.victim_id.and_then(|v| by_id.get(&v)).map(|(_, t)| *t) {
                        teams.insert(vt);
                    }
                }
            }
            teams.len() >= 2
        })
        .collect();
    let in_fight = |ts: i64| fights.iter().any(|f| f.contains(ts));

    for e in &kills {
        if e.victim_id == Some(my_id) {
            let ctx = if in_fight(e.timestamp) {
                " — in a teamfight"
            } else {
                ""
            };
            let side = side_label(my_team, &e.position);
            findings.push(Finding {
                category: "death".into(),
                impact: 1.0,
                timestamp_ms: Some(e.timestamp),
                summary: format!(
                    "Died at {}{}{side}{ctx}",
                    clock(e.timestamp),
                    pos_str(&e.position)
                ),
            });
        }

        let participated = e.killer_id == Some(my_id)
            || e.assisting_participant_ids
                .as_ref()
                .is_some_and(|a| a.contains(&my_id));
        if participated && !in_fight(e.timestamp) {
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

    // Summarize each teamfight we took part in as a single finding.
    for fight in &fights {
        let mine = kills
            .iter()
            .filter(|e| fight.contains(e.timestamp))
            .filter(|e| {
                e.killer_id == Some(my_id)
                    || e.assisting_participant_ids
                        .as_ref()
                        .is_some_and(|a| a.contains(&my_id))
            })
            .count();
        if mine > 0 {
            findings.push(Finding {
                category: "teamfight".into(),
                impact: 0.0,
                timestamp_ms: Some(fight.start),
                summary: format!(
                    "Teamfight {}–{}: {} kills total, you were in {}",
                    clock(fight.start),
                    clock(fight.end),
                    fight.total_kills,
                    mine
                ),
            });
        }
    }
}

/// Cluster kills by time (gap <= `FIGHT_GAP_MS`); clusters with at least
/// `FIGHT_MIN_KILLS` kills are teamfights. `kills` need not be pre-sorted.
fn detect_fights(kills: &[&ingest::Event]) -> Vec<Fight> {
    let mut times: Vec<i64> = kills.iter().map(|e| e.timestamp).collect();
    times.sort_unstable();

    let mut fights = Vec::new();
    let mut i = 0;
    while i < times.len() {
        let start = times[i];
        let mut end = start;
        let mut count = 1;
        while i + 1 < times.len() && times[i + 1] - end <= FIGHT_GAP_MS {
            end = times[i + 1];
            count += 1;
            i += 1;
        }
        if count >= FIGHT_MIN_KILLS {
            fights.push(Fight {
                start,
                end,
                total_kills: count,
            });
        }
        i += 1;
    }
    fights
}

/// Diff scalar metrics against the benchmark and emit ranked findings.
/// The scalar metrics for one game, keyed by metric name, plus the outcome.
///
/// The single source of truth for benchmarked metrics: the live path diffs this
/// against a bucket, and the offline builder (M4) aggregates it over many games
/// to *build* the bucket. Same code both directions → the comparison is honest.
#[derive(Debug, Clone)]
pub struct MetricSet {
    pub win: bool,
    pub values: std::collections::HashMap<String, f64>,
}

/// Compute the benchmarked scalar metrics for `puuid`'s game. `None` if the
/// player is not in the match. A metric is absent when it can't be computed
/// (e.g. the game ended before 10:00).
pub fn compute_metrics(puuid: &str, m: &Match, tl: &Timeline) -> Option<MetricSet> {
    let me = m.info.participants.iter().find(|p| p.puuid == puuid)?;
    let my_id = me.participant_id;
    let team_kills: i64 = m
        .info
        .participants
        .iter()
        .filter(|p| p.team_id == me.team_id)
        .map(|p| p.kills)
        .sum();

    let mut values = std::collections::HashMap::new();
    values.insert("deaths".into(), me.deaths as f64);
    if let Some(cs10) = cs_at(tl, my_id, 10) {
        values.insert("cs_at_10".into(), cs10 as f64);
    }
    if team_kills > 0 {
        values.insert(
            "kill_participation".into(),
            (me.kills + me.assists) as f64 / team_kills as f64,
        );
    }
    values.insert("wards_placed".into(), vision_counts(tl, my_id).0 as f64);

    Some(MetricSet {
        win: me.win,
        values,
    })
}

/// Coaching label for a metric value.
fn label_for(key: &str, v: f64) -> String {
    match key {
        "deaths" => format!("{} deaths", v as i64),
        "cs_at_10" => format!("{} CS at 10:00", v as i64),
        "kill_participation" => format!("{:.0}% kill participation", v * 100.0),
        "wards_placed" => format!("{} wards placed", v as i64),
        _ => format!("{key}: {v:.1}"),
    }
}

/// Diff a game's metrics against the bucket, emitting ranked findings.
fn extract_benchmark_diffs(findings: &mut Vec<Finding>, metrics: &MetricSet, bench: &Benchmark) {
    for (key, &val) in &metrics.values {
        diff_metric(findings, bench, key, val, label_for(key, val));
    }
}

/// (wards placed, wards cleared, control wards placed) by us.
fn vision_counts(tl: &Timeline, my_id: i64) -> (i64, i64, i64) {
    let (mut placed, mut killed, mut control) = (0, 0, 0);
    for e in tl.info.frames.iter().flat_map(|f| &f.events) {
        match e.kind.as_str() {
            "WARD_PLACED" if e.creator_id == Some(my_id) => {
                placed += 1;
                if e.ward_type.as_deref() == Some("CONTROL_WARD") {
                    control += 1;
                }
            }
            "WARD_KILL" if e.killer_id == Some(my_id) => killed += 1,
            _ => {}
        }
    }
    (placed, killed, control)
}

/// Context line on vision, always shown (impact 0 — the ranked leak, if any,
/// comes from the wards_placed benchmark diff).
fn extract_vision(findings: &mut Vec<Finding>, tl: &Timeline, my_id: i64) {
    let (placed, killed, control) = vision_counts(tl, my_id);
    if placed == 0 && killed == 0 {
        return;
    }
    findings.push(Finding {
        category: "vision".into(),
        impact: 0.0,
        timestamp_ms: None,
        summary: format!("Vision: {placed} wards placed ({control} control), {killed} cleared"),
    });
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
                "{label} — {:+.1} IQR vs the Bronze-Jax median",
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

// Jax build spikes (Data Dragon item ids).
const SHEEN: i64 = 3057;
const TRINITY_FORCE: i64 = 3078;
/// Completed boots (buying these before Sheen delays the first spike).
const BOOTS_UPGRADES: [i64; 4] = [3006, 3047, 3111, 3158];
const SHEEN_TARGET_MS: i64 = 660_000; // ~11:00
const TRINITY_TARGET_MS: i64 = 990_000; // ~16:30

/// Jax-specific item and skill-order timing. Gated on champion == Jax; a no-op
/// for anyone else, so it never fires on the wrong champion.
fn extract_jax_timing(findings: &mut Vec<Finding>, me: &ingest::Participant, tl: &Timeline, my_id: i64) {
    if !me.champion_name.eq_ignore_ascii_case("Jax") {
        return;
    }

    // First purchase time of a given item, for us.
    let first_purchase = |item: i64| -> Option<i64> {
        tl.info
            .frames
            .iter()
            .flat_map(|f| &f.events)
            .filter(|e| e.kind == "ITEM_PURCHASED" && e.participant_id == Some(my_id))
            .filter(|e| e.item_id == Some(item))
            .map(|e| e.timestamp)
            .min()
    };
    let first_boots = BOOTS_UPGRADES
        .iter()
        .filter_map(|b| first_purchase(*b))
        .min();
    let sheen = first_purchase(SHEEN);
    let trinity = first_purchase(TRINITY_FORCE);

    // Boots completed before Sheen — Sheen is the earlier power spike.
    if let Some(boots_ts) = first_boots {
        let sheen_after = sheen.map(|s| s > boots_ts).unwrap_or(true);
        if sheen_after {
            findings.push(Finding {
                category: "item".into(),
                impact: 0.35,
                timestamp_ms: Some(boots_ts),
                summary: format!(
                    "Finished boots at {} before Sheen — Sheen is your first power spike, buy it first",
                    clock(boots_ts)
                ),
            });
        }
    }

    // Sheen late.
    if let Some(ts) = sheen {
        if ts > SHEEN_TARGET_MS {
            findings.push(Finding {
                category: "item".into(),
                impact: 0.3,
                timestamp_ms: Some(ts),
                summary: format!("Sheen finished at {} — aim for ~8–10:00", clock(ts)),
            });
        }
    }

    // Trinity Force late (or never).
    match trinity {
        Some(ts) if ts > TRINITY_TARGET_MS => findings.push(Finding {
            category: "item".into(),
            impact: 0.4,
            timestamp_ms: Some(ts),
            summary: format!("Trinity Force finished at {} — aim for ~15:00", clock(ts)),
        }),
        None if game_len_ms(tl) > 1_200_000 => findings.push(Finding {
            category: "item".into(),
            impact: 0.5,
            timestamp_ms: None,
            summary: "No Trinity Force by end — your core first item never came online".into(),
        }),
        _ => {}
    }

    // Skill max order: flag maxing W (Empower) first — Jax wants Q or E.
    if let Some(slot) = first_ability_to_five(tl, my_id) {
        if slot == 2 {
            findings.push(Finding {
                category: "skill".into(),
                impact: 0.2,
                timestamp_ms: None,
                summary: "Maxed W (Empower) first — Jax usually maxes Q or E first".into(),
            });
        }
    }
}

/// Which basic ability (1=Q, 2=W, 3=E) reached 5 points first, by the timestamp
/// of its 5th level-up.
fn first_ability_to_five(tl: &Timeline, my_id: i64) -> Option<i64> {
    let mut counts: HashMap<i64, i64> = HashMap::new();
    let mut fifth: HashMap<i64, i64> = HashMap::new();
    for e in tl.info.frames.iter().flat_map(|f| &f.events) {
        if e.kind != "SKILL_LEVEL_UP" || e.participant_id != Some(my_id) {
            continue;
        }
        let Some(slot) = e.skill_slot else { continue };
        if slot == 4 {
            continue; // R is always maxed on cooldown; not a leak
        }
        let c = counts.entry(slot).or_default();
        *c += 1;
        if *c == 5 {
            fifth.entry(slot).or_insert(e.timestamp);
        }
    }
    fifth.into_iter().min_by_key(|(_, ts)| *ts).map(|(slot, _)| slot)
}

/// Approximate game length from the last timeline frame.
fn game_len_ms(tl: &Timeline) -> i64 {
    tl.info.frames.last().map(|f| f.timestamp).unwrap_or(0)
}

/// A jungle camp location on Summoner's Rift (approximate map coordinates).
struct Camp {
    name: &'static str,
    side: &'static str,
    x: i64,
    y: i64,
}

#[rustfmt::skip]
const CAMPS: &[Camp] = &[
    // Blue side (bottom-left)
    Camp { name: "Blue Buff", side: "blue", x: 3821, y: 8101 },
    Camp { name: "Gromp",     side: "blue", x: 2160, y: 8439 },
    Camp { name: "Wolves",    side: "blue", x: 3650, y: 6514 },
    Camp { name: "Raptors",   side: "blue", x: 7050, y: 5324 },
    Camp { name: "Red Buff",  side: "blue", x: 7461, y: 3606 },
    Camp { name: "Krugs",     side: "blue", x: 8599, y: 2601 },
    // Red side (top-right)
    Camp { name: "Blue Buff", side: "red",  x: 11060, y: 6900 },
    Camp { name: "Gromp",     side: "red",  x: 12780, y: 6510 },
    Camp { name: "Wolves",    side: "red",  x: 11160, y: 8456 },
    Camp { name: "Raptors",   side: "red",  x: 7820,  y: 9630 },
    Camp { name: "Red Buff",  side: "red",  x: 7351,  y: 11336 },
    Camp { name: "Krugs",     side: "red",  x: 6250,  y: 12343 },
    // River scuttle spawns
    Camp { name: "Scuttle",   side: "river", x: 4400,  y: 9700 },
    Camp { name: "Scuttle",   side: "river", x: 10500, y: 5200 },
];

/// Within this distance of a camp, a position reads as "at that camp".
const CAMP_RADIUS: f64 = 1600.0;
/// Reconstruct the route only over the opening (first clear window).
const EARLY_WINDOW_MS: i64 = 240_000; // 4:00

/// Jungle pathing: starting side and an approximate early route.
///
/// Honest about the data: per-minute frames can't pin exact camp order, so the
/// route is labelled approximate with a confidence derived from how often we
/// were actually sitting on a camp. The clear-speed *leak* waits for M4's real
/// benchmark rather than a guessed CS threshold.
fn extract_pathing(findings: &mut Vec<Finding>, me: &ingest::Participant, tl: &Timeline, my_id: i64) {
    if me.team_position != "JUNGLE" {
        return;
    }

    let mut route: Vec<&str> = Vec::new();
    let mut start_side: Option<&str> = None;
    let (mut near, mut total) = (0u32, 0u32);

    for frame in &tl.info.frames {
        if frame.timestamp == 0 || frame.timestamp > EARLY_WINDOW_MS {
            continue;
        }
        let Some(pf) = frame.participant_frames.get(&my_id.to_string()) else {
            continue;
        };
        total += 1;
        if let Some(camp) = nearest_camp(&pf.position) {
            near += 1;
            start_side.get_or_insert(camp.side);
            if route.last() != Some(&camp.name) {
                route.push(camp.name);
            }
        }
    }

    if route.is_empty() || total == 0 {
        return;
    }

    let confidence = match near as f64 / total as f64 {
        r if r >= 0.75 => "high",
        r if r >= 0.4 => "medium",
        _ => "low",
    };
    let side = start_side.unwrap_or("unknown");

    findings.push(Finding {
        category: "pathing".into(),
        impact: 0.0,
        timestamp_ms: Some(0),
        summary: format!(
            "Started {side} side; early route (approx, {confidence} confidence): {}",
            route.join(" → ")
        ),
    });
}

// Proactive-gank window tuning.
const GANK_WINDOW_START_MS: i64 = 240_000; // 4:00
const GANK_WINDOW_END_MS: i64 = 900_000; // 15:00
const MAP_CENTER: i64 = 14_870; // x+y of mid on the main diagonal
const OVEREXT_MARGIN: i64 = 3_000; // how far past mid counts as overextended
const GANK_REACH: f64 = 4_000.0; // how close you must be to punish
const CONVERT_WINDOW_MS: i64 = 120_000; // a gank "converts" if the kill lands within this
const GANK_DEDUP_MS: i64 = 180_000; // don't re-flag the same lane within this

/// Proactive gank decisions: enemy laners who were overextended onto your side
/// while you were close enough to punish, but no kill followed.
///
/// Deliberately conservative. Per-minute frames + no flash/HP data mean this
/// can only honestly flag the clearest windows, so it reports observations
/// ("X was overextended and you were nearby"), not confident prescriptions.
fn extract_gank_opportunities(
    findings: &mut Vec<Finding>,
    m: &Match,
    tl: &Timeline,
    me: &ingest::Participant,
    my_id: i64,
    my_team: i64,
) {
    if me.team_position != "JUNGLE" {
        return;
    }

    let enemy_laners: Vec<(i64, &str)> = m
        .info
        .participants
        .iter()
        .filter(|p| p.team_id != my_team && is_lane(&p.team_position))
        .map(|p| (p.participant_id, p.team_position.as_str()))
        .collect();

    let mut last_flagged: HashMap<i64, i64> = HashMap::new();

    for frame in &tl.info.frames {
        if frame.timestamp < GANK_WINDOW_START_MS || frame.timestamp > GANK_WINDOW_END_MS {
            continue;
        }
        let Some(me_pos) = frame.participant_frames.get(&my_id.to_string()) else {
            continue;
        };

        for (eid, role) in &enemy_laners {
            let Some(epos) = frame.participant_frames.get(&eid.to_string()) else {
                continue;
            };
            if !enemy_overextended(my_team, &epos.position) {
                continue;
            }
            if dist(&me_pos.position, &epos.position) > GANK_REACH {
                continue;
            }
            // Dedup repeated frames of the same overextension.
            if last_flagged
                .get(eid)
                .is_some_and(|t| frame.timestamp - t < GANK_DEDUP_MS)
            {
                continue;
            }
            last_flagged.insert(*eid, frame.timestamp);

            // Did it convert into a kill on that laner shortly after?
            let converted = kill_on_within(tl, *eid, frame.timestamp, CONVERT_WINDOW_MS);
            if !converted {
                findings.push(Finding {
                    category: "gank-opportunity".into(),
                    impact: 0.25,
                    timestamp_ms: Some(frame.timestamp),
                    summary: format!(
                        "{} was overextended at {} and you were nearby — no gank came of it",
                        lane_name(role),
                        clock(frame.timestamp)
                    ),
                });
            }
        }
    }
}

/// True when `pos` is pushed past mid toward our team's base.
fn enemy_overextended(my_team: i64, pos: &Position) -> bool {
    let diag = pos.x + pos.y;
    if my_team == 100 {
        diag < MAP_CENTER - OVEREXT_MARGIN // pushed toward blue (bottom-left) base
    } else {
        diag > MAP_CENTER + OVEREXT_MARGIN // pushed toward red (top-right) base
    }
}

/// Was `victim` killed within `window` ms after `from`?
fn kill_on_within(tl: &Timeline, victim: i64, from: i64, window: i64) -> bool {
    tl.info.frames.iter().flat_map(|f| &f.events).any(|e| {
        e.kind == "CHAMPION_KILL"
            && e.victim_id == Some(victim)
            && e.timestamp >= from
            && e.timestamp <= from + window
    })
}

/// Nearest camp within `CAMP_RADIUS`, if any.
fn nearest_camp(pos: &Position) -> Option<&'static Camp> {
    CAMPS
        .iter()
        .map(|c| (c, dist(pos, &Position { x: c.x, y: c.y })))
        .filter(|(_, d)| *d <= CAMP_RADIUS)
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(c, _)| c)
}

/// How close (map units) you must be to an objective to count as contesting it.
const PRESENCE_RADIUS: f64 = 2200.0;

/// Objective control: for each dragon/herald/baron, did your team take it, and
/// were you nearby to contest?
///
/// Presence-based only. `WARD_PLACED` events in Match-V5 carry no coordinates,
/// so true "did you have vision on the pit" is not derivable here — that waits
/// for the video-CV path. We report presence and say nothing we can't back up.
fn extract_objectives(
    findings: &mut Vec<Finding>,
    tl: &Timeline,
    my_id: i64,
    my_team: i64,
    by_id: &HashMap<i64, (String, i64)>,
) {
    for frame in &tl.info.frames {
        for e in &frame.events {
            if e.kind != "ELITE_MONSTER_KILL" {
                continue;
            }
            let Some(monster) = e.monster_type.as_deref() else {
                continue;
            };
            let Some((name, base)) = objective_kind(monster, e.monster_sub_type.as_deref()) else {
                continue; // voidgrubs / horde etc. — ignored for now
            };

            // Which team took it (via the killer's team).
            let killer_team = e.killer_id.and_then(|k| by_id.get(&k)).map(|(_, t)| *t);
            let taken_by_us = killer_team == Some(my_team);

            // Were we near the pit when it fell?
            let present = match (position_at(tl, my_id, e.timestamp), &e.position) {
                (Some(mine), Some(pit)) => dist(&mine, pit) <= PRESENCE_RADIUS,
                _ => false,
            };

            if taken_by_us {
                findings.push(Finding {
                    category: "objective".into(),
                    impact: 0.0,
                    timestamp_ms: Some(e.timestamp),
                    summary: format!("Secured {name} at {}", clock(e.timestamp)),
                });
            } else {
                // Losing it hurts less if you were at least there contesting.
                let impact = if present { base * 0.4 } else { base };
                let where_you_were = if present {
                    "you were contesting"
                } else {
                    "you were across the map"
                };
                findings.push(Finding {
                    category: "objective".into(),
                    impact,
                    timestamp_ms: Some(e.timestamp),
                    summary: format!("Lost {name} at {} — {where_you_were}", clock(e.timestamp)),
                });
            }
        }
    }
}

/// Map a monster type (+ optional dragon element) to a label and base impact.
fn objective_kind(monster_type: &str, sub_type: Option<&str>) -> Option<(String, f64)> {
    match monster_type {
        "DRAGON" => {
            let label = match sub_type {
                Some(s) => format!("{} dragon", s.trim_end_matches("_DRAGON").to_ascii_lowercase()),
                None => "dragon".to_string(),
            };
            Some((label, 0.6))
        }
        "RIFTHERALD" => Some(("rift herald".to_string(), 0.4)),
        "BARON_NASHOR" => Some(("baron".to_string(), 0.9)),
        _ => None,
    }
}

/// Gold lead/deficit vs the enemy jungler at ~15:00 — the clearest read on
/// whether you won the jungle matchup.
fn extract_jungle_gold_diff(
    findings: &mut Vec<Finding>,
    m: &Match,
    tl: &Timeline,
    me: &ingest::Participant,
    my_id: i64,
    my_team: i64,
) {
    if me.team_position != "JUNGLE" {
        return;
    }
    let Some(enemy) = m
        .info
        .participants
        .iter()
        .find(|p| p.team_id != my_team && p.team_position == "JUNGLE")
    else {
        return;
    };

    let minute = 15;
    let (Some(mine), Some(theirs)) = (
        gold_at(tl, my_id, minute),
        gold_at(tl, enemy.participant_id, minute),
    ) else {
        return;
    };
    let diff = mine - theirs;

    if diff < -1000 {
        let impact = (diff.unsigned_abs() as f64 / 3000.0).min(1.0) * 0.5;
        findings.push(Finding {
            category: "jungle-matchup".into(),
            impact,
            timestamp_ms: Some(minute * 60_000),
            summary: format!(
                "Behind the enemy jungler ({}) by {} gold at 15:00",
                enemy.champion_name, -diff
            ),
        });
    } else {
        findings.push(Finding {
            category: "jungle-matchup".into(),
            impact: 0.0,
            timestamp_ms: Some(minute * 60_000),
            summary: format!(
                "{:+} gold vs the enemy jungler ({}) at 15:00",
                diff, enemy.champion_name
            ),
        });
    }
}

/// A participant's total gold at the frame nearest `minute`.
fn gold_at(tl: &Timeline, id: i64, minute: i64) -> Option<i64> {
    let target = minute * 60_000;
    let frame = tl
        .info
        .frames
        .iter()
        .min_by_key(|f| (f.timestamp - target).abs())?;
    frame
        .participant_frames
        .get(&id.to_string())
        .map(|pf| pf.total_gold)
}

/// A participant's position at the frame nearest `ts`.
fn position_at(tl: &Timeline, id: i64, ts: i64) -> Option<Position> {
    let frame = tl
        .info
        .frames
        .iter()
        .min_by_key(|f| (f.timestamp - ts).abs())?;
    frame
        .participant_frames
        .get(&id.to_string())
        .map(|pf| pf.position.clone())
}

fn dist(a: &Position, b: &Position) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    (dx * dx + dy * dy).sqrt()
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

/// Which half of the map a death happened on, relative to your base. A coarse
/// but honest read on overextension (per-minute data can't do finer).
fn side_label(my_team: i64, pos: &Option<Position>) -> String {
    let Some(p) = pos else {
        return String::new();
    };
    let diag = p.x + p.y;
    if (diag - MAP_CENTER).abs() < 2500 {
        return " — near mid/river".into();
    }
    let on_our_side = if my_team == 100 {
        diag < MAP_CENTER
    } else {
        diag > MAP_CENTER
    };
    if on_our_side {
        " — on your side".into()
    } else {
        " — deep on the enemy side".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ingest::{
        Event, Frame, Match, MatchInfo, MatchMetadata, Participant, ParticipantFrame, Position,
        Timeline, TimelineInfo,
    };

    /// A CHAMPION_KILL / ELITE_MONSTER_KILL base with all optional fields cleared.
    fn event(kind: &str, ts: i64) -> Event {
        Event {
            kind: kind.into(),
            timestamp: ts,
            killer_id: None,
            victim_id: None,
            assisting_participant_ids: None,
            position: None,
            monster_type: None,
            monster_sub_type: None,
            participant_id: None,
            item_id: None,
            skill_slot: None,
            creator_id: None,
            ward_type: None,
        }
    }

    fn kill(ts: i64, killer: i64, victim: i64) -> Event {
        Event {
            killer_id: Some(killer),
            victim_id: Some(victim),
            ..event("CHAMPION_KILL", ts)
        }
    }

    fn elite(ts: i64, killer: i64, monster: &str, sub: Option<&str>, x: i64, y: i64) -> Event {
        Event {
            killer_id: Some(killer),
            position: Some(Position { x, y }),
            monster_type: Some(monster.into()),
            monster_sub_type: sub.map(Into::into),
            ..event("ELITE_MONSTER_KILL", ts)
        }
    }

    fn purchase(ts: i64, pid: i64, item: i64) -> Event {
        Event {
            participant_id: Some(pid),
            item_id: Some(item),
            ..event("ITEM_PURCHASED", ts)
        }
    }

    fn skillup(ts: i64, pid: i64, slot: i64) -> Event {
        Event {
            participant_id: Some(pid),
            skill_slot: Some(slot),
            ..event("SKILL_LEVEL_UP", ts)
        }
    }

    fn ward_placed(ts: i64, creator: i64, wtype: Option<&str>) -> Event {
        Event {
            creator_id: Some(creator),
            ward_type: wtype.map(Into::into),
            ..event("WARD_PLACED", ts)
        }
    }

    fn ward_kill(ts: i64, killer: i64) -> Event {
        Event {
            killer_id: Some(killer),
            ..event("WARD_KILL", ts)
        }
    }

    /// A frame at `ts` placing each `(id, (x, y))` at that position.
    fn frame_at(ts: i64, positions: &[(i64, (i64, i64))], events: Vec<Event>) -> Frame {
        let participant_frames = positions
            .iter()
            .map(|(id, (x, y))| {
                (
                    id.to_string(),
                    ParticipantFrame {
                        participant_id: *id,
                        position: Position { x: *x, y: *y },
                        current_gold: 0,
                        total_gold: 0,
                        level: 0,
                        xp: 0,
                        minions_killed: 0,
                        jungle_minions_killed: 0,
                    },
                )
            })
            .collect();
        Frame {
            timestamp: ts,
            events,
            participant_frames,
        }
    }

    fn refs(events: &[Event]) -> Vec<&Event> {
        events.iter().collect()
    }

    fn participant(id: i64, champ: &str, team: i64, role: &str) -> Participant {
        Participant {
            puuid: format!("p{id}"),
            participant_id: id,
            champion_name: champ.into(),
            team_id: team,
            team_position: role.into(),
            win: true,
            kills: 0,
            deaths: 0,
            assists: 0,
        }
    }

    fn game(parts: Vec<Participant>, events: Vec<Event>) -> (Match, Timeline) {
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_1".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![Frame {
                    timestamp: 0,
                    events,
                    participant_frames: HashMap::new(),
                }],
            },
        };
        (m, tl)
    }

    fn metric(p50: f64, iqr: f64, lower_is_better: bool, w: f64) -> MetricBench {
        MetricBench {
            p50,
            iqr,
            lower_is_better,
            outcome_weight: w,
        }
    }

    fn jax_bucket() -> Benchmark {
        let mut metrics = HashMap::new();
        metrics.insert("deaths".into(), metric(6.0, 3.0, true, 1.0));
        metrics.insert("cs_at_10".into(), metric(62.0, 14.0, false, 0.7));
        metrics.insert("kill_participation".into(), metric(0.55, 0.18, false, 0.6));
        metrics.insert("wards_placed".into(), metric(10.0, 5.0, false, 0.4));
        Benchmark {
            champion: "Jax".into(),
            rank: "BRONZE".into(),
            role: "JUNGLE".into(),
            metrics,
        }
    }

    fn count(report: &LeakReport, category: &str) -> usize {
        report.findings.iter().filter(|f| f.category == category).count()
    }

    #[test]
    fn detect_fights_groups_clustered_kills() {
        let evs = vec![kill(1_000, 1, 6), kill(3_000, 1, 7), kill(5_000, 1, 8)];
        let fights = detect_fights(&refs(&evs));
        assert_eq!(fights.len(), 1);
        assert_eq!(fights[0].total_kills, 3);
    }

    #[test]
    fn detect_fights_ignores_spaced_out_kills() {
        // Two kills, far apart: neither cluster reaches FIGHT_MIN_KILLS.
        let evs = vec![kill(1_000, 1, 6), kill(60_000, 1, 7)];
        assert!(detect_fights(&refs(&evs)).is_empty());
    }

    #[test]
    fn detect_fights_separates_distant_clusters() {
        let evs = vec![
            kill(1_000, 1, 6),
            kill(2_000, 1, 7),
            kill(3_000, 1, 8),
            kill(600_000, 1, 6),
            kill(601_000, 1, 7),
            kill(602_000, 1, 8),
        ];
        assert_eq!(detect_fights(&refs(&evs)).len(), 2);
    }

    #[test]
    fn analyze_separates_solo_gank_from_teamfight() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"), // us
            participant(6, "Ahri", 200, "MIDDLE"),
            participant(7, "Ezreal", 200, "BOTTOM"),
            participant(8, "Garen", 200, "TOP"),
        ];
        let events = vec![
            // isolated solo gank on mid
            kill(120_000, 1, 6),
            // a teamfight: three kills within ~10s, we're in it
            kill(300_000, 1, 6),
            kill(302_000, 7, 1), // our death, inside the fight
            kill(304_000, 1, 8),
        ];
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();

        assert_eq!(count(&report, "gank"), 1, "the isolated pick is a gank");
        assert_eq!(count(&report, "teamfight"), 1, "the cluster is one fight");
        assert_eq!(count(&report, "death"), 1);
        assert_eq!(count(&report, "note"), 0, "Jax JUNGLE matches the bucket");

        let death = report.findings.iter().find(|f| f.category == "death").unwrap();
        assert!(death.summary.contains("teamfight"), "death was inside the fight");
    }

    #[test]
    fn objectives_flag_losses_and_credit_secures() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"), // us
            participant(6, "Elise", 200, "JUNGLE"),
        ];
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_OBJ".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![
                    // We take dragon and we're standing on the pit.
                    frame_at(
                        600_000,
                        &[(1, (9_800, 4_400))],
                        vec![elite(600_000, 1, "DRAGON", Some("FIRE_DRAGON"), 9_866, 4_414)],
                    ),
                    // Enemy takes baron while we're bot-side.
                    frame_at(
                        1_200_000,
                        &[(1, (2_000, 2_000))],
                        vec![elite(1_200_000, 6, "BARON_NASHOR", None, 4_400, 10_400)],
                    ),
                ],
            },
        };

        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "objective"), 2);

        let baron = report
            .findings
            .iter()
            .find(|f| f.summary.contains("baron"))
            .unwrap();
        assert!(baron.summary.contains("Lost"));
        assert!(baron.summary.contains("across the map"));
        assert!(baron.impact > 0.8, "uncontested baron loss ranks high");

        let dragon = report
            .findings
            .iter()
            .find(|f| f.summary.contains("dragon"))
            .unwrap();
        assert!(dragon.summary.contains("Secured"));
        assert!(dragon.summary.contains("fire dragon"));
        assert_eq!(dragon.impact, 0.0);
    }

    #[test]
    fn jax_timing_flags_late_sheen_and_boots_first() {
        let parts = vec![participant(1, "Jax", 100, "JUNGLE")];
        // Boots upgrade (3006) at 9:00, Sheen (3057) only at 12:00 — both leaks.
        let events = vec![
            purchase(540_000, 1, 3006),
            purchase(720_000, 1, SHEEN),
        ];
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();

        let items: Vec<_> = report.findings.iter().filter(|f| f.category == "item").collect();
        assert!(items.iter().any(|f| f.summary.contains("before Sheen")));
        assert!(items.iter().any(|f| f.summary.contains("Sheen finished")));
    }

    #[test]
    fn jax_timing_flags_maxing_w_first() {
        let parts = vec![participant(1, "Jax", 100, "JUNGLE")];
        // W (slot 2) reaches 5 points before any other ability.
        let mut events = Vec::new();
        for i in 0..5 {
            events.push(skillup(60_000 * (i + 1), 1, 2));
        }
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert!(report.findings.iter().any(|f| f.category == "skill" && f.summary.contains("Maxed W")));
    }

    #[test]
    fn jax_timing_is_noop_for_other_champions() {
        let parts = vec![participant(1, "Nautilus", 100, "UTILITY")];
        let events = vec![purchase(540_000, 1, 3006)];
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "item"), 0);
        assert_eq!(count(&report, "skill"), 0);
    }

    /// A frame at `ts` giving each `(id, total_gold)` that gold.
    fn frame_gold(ts: i64, golds: &[(i64, i64)]) -> Frame {
        let participant_frames = golds
            .iter()
            .map(|(id, g)| {
                (
                    id.to_string(),
                    ParticipantFrame {
                        participant_id: *id,
                        position: Position { x: 0, y: 0 },
                        current_gold: *g,
                        total_gold: *g,
                        level: 0,
                        xp: 0,
                        minions_killed: 0,
                        jungle_minions_killed: 0,
                    },
                )
            })
            .collect();
        Frame {
            timestamp: ts,
            events: vec![],
            participant_frames,
        }
    }

    fn ms(win: bool, deaths: f64) -> MetricSet {
        let mut values = std::collections::HashMap::new();
        values.insert("deaths".to_string(), deaths);
        MetricSet { win, values }
    }

    #[test]
    fn percentile_interpolates() {
        let xs = [0.0, 10.0, 20.0, 30.0, 40.0];
        assert_eq!(percentile(&xs, 0.5), 20.0);
        assert_eq!(percentile(&xs, 0.0), 0.0);
        assert_eq!(percentile(&xs, 1.0), 40.0);
    }

    #[test]
    fn build_benchmark_learns_direction_and_weight() {
        let mut samples = Vec::new();
        for v in [1.0, 2.0, 3.0, 2.0, 1.0] {
            samples.push(ms(true, v)); // winners: few deaths
        }
        for v in [7.0, 8.0, 9.0, 8.0, 7.0] {
            samples.push(ms(false, v)); // losers: many deaths
        }
        let b = build_benchmark("Jax", "BRONZE", "JUNGLE", &samples);
        let m = b.metrics.get("deaths").expect("deaths metric");
        assert!(m.lower_is_better, "winners died less → lower is better");
        assert!(m.outcome_weight > 0.5, "clean separation → high weight");
        assert!((m.p50 - 5.0).abs() < 1.0, "median between the groups");
    }

    #[test]
    fn build_benchmark_skips_sparse_metrics() {
        let samples = vec![ms(true, 2.0), ms(false, 8.0)]; // only 2 samples
        let b = build_benchmark("Jax", "BRONZE", "JUNGLE", &samples);
        assert!(b.metrics.get("deaths").is_none());
    }

    #[test]
    fn compute_metrics_exposes_scalar_values() {
        let me = Participant {
            kills: 2,
            deaths: 4,
            assists: 2,
            ..participant(1, "Jax", 100, "JUNGLE")
        };
        let mate = Participant {
            kills: 6,
            ..participant(2, "Lux", 100, "MIDDLE")
        };
        let (m, tl) = game(vec![me, mate], vec![]);
        let ms = compute_metrics("p1", &m, &tl).unwrap();
        assert_eq!(ms.win, true);
        assert_eq!(ms.values.get("deaths"), Some(&4.0));
        assert_eq!(ms.values.get("kill_participation"), Some(&0.5)); // (2+2)/8
        assert!(compute_metrics("missing", &m, &tl).is_none());
    }

    #[test]
    fn scorecard_summarizes_headline_stats() {
        let me = Participant {
            kills: 2,
            deaths: 1,
            assists: 3,
            ..participant(1, "Jax", 100, "JUNGLE")
        };
        let mate = Participant {
            kills: 8,
            ..participant(2, "Lux", 100, "MIDDLE")
        };
        let (m, tl) = game(vec![me, mate], vec![]);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(report.scorecard.kills, 2);
        assert_eq!(report.scorecard.deaths, 1);
        assert_eq!(report.scorecard.kill_participation, Some(0.5)); // (2+3)/10
    }

    #[test]
    fn vision_counts_wards_placed_cleared_and_control() {
        let parts = vec![participant(1, "Jax", 100, "JUNGLE")];
        let events = vec![
            ward_placed(60_000, 1, Some("YELLOW_TRINKET")),
            ward_placed(120_000, 1, Some("CONTROL_WARD")),
            ward_placed(180_000, 1, None),
            ward_kill(200_000, 1),
        ];
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        let v = report.findings.iter().find(|f| f.category == "vision").unwrap();
        assert!(v.summary.contains("3 wards placed (1 control), 1 cleared"), "got: {}", v.summary);
    }

    #[test]
    fn jungle_gold_deficit_is_flagged() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"),
            participant(6, "Elise", 200, "JUNGLE"),
        ];
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_GOLD".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![frame_gold(900_000, &[(1, 5_000), (6, 8_000)])],
            },
        };
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        let gd = report
            .findings
            .iter()
            .find(|f| f.category == "jungle-matchup")
            .unwrap();
        assert!(gd.summary.contains("Behind the enemy jungler (Elise) by 3000"));
        assert!(gd.impact > 0.0);
    }

    #[test]
    fn low_kill_participation_is_flagged() {
        let me = Participant {
            kills: 1,
            assists: 1,
            ..participant(1, "Jax", 100, "JUNGLE")
        };
        let mate = Participant {
            kills: 10,
            ..participant(2, "Lux", 100, "MIDDLE")
        };
        let (m, tl) = game(vec![me, mate], vec![]);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert!(
            report.findings.iter().any(|f| f.summary.contains("kill participation")),
            "2 of 11 team kills should flag low KP"
        );
    }

    #[test]
    fn one_sided_snowball_is_not_a_teamfight() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"),
            participant(6, "Ahri", 200, "MIDDLE"),
            participant(7, "Ezreal", 200, "BOTTOM"),
            participant(8, "Garen", 200, "TOP"),
        ];
        // Three quick kills, all enemies, no trade back → a snowball, not a fight.
        let events = vec![
            kill(300_000, 1, 6),
            kill(302_000, 1, 7),
            kill(304_000, 1, 8),
        ];
        let (m, tl) = game(parts, events);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "teamfight"), 0, "no enemy trade = not a fight");
        assert!(count(&report, "gank") >= 3, "they stay individual picks");
    }

    #[test]
    fn death_is_labeled_with_map_side() {
        let parts = vec![participant(1, "Jax", 100, "JUNGLE")];
        let death = Event {
            position: Some(Position { x: 13_000, y: 13_000 }), // far into red territory
            ..kill(400_000, 6, 1)
        };
        let (m, tl) = game(parts, vec![death]);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        let d = report.findings.iter().find(|f| f.category == "death").unwrap();
        assert!(d.summary.contains("deep on the enemy side"), "got: {}", d.summary);
    }

    #[test]
    fn pathing_reconstructs_start_side_and_route() {
        let parts = vec![participant(1, "Jax", 100, "JUNGLE")];
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![
                    frame_at(60_000, &[(1, (3821, 8101))], vec![]),  // Blue Buff
                    frame_at(120_000, &[(1, (2160, 8439))], vec![]), // Gromp
                    frame_at(180_000, &[(1, (3650, 6514))], vec![]), // Wolves
                    frame_at(240_000, &[(1, (7050, 5324))], vec![]), // Raptors
                ],
            },
        };
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_PATH".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };

        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        let path = report
            .findings
            .iter()
            .find(|f| f.category == "pathing")
            .expect("a pathing finding");
        assert!(path.summary.contains("Started blue side"));
        assert!(path.summary.contains("Blue Buff → Gromp → Wolves → Raptors"));
        assert!(path.summary.contains("high confidence"));
    }

    #[test]
    fn pathing_is_noop_for_non_junglers() {
        let parts = vec![participant(1, "Jax", 100, "TOP")];
        let (m, tl) = game(parts, vec![]);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "pathing"), 0);
    }

    #[test]
    fn flags_unconverted_overextension_as_missed_gank() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"),  // us, blue side
            participant(6, "Ahri", 200, "MIDDLE"), // enemy mid
        ];
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_GANK".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };
        // 5:00 — enemy mid deep on our side (x+y = 10000), us right next to them.
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![frame_at(
                    300_000,
                    &[(1, (6_000, 6_000)), (6, (5_000, 5_000))],
                    vec![],
                )],
            },
        };
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        let opp = report
            .findings
            .iter()
            .find(|f| f.category == "gank-opportunity")
            .expect("a missed-gank finding");
        assert!(opp.summary.contains("mid lane"));
        assert!(opp.summary.contains("overextended"));
    }

    #[test]
    fn converted_overextension_is_not_flagged() {
        let parts = vec![
            participant(1, "Jax", 100, "JUNGLE"),
            participant(6, "Ahri", 200, "MIDDLE"),
        ];
        let m = Match {
            metadata: MatchMetadata {
                match_id: "TEST_GANK2".into(),
                participants: parts.iter().map(|p| p.puuid.clone()).collect(),
            },
            info: MatchInfo {
                game_duration: 1800,
                game_mode: "CLASSIC".into(),
                participants: parts,
            },
        };
        // Same overextension, but we kill the laner 20s later → converted.
        let tl = Timeline {
            info: TimelineInfo {
                frame_interval: 60_000,
                frames: vec![frame_at(
                    300_000,
                    &[(1, (6_000, 6_000)), (6, (5_000, 5_000))],
                    vec![kill(320_000, 1, 6)],
                )],
            },
        };
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "gank-opportunity"), 0);
    }

    #[test]
    fn analyze_notes_when_bucket_mismatches() {
        let parts = vec![
            participant(1, "Nautilus", 100, "UTILITY"), // us, not the bucket
            participant(6, "Ahri", 200, "MIDDLE"),
        ];
        let (m, tl) = game(parts, vec![]);
        let report = analyze("p1", &m, &tl, &jax_bucket()).unwrap();
        assert_eq!(count(&report, "note"), 1);
    }
}
