//! Offline benchmark builder (M4).
//!
//! Samples ranked games for a rank × champion × role bucket, runs the SAME
//! `analyzer::compute_metrics` as the live path over each, and writes a
//! benchmark JSON (real percentiles + learned outcome weights).
//!
//! Usage: `bench-builder <TIER> <Champion> <ROLE> [count]`
//!   RIOT_API_KEY    (required)
//!   BENCH_DELAY_MS  (optional) throttle between requests (default 1300)

use anyhow::{Context, Result};
use std::time::Duration;

const DIVISIONS: [&str; 4] = ["I", "II", "III", "IV"];

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let tier = a.first().cloned().unwrap_or_else(|| "BRONZE".into()).to_uppercase();
    let champion = a.get(1).cloned().unwrap_or_else(|| "Jax".into());
    let role = a.get(2).cloned().unwrap_or_else(|| "JUNGLE".into()).to_uppercase();
    let target: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);

    let key = std::env::var("RIOT_API_KEY").context("RIOT_API_KEY is not set")?;
    let delay = std::env::var("BENCH_DELAY_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1300u64);
    let client = ingest::RiotClient::new(key).with_cache_dir(".cache");

    eprintln!("sampling up to {target} {champion} {role} games in {tier}…");
    let samples = sample_bucket(&client, &tier, &champion, &role, target, delay).await?;
    eprintln!("collected {} games", samples.len());

    let bench = analyzer::build_benchmark(&champion, &tier, &role, &samples);
    let dir = std::path::Path::new("data/benchmarks");
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!(
        "{}-{}-{}.json",
        tier.to_lowercase(),
        champion.to_lowercase(),
        role.to_lowercase(),
    ));
    std::fs::write(&path, serde_json::to_string_pretty(&bench)?)?;
    eprintln!("wrote {} ({} metrics)", path.display(), bench.metrics.len());
    Ok(())
}

async fn sample_bucket(
    client: &ingest::RiotClient,
    tier: &str,
    champion: &str,
    role: &str,
    target: usize,
    delay_ms: u64,
) -> Result<Vec<analyzer::MetricSet>> {
    let mut out = Vec::new();

    for div in DIVISIONS {
        let mut page = 1;
        loop {
            let entries = client.league_entries(tier, div, page).await?;
            throttle(delay_ms).await;
            if entries.is_empty() {
                break;
            }
            for e in entries {
                let puuid = match e.puuid {
                    Some(p) => p,
                    None => {
                        let p = client.summoner_puuid(&e.summoner_id).await?;
                        throttle(delay_ms).await;
                        p
                    }
                };
                let ids = client.match_ids(&puuid, 10).await?;
                throttle(delay_ms).await;

                for id in ids {
                    let m = client.get_match(&id).await?;
                    throttle(delay_ms).await;
                    if m.info.game_mode != "CLASSIC" {
                        continue;
                    }
                    let Some(p) = m.info.participants.iter().find(|p| {
                        p.champion_name.eq_ignore_ascii_case(champion) && p.team_position == role
                    }) else {
                        continue;
                    };
                    let tl = client.get_timeline(&id).await?;
                    throttle(delay_ms).await;
                    if let Some(ms) = analyzer::compute_metrics(&p.puuid, &m, &tl) {
                        out.push(ms);
                        if out.len() % 10 == 0 {
                            eprintln!("  {}/{target}", out.len());
                        }
                    }
                    if out.len() >= target {
                        return Ok(out);
                    }
                }
            }
            page += 1;
        }
    }
    Ok(out)
}

async fn throttle(ms: u64) {
    if ms > 0 {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
}
