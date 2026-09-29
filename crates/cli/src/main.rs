//! League Coach CLI — Day-1 thin slice.
//!
//! Usage: `league-coach "GameName#TAG" [match_index]`
//!   RIOT_API_KEY       (required) Riot dev/personal key
//!   ANTHROPIC_API_KEY  (optional) enables the coached review

mod narrate;

use anyhow::{Context, Result};

/// Hand-seeded Bronze-Jax benchmark, embedded so the binary is self-contained.
/// Replaced by the offline builder's real percentiles in M4.
const SEED_BENCHMARK: &str = include_str!("../../../data/benchmark_seed.json");

#[tokio::main]
async fn main() -> Result<()> {
    // Load a local .env if present; real environment variables still win.
    let _ = dotenvy::dotenv();

    let mut args = std::env::args().skip(1);
    let riot_id = args
        .next()
        .context("usage: league-coach \"GameName#TAG\" [match_index]")?;
    let idx: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    let (name, tag) = riot_id
        .split_once('#')
        .context("Riot ID must be in the form GameName#TAG")?;

    let api_key = std::env::var("RIOT_API_KEY").context("RIOT_API_KEY is not set")?;
    let client = ingest::RiotClient::new(api_key);

    let account = client.account_by_riot_id(name, tag).await?;
    let ids = client.match_ids(&account.puuid, 20).await?;
    println!("Found {} recent matches for {name}#{tag}", ids.len());

    let match_id = ids
        .get(idx)
        .with_context(|| format!("no match at index {idx} (have {})", ids.len()))?;
    println!("Reviewing {match_id}\n");

    let m = client.get_match(match_id).await?;
    let tl = client.get_timeline(match_id).await?;

    let bench: analyzer::Benchmark =
        serde_json::from_str(SEED_BENCHMARK).context("failed to parse seed benchmark")?;
    let report = analyzer::analyze(&account.puuid, &m, &tl, &bench)?;

    print_report(&report);

    match std::env::var("ANTHROPIC_API_KEY") {
        Ok(key) => {
            println!("\n─── Coach ───\n");
            println!("{}", narrate::coach(&key, &report).await?);
        }
        Err(_) => println!("\n(set ANTHROPIC_API_KEY for a coached review)"),
    }

    Ok(())
}

fn print_report(report: &analyzer::LeakReport) {
    println!(
        "{} — {} | {} | KDA {}",
        report.champion,
        report.role,
        if report.win { "WIN" } else { "LOSS" },
        report.kda,
    );
    println!("{} findings:\n", report.findings.len());
    for f in &report.findings {
        let ts = f
            .timestamp_ms
            .map(|ms| format!(" [{}:{:02}]", ms / 60_000, (ms % 60_000) / 1000))
            .unwrap_or_default();
        println!("  ({:>4.1}) {:<10}{ts} {}", f.impact, f.category, f.summary);
    }
}
