//! League Coach CLI.
//!
//! Usage:
//!   league-coach "GameName#TAG" [match_index]   review one game (default: most recent)
//!   league-coach "GameName#TAG" --list          list your last 20 games with indexes
//!   league-coach "GameName#TAG" [index] --json   print the leak report as JSON
//!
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

    let args: Vec<String> = std::env::args().skip(1).collect();
    let riot_id = args
        .first()
        .context("usage: league-coach \"GameName#TAG\" [match_index] [--list|--json]")?;
    let list = args.iter().any(|a| a == "--list");
    let json = args.iter().any(|a| a == "--json");
    let no_roast = args.iter().any(|a| a == "--no-roast");
    let bucket_override = args
        .iter()
        .position(|a| a == "--bucket")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let idx: usize = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let (name, tag) = riot_id
        .split_once('#')
        .context("Riot ID must be in the form GameName#TAG")?;

    let api_key = std::env::var("RIOT_API_KEY").context("RIOT_API_KEY is not set")?;
    let client = ingest::RiotClient::new(api_key);

    let account = client.account_by_riot_id(name, tag).await?;
    let ids = client.match_ids(&account.puuid, 20).await?;

    if list {
        return list_matches(&client, &account.puuid, &ids, name, tag).await;
    }

    println!("Found {} recent matches for {name}#{tag}", ids.len());
    let match_id = ids
        .get(idx)
        .with_context(|| format!("no match at index {idx} (have {})", ids.len()))?;
    if !json {
        println!("Reviewing {match_id}\n");
    }

    let m = client.get_match(match_id).await?;
    let tl = client.get_timeline(match_id).await?;

    let bench = match &bucket_override {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read bucket {path}"))?;
            serde_json::from_str(&text).with_context(|| format!("failed to parse bucket {path}"))?
        }
        None => load_bucket(&client, &account.puuid, &m)
            .await
            .unwrap_or_else(|| serde_json::from_str(SEED_BENCHMARK).expect("seed benchmark parses")),
    };
    if !json {
        println!("Benchmark: {} {} {}\n", bench.rank, bench.champion, bench.role);
    }
    let report = analyzer::analyze(&account.puuid, &m, &tl, &bench)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let anthropic_key = std::env::var("ANTHROPIC_API_KEY").ok();

    // Roast first — the funny hook before the real coaching.
    if let Some(key) = &anthropic_key {
        if !no_roast {
            println!("─── Roast ───\n");
            println!("{}\n", narrate::roast(key, &report).await?);
        }
    }

    print_report(&report);

    match &anthropic_key {
        Some(key) => {
            println!("\n─── Coach ───\n");
            println!("{}", narrate::coach(key, &report).await?);
        }
        None => println!("\n(set ANTHROPIC_API_KEY for a roast + coached review)"),
    }

    Ok(())
}

/// List the last 20 games with champion, role, result, and KDA so you can pick
/// the index to review.
async fn list_matches(
    client: &ingest::RiotClient,
    puuid: &str,
    ids: &[String],
    name: &str,
    tag: &str,
) -> Result<()> {
    println!("Last {} games for {name}#{tag}:\n", ids.len());
    for (i, id) in ids.iter().enumerate() {
        match client.get_match(id).await {
            Ok(m) => {
                if let Some(me) = m.info.participants.iter().find(|p| p.puuid == puuid) {
                    println!(
                        "  {i:>2}  {:<12} {:<8} {:<4} {}/{}/{}",
                        me.champion_name,
                        if me.team_position.is_empty() {
                            "-"
                        } else {
                            &me.team_position
                        },
                        if me.win { "WIN" } else { "LOSS" },
                        me.kills,
                        me.deaths,
                        me.assists,
                    );
                }
            }
            Err(e) => println!("  {i:>2}  {id}  (fetch failed: {e})"),
        }
    }
    Ok(())
}

/// Load the benchmark bucket matching the player's rank and the reviewed
/// game's champion + role from `data/benchmarks/`. `None` → caller falls back
/// to the embedded seed. Never fails the review on a rank-lookup error.
async fn load_bucket(
    client: &ingest::RiotClient,
    puuid: &str,
    m: &ingest::Match,
) -> Option<analyzer::Benchmark> {
    let me = m.info.participants.iter().find(|p| p.puuid == puuid)?;
    let tier = match client.rank_by_puuid(puuid).await {
        Ok(Some((tier, _div))) => tier,
        _ => return None,
    };
    let path = format!(
        "data/benchmarks/{}-{}-{}.json",
        tier.to_lowercase(),
        me.champion_name.to_lowercase(),
        me.team_position.to_lowercase(),
    );
    let text = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&text).ok()
}

fn print_report(report: &analyzer::LeakReport) {
    println!(
        "{} — {} | {} | KDA {}",
        report.champion,
        report.role,
        if report.win { "WIN" } else { "LOSS" },
        report.kda,
    );
    let s = &report.scorecard;
    let kp = s
        .kill_participation
        .map(|v| format!("{:.0}%", v * 100.0))
        .unwrap_or_else(|| "–".into());
    let cs = s.cs_at_10.map(|v| v.to_string()).unwrap_or_else(|| "–".into());
    let gd = s
        .jungle_gold_diff_15
        .map(|v| format!("{v:+}"))
        .unwrap_or_else(|| "–".into());
    println!("KP {kp} | CS@10 {cs} | wards {} | jg gold@15 {gd}", s.wards_placed);
    println!("\n{} findings:\n", report.findings.len());
    for f in &report.findings {
        let ts = f
            .timestamp_ms
            .map(|ms| format!(" [{}:{:02}]", ms / 60_000, (ms % 60_000) / 1000))
            .unwrap_or_default();
        println!("  ({:>4.1}) {:<16}{ts} {}", f.impact, f.category, f.summary);
    }
}
