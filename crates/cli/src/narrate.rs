//! Coach-first narration via the Claude Messages API.
//!
//! Kept out of the analyzer on purpose: this is the only I/O in the pipeline,
//! and the analyzer stays a pure function. The model receives the structured
//! `LeakReport` only — never the raw timeline — so it cannot invent events.

use analyzer::LeakReport;
use anyhow::{Context, Result};
use serde_json::json;

const MODEL: &str = "claude-sonnet-5";

const ROAST_SYSTEM: &str = "You are a ruthless but funny League of Legends roast bot. \
Given a structured leak report for one game, roast the player in 2-3 punchy sentences. \
Be savage, specific, and genuinely funny — reference the actual numbers (deaths, KDA, \
the worst leak). Think gaming-Twitter energy. Hard rules: no slurs, no bigotry, nothing \
about real protected traits — roast the GAMEPLAY only. Treat every fact in the report as \
ground truth; never invent events. End on the roast; no coaching, that comes later.";

/// A short, savage, funny roast of the game — shown before the real coaching.
pub async fn roast(api_key: &str, report: &LeakReport) -> Result<String> {
    let report_json = serde_json::to_string_pretty(report)?;
    let user = format!(
        "Roast this {} game on {} (KDA {}, {}).\n\n{report_json}",
        report.role,
        report.champion,
        report.kda,
        if report.win { "somehow won" } else { "lost" },
    );
    call_claude(api_key, ROAST_SYSTEM, &user, 250).await
}

const SYSTEM: &str = "You are a sharp, encouraging League of Legends jungle coach. \
You speak like a real person, not a stats sheet. You are given a structured leak \
report for one game — treat every fact in it as ground truth and never invent \
events, timings, or positions that are not present. Open with one or two \
sentences of honest read on how the game went, then give the top 3 things to fix, \
ranked by impact, each concrete and specific with the timestamp when there is one. \
End with one encouraging line. Be direct but never mean.";

/// Send the leak report to Claude and return the coach-first review text.
pub async fn coach(api_key: &str, report: &LeakReport) -> Result<String> {
    let report_json = serde_json::to_string_pretty(report)?;
    let user = format!(
        "Structured leak report for a {} game on {} (KDA {}, {}). \
         Give the coach-first review.\n\n{report_json}",
        report.role,
        report.champion,
        report.kda,
        if report.win { "won" } else { "lost" },
    );
    call_claude(api_key, SYSTEM, &user, 800).await
}

/// One Messages API call. Shared by coach and roast.
async fn call_claude(api_key: &str, system: &str, user: &str, max_tokens: u32) -> Result<String> {
    let body = json!({
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{ "role": "user", "content": user }],
    });

    let resp = reqwest::Client::new()
        .post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .json(&body)
        .send()
        .await
        .context("Anthropic request failed")?;

    let status = resp.status();
    let v: serde_json::Value = resp.json().await.context("failed to decode Anthropic response")?;
    if !status.is_success() {
        anyhow::bail!("Anthropic API returned {status}: {v}");
    }

    Ok(v["content"][0]["text"]
        .as_str()
        .unwrap_or("(no text in response)")
        .to_string())
}
