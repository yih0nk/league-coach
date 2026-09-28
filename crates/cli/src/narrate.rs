//! Coach-first narration via the Claude Messages API.
//!
//! Kept out of the analyzer on purpose: this is the only I/O in the pipeline,
//! and the analyzer stays a pure function. The model receives the structured
//! `LeakReport` only — never the raw timeline — so it cannot invent events.

use analyzer::LeakReport;
use anyhow::{Context, Result};
use serde_json::json;

const MODEL: &str = "claude-sonnet-5";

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

    let body = json!({
        "model": MODEL,
        "max_tokens": 800,
        "system": SYSTEM,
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
