//! Riot API ingestion: typed client + the Match-V5 / Account-V1 DTOs we consume.
//!
//! Only the fields the analyzer needs are modelled; everything else is ignored
//! by serde. Regional routing defaults to `americas` (NA/BR/LAN/LAS/OCE).

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;

const DEFAULT_ROUTE: &str = "americas";
const DEFAULT_PLATFORM: &str = "na1";

/// A thin, typed wrapper over the Riot HTTP API.
pub struct RiotClient {
    http: reqwest::Client,
    api_key: String,
    route: String,
    platform: String,
    cache_dir: Option<PathBuf>,
}

impl RiotClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::new(),
            api_key: api_key.into(),
            route: DEFAULT_ROUTE.to_string(),
            platform: DEFAULT_PLATFORM.to_string(),
            cache_dir: None,
        }
    }

    /// Cache immutable match/timeline responses as JSON under `dir`. Matches
    /// never change once played, so a cached one is never re-fetched — the key
    /// lever against the Riot rate limit and what makes bulk pulls resumable.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Override the regional route (`americas` | `asia` | `europe`).
    pub fn with_route(mut self, route: impl Into<String>) -> Self {
        self.route = route.into();
        self
    }

    /// Override the platform host (`na1`, `euw1`, `kr`, ...) for ranked/summoner APIs.
    pub fn with_platform(mut self, platform: impl Into<String>) -> Self {
        self.platform = platform.into();
        self
    }

    /// One page (up to 205) of ranked solo-queue players in a tier+division.
    pub async fn league_entries(
        &self,
        tier: &str,
        division: &str,
        page: u32,
    ) -> Result<Vec<LeagueEntry>> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/league/v4/entries/RANKED_SOLO_5x5/{}/{}?page={}",
            self.platform, tier, division, page,
        );
        self.get(&url).await
    }

    /// Resolve a summonerId to its puuid.
    pub async fn summoner_puuid(&self, summoner_id: &str) -> Result<String> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/summoner/v4/summoners/{}",
            self.platform, summoner_id,
        );
        let s: Summoner = self.get(&url).await?;
        Ok(s.puuid)
    }

    /// Ranked solo (tier, division) for a puuid, if they are ranked.
    pub async fn rank_by_puuid(&self, puuid: &str) -> Result<Option<(String, String)>> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/league/v4/entries/by-puuid/{}",
            self.platform, puuid,
        );
        let entries: Vec<RankEntry> = self.get(&url).await?;
        Ok(entries
            .into_iter()
            .find(|e| e.queue_type == "RANKED_SOLO_5x5")
            .map(|e| (e.tier, e.rank)))
    }

    async fn get_raw(&self, url: &str) -> Result<String> {
        let resp = self
            .http
            .get(url)
            .header("X-Riot-Token", &self.api_key)
            .send()
            .await
            .with_context(|| format!("request failed: {url}"))?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            anyhow::bail!("Riot API returned {status} for {url}: {body}");
        }
        Ok(body)
    }

    async fn get<T: serde::de::DeserializeOwned>(&self, url: &str) -> Result<T> {
        let body = self.get_raw(url).await?;
        serde_json::from_str(&body).with_context(|| format!("failed to decode response from {url}"))
    }

    /// Fetch `url`, caching the raw JSON under `cache_dir/<key>.json` when a
    /// cache dir is set. Only use for immutable resources (matches, timelines).
    async fn cached_get<T: serde::de::DeserializeOwned>(&self, key: &str, url: &str) -> Result<T> {
        let Some(dir) = &self.cache_dir else {
            return self.get(url).await;
        };
        let path = dir.join(format!("{key}.json"));
        if let Ok(s) = std::fs::read_to_string(&path) {
            if let Ok(v) = serde_json::from_str::<T>(&s) {
                return Ok(v);
            }
        }
        let body = self.get_raw(url).await?;
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(&path, &body);
        serde_json::from_str(&body).with_context(|| format!("failed to decode response from {url}"))
    }

    /// Resolve a Riot ID (`gameName` + `tagLine`) to an account (puuid).
    pub async fn account_by_riot_id(&self, game_name: &str, tag_line: &str) -> Result<Account> {
        let url = format!(
            "https://{}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{}/{}",
            self.route,
            encode(game_name),
            encode(tag_line),
        );
        self.get(&url).await
    }

    /// Most recent match IDs for a puuid, newest first.
    pub async fn match_ids(&self, puuid: &str, count: u8) -> Result<Vec<String>> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/match/v5/matches/by-puuid/{}/ids?start=0&count={}",
            self.route, puuid, count,
        );
        self.get(&url).await
    }

    pub async fn get_match(&self, match_id: &str) -> Result<Match> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/match/v5/matches/{}",
            self.route, match_id,
        );
        self.cached_get(match_id, &url).await
    }

    pub async fn get_timeline(&self, match_id: &str) -> Result<Timeline> {
        let url = format!(
            "https://{}.api.riotgames.com/lol/match/v5/matches/{}/timeline",
            self.route, match_id,
        );
        self.cached_get(&format!("{match_id}-timeline"), &url).await
    }
}

/// Minimal percent-encoding for path segments (Riot IDs may contain spaces).
fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeagueEntry {
    pub summoner_id: String,
    /// Present on newer API responses; otherwise resolve via `summoner_puuid`.
    #[serde(default)]
    pub puuid: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RankEntry {
    pub queue_type: String,
    pub tier: String,
    pub rank: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Summoner {
    pub puuid: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Account {
    pub puuid: String,
    #[serde(default)]
    pub game_name: Option<String>,
    #[serde(default)]
    pub tag_line: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct Match {
    pub metadata: MatchMetadata,
    pub info: MatchInfo,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MatchMetadata {
    pub match_id: String,
    /// puuids in participant-id order (index 0 == participantId 1).
    pub participants: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MatchInfo {
    pub game_duration: i64,
    #[serde(default)]
    pub game_mode: String,
    pub participants: Vec<Participant>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Participant {
    pub puuid: String,
    pub participant_id: i64,
    pub champion_name: String,
    pub team_id: i64,
    #[serde(default)]
    pub team_position: String,
    pub win: bool,
    pub kills: i64,
    pub deaths: i64,
    pub assists: i64,
}

#[derive(Debug, Deserialize)]
pub struct Timeline {
    pub info: TimelineInfo,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineInfo {
    pub frame_interval: i64,
    pub frames: Vec<Frame>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Frame {
    pub timestamp: i64,
    #[serde(default)]
    pub events: Vec<Event>,
    pub participant_frames: HashMap<String, ParticipantFrame>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParticipantFrame {
    pub participant_id: i64,
    pub position: Position,
    #[serde(default)]
    pub current_gold: i64,
    #[serde(default)]
    pub total_gold: i64,
    #[serde(default)]
    pub level: i64,
    #[serde(default)]
    pub xp: i64,
    #[serde(default)]
    pub minions_killed: i64,
    #[serde(default)]
    pub jungle_minions_killed: i64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Position {
    pub x: i64,
    pub y: i64,
}

/// A timeline event. Fields are optional because the shape varies by `kind`;
/// we capture the union of what the Day-1 extractors need (kills, monsters).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Event {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default)]
    pub killer_id: Option<i64>,
    #[serde(default)]
    pub victim_id: Option<i64>,
    #[serde(default)]
    pub assisting_participant_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub position: Option<Position>,
    #[serde(default)]
    pub monster_type: Option<String>,
    #[serde(default)]
    pub monster_sub_type: Option<String>,
    /// Actor for participant-scoped events (ITEM_PURCHASED, SKILL_LEVEL_UP, ...).
    #[serde(default)]
    pub participant_id: Option<i64>,
    /// Data Dragon item id (ITEM_PURCHASED / ITEM_SOLD / ITEM_DESTROYED).
    #[serde(default)]
    pub item_id: Option<i64>,
    /// Ability leveled (SKILL_LEVEL_UP): 1=Q, 2=W, 3=E, 4=R.
    #[serde(default)]
    pub skill_slot: Option<i64>,
    /// Who placed a ward (WARD_PLACED). Ward events carry no coordinates.
    #[serde(default)]
    pub creator_id: Option<i64>,
    /// Ward kind (WARD_PLACED): e.g. YELLOW_TRINKET, CONTROL_WARD, SIGHT_WARD.
    #[serde(default)]
    pub ward_type: Option<String>,
}
