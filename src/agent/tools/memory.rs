//! save_memory, update_memory, delete_memory, search_memory.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{id, req_id, req_str, tool};
use crate::agent::{fmt_local, parse_local, truncate, Agent, DiscordOut, Turn};
use crate::llm::Llm;
use crate::store::Memory;

const MAX_MEMORY_CHARS: usize = 500;
const MAX_MEMORIES_PER_SCOPE: usize = 200;
const MAX_SEARCH_RESULTS: usize = 10;
const NOTICE_CHARS: usize = 100;
const DAY_MS: i64 = 86_400_000;

pub(super) fn schemas() -> Vec<Value> {
    let expiry = || {
        [
            ("expires_in_days", json!({"type": "integer", "description": "forget after this many days"})),
            ("expires_at", json!({"type": "string", "description": "forget at local time \"YYYY-MM-DD HH:MM\""})),
        ]
    };
    let mut save = json!({
        "content": {"type": "string", "description": "the fact, self-contained, with names (not \"he\"/\"it\")"},
        "scope": {"type": "string", "enum": ["channel", "server"], "description": "channel (default): only this channel; server: every channel of this server"},
    });
    let mut upd = json!({
        "id": id("memory id"),
        "content": {"type": "string", "description": "new text; omit to keep"},
        "no_expiry": {"type": "boolean", "description": "true: never expire"},
    });
    for (k, v) in expiry() {
        save[k] = v.clone();
        upd[k] = v;
    }
    vec![
        tool(
            "save_memory",
            "Remember a durable fact (a person's name or role, a preference, a decision, a deadline) so that later turns \
             can find it with search_memory. Without an expiry it is kept until deleted; give `expires_in_days` or \
             `expires_at` for short-lived facts. Never store secrets, tokens or passwords, or small talk. A confirmation with the id is posted automatically: do not repeat it.",
            save,
            &["content"],
        ),
        tool(
            "update_memory",
            "Edit a memory in place (keeps its id), e.g. to correct it or change its expiry. A confirmation is posted automatically.",
            upd,
            &["id"],
        ),
        tool("delete_memory", "Forget a memory by id. A confirmation is posted automatically.", json!({"id": id("memory id")}), &["id"]),
        tool(
            "search_memory",
            "Search the memories visible in this channel (its own plus its server's). `query` is whitespace-separated \
             keywords (any may match); empty returns the newest. At most 10 results, best match first.",
            json!({"query": {"type": "string"}}),
            &[],
        ),
    ]
}

/// Resolves `expires_in_days` / `expires_at` to unix ms; `None` when neither is given.
fn expiry(args: &Value, now_ms: i64, tz: i32) -> Result<Option<i64>> {
    let at = args.get("expires_at").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let days = args.get("expires_in_days").filter(|v| !v.is_null());
    let when = match (at, days) {
        (None, None) => return Ok(None),
        (Some(at), None) => {
            parse_local(at, tz).ok_or_else(|| anyhow!("expires_at must be local time \"YYYY-MM-DD HH:MM\", got {at:?}"))?
        }
        (None, Some(d)) => {
            let d = d.as_i64().filter(|&d| d > 0).ok_or_else(|| anyhow!("expires_in_days must be a positive integer"))?;
            now_ms.saturating_add(d.saturating_mul(DAY_MS))
        }
        _ => bail!("give at most one of expires_in_days or expires_at"),
    };
    if when <= now_ms {
        bail!("{} is in the past (now is {})", fmt_local(when, tz), fmt_local(now_ms, tz));
    }
    Ok(Some(when))
}

fn clean_content(args: &Value) -> Result<String> {
    let c = req_str(args, "content")?.trim();
    if c.is_empty() {
        bail!("content is empty");
    }
    if c.chars().count() > MAX_MEMORY_CHARS {
        bail!("content is longer than {MAX_MEMORY_CHARS} characters");
    }
    Ok(c.to_string())
}

impl<L: Llm, D: DiscordOut> Agent<L, D> {
    /// Guild of `ch`, written to kv `guild:<ch>` by the gateway handler (None in DMs).
    fn guild_of(&self, ch: u64) -> Result<Option<u64>> {
        Ok(self.db(|s| s.get_kv(&format!("guild:{ch}")))?.and_then(|g| g.parse().ok()))
    }

    fn expiry_label(&self, e: Option<i64>) -> String {
        e.map_or("期限なし".into(), |e| format!("期限 {}", fmt_local(e, self.tz_offset_h)))
    }

    pub(super) async fn save_memory(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let content = clean_content(args)?;
        let server = match args.get("scope").and_then(Value::as_str).unwrap_or("channel") {
            "channel" => false,
            "server" => true,
            _ => bail!("scope must be channel or server"),
        };
        let expires = expiry(args, t.now_ms, self.tz_offset_h)?;
        let (ch, guild) = if server {
            let g = self.guild_of(cur)?.ok_or_else(|| anyhow!("server scope is unavailable here (no server for this channel, e.g. a DM); use channel scope"))?;
            (None, Some(g))
        } else {
            (Some(cur), None)
        };
        let by = t.request.as_ref().map_or("unknown".into(), |m| format!("{} <@{}>", m.author, m.author_id));
        let id = self.db(|s| {
            if s.scope_memory_count(ch, guild)? >= MAX_MEMORIES_PER_SCOPE {
                return Ok(None);
            }
            s.add_memory(ch, guild, &content, expires, &by, t.now_ms).map(Some)
        })?;
        let id = id.ok_or_else(|| anyhow!("this scope already has {MAX_MEMORIES_PER_SCOPE} memories; delete one first"))?;
        let scope = if server { "server" } else { "channel" };
        let label = if server { "サーバー" } else { "チャンネル" };
        let shown = truncate(&content.replace('\n', " "), NOTICE_CHARS);
        let mut v = json!({"ok": true, "id": id, "scope": scope, "expires_at": expires.map(|e| fmt_local(e, self.tz_offset_h))});
        self.notice(t, cur, &format!("📝 記憶 #{id} ({label}, {})\n> {shown}", self.expiry_label(expires)), &mut v).await;
        Ok(v)
    }

    pub(super) async fn update_memory(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let id = req_id(args, "id")?;
        let content = if args.get("content").is_some_and(|c| !c.is_null()) { Some(clean_content(args)?) } else { None };
        let no_expiry = args.get("no_expiry").and_then(Value::as_bool).unwrap_or(false);
        let new_exp = expiry(args, t.now_ms, self.tz_offset_h)?;
        if no_expiry && new_exp.is_some() {
            bail!("no_expiry conflicts with expires_in_days / expires_at");
        }
        if content.is_none() && !no_expiry && new_exp.is_none() {
            bail!("nothing to update: give content, an expiry or no_expiry");
        }
        let exp = if no_expiry { Some(None) } else { new_exp.map(Some) };
        let guild = self.guild_of(cur)?;
        if !self.db(|s| s.update_memory(id as i64, cur, guild, content.as_deref(), exp, t.now_ms))? {
            bail!("no memory {id} here");
        }
        let mut v = json!({"ok": true});
        self.notice(t, cur, &format!("✏️ 記憶更新 #{id}"), &mut v).await;
        Ok(v)
    }

    pub(super) async fn delete_memory(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let id = req_id(args, "id")?;
        let guild = self.guild_of(cur)?;
        if !self.db(|s| s.delete_memory(id as i64, cur, guild, t.now_ms))? {
            bail!("no memory {id} here");
        }
        let mut v = json!({"ok": true});
        self.notice(t, cur, &format!("🗑️ 記憶削除 #{id}"), &mut v).await;
        Ok(v)
    }

    pub(super) async fn search_memory(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let guild = self.guild_of(cur)?;
        let all = self.db(|s| s.visible_memories(cur, guild, t.now_ms))?;
        let query = args.get("query").and_then(Value::as_str).unwrap_or("").to_lowercase();
        let words: Vec<&str> = query.split_whitespace().collect();
        let hits = |m: &Memory| {
            let c = m.content.to_lowercase();
            words.iter().filter(|w| c.contains(**w)).count()
        };
        // ponytail: substring scan over <= 400 rows; switch to FTS5 trigram if the cap grows
        let mut found: Vec<(usize, Memory)> = all.into_iter().map(|m| (hits(&m), m)).filter(|(h, _)| words.is_empty() || *h > 0).collect();
        found.sort_by_key(|(h, _)| std::cmp::Reverse(*h)); // stable: newest first among equal hits
        let list: Vec<Value> = found
            .into_iter()
            .take(MAX_SEARCH_RESULTS)
            .map(|(_, m)| {
                json!({"id": m.id, "content": m.content, "scope": if m.guild_id.is_some() { "server" } else { "channel" },
                       "expires_at": m.expires_at.map(|e| fmt_local(e, self.tz_offset_h)), "created_by": m.created_by})
            })
            .collect();
        Ok(json!({"memories": list}))
    }
}
