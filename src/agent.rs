//! Tools, dispatch and the per-tick agent loop.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, NaiveDateTime, TimeZone};
use serde::Deserialize;
use serde_json::{json, Value};

#[cfg(test)]
use crate::llm::FunctionCall;
use crate::llm::{Llm, Message, ToolCall};
use crate::split::split_message;
use crate::store::{group_bursts, Msg, Schedule, Store};
use crate::timing::RateLimiter;

const DISCORD_MAX_CHARS: usize = 2000;
const SYSTEM_PROMPT: &str = include_str!("../prompts/system.md");
const REFLECTION_PROMPT: &str = "You are reviewing your own recent behaviour as a Discord chat member. \
Look at what you posted and how people reacted or replied. Then call update_notes with a short \
list (at most 10 bullet points) of concrete guidelines for yourself: what worked, what to do \
less, what people seem to want. Keep the useful parts of your current notes. If nothing \
should change, call done.";
const BACKGROUND_MESSAGES: usize = 5;
const CONTEXT_MESSAGES: usize = 10;
const BACKGROUND_CHARS: usize = 200;
const REFLECT_AFTER_MS: i64 = 6 * 3_600_000;
const REFLECT_AFTER_MESSAGES: usize = 10;
const MENTION_REFUSAL: &str = "you were mentioned: reply or react before ending";
const SCHEDULE_REFUSAL: &str = "this is a scheduled task: post the result with send_message before ending";
const MAX_SCHEDULES_PER_CHANNEL: usize = 20;
const MAX_SCHEDULE_PROMPT_CHARS: usize = 1000;
const LATE_AFTER_MS: i64 = 60_000;
/// A relative schedule whose time already passed (long backlog) fires this soon instead.
const OVERDUE_DELAY_MS: i64 = 5_000;
const NOTICE_PROMPT_CHARS: usize = 100;

/// Fixed offset (no DST). Panics outside -23..=23 h; `main` validates TZ_OFFSET_HOURS.
fn tz(offset_h: i32) -> FixedOffset {
    FixedOffset::east_opt(offset_h * 3600).expect("UTC offset out of range")
}

/// "YYYY-MM-DD HH:MM" in local time -> unix ms.
pub fn parse_local(s: &str, offset_h: i32) -> Option<i64> {
    let naive = NaiveDateTime::parse_from_str(s.trim(), "%Y-%m-%d %H:%M").ok()?;
    Some(tz(offset_h).from_local_datetime(&naive).single()?.timestamp_millis())
}

/// unix ms -> "2026-12-01 (Tue) 14:03 (UTC+09:00)".
pub fn fmt_local(ms: i64, offset_h: i32) -> String {
    DateTime::from_timestamp_millis(ms)
        .map(|d| d.with_timezone(&tz(offset_h)).format("%Y-%m-%d (%a) %H:%M (UTC%:z)").to_string())
        .unwrap_or_default()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EndReason {
    NoToolCall,
    Done,
    MaxSteps,
}

#[derive(Debug)]
pub struct Outcome {
    pub end: EndReason,
    /// (tool name, raw arguments) in call order.
    pub calls: Vec<(String, String)>,
}

/// Title of every code-posted notice embed (also prefixed to the stored text), so nobody takes it for the agent speaking.
pub const SYSTEM_NOTICE_HEADER: &str = "⚙️ システム通知（自動投稿・エージェントの発言ではありません）";
/// Discord blurple-grey; keeps notices visually apart from the agent's own embeds.
const SYSTEM_NOTICE_COLOR: u32 = 0x99AAB5;

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Embed {
    pub title: Option<String>,
    pub description: Option<String>,
    pub color: Option<u32>,
}

/// Outgoing side of Discord; serenity in production, `FakeDiscord` in tests.
#[async_trait]
pub trait DiscordOut: Send + Sync {
    /// Returns the id of the sent message.
    async fn send(&self, channel: u64, content: &str, reply_to: Option<u64>, embed: Option<&Embed>) -> Result<u64>;
    async fn react(&self, channel: u64, message: u64, emoji: &str) -> Result<()>;
    async fn history(&self, channel: u64, before: Option<u64>, limit: u8) -> Result<Vec<Msg>>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    Tick,
    Reflection,
}

/// State of one tick / reflection run. Nothing here survives the run.
pub struct Turn {
    pub mode: Mode,
    /// The channel this tick is about (`None` for reflection). Writes are limited to it.
    pub channel: Option<u64>,
    pub now: Instant,
    pub now_ms: i64,
    pub ended: bool,
    /// (tool name, raw arguments) in call order, for logs and the dry run.
    pub calls: Vec<(String, String)>,
    stale_refused: HashSet<u64>,
    /// read_chat returned a message that mentions the bot (DMs count as mentions).
    mentioned: bool,
    /// Newest message read_chat returned this turn: the request a `schedule` answers.
    request: Option<Msg>,
    /// A send_message or add_reaction went through this turn.
    responded: bool,
    /// A send_message went through this turn.
    sent: bool,
    /// Scheduled turn: ending without a send_message is refused once.
    pub must_post: bool,
    end_refused: bool,
}

impl Turn {
    pub fn new(mode: Mode, channel: Option<u64>, now: Instant, now_ms: i64) -> Self {
        Self { mode, channel, now, now_ms, ended: false, calls: Vec::new(), stale_refused: HashSet::new(),
               mentioned: false, request: None, responded: false, sent: false, must_post: false, end_refused: false }
    }

    /// Ending a scheduled turn without a post, or with an unanswered mention, is refused
    /// once (returns the refusal); the second attempt goes through.
    fn refuse_end(&mut self) -> Option<&'static str> {
        if self.end_refused {
            return None;
        }
        let why = if self.must_post && !self.sent {
            tracing::info!("schedule guard: refused ending without send_message");
            SCHEDULE_REFUSAL
        } else if self.mentioned && !self.responded {
            tracing::info!("mention guard: refused ending without reply or reaction");
            MENTION_REFUSAL
        } else {
            return None;
        };
        self.end_refused = true;
        Some(why)
    }
}

fn tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }
    })
}

pub fn tool_schemas(mode: Mode) -> Vec<Value> {
    let id = |d: &str| json!({"type": "string", "description": d});
    match mode {
        Mode::Tick => vec![
            tool(
                "read_chat",
                "Read unread messages of the current channel (and mark them read). Consecutive posts by one author are grouped into one block. \
                 `context` (if present) is the earlier conversation, already handled, including your own messages (author \"you (bot)\"): \
                 use it to understand follow-ups, do not respond to it again. \
                 `reactions_to_you` (if present) are new reactions on your own messages: feedback. \
                 ❓/🤔: clarify or expand (send_message with reply_to = your message). ❌/👎: reconsider and correct if wrong. \
                 Otherwise usually ignore. Never thank people for reactions.",
                json!({"channel_id": id("optional; must be the current channel"), "limit": {"type": "integer"}}),
                &[],
            ),
            tool(
                "read_channel",
                "Look at recent messages of another channel for background (read-only; you cannot reply there this turn).",
                json!({"channel_id": id("channel id"), "limit": {"type": "integer"}}),
                &["channel_id"],
            ),
            tool(
                "read_history",
                "Fetch older messages of a channel from Discord for more context.",
                json!({"channel_id": id("channel id"), "before_id": id("optional message id"), "limit": {"type": "integer"}}),
                &["channel_id"],
            ),
            tool(
                "send_message",
                "Post a message (markdown, ``` code blocks). Optionally reply to a message and attach an embed.",
                json!({
                    "channel_id": id("channel id"),
                    "content": {"type": "string"},
                    "reply_to": id("optional message id to reply to"),
                    "embed": {"type": "object", "properties": {
                        "title": {"type": "string"}, "description": {"type": "string"}, "color": {"type": "integer"}}},
                }),
                &["channel_id", "content"],
            ),
            tool(
                "add_reaction",
                "React to a message with a Unicode emoji or a custom emoji name:id.",
                json!({"channel_id": id("channel id"), "message_id": id("message id"), "emoji": {"type": "string"}}),
                &["channel_id", "message_id", "emoji"],
            ),
            tool(
                "ignore",
                "Deliberately do nothing this turn. Ends the turn. Not allowed for a message that mentions you (mentions_me): reply or react to it instead.",
                json!({"reason": {"type": "string"}}),
                &["reason"],
            ),
            tool(
                "sleep",
                "Wake up again after this many seconds even if nobody posts.",
                json!({"seconds": {"type": "integer"}}),
                &["seconds"],
            ),
            tool(
                "schedule",
                "Schedule a task in the current channel: at that time you get a turn with `prompt` as the task and must post \
                 the result. Use for reminders (\"remind me in 3 days\") and recurring posts (\"every Monday 9:00\"). \
                 Give exactly one of `at` (local time \"YYYY-MM-DD HH:MM\") or `in_minutes`. `repeat`: none (default), \
                 daily, or weekly (same weekday and time as `at`). `in_minutes` counts from the request message, not from now. \
                 A confirmation with the id and the resolved time is posted to the channel automatically: do not repeat it.",
                json!({
                    "prompt": {"type": "string", "description": "what to do or say then, self-contained; no <@…> mentions (the asker is recorded automatically)"},
                    "at": {"type": "string", "description": "local time \"YYYY-MM-DD HH:MM\""},
                    "in_minutes": {"type": "integer"},
                    "repeat": {"type": "string", "enum": ["none", "daily", "weekly"]},
                }),
                &["prompt"],
            ),
            tool("list_schedules", "List this channel's scheduled tasks.", json!({}), &[]),
            tool("cancel_schedule", "Cancel one of this channel's scheduled tasks by id. A confirmation is posted automatically.", json!({"id": id("schedule id")}), &["id"]),
            tool("done", "End the turn. If a message mentions you (mentions_me), reply or react to it first.", json!({}), &[]),
        ],
        Mode::Reflection => vec![
            tool(
                "update_notes",
                "Replace your learned guidelines with this text.",
                json!({"text": {"type": "string"}}),
                &["text"],
            ),
            tool("done", "End without changing the notes.", json!({}), &[]),
        ],
    }
}

fn opt_id(args: &Value, key: &str) -> Result<Option<u64>> {
    match args.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(None),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok().filter(|&id| id != 0).map(Some),
        Some(Value::Number(n)) => n.as_u64().filter(|&id| id != 0).map(Some),
        Some(_) => None,
    }
    .ok_or_else(|| anyhow!("{key} must be a non-zero numeric id"))
}

fn req_id(args: &Value, key: &str) -> Result<u64> {
    opt_id(args, key)?.ok_or_else(|| anyhow!("missing {key}"))
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key).and_then(Value::as_str).ok_or_else(|| anyhow!("missing {key}"))
}

/// First `n` chars, with `…` when cut.
fn truncate(s: &str, n: usize) -> String {
    let mut t: String = s.chars().take(n).collect();
    if t.len() < s.len() {
        t.push('…');
    }
    t
}

fn msg_json(m: &Msg, reactions: &[(String, u32)]) -> Value {
    let mut v = json!({"id": m.id.to_string(), "content": m.content});
    if let Some(r) = m.reply_to {
        v["reply_to"] = r.to_string().into();
    }
    if m.mentions_me {
        v["mentions_me"] = true.into();
    }
    if !reactions.is_empty() {
        v["reactions"] = reactions.iter().map(|(e, n)| format!("{e}x{n}")).collect::<Vec<_>>().into();
    }
    v
}

/// Burst-grouped messages as read_chat / read_channel return them.
fn blocks_json(s: &Store, msgs: Vec<Msg>) -> rusqlite::Result<Vec<Value>> {
    let mut out = Vec::new();
    for b in group_bursts(msgs) {
        let mut ms = Vec::new();
        for m in &b.messages {
            ms.push(msg_json(m, &s.reactions(m.id)?));
        }
        out.push(json!({"channel_id": b.channel_id.to_string(), "author": b.author, "messages": ms}));
    }
    Ok(out)
}

pub struct Agent<L, D> {
    pub llm: L,
    pub discord: D,
    pub store: Arc<Mutex<Store>>,
    pub allowed: Vec<u64>,
    pub max_steps: usize,
    /// Local time zone as a fixed UTC offset in hours (TZ_OFFSET_HOURS).
    pub tz_offset_h: i32,
    limiter: RateLimiter,
}

impl<L: Llm, D: DiscordOut> Agent<L, D> {
    pub fn new(llm: L, discord: D, store: Arc<Mutex<Store>>, allowed: Vec<u64>) -> Self {
        Self { llm, discord, store, allowed, max_steps: 8, tz_offset_h: 9, limiter: RateLimiter::default() }
    }

    /// Prompt for one tick. Rebuilt from the DB every time (Ralph-style: no carried context).
    fn system_prompt(&self, channel: u64) -> Result<String> {
        // Discord nickname of the bot in this channel's server (set by the gateway handler),
        // else its global name.
        let name = self.db(|s| Ok(s.get_kv(&format!("bot_name:{channel}"))?.or(s.get_kv("bot_name")?)))?;
        let mut p = SYSTEM_PROMPT.replace("{name}", name.as_deref().unwrap_or("the bot"));
        if let Some(notes) = self.db(|s| s.get_kv("notes"))? {
            p.push_str("\n# Learned notes (from your own reflection)\n");
            p.push_str(&notes);
            p.push('\n');
        }
        let mut bg = String::new();
        for &ch in self.allowed.iter().filter(|&&c| c != channel) {
            let msgs = self.db(|s| s.recent(ch, BACKGROUND_MESSAGES))?;
            if msgs.is_empty() {
                continue;
            }
            bg.push_str(&format!("## channel {ch}\n"));
            for m in msgs {
                bg.push_str(&format!("{}: {}\n", m.author, truncate(&m.content, BACKGROUND_CHARS)));
            }
        }
        if !bg.is_empty() {
            p.push_str("\n# Other channels (background only — do not reply to these here)\n");
            p.push_str(&bg);
        }
        Ok(p)
    }

    /// One turn about one channel.
    pub async fn tick(&mut self, channel: u64, now: Instant, now_ms: i64) -> Result<Outcome> {
        let (unread, reactions) = self.db(|s| Ok((s.unread_count(Some(channel))?, s.pending_reaction_count(channel)?)))?;
        let extra = if reactions > 0 { format!(" and {reactions} new reactions to your messages") } else { String::new() };
        let user = format!(
            "New turn for channel {channel}. Current time: {}. There are {} unread messages{extra} in channel {channel}. \
             Call read_chat, then decide: reply, react, or ignore.",
            fmt_local(now_ms, self.tz_offset_h),
            unread - reactions
        );
        let system = self.system_prompt(channel)?;
        self.run_loop(Turn::new(Mode::Tick, Some(channel), now, now_ms), system, user).await
    }

    /// A turn that runs due schedules of `channel`. They are advanced first, so a failing
    /// turn cannot refire them forever (at-most-once).
    pub async fn scheduled_tick(&mut self, channel: u64, due: &[Schedule], now: Instant, now_ms: i64) -> Result<Outcome> {
        let mut tasks = String::new();
        for s in due {
            self.db(|st| st.advance_schedule(s.id, now_ms))?;
            let late = now_ms - s.next_at;
            let late = if late > LATE_AFTER_MS { format!(", late by {} min (the bot was down)", late / 60_000) } else { String::new() };
            tasks.push_str(&format!(
                "- #{} set by {}, due {}{late}: {}\n",
                s.id,
                s.created_by,
                fmt_local(s.next_at, self.tz_offset_h),
                s.prompt
            ));
        }
        let unread = self.db(|s| s.unread_count(Some(channel)))?;
        let user = format!(
            "Scheduled turn for channel {channel}. Current time: {}.\nScheduled task(s) due now:\n{tasks}\
             Do the task(s) and post the result in this channel with send_message. \
             There are also {unread} unread messages in channel {channel}: call read_chat first.",
            fmt_local(now_ms, self.tz_offset_h)
        );
        let system = self.system_prompt(channel)?;
        let mut t = Turn::new(Mode::Tick, Some(channel), now, now_ms);
        t.must_post = true;
        self.run_loop(t, system, user).await
    }

    /// LLM <-> tools until the model stops calling tools, calls done/ignore, or max_steps.
    pub async fn run_loop(&mut self, mut t: Turn, system: String, user: String) -> Result<Outcome> {
        let tools = tool_schemas(t.mode);
        let mut msgs = vec![Message::new("system", system), Message::new("user", user)];
        for _ in 0..self.max_steps {
            let reply = self.llm.chat(&msgs, &tools).await?;
            let calls: Vec<ToolCall> = reply.tool_calls.clone().unwrap_or_default();
            msgs.push(reply);
            if calls.is_empty() {
                if let Some(why) = t.refuse_end() {
                    msgs.push(Message::new("user", why));
                    continue;
                }
                return Ok(Outcome { end: EndReason::NoToolCall, calls: t.calls });
            }
            for c in &calls {
                let result = self.dispatch(&mut t, &c.function.name, &c.function.arguments).await;
                tracing::info!(tool = %c.function.name, args = %c.function.arguments, %result, "tool call");
                msgs.push(Message::tool_result(&c.id, result));
            }
            if t.ended {
                return Ok(Outcome { end: EndReason::Done, calls: t.calls });
            }
        }
        tracing::warn!(max_steps = self.max_steps, "agent loop hit max_steps");
        Ok(Outcome { end: EndReason::MaxSteps, calls: t.calls })
    }

    /// Pending `sleep` wake times (channel, unix ms) over the allowed channels.
    pub fn wake_times(&self) -> Result<Vec<(u64, i64)>> {
        let mut out = Vec::new();
        for &ch in &self.allowed {
            if let Some(w) = self.db(|s| s.get_kv(&format!("next_wake_at:{ch}")))?.and_then(|v| v.parse().ok()) {
                out.push((ch, w));
            }
        }
        Ok(out)
    }

    pub fn clear_wake(&self, channel: u64) -> Result<()> {
        self.db(|s| s.set_kv(&format!("next_wake_at:{channel}"), ""))
    }

    /// Reflection is due after 6h or 10 bot messages since the last one (and only if
    /// the bot said anything). The first call only starts the clock.
    pub fn should_reflect(&self, now_ms: i64) -> Result<bool> {
        let Some(last) = self.db(|s| s.get_kv("last_reflection_at"))? else {
            self.db(|s| s.set_kv("last_reflection_at", &now_ms.to_string()))?;
            return Ok(false);
        };
        let last: i64 = last.parse().unwrap_or(0);
        let said = self.db(|s| s.bot_messages_since(last))?;
        Ok(said >= REFLECT_AFTER_MESSAGES || (said > 0 && now_ms - last >= REFLECT_AFTER_MS))
    }

    /// Shows the model its recent messages with the reactions/replies they got and lets
    /// it rewrite `notes`, which the next tick's system prompt includes.
    pub async fn reflect(&mut self, now: Instant, now_ms: i64) -> Result<Outcome> {
        let (report, notes) = self.db(|s| {
            let mut report = String::new();
            for (id, ch, content) in s.recent_bot_messages(20)? {
                report.push_str(&format!("## message {id} in channel {ch}\n{content}\n"));
                let reactions = s.reactions(id)?;
                if !reactions.is_empty() {
                    let r: Vec<String> = reactions.iter().map(|(e, n)| format!("{e}x{n}")).collect();
                    report.push_str(&format!("reactions: {}\n", r.join(" ")));
                }
                for r in s.replies_to(id)? {
                    report.push_str(&format!("reply from {}: {}\n", r.author, r.content));
                }
                report.push('\n');
            }
            Ok((report, s.get_kv("notes")?))
        })?;
        let user = format!(
            "Your current notes:\n{}\n\nYour recent messages and how people responded:\n\n{report}",
            notes.as_deref().unwrap_or("(none)")
        );
        let outcome = self.run_loop(Turn::new(Mode::Reflection, None, now, now_ms), REFLECTION_PROMPT.into(), user).await?;
        self.db(|s| s.set_kv("last_reflection_at", &now_ms.to_string()))?;
        Ok(outcome)
    }

    fn db<T>(&self, f: impl FnOnce(&Store) -> rusqlite::Result<T>) -> Result<T> {
        Ok(f(&self.store.lock().expect("store mutex poisoned"))?)
    }

    fn check_channel(&self, ch: u64) -> Result<()> {
        if !self.allowed.contains(&ch) {
            bail!("channel {ch} is not allowed");
        }
        Ok(())
    }

    /// Writing tools may only target the channel the tick is about.
    fn check_writable(t: &Turn, ch: u64) -> Result<u64> {
        match t.channel {
            Some(cur) if cur == ch => Ok(ch),
            Some(cur) => bail!("you can only write to the current channel {cur}"),
            None => bail!("no current channel in this turn"),
        }
    }

    /// Code-written confirmation, replying to the turn's request message. Bypasses the
    /// rate limiter (bounded by the schedule rails and max_steps) so the model's own sends
    /// cannot starve it. Marks the turn as having posted; the outcome goes into `v`.
    async fn notice(&mut self, t: &mut Turn, ch: u64, content: &str, v: &mut Value) {
        let embed = Embed { title: Some(SYSTEM_NOTICE_HEADER.into()), description: Some(content.into()), color: Some(SYSTEM_NOTICE_COLOR) };
        // stored with the header so `context` and reflection show it is not the agent speaking
        let content = &format!("{SYSTEM_NOTICE_HEADER}\n{content}");
        let reply_to = t.request.as_ref().map(|m| m.id);
        match self.discord.send(ch, "", reply_to, Some(&embed)).await {
            Ok(id) => {
                t.responded = true;
                t.sent = true;
                if let Err(e) = self.db(|s| s.record_bot_message(id, ch, content, t.now_ms)) {
                    tracing::error!(error = %e, "recording confirmation failed");
                }
                v["confirmation_posted"] = true.into();
            }
            Err(e) => v["confirmation_error"] = e.to_string().into(),
        }
    }

    /// Runs one tool call. Never fails: errors become `{"error": ...}` for the model.
    pub async fn dispatch(&mut self, t: &mut Turn, name: &str, raw_args: &str) -> String {
        t.calls.push((name.to_string(), raw_args.to_string()));
        let mut v = match self.run_tool(t, name, raw_args).await {
            Ok(v) => v,
            Err(e) => json!({"error": e.to_string()}),
        };
        let unread = self.db(|s| s.unread_count(t.channel)).unwrap_or(0);
        if unread > 0 {
            v["new_unread"] = unread.into();
        }
        v.to_string()
    }

    async fn run_tool(&mut self, t: &mut Turn, name: &str, raw: &str) -> Result<Value> {
        if !tool_schemas(t.mode).iter().any(|s| s["function"]["name"] == name) {
            bail!("unknown tool: {name}");
        }
        let args: Value = if raw.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(raw).map_err(|e| anyhow!("invalid arguments JSON: {e}"))?
        };
        if !args.is_object() {
            bail!("invalid arguments: expected a JSON object");
        }

        match name {
            "read_chat" => {
                let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
                if let Some(ch) = opt_id(&args, "channel_id")?.filter(|&c| c != cur) {
                    bail!("read_chat only reads the current channel {cur}; use read_channel to look at channel {ch}");
                }
                let limit = args["limit"].as_u64().unwrap_or(50).clamp(1, 100) as usize;
                let (context, blocks, reactions) = self.db(|s| {
                    let mut context = Vec::new();
                    for m in s.context(cur, CONTEXT_MESSAGES)? {
                        let mut v = msg_json(&m, &s.reactions(m.id)?);
                        v["author"] = m.author.into();
                        context.push(v);
                    }
                    let msgs = s.unread(Some(cur), limit)?;
                    t.mentioned |= msgs.iter().any(|m| m.mentions_me);
                    if let Some(m) = msgs.last() {
                        t.request = Some(m.clone());
                    }
                    s.mark_read(&msgs.iter().map(|m| m.id).collect::<Vec<_>>())?;
                    let reactions: Vec<Value> = s
                        .take_pending_reactions(cur)?
                        .into_iter()
                        .map(|r| {
                            json!({"user": r.user, "emoji": r.emoji, "message_id": r.message_id.to_string(),
                                   "your_message": truncate(&r.content, BACKGROUND_CHARS)})
                        })
                        .collect();
                    Ok((context, blocks_json(s, msgs)?, reactions))
                })?;
                t.stale_refused.clear();
                let mut v = json!({"blocks": blocks});
                if !context.is_empty() {
                    v["context"] = context.into();
                }
                if !reactions.is_empty() {
                    v["reactions_to_you"] = reactions.into();
                }
                Ok(v)
            }
            "read_channel" => {
                let ch = req_id(&args, "channel_id")?;
                self.check_channel(ch)?;
                let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 50) as usize;
                let blocks = self.db(|s| blocks_json(s, s.recent(ch, limit)?))?;
                Ok(json!({"blocks": blocks}))
            }
            "read_history" => {
                let ch = req_id(&args, "channel_id")?;
                self.check_channel(ch)?;
                let before = opt_id(&args, "before_id")?;
                let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 50) as u8;
                let msgs = self.discord.history(ch, before, limit).await?;
                let msgs: Vec<Value> = msgs
                    .iter()
                    .map(|m| {
                        let mut v = msg_json(m, &[]);
                        v["author"] = m.author.clone().into();
                        v
                    })
                    .collect();
                Ok(json!({"messages": msgs}))
            }
            "send_message" => {
                let ch = Self::check_writable(t, req_id(&args, "channel_id")?)?;
                self.check_channel(ch)?;
                let content = args["content"].as_str().unwrap_or("");
                let reply_to = opt_id(&args, "reply_to")?;
                let embed: Option<Embed> = match args.get("embed") {
                    None | Some(Value::Null) => None,
                    Some(e) => Some(serde_json::from_value(e.clone()).map_err(|e| anyhow!("invalid embed: {e}"))?),
                };
                if content.trim().is_empty() && embed.is_none() {
                    bail!("content is empty");
                }
                if self.db(|s| s.unread_count(Some(ch)))? > 0 && t.stale_refused.insert(ch) {
                    bail!("stale: new messages arrived, call read_chat first");
                }
                let mut chunks = split_message(content, DISCORD_MAX_CHARS);
                if chunks.is_empty() {
                    chunks.push(String::new());
                }
                let last = chunks.len() - 1;
                let mut ids = Vec::new();
                for (i, chunk) in chunks.iter().enumerate() {
                    if !self.limiter.try_acquire(ch, t.now) {
                        return Ok(json!({
                            "error": "rate limited: at most 3 messages per channel per 60s",
                            "sent_message_ids": ids,
                        }));
                    }
                    let reply = if i == 0 { reply_to } else { None };
                    let emb = if i == last { embed.as_ref() } else { None };
                    let id = self.discord.send(ch, chunk, reply, emb).await?;
                    t.responded = true;
                    t.sent = true;
                    self.db(|s| s.record_bot_message(id, ch, chunk, t.now_ms))?;
                    ids.push(id.to_string());
                }
                Ok(json!({"ok": true, "message_ids": ids}))
            }
            "add_reaction" => {
                let ch = Self::check_writable(t, req_id(&args, "channel_id")?)?;
                self.check_channel(ch)?;
                let message = req_id(&args, "message_id")?;
                let emoji = req_str(&args, "emoji")?;
                self.discord.react(ch, message, emoji).await?;
                t.responded = true;
                Ok(json!({"ok": true}))
            }
            "ignore" => {
                if let Some(why) = t.refuse_end() {
                    bail!(why);
                }
                tracing::info!(reason = args["reason"].as_str().unwrap_or(""), "model chose to ignore");
                t.ended = true;
                Ok(json!({"ok": true}))
            }
            "sleep" => {
                let secs = args["seconds"].as_f64().ok_or_else(|| anyhow!("missing seconds"))?.clamp(10.0, 86_400.0) as i64;
                let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
                self.db(|s| s.set_kv(&format!("next_wake_at:{cur}"), &(t.now_ms + secs * 1000).to_string()))?;
                Ok(json!({"ok": true, "wake_in_seconds": secs}))
            }
            "schedule" => {
                let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
                let prompt = req_str(&args, "prompt")?.trim();
                if prompt.is_empty() {
                    bail!("prompt is empty");
                }
                if prompt.chars().count() > MAX_SCHEDULE_PROMPT_CHARS {
                    bail!("prompt is longer than {MAX_SCHEDULE_PROMPT_CHARS} characters");
                }
                let at = args.get("at").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
                let mins = args.get("in_minutes").filter(|v| !v.is_null());
                let next_at = match (at, mins) {
                    (Some(at), None) => parse_local(at, self.tz_offset_h)
                        .ok_or_else(|| anyhow!("at must be local time \"YYYY-MM-DD HH:MM\", got {at:?}"))?,
                    (None, Some(m)) => {
                        let m = m.as_i64().filter(|&m| m > 0).ok_or_else(|| anyhow!("in_minutes must be a positive integer"))?;
                        let base = t.request.as_ref().map_or(t.now_ms, |r| r.created_at);
                        (base + m * 60_000).max(t.now_ms + OVERDUE_DELAY_MS)
                    }
                    _ => bail!("give exactly one of at or in_minutes"),
                };
                if next_at <= t.now_ms {
                    bail!("{} is in the past (now is {})", fmt_local(next_at, self.tz_offset_h), fmt_local(t.now_ms, self.tz_offset_h));
                }
                let repeat = args.get("repeat").and_then(Value::as_str).unwrap_or("none");
                if !["none", "daily", "weekly"].contains(&repeat) {
                    bail!("repeat must be none, daily or weekly");
                }
                let by = t.request.as_ref().map_or("unknown".into(), |m| format!("{} <@{}>", m.author, m.author_id));
                let id = self.db(|s| {
                    if s.list_schedules(cur)?.len() >= MAX_SCHEDULES_PER_CHANNEL {
                        return Ok(None);
                    }
                    s.add_schedule(cur, prompt, next_at, repeat, &by, t.now_ms).map(Some)
                })?;
                let id = id.ok_or_else(|| anyhow!("this channel already has {MAX_SCHEDULES_PER_CHANNEL} schedules; cancel one first"))?;
                let when = fmt_local(next_at, self.tz_offset_h);
                let kind = match repeat { "daily" => "毎日", "weekly" => "毎週", _ => "1回" };
                let shown = truncate(&prompt.replace('\n', " "), NOTICE_PROMPT_CHARS);
                let mut v = json!({"ok": true, "id": id, "at": when, "repeat": repeat});
                self.notice(t, cur, &format!("⏰ スケジュール登録 #{id}: {when} ({kind})\n> {shown}"), &mut v).await;
                Ok(v)
            }
            "list_schedules" => {
                let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
                let list: Vec<Value> = self
                    .db(|s| s.list_schedules(cur))?
                    .into_iter()
                    .map(|s| {
                        json!({"id": s.id, "at": fmt_local(s.next_at, self.tz_offset_h), "repeat": s.repeat,
                               "prompt": s.prompt, "created_by": s.created_by})
                    })
                    .collect();
                Ok(json!({"schedules": list}))
            }
            "cancel_schedule" => {
                let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
                let id = req_id(&args, "id")?;
                if !self.db(|s| s.cancel_schedule(id as i64, cur))? {
                    bail!("no schedule {id} in this channel");
                }
                let mut v = json!({"ok": true});
                self.notice(t, cur, &format!("🗑️ スケジュール削除 #{id}"), &mut v).await;
                Ok(v)
            }
            "update_notes" => {
                let text = req_str(&args, "text")?;
                self.db(|s| s.set_kv("notes", text))?;
                t.ended = true;
                Ok(json!({"ok": true}))
            }
            "done" => {
                if let Some(why) = t.refuse_end() {
                    bail!(why);
                }
                t.ended = true;
                Ok(json!({"ok": true}))
            }
            _ => unreachable!("every schema name is matched above"),
        }
    }
}

#[cfg(test)]
pub(crate) mod fakes {
    use super::*;
    use std::collections::VecDeque;

    /// Replays canned assistant replies and records every request it received.
    #[derive(Default)]
    pub struct ScriptedLlm {
        pub replies: Mutex<VecDeque<Message>>,
        pub requests: Mutex<Vec<Vec<Message>>>,
    }

    impl ScriptedLlm {
        pub fn new(replies: Vec<Message>) -> Self {
            Self { replies: Mutex::new(replies.into()), ..Default::default() }
        }
    }

    #[async_trait]
    impl Llm for ScriptedLlm {
        async fn chat(&self, messages: &[Message], _tools: &[Value]) -> Result<Message> {
            self.requests.lock().unwrap().push(messages.to_vec());
            let next = self.replies.lock().unwrap().pop_front();
            Ok(next.unwrap_or_else(|| Message::new("assistant", "")))
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum Call {
        Send { channel: u64, content: String, reply_to: Option<u64>, embed: Option<Embed> },
        React { channel: u64, message: u64, emoji: String },
        History { channel: u64, before: Option<u64>, limit: u8 },
    }

    #[derive(Default)]
    pub struct FakeDiscord {
        pub calls: Mutex<Vec<Call>>,
    }

    #[async_trait]
    impl DiscordOut for FakeDiscord {
        async fn send(&self, channel: u64, content: &str, reply_to: Option<u64>, embed: Option<&Embed>) -> Result<u64> {
            let mut calls = self.calls.lock().unwrap();
            calls.push(Call::Send { channel, content: content.into(), reply_to, embed: embed.cloned() });
            Ok(1000 + calls.len() as u64)
        }
        async fn react(&self, channel: u64, message: u64, emoji: &str) -> Result<()> {
            self.calls.lock().unwrap().push(Call::React { channel, message, emoji: emoji.into() });
            Ok(())
        }
        async fn history(&self, channel: u64, before: Option<u64>, limit: u8) -> Result<Vec<Msg>> {
            self.calls.lock().unwrap().push(Call::History { channel, before, limit });
            Ok(vec![])
        }
    }

    pub fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            id: format!("call_{name}"),
            kind: "function".into(),
            function: FunctionCall { name: name.into(), arguments: args.to_string() },
        }
    }

    pub fn reply(calls: Vec<ToolCall>) -> Message {
        Message { role: "assistant".into(), tool_calls: Some(calls), ..Default::default() }
    }

    pub fn msg(id: u64, author_id: u64, at_s: i64, content: &str) -> Msg {
        Msg {
            id,
            channel_id: 10,
            author_id,
            author: format!("user{author_id}"),
            content: content.into(),
            reply_to: None,
            created_at: at_s * 1000,
            mentions_me: false,
        }
    }

    pub fn agent(script: Vec<Message>) -> Agent<ScriptedLlm, FakeDiscord> {
        let store = Arc::new(Mutex::new(Store::open(":memory:").unwrap()));
        Agent::new(ScriptedLlm::new(script), FakeDiscord::default(), store, vec![10])
    }
}

#[cfg(test)]
mod dispatch_tests {
    use super::fakes::*;
    use super::*;
    use serde_json::json;

    const NOW_MS: i64 = 1_000_000;

    fn turn(mode: Mode) -> Turn {
        Turn::new(mode, Some(10), Instant::now(), NOW_MS)
    }

    async fn run(a: &mut Agent<ScriptedLlm, FakeDiscord>, t: &mut Turn, name: &str, args: &str) -> Value {
        serde_json::from_str(&a.dispatch(t, name, args).await).expect("tool results are JSON")
    }

    fn err(v: &Value) -> &str {
        v["error"].as_str().unwrap_or_else(|| panic!("expected error, got {v}"))
    }

    fn sends(a: &Agent<ScriptedLlm, FakeDiscord>) -> Vec<Call> {
        let calls = a.discord.calls.lock().unwrap();
        calls.iter().filter(|c| matches!(c, Call::Send { .. })).cloned().collect()
    }

    fn other(id: u64, at_s: i64, content: &str) -> Msg {
        Msg { channel_id: 20, ..msg(id, 8, at_s, content) }
    }

    #[tokio::test]
    async fn read_chat_is_scoped_to_the_turn_channel() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        {
            let s = a.store.lock().unwrap();
            s.insert_message(&msg(1, 7, 0, "here")).unwrap();
            s.insert_message(&other(2, 1, "there")).unwrap();
        }
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["channel_id"], "10");
        // other channels' unread do not count for this turn
        assert!(v.get("new_unread").is_none(), "{v}");
        assert_eq!(a.store.lock().unwrap().unread_count(Some(20)).unwrap(), 1);

        let v = run(&mut a, &mut t, "read_chat", r#"{"channel_id":"20"}"#).await;
        assert!(err(&v).contains("read_channel"));
        assert_eq!(a.store.lock().unwrap().unread_count(Some(20)).unwrap(), 1);
        // explicitly naming the turn channel is fine
        assert!(run(&mut a, &mut t, "read_chat", r#"{"channel_id":"10"}"#).await["blocks"].is_array());

        a.store.lock().unwrap().insert_message(&msg(3, 7, 5, "more")).unwrap();
        assert_eq!(run(&mut a, &mut t, "done", "{}").await["new_unread"], 1);
    }

    #[tokio::test]
    async fn read_channel_shows_other_channel_without_marking_read() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        {
            let s = a.store.lock().unwrap();
            s.insert_message(&other(1, 0, "old")).unwrap();
            s.mark_read(&[1]).unwrap();
            s.insert_message(&other(2, 10, "deploy moved")).unwrap();
            s.insert_message(&Msg { author_id: 9, author: "user9".into(), ..other(3, 20, "ok") }).unwrap();
        }
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "read_channel", r#"{"channel_id":"20","limit":2}"#).await;
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2, "{v}");
        assert_eq!(blocks[0]["channel_id"], "20");
        assert_eq!(blocks[0]["messages"][0]["content"], "deploy moved");
        assert_eq!(blocks[1]["author"], "user9");
        assert_eq!(a.store.lock().unwrap().unread_count(Some(20)).unwrap(), 2);

        let v = run(&mut a, &mut t, "read_channel", r#"{"channel_id":"99"}"#).await;
        assert!(err(&v).contains("not allowed"));
        let mut r = turn(Mode::Reflection);
        assert!(err(&run(&mut a, &mut r, "read_channel", r#"{"channel_id":"20"}"#).await).contains("unknown tool"));
    }

    #[tokio::test]
    async fn writes_are_limited_to_the_turn_channel() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "send_message", r#"{"channel_id":"20","content":"x"}"#).await;
        assert!(err(&v).contains("you can only write to the current channel 10"));
        let v = run(&mut a, &mut t, "add_reaction", r#"{"channel_id":20,"message_id":"1","emoji":"👍"}"#).await;
        assert!(err(&v).contains("you can only write to the current channel 10"));
        assert!(a.discord.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn unknown_tool_and_bad_arguments_are_error_results() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        assert!(err(&run(&mut a, &mut t, "fly", "{}").await).contains("unknown tool"));
        assert!(err(&run(&mut a, &mut t, "add_reaction", "{not json").await).contains("invalid arguments"));
        assert!(err(&run(&mut a, &mut t, "add_reaction", "").await).contains("channel_id"));
        // id 0 would panic in serenity's Id::new
        let zero = r#"{"channel_id":"10","message_id":0,"emoji":"x"}"#;
        assert!(err(&run(&mut a, &mut t, "add_reaction", zero).await).contains("message_id"));
        assert!(err(&run(&mut a, &mut t, "send_message", "[1,2]").await).contains("invalid arguments"));
        // update_notes only exists in reflection
        assert!(err(&run(&mut a, &mut t, "update_notes", r#"{"text":"x"}"#).await).contains("unknown tool"));
        assert!(a.discord.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn read_chat_groups_bursts_and_marks_read() {
        let mut a = agent(vec![]);
        {
            let s = a.store.lock().unwrap();
            for m in [msg(1, 7, 0, "how do I"), msg(2, 7, 10, "read a file"), msg(3, 7, 20, "in rust?"), msg(4, 8, 30, "hi")] {
                s.insert_message(&m).unwrap();
            }
            s.add_reaction(4, "👋", 7).unwrap();
        }
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["author"], "user7");
        assert_eq!(blocks[0]["channel_id"], "10");
        let ids: Vec<&str> = blocks[0]["messages"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["1", "2", "3"]);
        assert_eq!(blocks[1]["messages"][0]["reactions"], json!(["👋x1"]));
        assert_eq!(a.store.lock().unwrap().unread_count(None).unwrap(), 0);
        assert!(v.get("new_unread").is_none());

        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        assert!(v["blocks"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn read_chat_shows_earlier_conversation_as_context() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        assert!(run(&mut a, &mut t, "read_chat", "{}").await.get("context").is_none(), "omitted when empty");
        {
            let s = a.store.lock().unwrap();
            s.insert_message(&msg(1, 7, 0, "こんにちは")).unwrap();
            s.mark_read(&[1]).unwrap();
            s.record_bot_message(500, 10, "こんにちは！", 1_000).unwrap();
            for i in 0..12 {
                s.insert_message(&msg(10 + i, 8, 2 + i as i64, &format!("old{i}"))).unwrap();
            }
            s.mark_read(&(10..22).collect::<Vec<_>>()).unwrap();
            s.insert_message(&msg(30, 7, 100, "あなたは何ができますか？")).unwrap();
        }
        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        let ctx = v["context"].as_array().unwrap_or_else(|| panic!("no context: {v}"));
        let contents: Vec<&str> = ctx.iter().map(|m| m["content"].as_str().unwrap()).collect();
        assert_eq!(contents.len(), 10, "{v}");
        assert_eq!(contents[0], "old2");
        assert_eq!(contents[9], "old11");
        assert!(!contents.contains(&"あなたは何ができますか？"));
        assert_eq!(ctx[0]["author"], "user8");
        assert_eq!(v["blocks"][0]["messages"][0]["content"], "あなたは何ができますか？");

        // bot replies are in it, marked as the bot's own
        a.store.lock().unwrap().record_bot_message(600, 10, "いろいろできます", 200_000).unwrap();
        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        let last = v["context"].as_array().unwrap().last().unwrap().clone();
        assert_eq!(last["author"], crate::store::BOT_AUTHOR);
        assert_eq!(last["content"], "いろいろできます");
    }

    #[tokio::test]
    async fn read_chat_returns_reactions_to_you_once() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        assert!(run(&mut a, &mut t, "read_chat", "{}").await.get("reactions_to_you").is_none(), "omitted when empty");
        {
            let s = a.store.lock().unwrap();
            s.record_bot_message(500, 10, &format!("`Arc<Mutex<T>>` {}", "あ".repeat(300)), 0).unwrap();
            assert_eq!(s.record_reaction(500, "❓", 7, "alice").unwrap(), Some(10));
        }
        // the pending reaction alone shows up as new_unread
        assert_eq!(run(&mut a, &mut t, "done", "{}").await["new_unread"], 1);

        let v = run(&mut a, &mut t, "read_chat", "{}").await;
        let r = &v["reactions_to_you"][0];
        assert_eq!((r["user"].as_str(), r["emoji"].as_str(), r["message_id"].as_str()), (Some("alice"), Some("❓"), Some("500")), "{v}");
        let content = r["your_message"].as_str().unwrap();
        assert!(content.starts_with("`Arc<Mutex<T>>` あ") && content.ends_with('…'), "{content}");
        assert_eq!(content.chars().count(), 201);
        assert!(v.get("new_unread").is_none(), "{v}");

        assert!(run(&mut a, &mut t, "read_chat", "{}").await.get("reactions_to_you").is_none(), "marked seen");
    }

    #[tokio::test]
    async fn tick_prompt_mentions_pending_reactions() {
        let mut a = agent(vec![]);
        {
            let s = a.store.lock().unwrap();
            s.record_bot_message(500, 10, "x", 0).unwrap();
            s.record_reaction(500, "🤔", 7, "alice").unwrap();
        }
        a.tick(10, Instant::now(), 0).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        let user = reqs[0][1].content.as_deref().unwrap();
        assert!(user.contains("0 unread messages and 1 new reactions to your messages"), "{user}");
    }

    #[tokio::test]
    async fn send_message_stale_guard_refuses_once_per_burst() {
        let mut a = agent(vec![]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "q")).unwrap();
        let mut t = turn(Mode::Tick);
        let send = r#"{"channel_id":"10","content":"hi"}"#;

        assert!(err(&run(&mut a, &mut t, "send_message", send).await).contains("stale"));
        assert!(sends(&a).is_empty());

        run(&mut a, &mut t, "read_chat", "{}").await;
        assert_eq!(run(&mut a, &mut t, "send_message", send).await["ok"], true);

        // a new message arrives mid-tick: refused once, then let through
        a.store.lock().unwrap().insert_message(&msg(2, 7, 5, "more")).unwrap();
        assert!(err(&run(&mut a, &mut t, "send_message", send).await).contains("stale"));
        assert_eq!(run(&mut a, &mut t, "send_message", send).await["ok"], true);
        assert_eq!(sends(&a).len(), 2);
    }

    #[tokio::test]
    async fn results_carry_new_unread_and_sleep_sets_wake_time() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "sleep", r#"{"seconds":60}"#).await;
        assert!(v.get("new_unread").is_none());
        assert_eq!(a.store.lock().unwrap().get_kv("next_wake_at:10").unwrap().as_deref(), Some("1060000"));

        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "q")).unwrap();
        let v = run(&mut a, &mut t, "sleep", r#"{"seconds":120}"#).await;
        assert_eq!(v["new_unread"], 1);
    }

    #[tokio::test]
    async fn sleep_wakes_only_its_own_channel() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        assert!(a.wake_times().unwrap().is_empty());
        let mut t = Turn::new(Mode::Tick, Some(20), Instant::now(), NOW_MS);
        run(&mut a, &mut t, "sleep", r#"{"seconds":30}"#).await;
        assert_eq!(a.wake_times().unwrap(), vec![(20, NOW_MS + 30_000)]);
        a.clear_wake(20).unwrap();
        assert!(a.wake_times().unwrap().is_empty());
    }

    #[tokio::test]
    async fn long_send_is_split_and_replies_with_first_chunk() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        let args = json!({"channel_id": "10", "content": "x".repeat(2500), "reply_to": "1",
                          "embed": {"title": "T", "color": 255}});
        let v = run(&mut a, &mut t, "send_message", &args.to_string()).await;
        assert_eq!(v["message_ids"].as_array().unwrap().len(), 2);
        let s = sends(&a);
        let embed = Embed { title: Some("T".into()), description: None, color: Some(255) };
        assert!(matches!(&s[0], Call::Send { reply_to: Some(1), embed: None, content, .. } if content.len() == 2000));
        assert!(matches!(&s[1], Call::Send { reply_to: None, embed: Some(e), content, .. } if content.len() == 500 && *e == embed));
    }

    #[tokio::test]
    async fn send_message_enforces_allowlist_and_rate_limit() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        assert!(err(&run(&mut a, &mut t, "send_message", r#"{"channel_id":"99","content":"x"}"#).await).contains("current channel 10"));
        for _ in 0..3 {
            assert_eq!(run(&mut a, &mut t, "send_message", r#"{"channel_id":10,"content":"x"}"#).await["ok"], true);
        }
        assert!(err(&run(&mut a, &mut t, "send_message", r#"{"channel_id":10,"content":"x"}"#).await).contains("rate"));
        assert_eq!(sends(&a).len(), 3);
    }

    #[tokio::test]
    async fn add_reaction_accepts_string_or_number_ids_and_ignore_ends_turn() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        let v = run(&mut a, &mut t, "add_reaction", r#"{"channel_id":10,"message_id":"1","emoji":"🎉"}"#).await;
        assert_eq!(v["ok"], true);
        assert_eq!(a.discord.calls.lock().unwrap()[0], Call::React { channel: 10, message: 1, emoji: "🎉".into() });
        assert!(!t.ended);
        run(&mut a, &mut t, "ignore", r#"{"reason":"small talk"}"#).await;
        assert!(t.ended);
    }
}

#[cfg(test)]
mod loop_tests {
    use super::fakes::*;
    use super::*;
    use serde_json::json;

    fn names(o: &Outcome) -> Vec<&str> {
        o.calls.iter().map(|(n, _)| n.as_str()).collect()
    }

    #[tokio::test]
    async fn read_chat_then_react_then_done() {
        let mut a = agent(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("add_reaction", json!({"channel_id": "10", "message_id": "1", "emoji": "🎉"}))]),
            reply(vec![call("done", json!({}))]),
        ]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "deploy succeeded!")).unwrap();

        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(names(&o), ["read_chat", "add_reaction", "done"]);
        assert_eq!(*a.discord.calls.lock().unwrap(), vec![Call::React { channel: 10, message: 1, emoji: "🎉".into() }]);

        let reqs = a.llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0][0].role, "system");
        assert!(reqs[0][0].content.as_deref().unwrap().contains("read_chat"));
        assert!(reqs[0][1].content.as_deref().unwrap().contains("1 unread"));
        let tool_msg = reqs[1].last().unwrap();
        assert_eq!(tool_msg.role, "tool");
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_read_chat"));
        assert!(tool_msg.content.as_deref().unwrap().contains("deploy succeeded!"));
    }

    #[tokio::test]
    async fn model_driven_two_message_reply_then_no_tool_call_ends() {
        let mut a = agent(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![
                call("send_message", json!({"channel_id": "10", "content": "こうです", "reply_to": "1"})),
                call("send_message", json!({"channel_id": "10", "content": "```rust\nfn main() {}\n```"})),
            ]),
            Message::new("assistant", "ok"),
        ]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "main関数は?")).unwrap();

        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::NoToolCall);
        assert_eq!(names(&o), ["read_chat", "send_message", "send_message"]);
        let calls = a.discord.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(matches!(&calls[0], Call::Send { reply_to: Some(1), .. }));
        assert!(matches!(&calls[1], Call::Send { content, .. } if content.starts_with("```rust")));
    }

    #[tokio::test]
    async fn tick_prompt_names_only_its_channel() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        {
            let s = a.store.lock().unwrap();
            s.insert_message(&msg(1, 7, 0, "a")).unwrap();
            s.insert_message(&Msg { channel_id: 20, ..msg(2, 7, 0, "b") }).unwrap();
            s.insert_message(&Msg { channel_id: 20, ..msg(3, 7, 0, "c") }).unwrap();
        }
        a.tick(20, Instant::now(), 0).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        let user = reqs[0][1].content.as_deref().unwrap();
        assert!(user.contains("2 unread") && user.contains("channel 20"), "{user}");
        assert!(!user.contains("10"), "{user}");
    }

    #[tokio::test]
    async fn system_prompt_uses_the_channel_nickname() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        let system = |a: &Agent<ScriptedLlm, FakeDiscord>, ch| a.system_prompt(ch).unwrap();
        assert!(system(&a, 10).starts_with("You are the bot,"));
        a.store.lock().unwrap().set_kv("bot_name", "global").unwrap();
        a.store.lock().unwrap().set_kv("bot_name:10", "ニック").unwrap();
        assert!(system(&a, 10).starts_with("You are ニック,"));
        assert!(system(&a, 20).starts_with("You are global,"), "no nickname -> global name");
        assert!(!system(&a, 10).contains("{name}") && !system(&a, 10).contains("Muse"));
    }

    #[tokio::test]
    async fn tick_system_prompt_has_other_channels_as_background() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20, 30];
        {
            let s = a.store.lock().unwrap();
            s.insert_message(&msg(1, 7, 0, "current-channel text")).unwrap();
            for i in 0..6 {
                s.insert_message(&Msg { channel_id: 20, ..msg(10 + i, 8, i as i64, &format!("bg{i}")) }).unwrap();
            }
            s.insert_message(&Msg { channel_id: 20, ..msg(20, 9, 9, &"あ".repeat(300)) }).unwrap();
        }
        a.tick(10, Instant::now(), 0).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        let system = reqs[0][0].content.as_deref().unwrap();
        let bg = &system[system.find("# Other channels").expect("background section")..];
        assert!(bg.contains("channel 20"), "{bg}");
        assert!(!bg.contains("channel 30"), "channels without messages are left out: {bg}");
        assert!(!bg.contains("bg0") && !bg.contains("bg1"), "only the last 5: {bg}");
        assert!(bg.contains("user8: bg2") && bg.contains("user8: bg5"), "{bg}");
        assert!(bg.contains(&format!("user9: {}…", "あ".repeat(200))), "{bg}");
        assert!(!bg.contains(&"あ".repeat(201)), "{bg}");
        assert!(!system.contains("current-channel text"));
    }

    #[tokio::test]
    async fn background_section_is_omitted_without_other_messages() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "x")).unwrap();
        a.tick(10, Instant::now(), 0).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        assert!(!reqs[0][0].content.as_deref().unwrap().contains("# Other channels"));
    }

    #[tokio::test]
    async fn loop_stops_at_max_steps() {
        let mut a = agent((0..20).map(|_| reply(vec![call("read_chat", json!({}))])).collect());
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::MaxSteps);
        assert_eq!(a.llm.requests.lock().unwrap().len(), 8);
    }

    #[tokio::test]
    async fn no_tool_call_ends_immediately() {
        let mut a = agent(vec![Message::new("assistant", "hello")]);
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::NoToolCall);
        assert!(o.calls.is_empty());
        assert_eq!(a.llm.requests.lock().unwrap().len(), 1);
        assert!(a.discord.calls.lock().unwrap().is_empty());
    }
}

#[cfg(test)]
mod reflection_tests {
    use super::fakes::*;
    use super::*;
    use serde_json::json;

    const HOUR_MS: i64 = 3_600_000;

    #[tokio::test]
    async fn reflection_sees_feedback_and_notes_reach_next_tick() {
        let mut a = agent(vec![
            reply(vec![call("update_notes", json!({"text": "コードは短く示す"}))]),
            Message::new("assistant", ""),
        ]);
        {
            let s = a.store.lock().unwrap();
            s.record_bot_message(500, 10, "deploy手順はこちら", 0).unwrap();
            s.add_reaction(500, "👍", 7).unwrap();
            let mut r = msg(2, 7, 5, "助かった");
            r.reply_to = Some(500);
            s.insert_message(&r).unwrap();
        }

        let o = a.reflect(Instant::now(), 1000).await.unwrap();
        assert_eq!(o.end, EndReason::Done, "update_notes ends the reflection run");
        assert_eq!(o.calls[0].0, "update_notes");
        {
            let s = a.store.lock().unwrap();
            assert_eq!(s.get_kv("notes").unwrap().as_deref(), Some("コードは短く示す"));
            assert_eq!(s.get_kv("last_reflection_at").unwrap().as_deref(), Some("1000"));
        }

        a.tick(10, Instant::now(), 2000).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        let prompt = reqs[0][1].content.as_deref().unwrap();
        for needle in ["deploy手順はこちら", "👍", "助かった"] {
            assert!(prompt.contains(needle), "reflection prompt lacks {needle}: {prompt}");
        }
        assert!(reqs[1][0].content.as_deref().unwrap().contains("コードは短く示す"));
    }

    #[test]
    fn should_reflect_after_6h_or_10_bot_messages() {
        let a = agent(vec![]);
        // first call only starts the clock
        assert!(!a.should_reflect(0).unwrap());
        assert!(!a.should_reflect(7 * HOUR_MS).unwrap(), "nothing said, nothing to reflect on");
        a.store.lock().unwrap().record_bot_message(1, 10, "x", 1000).unwrap();
        assert!(!a.should_reflect(2 * HOUR_MS).unwrap());
        assert!(a.should_reflect(6 * HOUR_MS).unwrap());
        for id in 2..=10 {
            a.store.lock().unwrap().record_bot_message(id, 10, "x", 2000).unwrap();
        }
        assert!(a.should_reflect(3000).unwrap());
    }
}

#[cfg(test)]
mod mention_guard_tests {
    use super::fakes::*;
    use super::*;
    use serde_json::json;

    const REFUSAL: &str = "you were mentioned: reply or react before ending";

    fn mentioned(script: Vec<Message>) -> Agent<ScriptedLlm, FakeDiscord> {
        let a = agent(script);
        a.store.lock().unwrap().insert_message(&Msg { mentions_me: true, ..msg(1, 7, 0, "<@999> DBには何が入ってる？") }).unwrap();
        a
    }

    fn names(o: &Outcome) -> Vec<&str> {
        o.calls.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Content of the last message of request `i`.
    fn last_of(a: &Agent<ScriptedLlm, FakeDiscord>, i: usize) -> (String, String) {
        let reqs = a.llm.requests.lock().unwrap();
        let m = reqs[i].last().unwrap();
        (m.role.clone(), m.content.clone().unwrap_or_default())
    }

    #[tokio::test]
    async fn done_after_unanswered_mention_is_refused_once() {
        let mut a = mentioned(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("done", json!({}))]),
            reply(vec![call("done", json!({}))]),
        ]);
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(names(&o), ["read_chat", "done", "done"]);
        let (role, content) = last_of(&a, 2);
        assert_eq!(role, "tool");
        assert!(content.contains(REFUSAL), "{content}");
    }

    #[tokio::test]
    async fn ignore_after_unanswered_mention_is_refused_once() {
        let mut a = mentioned(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("ignore", json!({"reason": "no question"}))]),
            reply(vec![call("ignore", json!({"reason": "still nothing"}))]),
        ]);
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(names(&o), ["read_chat", "ignore", "ignore"]);
        assert!(last_of(&a, 2).1.contains(REFUSAL));
    }

    #[tokio::test]
    async fn no_tool_call_after_unanswered_mention_continues_once() {
        let mut a = mentioned(vec![
            reply(vec![call("read_chat", json!({}))]),
            Message::new("assistant", "わかりません"),
            Message::new("assistant", "わかりません"),
        ]);
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::NoToolCall);
        assert_eq!(a.llm.requests.lock().unwrap().len(), 3);
        assert_eq!(last_of(&a, 2), ("user".into(), REFUSAL.into()));
    }

    #[tokio::test]
    async fn reply_or_reaction_lets_the_turn_end() {
        for answer in [
            call("send_message", json!({"channel_id": "10", "content": "見えません", "reply_to": "1"})),
            call("add_reaction", json!({"channel_id": "10", "message_id": "1", "emoji": "👀"})),
        ] {
            let mut a = mentioned(vec![
                reply(vec![call("read_chat", json!({}))]),
                reply(vec![answer]),
                reply(vec![call("done", json!({}))]),
            ]);
            let o = a.tick(10, Instant::now(), 0).await.unwrap();
            assert_eq!(o.end, EndReason::Done);
            assert_eq!(o.calls.len(), 3);
            assert_eq!(a.llm.requests.lock().unwrap().len(), 3);
        }
    }

    #[tokio::test]
    async fn without_mention_ignore_ends_immediately() {
        let mut a = agent(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("ignore", json!({"reason": "small talk"}))]),
        ]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, 0, "今日は寒いね")).unwrap();
        let o = a.tick(10, Instant::now(), 0).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(names(&o), ["read_chat", "ignore"]);
        assert_eq!(a.llm.requests.lock().unwrap().len(), 2);
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::fakes::*;
    use super::*;
    use serde_json::json;

    /// 2026-12-01 (Tue) 14:03 at UTC+9.
    const NOW_MS: i64 = 1_796_101_380_000;

    fn turn(mode: Mode) -> Turn {
        Turn::new(mode, Some(10), Instant::now(), NOW_MS)
    }

    async fn run(a: &mut Agent<ScriptedLlm, FakeDiscord>, t: &mut Turn, name: &str, args: Value) -> Value {
        serde_json::from_str(&a.dispatch(t, name, &args.to_string()).await).unwrap()
    }

    fn err(v: &Value) -> &str {
        v["error"].as_str().unwrap_or_else(|| panic!("expected error, got {v}"))
    }

    #[test]
    fn local_time_parses_and_formats_at_the_offset() {
        assert_eq!(parse_local("2026-12-01 14:03", 9), Some(NOW_MS));
        assert_eq!(parse_local(" 2026-12-01 05:03 ", 0), Some(NOW_MS));
        assert_eq!(fmt_local(NOW_MS, 9), "2026-12-01 (Tue) 14:03 (UTC+09:00)");
        assert_eq!(fmt_local(NOW_MS, -5), "2026-12-01 (Tue) 00:03 (UTC-05:00)");
        let monday = parse_local("2026-12-07 09:00", 9).unwrap();
        assert_eq!(fmt_local(monday, 9), "2026-12-07 (Mon) 09:00 (UTC+09:00)");
        for bad in ["2026-12-01", "2026-13-01 10:00", "tomorrow 9:00", "2026-12-01T14:03"] {
            assert_eq!(parse_local(bad, 9), None, "{bad}");
        }
    }

    #[tokio::test]
    async fn schedule_resolves_at_or_in_minutes_and_rejects_bad_input() {
        let mut a = agent(vec![]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, NOW_MS / 1000, "remind me")).unwrap();
        let mut t = turn(Mode::Tick);
        run(&mut a, &mut t, "read_chat", json!({})).await;

        let v = run(&mut a, &mut t, "schedule", json!({"prompt": "ping alice", "in_minutes": 4320})).await;
        assert_eq!(v["at"], "2026-12-04 (Fri) 14:03 (UTC+09:00)", "{v}");
        assert_eq!(v["repeat"], "none");
        let v = run(&mut a, &mut t, "schedule", json!({"prompt": "weekly summary", "at": "2026-12-07 09:00", "repeat": "weekly"})).await;
        assert_eq!(v["at"], "2026-12-07 (Mon) 09:00 (UTC+09:00)", "{v}");

        let list = a.store.lock().unwrap().list_schedules(10).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].next_at, NOW_MS + 4320 * 60_000);
        assert_eq!(list[0].created_by, "user7 <@7>");
        assert_eq!(list[1].repeat, "weekly");

        let both = json!({"prompt": "x", "at": "2026-12-07 09:00", "in_minutes": 5});
        assert!(err(&run(&mut a, &mut t, "schedule", both).await).contains("exactly one"));
        assert!(err(&run(&mut a, &mut t, "schedule", json!({"prompt": "x"})).await).contains("exactly one"));
        let past = json!({"prompt": "x", "at": "2026-12-01 14:00"});
        assert!(err(&run(&mut a, &mut t, "schedule", past).await).contains("in the past"));
        assert!(err(&run(&mut a, &mut t, "schedule", json!({"prompt": "x", "in_minutes": 0})).await).contains("positive"));
        assert!(err(&run(&mut a, &mut t, "schedule", json!({"prompt": "x", "at": "next monday"})).await).contains("YYYY-MM-DD"));
        let monthly = json!({"prompt": "x", "in_minutes": 5, "repeat": "monthly"});
        assert!(err(&run(&mut a, &mut t, "schedule", monthly).await).contains("repeat"));
        let long = json!({"prompt": "x".repeat(1001), "in_minutes": 5});
        assert!(err(&run(&mut a, &mut t, "schedule", long).await).contains("1000"));
        assert_eq!(a.store.lock().unwrap().list_schedules(10).unwrap().len(), 2, "nothing bad was stored");
    }

    fn sent(a: &Agent<ScriptedLlm, FakeDiscord>) -> Vec<(Option<u64>, String)> {
        let calls = a.discord.calls.lock().unwrap();
        calls.iter().filter_map(|c| match c { Call::Send { reply_to, content, embed, .. } => Some((*reply_to, if content.is_empty() { embed.as_ref().and_then(|e| e.description.clone()).unwrap_or_default() } else { content.clone() })), _ => None }).collect()
    }

    #[tokio::test]
    async fn in_minutes_counts_from_the_request_and_overdue_fires_soon() {
        let mut a = agent(vec![]);
        a.store.lock().unwrap().insert_message(&msg(1, 7, NOW_MS / 1000 - 125, "2分後にリマインドして")).unwrap();
        let mut t = turn(Mode::Tick);
        // the tick started 125 s after the request (e.g. a reflection blocked the worker)
        run(&mut a, &mut t, "read_chat", json!({})).await;
        let v = run(&mut a, &mut t, "schedule", json!({"prompt": "test", "in_minutes": 2})).await;
        assert_eq!(v["ok"], true, "{v}");
        let next = a.store.lock().unwrap().list_schedules(10).unwrap()[0].next_at;
        assert_eq!(next, NOW_MS + 5_000, "2 min after the request is already past: fire right away");

        let v = run(&mut a, &mut t, "schedule", json!({"prompt": "test", "in_minutes": 3})).await;
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(a.store.lock().unwrap().list_schedules(10).unwrap()[1].next_at, NOW_MS - 125_000 + 180_000);

        // without read_chat the turn start is the base; `at` in the past is still rejected
        let mut t2 = turn(Mode::Tick);
        run(&mut a, &mut t2, "schedule", json!({"prompt": "x", "in_minutes": 10})).await;
        assert_eq!(a.store.lock().unwrap().list_schedules(10).unwrap()[2].next_at, NOW_MS + 600_000);
        assert!(err(&run(&mut a, &mut t2, "schedule", json!({"prompt": "x", "at": "2026-12-01 14:02"})).await).contains("past"));
    }

    #[tokio::test]
    async fn schedule_and_cancel_post_a_confirmation_replying_to_the_request() {
        let mut a = agent(vec![]);
        a.store.lock().unwrap().insert_message(&msg(5, 7, NOW_MS / 1000, "毎週月曜9時にまとめて")).unwrap();
        let mut t = turn(Mode::Tick);
        run(&mut a, &mut t, "read_chat", json!({})).await;
        let long = format!("週のまとめ\n{}", "あ".repeat(200));
        let v = run(&mut a, &mut t, "schedule", json!({"prompt": long, "at": "2026-12-07 09:00", "repeat": "weekly"})).await;
        assert_eq!(v["confirmation_posted"], true, "{v}");
        let s = sent(&a);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].0, Some(5));
        let shown = format!("週のまとめ {}…", "あ".repeat(94));
        assert_eq!(s[0].1, format!("⏰ スケジュール登録 #1: 2026-12-07 (Mon) 09:00 (UTC+09:00) (毎週)\n> {shown}"));
        assert_eq!(a.store.lock().unwrap().list_schedules(10).unwrap()[0].created_by, "user7 <@7>");
        // recorded like send_message, so context and reflection see it
        assert_eq!(a.store.lock().unwrap().recent_bot_messages(5).unwrap()[0].2, format!("{SYSTEM_NOTICE_HEADER}\n{}", s[0].1));
        {
            let calls = a.discord.calls.lock().unwrap();
            let Call::Send { content, embed: Some(e), .. } = &calls[0] else { panic!("notice must be an embed: {:?}", calls[0]) };
            assert!(content.is_empty());
            assert_eq!((e.title.as_deref(), e.color), (Some(SYSTEM_NOTICE_HEADER), Some(SYSTEM_NOTICE_COLOR)));
        }

        run(&mut a, &mut t, "schedule", json!({"prompt": "x", "in_minutes": 1})).await;
        assert!(sent(&a)[1].1.starts_with("⏰ スケジュール登録 #2: 2026-12-01 (Tue) 14:04 (UTC+09:00) (1回)\n> x"), "{:?}", sent(&a));
        let v = run(&mut a, &mut t, "cancel_schedule", json!({"id": 1})).await;
        assert_eq!(v["confirmation_posted"], true);
        assert_eq!(sent(&a)[2], (Some(5), "🗑️ スケジュール削除 #1".to_string()));
        // a failed schedule posts nothing
        run(&mut a, &mut t, "schedule", json!({"prompt": "x"})).await;
        run(&mut a, &mut t, "cancel_schedule", json!({"id": 1})).await;
        assert_eq!(sent(&a).len(), 3);
    }

    #[tokio::test]
    async fn confirmation_is_not_starved_by_the_rate_limit() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        for _ in 0..3 {
            assert_eq!(run(&mut a, &mut t, "send_message", json!({"channel_id": "10", "content": "x"})).await["ok"], true);
        }
        let v = run(&mut a, &mut t, "schedule", json!({"prompt": "x", "in_minutes": 1})).await;
        assert_eq!(v["confirmation_posted"], true, "{v}");
        assert_eq!(sent(&a).len(), 4);
        assert_eq!(sent(&a)[3].0, None, "no request message to reply to");
    }

    #[tokio::test]
    async fn confirmation_answers_a_mention() {
        let mut a = agent(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("schedule", json!({"prompt": "x", "in_minutes": 3}))]),
            reply(vec![call("done", json!({}))]),
        ]);
        a.store.lock().unwrap().insert_message(&Msg { mentions_me: true, ..msg(1, 7, NOW_MS / 1000, "<@999> 3分後に教えて") }).unwrap();
        let o = a.tick(10, Instant::now(), NOW_MS).await.unwrap();
        assert_eq!(o.calls.len(), 3, "mention guard does not fire");
        assert_eq!(a.llm.requests.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn at_most_20_schedules_per_channel() {
        let mut a = agent(vec![]);
        let mut t = turn(Mode::Tick);
        for i in 0..20 {
            assert_eq!(run(&mut a, &mut t, "schedule", json!({"prompt": "x", "in_minutes": i + 1})).await["ok"], true);
        }
        assert!(err(&run(&mut a, &mut t, "schedule", json!({"prompt": "x", "in_minutes": 1})).await).contains("20"));
        let mut other = Turn::new(Mode::Tick, Some(20), Instant::now(), NOW_MS);
        a.allowed = vec![10, 20];
        assert_eq!(run(&mut a, &mut other, "schedule", json!({"prompt": "x", "in_minutes": 1})).await["ok"], true);
    }

    #[tokio::test]
    async fn list_and_cancel_are_scoped_to_the_channel_and_tick_only() {
        let mut a = agent(vec![]);
        a.allowed = vec![10, 20];
        let mut t = turn(Mode::Tick);
        let mine = run(&mut a, &mut t, "schedule", json!({"prompt": "mine", "in_minutes": 10})).await["id"].as_i64().unwrap();
        let mut t20 = Turn::new(Mode::Tick, Some(20), Instant::now(), NOW_MS);
        let theirs = run(&mut a, &mut t20, "schedule", json!({"prompt": "theirs", "in_minutes": 10})).await["id"].as_i64().unwrap();

        let v = run(&mut a, &mut t, "list_schedules", json!({})).await;
        let list = v["schedules"].as_array().unwrap();
        assert_eq!(list.len(), 1, "{v}");
        assert_eq!((list[0]["id"].as_i64(), list[0]["prompt"].as_str()), (Some(mine), Some("mine")));
        assert_eq!(list[0]["at"], "2026-12-01 (Tue) 14:13 (UTC+09:00)");

        assert!(err(&run(&mut a, &mut t, "cancel_schedule", json!({"id": theirs})).await).contains("no schedule"));
        assert_eq!(run(&mut a, &mut t, "cancel_schedule", json!({"id": mine.to_string()})).await["ok"], true);
        assert!(run(&mut a, &mut t, "list_schedules", json!({})).await["schedules"].as_array().unwrap().is_empty());
        assert_eq!(a.store.lock().unwrap().list_schedules(20).unwrap().len(), 1);

        let mut r = Turn::new(Mode::Reflection, None, Instant::now(), NOW_MS);
        for name in ["schedule", "list_schedules", "cancel_schedule"] {
            assert!(err(&run(&mut a, &mut r, name, json!({})).await).contains("unknown tool"), "{name}");
        }
    }

    #[tokio::test]
    async fn tick_prompt_has_the_current_local_time() {
        let mut a = agent(vec![]);
        a.tick(10, Instant::now(), NOW_MS).await.unwrap();
        let reqs = a.llm.requests.lock().unwrap();
        let user = reqs[0][1].content.as_deref().unwrap();
        assert!(user.contains("Current time: 2026-12-01 (Tue) 14:03 (UTC+09:00)."), "{user}");
    }

    fn due(a: &Agent<ScriptedLlm, FakeDiscord>, at: i64, repeat: &str) -> Vec<Schedule> {
        let s = a.store.lock().unwrap();
        s.add_schedule(10, "今週のまとめを投稿", at, repeat, "alice <@7>", 0).unwrap();
        s.due_schedules(NOW_MS).unwrap()
    }

    #[tokio::test]
    async fn scheduled_tick_prompt_names_the_task_and_lateness() {
        let mut a = agent(vec![]);
        let d = due(&a, NOW_MS - 3 * 3_600_000, "none");
        a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.unwrap();
        let user = a.llm.requests.lock().unwrap()[0][1].content.clone().unwrap();
        for needle in ["#1 set by alice <@7>", "due 2026-12-01 (Tue) 11:03", "late by 180 min", "今週のまとめを投稿", "send_message"] {
            assert!(user.contains(needle), "{needle}: {user}");
        }

        let mut a = agent(vec![]);
        let d = due(&a, NOW_MS - 30_000, "none");
        a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.unwrap();
        let user = a.llm.requests.lock().unwrap()[0][1].content.clone().unwrap();
        assert!(!user.contains("late"), "30 s is on time: {user}");
    }

    #[tokio::test]
    async fn scheduled_tick_without_post_is_refused_once() {
        let mut a = agent(vec![
            reply(vec![call("read_chat", json!({}))]),
            reply(vec![call("done", json!({}))]),
            reply(vec![call("done", json!({}))]),
        ]);
        let d = due(&a, NOW_MS, "none");
        let o = a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(o.calls.len(), 3);
        let refusal = a.llm.requests.lock().unwrap()[2].last().unwrap().content.clone().unwrap();
        assert!(refusal.contains(SCHEDULE_REFUSAL), "{refusal}");

        // a reaction is not a post; no tool call is refused too
        let mut a = agent(vec![Message::new("assistant", "ok"), Message::new("assistant", "ok")]);
        let d = due(&a, NOW_MS, "none");
        a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.unwrap();
        assert_eq!(a.llm.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn scheduled_tick_that_posts_ends_normally() {
        let mut a = agent(vec![
            reply(vec![call("send_message", json!({"channel_id": "10", "content": "まとめ"}))]),
            reply(vec![call("done", json!({}))]),
        ]);
        let d = due(&a, NOW_MS, "none");
        let o = a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.unwrap();
        assert_eq!(o.calls.len(), 2);
        assert_eq!(a.llm.requests.lock().unwrap().len(), 2);
    }

    struct FailingLlm;

    #[async_trait]
    impl Llm for FailingLlm {
        async fn chat(&self, _: &[Message], _: &[Value]) -> Result<Message> {
            bail!("llm down")
        }
    }

    #[tokio::test]
    async fn schedules_are_advanced_before_the_turn_runs() {
        let store = Arc::new(Mutex::new(Store::open(":memory:").unwrap()));
        let mut a = Agent::new(FailingLlm, FakeDiscord::default(), store.clone(), vec![10]);
        let (once, weekly) = {
            let s = store.lock().unwrap();
            (s.add_schedule(10, "once", NOW_MS - 1000, "none", "x", 0).unwrap(),
             s.add_schedule(10, "weekly", NOW_MS - 1000, "weekly", "x", 0).unwrap())
        };
        let d = store.lock().unwrap().due_schedules(NOW_MS).unwrap();
        assert_eq!(d.len(), 2);
        assert!(a.scheduled_tick(10, &d, Instant::now(), NOW_MS).await.is_err());
        let s = store.lock().unwrap();
        assert!(s.due_schedules(NOW_MS).unwrap().is_empty(), "a failed turn does not refire");
        let left = s.list_schedules(10).unwrap();
        assert_eq!(left.iter().map(|x| x.id).collect::<Vec<_>>(), [weekly]);
        assert_ne!(once, weekly);
        assert_eq!(left[0].next_at, NOW_MS - 1000 + 7 * 86_400_000);
    }
}
