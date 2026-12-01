//! Tools, dispatch and the per-tick agent loop.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

#[cfg(test)]
use crate::llm::FunctionCall;
use crate::llm::{Llm, Message, ToolCall};
use crate::split::split_message;
use crate::store::{group_bursts, Msg, Store};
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
    /// A send_message or add_reaction went through this turn.
    responded: bool,
    end_refused: bool,
}

impl Turn {
    pub fn new(mode: Mode, channel: Option<u64>, now: Instant, now_ms: i64) -> Self {
        Self { mode, channel, now, now_ms, ended: false, calls: Vec::new(), stale_refused: HashSet::new(),
               mentioned: false, responded: false, end_refused: false }
    }

    /// Ending with an unanswered mention is refused once; the second attempt goes through.
    fn refuse_end(&mut self) -> bool {
        let refuse = self.mentioned && !self.responded && !self.end_refused;
        if refuse {
            self.end_refused = true;
            tracing::info!("mention guard: refused ending without reply or reaction");
        }
        refuse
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
    limiter: RateLimiter,
}

impl<L: Llm, D: DiscordOut> Agent<L, D> {
    pub fn new(llm: L, discord: D, store: Arc<Mutex<Store>>, allowed: Vec<u64>) -> Self {
        Self { llm, discord, store, allowed, max_steps: 8, limiter: RateLimiter::default() }
    }

    /// Prompt for one tick. Rebuilt from the DB every time (Ralph-style: no carried context).
    fn system_prompt(&self, channel: u64) -> Result<String> {
        let mut p = SYSTEM_PROMPT.to_string();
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
            "New turn for channel {channel}. There are {} unread messages{extra} in channel {channel}. \
             Call read_chat, then decide: reply, react, or ignore.",
            unread - reactions
        );
        let system = self.system_prompt(channel)?;
        self.run_loop(Mode::Tick, Some(channel), system, user, now, now_ms).await
    }

    /// LLM <-> tools until the model stops calling tools, calls done/ignore, or max_steps.
    pub async fn run_loop(
        &mut self,
        mode: Mode,
        channel: Option<u64>,
        system: String,
        user: String,
        now: Instant,
        now_ms: i64,
    ) -> Result<Outcome> {
        let tools = tool_schemas(mode);
        let mut msgs = vec![Message::new("system", system), Message::new("user", user)];
        let mut t = Turn::new(mode, channel, now, now_ms);
        for _ in 0..self.max_steps {
            let reply = self.llm.chat(&msgs, &tools).await?;
            let calls: Vec<ToolCall> = reply.tool_calls.clone().unwrap_or_default();
            msgs.push(reply);
            if calls.is_empty() {
                if t.refuse_end() {
                    msgs.push(Message::new("user", MENTION_REFUSAL));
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
        let outcome = self.run_loop(Mode::Reflection, None, REFLECTION_PROMPT.into(), user, now, now_ms).await?;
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
                if t.refuse_end() {
                    bail!(MENTION_REFUSAL);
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
            "update_notes" => {
                let text = req_str(&args, "text")?;
                self.db(|s| s.set_kv("notes", text))?;
                t.ended = true;
                Ok(json!({"ok": true}))
            }
            "done" => {
                if t.refuse_end() {
                    bail!(MENTION_REFUSAL);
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
