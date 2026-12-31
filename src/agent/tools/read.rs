//! read_chat, read_channel, read_history.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{id, opt_id, req_id, tool};
use crate::agent::{truncate, Agent, DiscordOut, Turn, BACKGROUND_CHARS};
use gotoku::Llm;
use crate::store::{group_bursts, Msg, Store, SPOKEN, FROM_MAIN};

const CONTEXT_MESSAGES: usize = 10;
/// `context` also stops at this age, so a stale topic is not taken for the current one.
pub const CONTEXT_MAX_AGE_MS: i64 = 3 * 3_600_000;

fn msg_json(m: &Msg, reactions: &[(String, u32)]) -> Value {
    let mut v = match m.content.strip_prefix(SPOKEN) {
        // no id: it is not a Discord message one could reply or react to
        Some(said) => json!({"spoken_in_voice_call": true, "content": said}),
        // no id either: main's words to its thread exist only here
        None if m.content.starts_with(FROM_MAIN) => json!({"content": m.content}),
        None => json!({"id": m.id.to_string(), "content": m.content}),
    };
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

/// What `read_chat` returns: the unread messages of `cur`, which it marks read, with context and reactions.
pub fn take_unread(s: &Store, t: &mut Turn, cur: u64, limit: usize) -> rusqlite::Result<Value> {
    let mut context = Vec::new();
    for m in s.context(cur, CONTEXT_MESSAGES, t.now_ms - CONTEXT_MAX_AGE_MS)? {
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
    t.stale_refused.clear();
    let mut v = json!({"blocks": blocks_json(s, msgs)?});
    if !context.is_empty() {
        v["context"] = context.into();
    }
    if !reactions.is_empty() {
        v["reactions_to_you"] = reactions.into();
    }
    Ok(v)
}

pub(super) fn schemas() -> Vec<Value> {
    vec![
        tool(
            "read_chat",
            "Read unread messages of the current channel (and mark them read). The turn message already holds what was unread at the start: \
             call this only when a tool result shows `new_unread`. Consecutive posts by one author are grouped into one block. \
             `context` (if present) is the earlier conversation of the last 3 hours, already handled, including your own messages (author \"you (bot)\"): \
             use it to understand follow-ups, do not respond to it again. \
             `reactions_to_you` (if present) are new reactions on your own messages: feedback. \
             ❓/🤔: clarify or expand (send_message with reply_to = your message). ❌/👎: if you were wrong, correct it with edit_message. \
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
            "read_poll",
            "Read a poll message of this server: question, votes per answer, whether it is closed, expiry.",
            json!({"channel_id": id("channel id"), "message_id": id("poll message id")}),
            &["channel_id", "message_id"],
        ),
    ]
}

impl<L: Llm + 'static, D: DiscordOut + 'static> Agent<L, D> {
    pub(super) async fn read_chat(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        if let Some(ch) = opt_id(args, "channel_id")?.filter(|&c| c != cur) {
            bail!("read_chat only reads the current channel {cur}; use read_channel to look at channel {ch}");
        }
        let limit = args["limit"].as_u64().unwrap_or(50).clamp(1, 100) as usize;
        self.db(|s| take_unread(s, t, cur, limit))
    }

    pub(super) async fn read_channel(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = req_id(args, "channel_id")?;
        self.check_readable(t, ch)?;
        let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 50) as usize;
        let blocks = self.db(|s| blocks_json(s, s.recent(ch, limit)?))?;
        Ok(json!({"blocks": blocks}))
    }

    pub(super) async fn read_poll(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = req_id(args, "channel_id")?;
        self.check_readable(t, ch)?;
        let p = self.discord.poll(ch, req_id(args, "message_id")?).await?.ok_or_else(|| anyhow!("that message has no poll"))?;
        let answers: Vec<Value> = p.answers.iter().map(|(text, votes)| json!({"answer": text, "votes": votes})).collect();
        Ok(json!({"question": p.question, "answers": answers, "finalized": p.finalized, "expires_at": p.expiry}))
    }

    pub(super) async fn read_history(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = req_id(args, "channel_id")?;
        self.check_readable(t, ch)?;
        let before = opt_id(args, "before_id")?;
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
}
