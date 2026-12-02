//! send_message, add_reaction.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{id, opt_id, req_id, req_str, tool};
use crate::agent::{Agent, DiscordOut, Embed, Turn};
use crate::llm::Llm;
use crate::split::split_message;

const DISCORD_MAX_CHARS: usize = 2000;

pub(super) fn schemas() -> Vec<Value> {
    vec![
        tool(
            "send_message",
            "Post a message (markdown, ``` code blocks) in this turn's channel only; you cannot post to other channels. Optionally reply to a message and attach an embed.",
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
    ]
}

impl<L: Llm, D: DiscordOut> Agent<L, D> {
    pub(super) async fn send_message(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let content = args["content"].as_str().unwrap_or("");
        let reply_to = opt_id(args, "reply_to")?;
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

    pub(super) async fn add_reaction(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let message = req_id(args, "message_id")?;
        let emoji = req_str(args, "emoji")?;
        self.discord.react(ch, message, emoji).await?;
        t.responded = true;
        Ok(json!({"ok": true}))
    }
}
