//! send_message, add_reaction, create_poll, edit_message, delete_message.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{id, opt_id, req_id, req_str, tool};
use crate::agent::{Agent, DiscordOut, Embed, Turn};
use crate::render::{self, take_tables, Table};
use gotoku::Llm;
use crate::split::split_message;

const DISCORD_MAX_CHARS: usize = 2000;
const MAX_FILES: usize = 10;
const MAX_UPLOAD_BYTES: usize = 10 << 20;
// Discord poll limits; serenity 0.12.5 enforces none of them (only clamps the duration to 768 h).
const POLL_QUESTION_CHARS: usize = 300;
const POLL_ANSWER_CHARS: usize = 55;

/// One PNG per table, and their Markdown for copying.
fn draw(tables: &[Table], max: usize) -> Result<Vec<(String, Vec<u8>)>> {
    // Discord takes 10 attachments; leave room for tables.md and the other attachments
    if tables.len() > max {
        bail!("too many tables");
    }
    let mut files = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        files.push((format!("table-{}.png", i + 1), render::png(&render::table_svg(table))?));
    }
    let raw: Vec<&str> = tables.iter().map(|t| t.markdown.as_str()).collect();
    files.push(("tables.md".to_string(), raw.join("\n\n").into_bytes()));
    Ok(files)
}

pub(super) fn has_attach_path(args: &Value) -> bool {
    args.get("attach_path").and_then(Value::as_str).is_some_and(|p| !p.trim().is_empty())
}

pub(super) fn schemas(attach: bool) -> Vec<Value> {
    let mut send = tool(
            "send_message",
            "Post a message (markdown, ``` code blocks; tables become images; draw what else Discord cannot show in image_svg; send a full document as pdf_markdown) in this turn's channel only; you cannot post to other channels. Optionally reply to a message and attach an embed.",
            json!({
                "channel_id": id("channel id"),
                "content": {"type": "string"},
                "reply_to": id("optional message id to reply to"),
                "image_svg": {"type": "string", "description": "optional SVG with width and height, attached as a PNG image; for diagrams, charts, formulas, layouts"},
                "pdf_markdown": {"type": "string", "description": "optional Markdown document rendered as an A4 PDF attachment (headings, lists, tables, code blocks, page numbers); for reports, guides and handouts"},
                "embed": {"type": "object", "properties": {
                    "title": {"type": "string"}, "description": {"type": "string"}, "color": {"type": "integer"}}},
            }),
            &["channel_id", "content"],
    );
    if attach {
        send["function"]["description"] = format!("{} Optionally attach a text file from your workspace (attach_path; max 64 KiB, content then max 2000 chars, no embed).", send["function"]["description"].as_str().unwrap_or("")).into();
        send["function"]["parameters"]["properties"]["attach_path"] = id("optional workspace file to attach, relative path");
    }
    vec![
        send,
        tool(
            "add_reaction",
            "React to a message with a Unicode emoji or a custom emoji name:id.",
            json!({"channel_id": id("channel id"), "message_id": id("message id"), "emoji": {"type": "string"}}),
            &["channel_id", "message_id", "emoji"],
        ),
        tool(
            "create_poll",
            "Post a poll in this channel (one message). Consider `schedule` to announce the result when it closes.",
            json!({
                "channel_id": id("channel id"),
                "question": {"type": "string", "description": "max 300 chars"},
                "answers": {"type": "array", "items": {"type": "string"}, "description": "2 to 10 answers, each max 55 chars"},
                "hours": {"type": "integer", "description": "open for 1 to 768 hours"},
                "multi": {"type": "boolean", "description": "allow several answers, default false"},
            }),
            &["channel_id", "question", "answers", "hours"],
        ),
        tool(
            "edit_message",
            "Replace the text of one of your own earlier messages in this channel (max 2000 chars).",
            json!({"channel_id": id("channel id"), "message_id": id("your message id"), "content": {"type": "string"}}),
            &["channel_id", "message_id", "content"],
        ),
        tool(
            "delete_message",
            "Delete one of your own earlier messages in this channel.",
            json!({"channel_id": id("channel id"), "message_id": id("your message id")}),
            &["channel_id", "message_id"],
        ),
    ]
}

impl<L: Llm + 'static, D: DiscordOut + 'static> Agent<L, D> {
    pub(super) async fn send_message(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let content = args["content"].as_str().unwrap_or("");
        let reply_to = opt_id(args, "reply_to")?;
        let embed: Option<Embed> = match args.get("embed") {
            None | Some(Value::Null) => None,
            Some(e) => Some(serde_json::from_value(e.clone()).map_err(|e| anyhow!("invalid embed: {e}"))?),
        };
        let svg = args["image_svg"].as_str().filter(|s| !s.trim().is_empty());
        let pdf_md = args["pdf_markdown"].as_str().filter(|s| !s.trim().is_empty());
        if content.trim().is_empty() && embed.is_none() && svg.is_none() && pdf_md.is_none() {
            bail!("content is empty");
        }
        if embed.is_some() && (svg.is_some() || pdf_md.is_some() || !take_tables(content).1.is_empty()) {
            bail!("an embed cannot go with a table, image_svg or pdf_markdown");
        }
        if has_attach_path(args) && (embed.is_some() || content.chars().count() > DISCORD_MAX_CHARS) {
            bail!("with attach_path, content must be at most {DISCORD_MAX_CHARS} characters and no embed");
        }
        self.check_stale(t, ch)?;
        let mut files = Vec::new();
        let attach = self.read_attachment(args).await?;
        let attached = attach.is_some();
        if let Some((name, data)) = attach {
            files.push((name, data.into_bytes()));
        }
        // a table that cannot be drawn is sent as the text it was
        let (text, tables) = take_tables(content);
        let mut text = if attached { content.to_string() } else { text };
        let reserved = attached as usize + svg.is_some() as usize + pdf_md.is_some() as usize;
        if !attached && !tables.is_empty() {
            match draw(&tables, 9usize.saturating_sub(reserved)) {
                Ok(drawn) => files.extend(drawn),
                Err(e) => {
                    tracing::warn!(error = %e, "table not drawn");
                    text = content.to_string();
                }
            }
        }
        if let Some(svg) = svg {
            files.push(("image.png".to_string(), render::png(svg)?));
        }
        if let Some(markdown) = pdf_md {
            files.push(("document.pdf".to_string(), render::pdf::pdf(markdown)?));
        }
        if files.len() > MAX_FILES {
            bail!("too many attachments (max {MAX_FILES})");
        }
        if files.iter().map(|(_, data)| data.len()).sum::<usize>() > MAX_UPLOAD_BYTES {
            bail!("attachments are too large (max {} MiB)", MAX_UPLOAD_BYTES >> 20);
        }
        let mut chunks = if attached { vec![text] } else { split_message(&text, DISCORD_MAX_CHARS) };
        if chunks.is_empty() {
            chunks.push(String::new());
        }
        let last = chunks.len() - 1;
        let mut ids = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            if !self.limiter.lock().expect("limiter mutex poisoned").try_acquire(ch, t.now) {
                return Ok(json!({
                    "error": "rate limited: at most 3 messages per channel per 60s",
                    "sent_message_ids": ids,
                }));
            }
            let reply = if i == 0 { reply_to } else { None };
            let id = if i == last && !files.is_empty() {
                // attachments go with the last chunk, which then has no embed
                self.discord.send_files(ch, chunk, reply, &files).await?
            } else {
                let emb = if i == last { embed.as_ref() } else { None };
                self.discord.send(ch, chunk, reply, emb).await?
            };
            t.responded = true;
            t.sent = true;
            // remember the tables themselves, not their placeholders
            let said = if i == last && !attached { tables.iter().fold(chunk.clone(), |s, t| s + "\n" + &t.markdown) } else { chunk.clone() };
            self.db(|s| s.record_bot_message(id, ch, &said, t.now_ms))?;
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

    pub(super) async fn create_poll(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let question = req_str(args, "question")?.trim();
        if question.is_empty() || question.chars().count() > POLL_QUESTION_CHARS {
            bail!("question must be 1-{POLL_QUESTION_CHARS} characters");
        }
        let answers: Vec<String> = args
            .get("answers")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("answers must be an array of strings"))?
            .iter()
            .map(|a| a.as_str().map(|a| a.trim().to_string()))
            .collect::<Option<_>>()
            .ok_or_else(|| anyhow!("answers must be an array of strings"))?;
        if !(2..=10).contains(&answers.len()) {
            bail!("a poll needs 2 to 10 answers");
        }
        if answers.iter().any(|a| a.is_empty() || a.chars().count() > POLL_ANSWER_CHARS) {
            bail!("each answer must be 1-{POLL_ANSWER_CHARS} characters");
        }
        let hours = args.get("hours").and_then(Value::as_u64).filter(|h| (1..=768).contains(h)).ok_or_else(|| anyhow!("hours must be an integer from 1 to 768"))? as u16;
        let multi = args.get("multi").and_then(Value::as_bool).unwrap_or(false);
        self.check_stale(t, ch)?;
        if !self.limiter.lock().expect("limiter mutex poisoned").try_acquire(ch, t.now) {
            return Ok(json!({"error": "rate limited: at most 3 messages per channel per 60s"}));
        }
        let id = self.discord.send_poll(ch, question, &answers, hours, multi).await?;
        t.responded = true;
        t.sent = true;
        self.db(|s| s.record_bot_message(id, ch, question, t.now_ms))?;
        Ok(json!({"ok": true, "message_id": id.to_string()}))
    }

    fn check_own(&self, ch: u64, message: u64, verb: &str) -> Result<()> {
        if self.db(|s| s.bot_message_channel(message))? != Some(ch) {
            bail!("you can only {verb} your own messages in this channel");
        }
        Ok(())
    }

    pub(super) async fn edit_message(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let message = req_id(args, "message_id")?;
        self.check_own(ch, message, "edit")?;
        let content = req_str(args, "content")?;
        if content.trim().is_empty() {
            bail!("content is empty");
        }
        if content.chars().count() > DISCORD_MAX_CHARS {
            bail!("content exceeds {DISCORD_MAX_CHARS} characters");
        }
        self.discord.edit(ch, message, content).await?;
        t.responded = true;
        self.db(|s| s.edit_bot_message(message, content))?;
        Ok(json!({"ok": true}))
    }

    pub(super) async fn delete_message(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        let message = req_id(args, "message_id")?;
        self.check_own(ch, message, "delete")?;
        self.discord.delete(ch, message).await?;
        t.responded = true;
        self.db(|s| s.delete_bot_message(message))?;
        Ok(json!({"ok": true}))
    }
}
