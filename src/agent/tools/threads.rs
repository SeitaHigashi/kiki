//! start_thread, message_thread, read_thread: the channel's chat (main) hands heavy work to Discord threads,
//! each with its own job (`agent::threads`).

use anyhow::{anyhow, bail, Result};
use gotoku::Llm;
use serde_json::{json, Value};

use super::{id, req_id, req_str, tool};
use crate::agent::{Agent, DiscordOut, Turn, EFFORTS};
use crate::store::{spoken_id, Msg, ThreadRow, FROM_MAIN};

/// Adds `effort`, and `model` when there is a choice, to the tools that give a thread work.
pub fn offer_llm(schemas: &mut [Value], models: &[String]) {
    for s in schemas.iter_mut().filter(|s| matches!(s["function"]["name"].as_str(), Some("start_thread" | "message_thread"))) {
        let props = &mut s["function"]["parameters"]["properties"];
        props["effort"] = json!({"type": "string", "enum": EFFORTS, "description": "the thread's reasoning effort; only when someone asks for one"});
        if !models.is_empty() {
            props["model"] = json!({"type": "string", "enum": models, "description": "the thread's LLM model; only when someone asks for one"});
        }
    }
}

pub(super) fn schemas() -> Vec<Value> {
    let thread = || id("the thread's id, from your thread list");
    vec![
        tool(
            "start_thread",
            "Start a Discord thread on a message of this channel and do one job there in the background, with your tools. \
             Returns at once; you are told the report when it finishes. Not available inside a thread.",
            json!({
                "channel_id": id("channel id"),
                "message_id": id("message to start the thread from"),
                "title": {"type": "string", "description": "a few words naming the job, max 100 chars"},
                "task": {"type": "string", "description": "everything the thread needs to know"},
            }),
            &["channel_id", "message_id", "title", "task"],
        ),
        tool(
            "message_thread",
            "Send a thread more to do, or a correction. A working thread takes it at its next step; a new model or effort applies from its next job.",
            json!({"id": thread(), "text": {"type": "string"}}),
            &["id", "text"],
        ),
        tool("read_thread", "Read a thread's state and report.", json!({"id": thread()}), &["id"]),
    ]
}

impl<L: Llm + 'static, D: DiscordOut + 'static> Agent<L, D> {
    pub(super) async fn start_thread(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let ch = Self::check_writable(t, req_id(args, "channel_id")?)?;
        self.check_channel(ch)?;
        if self.db(|s| s.thread_parent(ch))?.is_some() {
            bail!("already in a thread: do the job here");
        }
        let Some(jobs) = self.jobs.clone() else { bail!("threads are not available here") };
        let message = req_id(args, "message_id")?;
        let title = req_str(args, "title")?.trim();
        if title.is_empty() || title.chars().count() > 100 {
            bail!("title must be 1-100 characters");
        }
        let task = req_str(args, "task")?.trim();
        if task.is_empty() {
            bail!("task is empty");
        }
        let (model, effort) = self.llm_args(args)?;
        self.check_stale(t, ch)?;
        if !self.limiter.lock().expect("limiter mutex poisoned").try_acquire(ch, t.now) {
            return Ok(json!({"error": "rate limited: at most 3 messages per channel per 60s"}));
        }
        let thread = self.discord.create_thread(ch, message, title).await?;
        self.db(|s| {
            s.add_thread(thread, ch, t.now_ms)?;
            s.set_thread_llm(thread, model, effort)
        })?;
        self.hand_over(thread, task, Some(title), t.now_ms)?;
        // the thread shows under the message: that is the answer for now
        t.responded = true;
        t.sent = true;
        let _ = jobs.send(thread);
        Ok(json!({"ok": true, "id": thread.to_string(), "state": "started", "note": "It works on its own; do not wait for it."}))
    }

    /// The `model` and `effort` of a call, refused unless offered.
    fn llm_args<'a>(&self, args: &'a Value) -> Result<(Option<&'a str>, Option<&'a str>)> {
        let get = |k: &str| args[k].as_str().map(str::trim).filter(|v| !v.is_empty());
        let (model, effort) = (get("model"), get("effort"));
        if let Some(m) = model.filter(|m| !self.thread_models.iter().any(|x| x == m)) {
            bail!("unknown model {m}; choose from: {}", if self.thread_models.is_empty() { "(only the default)".into() } else { self.thread_models.join(", ") });
        }
        if let Some(e) = effort.filter(|e| !EFFORTS.contains(e)) {
            bail!("unknown effort {e}; choose from: {}", EFFORTS.join(", "));
        }
        Ok((model, effort))
    }

    /// Main's words to a thread, stored as a message its job reads, and the thread marked waiting.
    /// Returns true when a job was already waiting or running: it reads the message, no new one is needed.
    fn hand_over(&self, thread: u64, text: &str, title: Option<&str>, now_ms: i64) -> Result<bool> {
        let m = Msg { id: spoken_id(now_ms), channel_id: thread, author_id: 0, author: "main".into(),
                      content: format!("{FROM_MAIN}{text}"), reply_to: None, created_at: now_ms, mentions_me: false };
        self.db(|s| {
            let busy = s.thread(thread)?.is_some_and(|r| r.busy());
            s.insert_message(&m)?;
            s.queue_thread(thread, title)?;
            Ok(busy)
        })
    }

    /// A thread of this channel: ids of other channels' threads are refused.
    fn own_thread(&self, t: &Turn, args: &Value) -> Result<ThreadRow> {
        let id = req_id(args, "id")?;
        self.db(|s| s.thread(id))?.filter(|r| Some(r.parent) == t.channel).ok_or_else(|| anyhow!("no thread {id}: use an id from your thread list"))
    }

    pub(super) async fn message_thread(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let row = self.own_thread(t, args)?;
        let text = req_str(args, "text")?;
        let Some(jobs) = self.jobs.clone() else { bail!("threads are not available here") };
        let (model, effort) = self.llm_args(args)?;
        self.db(|s| s.set_thread_llm(row.id, model, effort))?;
        if !self.hand_over(row.id, text, None, t.now_ms)? {
            let _ = jobs.send(row.id);
        }
        Ok(json!({"ok": true}))
    }

    pub(super) async fn read_thread(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let r = self.own_thread(t, args)?;
        Ok(json!({"id": r.id.to_string(), "title": r.title, "state": r.state, "report": r.report, "model": r.model, "effort": r.effort}))
    }
}
