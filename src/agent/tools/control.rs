//! ignore, sleep, done, update_notes.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{req_str, tool};
use crate::agent::{Agent, DiscordOut, Mode, Turn};
use gotoku::Llm;

/// ignore and sleep; `done` is listed last, after the schedule tools.
pub(super) fn schemas() -> Vec<Value> {
    vec![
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
    ]
}

pub(super) fn done_schema(mode: Mode) -> Value {
    match mode {
        Mode::Tick | Mode::Voice => tool(
            "done",
            "End the turn. If a message mentions you (mentions_me), reply or react to it first.",
            json!({"idle_thought": {"type": "string", "description": "Shown as your Discord status while idle: one short Japanese inner monologue line (max 30 chars) about what you are idly wondering after this turn, e.g. 次はどんなテーマだろう？"}}),
            &["idle_thought"],
        ),
        Mode::Reflection => tool("done", "End without changing the notes.", json!({}), &[]),
    }
}

pub(super) fn update_notes_schema() -> Value {
    tool(
        "update_notes",
        "Replace your learned guidelines with this text.",
        json!({"text": {"type": "string"}}),
        &["text"],
    )
}

impl<L: Llm + 'static, D: DiscordOut + 'static> Agent<L, D> {
    pub(super) async fn ignore(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        if let Some(why) = t.refuse_end() {
            bail!(why);
        }
        tracing::info!(reason = args["reason"].as_str().unwrap_or(""), "model chose to ignore");
        t.ended = true;
        Ok(json!({"ok": true}))
    }

    pub(super) async fn sleep(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let secs = args["seconds"].as_f64().ok_or_else(|| anyhow!("missing seconds"))?.clamp(10.0, 86_400.0) as i64;
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        self.db(|s| s.set_kv(&format!("next_wake_at:{cur}"), &(t.now_ms + secs * 1000).to_string()))?;
        Ok(json!({"ok": true, "wake_in_seconds": secs}))
    }

    pub(super) async fn done(&mut self, t: &mut Turn, _args: &Value) -> Result<Value> {
        if let Some(why) = t.refuse_end() {
            bail!(why);
        }
        t.ended = true;
        Ok(json!({"ok": true}))
    }

    pub(super) async fn update_notes(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let text = req_str(args, "text")?;
        self.db(|s| s.set_kv("notes", text))?;
        t.ended = true;
        Ok(json!({"ok": true}))
    }
}
