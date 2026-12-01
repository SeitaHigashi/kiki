//! schedule, list_schedules, cancel_schedule.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{id, req_id, req_str, tool};
use crate::agent::{fmt_local, parse_local, truncate, Agent, DiscordOut, Embed, Turn, SYSTEM_NOTICE_COLOR, SYSTEM_NOTICE_HEADER};
use crate::llm::Llm;

const MAX_SCHEDULES_PER_CHANNEL: usize = 20;
const MAX_SCHEDULE_PROMPT_CHARS: usize = 1000;
/// A relative schedule whose time already passed (long backlog) fires this soon instead.
const OVERDUE_DELAY_MS: i64 = 5_000;
const NOTICE_PROMPT_CHARS: usize = 100;

pub(super) fn schemas() -> Vec<Value> {
    vec![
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
    ]
}

impl<L: Llm, D: DiscordOut> Agent<L, D> {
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

    pub(super) async fn schedule(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let prompt = req_str(args, "prompt")?.trim();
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

    pub(super) async fn list_schedules(&mut self, t: &mut Turn, _args: &Value) -> Result<Value> {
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

    pub(super) async fn cancel_schedule(&mut self, t: &mut Turn, args: &Value) -> Result<Value> {
        let cur = t.channel.ok_or_else(|| anyhow!("no current channel in this turn"))?;
        let id = req_id(args, "id")?;
        if !self.db(|s| s.cancel_schedule(id as i64, cur))? {
            bail!("no schedule {id} in this channel");
        }
        let mut v = json!({"ok": true});
        self.notice(t, cur, &format!("🗑️ スケジュール削除 #{id}"), &mut v).await;
        Ok(v)
    }
}
