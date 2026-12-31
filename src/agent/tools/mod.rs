//! Tool schemas and dispatch; one file per tool group holds its schemas and handlers.

mod control;
mod egress;
mod memory;
mod read;
mod sandbox;
mod schedule;
mod threads;
mod web;
mod write;

pub use sandbox::{Sandbox, SandboxConfig, PROMPT as SANDBOX_PROMPT};
pub use web::Web;
pub use threads::offer_llm;
pub use read::{take_unread, CONTEXT_MAX_AGE_MS};

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{Agent, DiscordOut, Embed, Mode, Turn, SYSTEM_NOTICE_COLOR, SYSTEM_NOTICE_HEADER};
use gotoku::Llm;

/// Looking things up and working in the workspace: what makes a turn heavy, and what owes the channel a post.
const WORK: [&str; 6] = ["web_search", "web_fetch", "list_files", "read_file", "write_file", "run_command"];

/// The tools only a chat that can hand work out gets.
pub const THREAD_TOOLS: [&str; 3] = ["start_thread", "message_thread", "read_thread"];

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

fn id(d: &str) -> Value {
    json!({"type": "string", "description": d})
}

/// In a call the reply is spoken, the words come without `read_chat`, and spoken words are no messages one could react to.
const NOT_IN_A_CALL: [&str; 10] = ["read_chat", "add_reaction", "start_thread", "message_thread", "read_thread", "edit_message", "delete_message", "ignore", "sleep", "done"];

pub fn tool_schemas(mode: Mode, web: Option<&Web>, sandbox: Option<&Sandbox>) -> Vec<Value> {
    match mode {
        Mode::Tick => [read::schemas(), web::schemas(web), sandbox::schemas(sandbox), write::schemas(sandbox.is_some()), threads::schemas(), control::schemas(), schedule::schemas(), memory::schemas(), vec![control::done_schema(mode)]].concat(),
        Mode::Voice => {
            let mut v = tool_schemas(Mode::Tick, web, sandbox);
            v.retain(|s| !NOT_IN_A_CALL.iter().any(|n| s["function"]["name"] == *n));
            v
        }
        Mode::Reflection => vec![control::update_notes_schema(), control::done_schema(mode)],
    }
}

/// Tools that write to the turn's channel only.
pub fn writes_to_channel(name: &str) -> bool {
    matches!(name, "send_message" | "add_reaction" | "create_poll" | "start_thread" | "edit_message" | "delete_message")
}

/// Code mode: no `read_chat` (new messages are handed over by themselves), and no `channel_id` to
/// pass on writes (a JavaScript number would lose the last digits of a Discord id).
pub fn for_code_mode(schemas: &mut Vec<Value>) {
    schemas.retain(|s| s["function"]["name"] != "read_chat");
    for s in schemas {
        if !writes_to_channel(s["function"]["name"].as_str().unwrap_or_default()) {
            continue;
        }
        let params = &mut s["function"]["parameters"];
        if let Some(p) = params["properties"].as_object_mut() {
            p.remove("channel_id");
        }
        if let Some(r) = params["required"].as_array_mut() {
            r.retain(|k| k != "channel_id");
        }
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

impl<L: Llm + 'static, D: DiscordOut + 'static> Agent<L, D> {
    pub(super) async fn run_tool(&mut self, t: &mut Turn, name: &str, raw: &str) -> Result<Value> {
        if !tool_schemas(t.mode, self.web.as_ref(), self.sandbox.as_deref()).iter().any(|s| s["function"]["name"] == name) {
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

        if WORK.contains(&name) {
            t.researched = true;
        }
        match name {
            "read_chat" => self.read_chat(t, &args).await,
            "read_channel" => self.read_channel(t, &args).await,
            "read_history" => self.read_history(t, &args).await,
            "read_poll" => self.read_poll(t, &args).await,
            "web_search" => self.web_search(t, &args).await,
            "web_fetch" => self.web_fetch(t, &args).await,
            "list_files" => self.list_files(t, &args).await,
            "read_file" => self.read_file(t, &args).await,
            "write_file" => self.write_file(t, &args).await,
            "run_command" => self.run_command(t, &args).await,
            "send_message" => self.send_message(t, &args).await,
            "add_reaction" => self.add_reaction(t, &args).await,
            "create_poll" => self.create_poll(t, &args).await,
            "start_thread" => self.start_thread(t, &args).await,
            "message_thread" => self.message_thread(t, &args).await,
            "read_thread" => self.read_thread(t, &args).await,
            "edit_message" => self.edit_message(t, &args).await,
            "delete_message" => self.delete_message(t, &args).await,
            "ignore" => self.ignore(t, &args).await,
            "sleep" => self.sleep(t, &args).await,
            "schedule" => self.schedule(t, &args).await,
            "list_schedules" => self.list_schedules(t, &args).await,
            "cancel_schedule" => self.cancel_schedule(t, &args).await,
            "save_memory" => self.save_memory(t, &args).await,
            "update_memory" => self.update_memory(t, &args).await,
            "delete_memory" => self.delete_memory(t, &args).await,
            "search_memory" => self.search_memory(t, &args).await,
            "update_notes" => self.update_notes(t, &args).await,
            "done" => self.done(t, &args).await,
            _ => unreachable!("every schema name is matched above"),
        }
        .map(|v| self.weigh(t, name, v))
    }

    /// Counts the work a tick of the channel's chat does itself, and says once when a thread would be better.
    /// A guideline: nothing is refused.
    pub(crate) fn weigh(&self, t: &Turn, name: &str, mut v: Value) -> Value {
        if WORK.contains(&name) && self.may_hand_over(t) {
            if let Some(note) = t.work.note(self.heavy_at) {
                v["note"] = note.into();
            }
        }
        v
    }

    /// Code-written confirmation, replying to the turn's request message. Bypasses the
    /// rate limiter (bounded by the schedule rails and max_steps) so the model's own sends
    /// cannot starve it. Marks the turn as having posted; the outcome goes into `v`.
    pub(super) async fn notice(&mut self, t: &mut Turn, ch: u64, content: &str, v: &mut Value) {
        let embed = Embed { title: Some(SYSTEM_NOTICE_HEADER.into()), description: Some(content.into()), color: Some(SYSTEM_NOTICE_COLOR) };
        // stored with the header so `context` and reflection show it is not the agent speaking
        let content = &format!("{SYSTEM_NOTICE_HEADER}\n{content}");
        let reply_to = t.request.as_ref().map(|m| m.id).filter(|&id| id != 0); // 0: slash command, nothing to reply to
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
}
