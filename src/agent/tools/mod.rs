//! Tool schemas and dispatch; one file per tool group holds its schemas and handlers.

mod control;
mod egress;
mod read;
mod sandbox;
mod schedule;
mod web;
mod write;

pub use sandbox::{Sandbox, SandboxConfig, PROMPT as SANDBOX_PROMPT};
pub use web::Web;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::{Agent, DiscordOut, Mode, Turn};
use crate::llm::Llm;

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

pub fn tool_schemas(mode: Mode, web: Option<&Web>, sandbox: Option<&Sandbox>) -> Vec<Value> {
    match mode {
        Mode::Tick => [read::schemas(), web::schemas(web), sandbox::schemas(sandbox), write::schemas(), control::schemas(), schedule::schemas(), vec![control::done_schema(mode)]].concat(),
        Mode::Reflection => vec![control::update_notes_schema(), control::done_schema(mode)],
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

impl<L: Llm, D: DiscordOut> Agent<L, D> {
    pub(super) async fn run_tool(&mut self, t: &mut Turn, name: &str, raw: &str) -> Result<Value> {
        if !tool_schemas(t.mode, self.web.as_ref(), self.sandbox.as_ref()).iter().any(|s| s["function"]["name"] == name) {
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
            "read_chat" => self.read_chat(t, &args).await,
            "read_channel" => self.read_channel(t, &args).await,
            "read_history" => self.read_history(t, &args).await,
            "web_search" => self.web_search(t, &args).await,
            "web_fetch" => self.web_fetch(t, &args).await,
            "list_files" => self.list_files(t, &args).await,
            "read_file" => self.read_file(t, &args).await,
            "write_file" => self.write_file(t, &args).await,
            "run_command" => self.run_command(t, &args).await,
            "send_message" => self.send_message(t, &args).await,
            "add_reaction" => self.add_reaction(t, &args).await,
            "ignore" => self.ignore(t, &args).await,
            "sleep" => self.sleep(t, &args).await,
            "schedule" => self.schedule(t, &args).await,
            "list_schedules" => self.list_schedules(t, &args).await,
            "cancel_schedule" => self.cancel_schedule(t, &args).await,
            "update_notes" => self.update_notes(t, &args).await,
            "done" => self.done(t, &args).await,
            _ => unreachable!("every schema name is matched above"),
        }
    }
}
