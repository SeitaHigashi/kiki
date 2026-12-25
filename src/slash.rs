//! Slash commands: thin wrappers that run an existing tool for the invoking user.

use serde_json::{json, Map, Value};
use serenity::all::{CommandOptionType as T, CreateCommand, CreateCommandOption, Permissions, ResolvedOption, ResolvedValue};

/// A slash-command request handed to the tick loop, which owns the agent.
pub struct Request {
    pub channel: u64,
    pub user_id: u64,
    pub user: String,
    pub tool: &'static str,
    pub args: Value,
    pub reply: tokio::sync::oneshot::Sender<Value>,
}

fn sub(name: &str, desc: &str) -> CreateCommandOption {
    CreateCommandOption::new(T::SubCommand, name, desc)
}

fn opt(kind: T, name: &str, desc: &str, required: bool) -> CreateCommandOption {
    CreateCommandOption::new(kind, name, desc).required(required)
}

/// Commands to register; `web_search` / `sandbox` hide the parts that are not configured.
pub fn commands(web_search: bool, sandbox: bool) -> Vec<CreateCommand> {
    let id = |what| opt(T::Integer, "id", what, true);
    let at = || opt(T::String, "at", "local time \"YYYY-MM-DD HH:MM\"", false);
    let days = || opt(T::Integer, "expires_in_days", "forget after this many days", false);
    let mut v = vec![
        CreateCommand::new("schedule").description("kiki's scheduled tasks in this channel")
            .add_option(sub("list", "list scheduled tasks"))
            .add_option(sub("add", "schedule a task (give `at` or `in_minutes`)")
                .add_sub_option(opt(T::String, "prompt", "what kiki should do or say then", true))
                .add_sub_option(at())
                .add_sub_option(opt(T::Integer, "in_minutes", "minutes from now", false))
                .add_sub_option(opt(T::String, "repeat", "repeat", false)
                    .add_string_choice("none", "none").add_string_choice("daily", "daily").add_string_choice("weekly", "weekly")))
            .add_option(sub("cancel", "cancel a scheduled task").add_sub_option(id("schedule id"))),
        CreateCommand::new("memory").description("kiki's memories visible in this channel")
            .add_option(sub("search", "search memories (empty: newest)").add_sub_option(opt(T::String, "query", "keywords", false)))
            .add_option(sub("save", "remember a fact")
                .add_sub_option(opt(T::String, "content", "the fact", true))
                .add_sub_option(opt(T::String, "scope", "default: channel", false)
                    .add_string_choice("channel", "channel").add_string_choice("server", "server"))
                .add_sub_option(days()))
            .add_option(sub("update", "edit a memory")
                .add_sub_option(id("memory id"))
                .add_sub_option(opt(T::String, "content", "new text", false))
                .add_sub_option(days())
                .add_sub_option(opt(T::Boolean, "no_expiry", "never expire", false)))
            .add_option(sub("delete", "forget a memory").add_sub_option(id("memory id"))),
        CreateCommand::new("wake").description("make kiki look at this channel again after N minutes")
            .add_option(opt(T::Integer, "minutes", "minutes from now", true).min_int_value(1).max_int_value(1440))
            .default_member_permissions(Permissions::MANAGE_GUILD),
        // notes are global (learned from every server), so admins only
        CreateCommand::new("notes").description("kiki's learned style notes (shared across servers)")
            .default_member_permissions(Permissions::MANAGE_GUILD),
    ];
    let mut web = CreateCommand::new("web").description("web lookups")
        .add_option(sub("fetch", "fetch a public page").add_sub_option(opt(T::String, "url", "http(s) url", true)));
    if web_search {
        web = web.add_option(sub("search", "search the web").add_sub_option(opt(T::String, "query", "query", true)));
    }
    v.push(web);
    if sandbox {
        v.push(CreateCommand::new("files").description("kiki's sandbox workspace")
            .add_option(sub("list", "list files").add_sub_option(opt(T::String, "path", "folder, default .", false)))
            .add_option(sub("read", "read a file")
                .add_sub_option(opt(T::String, "path", "file", true))
                .add_sub_option(opt(T::Integer, "start_line", "first line", false)))
            .default_member_permissions(Permissions::MANAGE_GUILD));
    }
    v
}

/// Registered next to `commands` when voice is configured. Runs no tool: `main` hands it to `voice`.
pub fn voice_command() -> CreateCommand {
    CreateCommand::new("voice").description("talk with kiki in a voice channel")
        .add_option(sub("join", "call kiki into the voice channel you are in"))
        .add_option(sub("leave", "end the call"))
}

/// Maps a command to its tool and the tool's JSON arguments (option names equal argument names).
pub fn to_tool(command: &str, options: &[ResolvedOption]) -> Option<(&'static str, Value)> {
    let (sub, opts) = match options.first() {
        Some(ResolvedOption { name, value: ResolvedValue::SubCommand(o), .. }) => (*name, o.as_slice()),
        _ => ("", options),
    };
    let mut args = Map::new();
    for o in opts {
        let v = match &o.value {
            ResolvedValue::String(s) => json!(s),
            ResolvedValue::Integer(i) => json!(i),
            ResolvedValue::Boolean(b) => json!(b),
            _ => continue,
        };
        args.insert(o.name.to_string(), v);
    }
    let tool = match (command, sub) {
        ("schedule", "list") => "list_schedules",
        ("schedule", "add") => "schedule",
        ("schedule", "cancel") => "cancel_schedule",
        ("memory", "search") => "search_memory",
        ("memory", "save") => "save_memory",
        ("memory", "update") => "update_memory",
        ("memory", "delete") => "delete_memory",
        ("web", "search") => "web_search",
        ("web", "fetch") => "web_fetch",
        ("files", "list") => "list_files",
        ("files", "read") => "read_file",
        ("notes", _) => "show_notes",
        ("wake", _) => {
            let secs = args.remove("minutes")?.as_i64()? * 60;
            return Some(("sleep", json!({"seconds": secs})));
        }
        _ => return None,
    };
    Some((tool, Value::Object(args)))
}

/// Ephemeral reply text: the error, the page text, or the result as JSON; fits Discord's 2000 chars.
pub fn render(v: &Value) -> String {
    let body = if let Some(e) = v["error"].as_str() {
        return crate::split::split_message(&format!("⚠️ {e}"), 2000).swap_remove(0);
    } else if let Some(t) = v["text"].as_str() {
        t.to_string()
    } else {
        serde_json::to_string_pretty(v).unwrap_or_default()
    };
    // ponytail: long results are cut to one message; page through with start_line / a narrower query
    let mut s: String = body.chars().take(1980).collect();
    if s.len() < body.len() {
        s.push('…');
    }
    format!("```\n{}\n```", s.replace("```", "'''"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_error_and_truncation() {
        assert_eq!(render(&json!({"error": "no schedule 3 in this channel"})), "⚠️ no schedule 3 in this channel");
        let long = render(&json!({"text": "あ".repeat(5000)}));
        assert!(long.chars().count() <= 2000 && long.contains('…'), "{}", long.chars().count());
    }

    #[test]
    fn registered_commands_cover_their_tools() {
        assert_eq!(commands(false, false).len(), 5);
        assert_eq!(commands(true, true).len(), 6);
        assert_eq!(to_tool("notes", &[]).unwrap().0, "show_notes");
        assert!(to_tool("nope", &[]).is_none());
    }
}
