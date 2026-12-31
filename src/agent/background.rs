//! Code mode's `run_code` for kiki: each call a program makes runs on its own copy of the agent, so a
//! program that takes long answers with a status and goes on by itself ([`gotoku::later`]); its result
//! reaches the model as a late result.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use async_trait::async_trait;
use gotoku::later::{self, run_program, Phase, Prepared, Table};
use gotoku::tool::{check_args, example_args, numbers_to_strings};
use gotoku::{Llm, Output, Tool};
use serde_json::{json, Value};

use super::{log_entry, tools, Agent, Ctx, DiscordOut, Turn};

/// gotoku's wording for calls that run one at a time, and how kiki runs them.
const SERIAL: &str = "Calls run one at a time, in order. ";
const BACKGROUND: &str = "Calls that only read run together; calls that change something run one at a time, in order. \
    To only see results, return the Promises without await, `return {a: web_fetch({url: A}), b: web_fetch({url: B})}` \
    (a failure or a slow one then touches only its own value). To use a result in the code, await it first: \
    `const s = await web_search({query: q}); return {page: web_fetch({url: s.results[0].url})}`. \
    What is not ready after about 5 s comes back as {\"status\", \"id\"} and its result arrives later by itself. ";

/// Calls that only read: they may run next to each other.
fn reads(name: &str) -> bool {
    matches!(name, "web_search" | "web_fetch" | "list_files" | "read_file" | "search_memory" | "list_schedules" | "read_thread" | "read_channel" | "read_history" | "read_poll")
}

/// Calls that may take long. They work on a copy of the turn, so nothing waits for them.
fn slow(name: &str) -> bool {
    matches!(name, "web_search" | "web_fetch" | "list_files" | "read_file" | "run_command" | "read_channel" | "read_history" | "read_poll")
}

/// What the programs of one turn leave behind, also across the restarts of a voice answer.
#[derive(Clone)]
pub(super) struct Work {
    pub table: Table,
    /// In a call: set while the model waits for the rest of a sentence.
    pub hold: Option<Arc<AtomicBool>>,
    /// Log-channel posts of the calls inside programs, not sent yet.
    pub log: Arc<Mutex<Vec<String>>>,
    /// (tool name, arguments) of those calls.
    pub calls: Arc<Mutex<Vec<(String, String)>>>,
}

impl Default for Work {
    fn default() -> Self {
        Self { table: Table::new(Arc::new(later::NoObserver)), hold: None, log: Arc::default(), calls: Arc::default() }
    }
}

/// The `run_code` tool over `hidden`, the schemas of the tools the program can call.
pub(super) struct RunCode {
    pub schema: Value,
    pub hidden: Arc<Vec<Value>>,
    pub work: Work,
}

impl RunCode {
    pub fn new(hidden: Vec<Value>, work: Work) -> Self {
        let defs: Vec<Value> = hidden.iter().map(gotoku::code::def).collect();
        let mut schema = gotoku::code::schema(&defs, 3000);
        if let Some(d) = schema["function"]["description"].as_str() {
            schema["function"]["description"] = d.replace(SERIAL, BACKGROUND).into();
        }
        Self { schema, hidden: Arc::new(hidden), work }
    }
}

#[async_trait]
impl<'a, L: Llm + 'static, D: DiscordOut + 'static> Tool<Ctx<'a, L, D>> for RunCode {
    fn schema(&self) -> Value {
        self.schema.clone()
    }
    async fn call(&self, ctx: &mut Ctx<'a, L, D>, args: Value) -> Result<Output> {
        let Some(code) = args["code"].as_str().map(String::from) else { bail!("missing required argument \"code\"") };
        let channel = {
            let mut t = ctx.turn.lock().await;
            (t.changes, t.deletes) = (0, 0);
            t.channel
        };
        let host = Host { agent: ctx.agent.fork(), turn: Arc::clone(&ctx.turn), channel, hidden: Arc::clone(&self.hidden), work: self.work.clone() };
        let defs = self.hidden.iter().map(gotoku::code::def).collect();
        let value = run_program(&self.work.table, code, defs, args, host).await;
        // `sleep` ends the turn, but not while something is still on its way
        let end = ctx.turn.lock().await.ended && self.work.table.late_counts() == (0, 0);
        Ok(Output { end, ..value.into() })
    }
}

struct Host<L, D> {
    agent: Agent<L, D>,
    turn: Arc<tokio::sync::Mutex<Turn>>,
    channel: Option<u64>,
    hidden: Arc<Vec<Value>>,
    work: Work,
}

#[async_trait]
impl<L: Llm + 'static, D: DiscordOut + 'static> later::Host for Host<L, D> {
    async fn prepare(&mut self, _: usize, name: &str, args: &Value) -> Result<Prepared, String> {
        let schema = self.hidden.iter().find(|s| s["function"]["name"] == name).ok_or("no such function; use tools.search()")?;
        let mut args = args.clone();
        numbers_to_strings(schema, &mut args);
        if let Some(k) = gotoku::code::unknown_arg(schema, &args) {
            return Err(format!("no argument \"{k}\"; expected arguments like {}", example_args(schema)));
        }
        // writes always go to the turn's channel: the program does not pass it
        if let (true, Some(ch)) = (tools::writes_to_channel(name), self.channel) {
            args["channel_id"] = ch.to_string().into();
        }
        check_args(schema, &args)?;
        let raw = args.to_string();
        if let Some(k) = self.work.table.open_like(|u| u.tool == name && u.args == args) {
            return Ok(Prepared::Same(k));
        }
        self.work.calls.lock().expect("calls").push((name.into(), raw.clone()));
        let (mut agent, turn, table, log, name, row_args) = (self.agent.fork(), Arc::clone(&self.turn), self.work.table.clone(), Arc::clone(&self.work.log), name.to_string(), args);
        let is_read = reads(&name);
        let job: later::Job = Box::new(move |key| {
            Box::pin(async move {
                table.phase(key, Phase::Running).await;
                let value = run_call(&mut agent, &turn, &name, &raw).await;
                if let Some(ch) = turn.lock().await.channel {
                    let entry = log_entry(ch, &name, &row_args.to_string(), &value);
                    log.lock().expect("log").push(entry);
                }
                value
            })
        });
        Ok(Prepared::Run { row: None, reads: is_read, job })
    }
}

async fn run_call<L: Llm + 'static, D: DiscordOut + 'static>(agent: &mut Agent<L, D>, turn: &tokio::sync::Mutex<Turn>, name: &str, raw: &str) -> Value {
    let mut t = turn.lock().await;
    if t.ended {
        return json!({"error": "not run: the turn has ended"});
    }
    if let Some(why) = t.over_limit(name) {
        return json!({"error": why});
    }
    if !slow(name) {
        return agent.dispatch(&mut t, name, raw).await;
    }
    let mut own = t.clone();
    drop(t);
    let value = agent.dispatch(&mut own, name, raw).await;
    let mut t = turn.lock().await;
    t.researched |= own.researched;
    t.search_limited |= own.search_limited;
    value
}
