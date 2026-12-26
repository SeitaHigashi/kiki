//! How the model talks in a call: only through `say`; plain text is never read out. `wait` (the sentence is
//! not over) and `ignore` (no answer needed) keep it quiet. These calls are handled here and never reach the
//! loop: the words of `say` become the reply's text, so a turn ends with them.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

use anyhow::Result;
use async_trait::async_trait;
use gotoku::{text::partial_json_str, Delta, Llm, Message, Reply};
use serde_json::{json, Value};

const SAY: &str = "say";
const WAIT: &str = "wait";
const IGNORE: &str = "ignore";

fn schema(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }})
}

/// The tools a call adds; `may_wait` is false once it waited in vain.
pub fn call_schemas(may_wait: bool) -> Vec<Value> {
    let mut v = vec![
        schema(SAY, "声で話す。相手に聞こえるのはこの text だけ。", json!({"text": {"type": "string"}}), &["text"]),
        schema(IGNORE, "何も言わない（相づち、独り言、人どうしの会話など、返事がいらないとき）。", json!({}), &[]),
    ];
    if may_wait {
        v.push(schema(WAIT, "相手が言いかけで続きがありそうなとき（文の途中で切れている、「えっと」「それで」で終わる）に呼んで、黙って続きを待つ。", json!({}), &[]));
    }
    v
}

/// The LLM of a call, and what the call knows about people still talking.
pub struct Patience {
    llm: Arc<dyn Llm>,
    asked: Arc<AtomicBool>,
    /// Someone's utterance is still going on.
    pub speaking: AtomicBool,
    /// Utterances that are still being turned into text.
    pub transcribing: AtomicUsize,
}

impl Patience {
    pub fn new(llm: Arc<dyn Llm>) -> Self {
        Self { llm, asked: Arc::default(), speaking: AtomicBool::new(false), transcribing: AtomicUsize::new(0) }
    }

    /// The flag behind [`Patience::take_asked`], for the turn that must not do anything else meanwhile.
    pub fn asked(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.asked)
    }

    /// Whether the last reply asked to wait; asked once.
    pub fn take_asked(&self) -> bool {
        self.asked.swap(false, Ordering::Relaxed)
    }

    /// More words are on their way.
    pub fn more_coming(&self) -> bool {
        self.speaking.load(Ordering::Relaxed) || self.transcribing.load(Ordering::Relaxed) > 0
    }
}

#[async_trait]
impl Llm for Patience {
    async fn chat(&self, messages: &[Message], tools: &[Value], on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
        let mut each = |d: Delta| {
            if !matches!(d, Delta::Text(_)) {
                on_delta(d);
            }
        };
        let mut reply = self.llm.chat(messages, tools, &mut each).await?;
        let mut calls = reply.message.tool_calls.take().unwrap_or_default();
        // read out only once the call is whole, not while its arguments stream (Seita's choice for now)
        let said: Vec<String> = calls.iter().filter(|c| c.function.name == SAY).filter_map(|c| partial_json_str(&c.function.arguments, "text")).collect();
        if !said.is_empty() {
            on_delta(Delta::Text(&said.join("\n")));
        }
        // not offered: the loop tells the model it is unknown, and it answers
        let may_wait = tools.iter().any(|t| t["function"]["name"] == WAIT);
        let waits = may_wait && calls.iter().any(|c| c.function.name == WAIT);
        calls.retain(|c| !matches!(c.function.name.as_str(), SAY | IGNORE) && !(may_wait && c.function.name == WAIT));
        // with words or other calls beside it, it is answering after all
        self.asked.store(waits && calls.is_empty() && said.is_empty(), Ordering::Relaxed);
        let text = reply.message.text();
        // a tool call written as text stays for the loop to repair
        if !(calls.is_empty() && text.contains("<tool")) {
            if said.is_empty() && !text.trim().is_empty() {
                tracing::warn!(chars = text.chars().count(), "text outside say is not read out");
            }
            reply.message.content = None;
            if !said.is_empty() {
                reply.message.content = Message::new("assistant", said.join("\n")).content;
            }
        }
        reply.message.tool_calls = Some(calls).filter(|c| !c.is_empty());
        Ok(reply)
    }
}
