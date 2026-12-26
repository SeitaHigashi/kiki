//! Waiting for the rest of a half-said sentence in a call: the LLM calls `wait` instead of answering.
//! The call is taken out of the reply here, so it never reaches the loop: nothing is run, nothing is said
//! (not even the filler before a tool), and `voice_turn` does the waiting.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

use anyhow::Result;
use async_trait::async_trait;
use gotoku::{Delta, Llm, Message, Reply};
use serde_json::{json, Value};

pub const WAIT: &str = "wait";

pub fn wait_schema() -> Value {
    json!({"type": "function", "function": {
        "name": WAIT,
        "description": "相手が言いかけで続きがありそうなとき（文の途中で切れている、「えっと」「それで」で終わる）だけ、何も言わずに呼んで続きを待つ。言い切っていれば呼ばずに答える。",
        "parameters": {"type": "object", "properties": {}},
    }})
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
        let mut spoke = false;
        let mut each = |d: Delta| {
            spoke |= matches!(&d, Delta::Text(t) if t.contains(char::is_alphanumeric));
            on_delta(d);
        };
        let mut reply = self.llm.chat(messages, tools, &mut each).await?;
        // not offered: the loop tells the model it is unknown, and it answers
        if tools.iter().any(|t| t["function"]["name"] == WAIT) {
            if let Some(calls) = &mut reply.message.tool_calls {
                let n = calls.len();
                calls.retain(|c| c.function.name != WAIT);
                // with words or other calls beside it, it is answering after all
                self.asked.store(calls.is_empty() && n > 0 && !spoke, Ordering::Relaxed);
                if calls.is_empty() {
                    reply.message.tool_calls = None;
                }
            }
        }
        Ok(reply)
    }
}
