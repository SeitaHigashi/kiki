//! OpenAI-compatible chat completions with tool calling (hand-written wire types).

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments, exactly as the model produced them (may be invalid).
    #[serde(default)]
    pub arguments: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: Some(content.into()), ..Default::default() }
    }

    pub fn tool_result(call_id: &str, content: String) -> Self {
        Self { tool_call_id: Some(call_id.into()), ..Self::new("tool", content) }
    }
}

#[async_trait]
pub trait Llm: Send + Sync {
    /// One `/chat/completions` round; returns the assistant message.
    async fn chat(&self, messages: &[Message], tools: &[Value]) -> Result<Message>;
}

/// `/chat/completions` on an OpenAI-compatible server (llama-swap / llama.cpp).
pub struct OpenAiLlm {
    client: reqwest::Client,
    base_url: String,
    model: String,
    reasoning_effort: String,
    /// `tool_choice` sent when set (LLM_TOOL_CHOICE, e.g. "required"); omitted means "auto".
    pub tool_choice: Option<String>,
}

impl OpenAiLlm {
    pub fn new(base_url: &str, model: &str, reasoning_effort: &str) -> Result<Self> {
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(300)).build()?;
        Ok(Self { client, base_url: base_url.trim_end_matches('/').into(), model: model.into(), reasoning_effort: reasoning_effort.into(), tool_choice: None })
    }

    fn body(&self, messages: &[Message], tools: &[Value]) -> Value {
        let mut b = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "reasoning_effort": self.reasoning_effort,
        });
        if let Some(tc) = &self.tool_choice {
            b["tool_choice"] = tc.as_str().into();
        }
        b
    }
}

#[async_trait]
impl Llm for OpenAiLlm {
    async fn chat(&self, messages: &[Message], tools: &[Value]) -> Result<Message> {
        #[derive(Deserialize)]
        struct Choice {
            message: Message,
        }
        #[derive(Deserialize)]
        struct Resp {
            choices: Vec<Choice>,
        }
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(&self.body(messages, tools))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            anyhow::bail!("LLM returned HTTP {status}: {text}");
        }
        let r: Resp = serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("bad LLM response ({e}): {text}"))?;
        r.choices.into_iter().next().map(|c| c.message).ok_or_else(|| anyhow::anyhow!("LLM returned no choices"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_choice_is_sent_only_when_set() {
        let mut llm = OpenAiLlm::new("http://x/v1", "m", "low").unwrap();
        assert!(llm.body(&[], &[]).get("tool_choice").is_none());
        llm.tool_choice = Some("required".into());
        assert_eq!(llm.body(&[], &[])["tool_choice"], "required");
    }

    #[test]
    fn reasoning_effort_is_configurable() {
        let llm = OpenAiLlm::new("http://x/v1", "m", "low").unwrap();
        assert_eq!(llm.body(&[], &[])["reasoning_effort"], "low");
    }

    #[test]
    fn request_disables_reasoning_and_parses_tool_calls() {
        let llm = OpenAiLlm::new("http://x/v1/", "m", "none").unwrap();
        let body = llm.body(&[Message::new("user", "hi")], &[]);
        assert_eq!(body["reasoning_effort"], "none");
        assert_eq!(body["model"], "m");
        assert_eq!(llm.base_url, "http://x/v1");

        // shape returned by llama.cpp: content null, arguments as a JSON string
        let m: Message = serde_json::from_str(
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
                "function":{"name":"add_reaction","arguments":"{\"emoji\":\"🎉\"}"}}]}"#,
        )
        .unwrap();
        assert_eq!(m.tool_calls.unwrap()[0].function.arguments, r#"{"emoji":"🎉"}"#);
    }
}
