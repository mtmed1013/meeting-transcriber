//! OpenAI-compatible chat client. Enforces the input budget before any network call and sends
//! `chat_template_kwargs.enable_thinking` only to loopback endpoints.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::budget::estimate_messages_tokens;
use crate::error::AiError;

/// Connection and sampling settings for one chat model.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    /// Base URL such as `http://127.0.0.1:8080/v1`; `/chat/completions` is appended.
    pub endpoint: String,
    /// Bearer token. Empty means no `Authorization` header.
    pub api_key: String,
    pub model: String,
    pub timeout_seconds: u64,
    pub temperature: f32,
    /// Nucleus sampling cutoff. Omitted from the request when `None`.
    pub top_p: Option<f32>,
    /// Top-k sampling cutoff. Only sent to loopback endpoints, and only when `Some`.
    pub top_k: Option<u32>,
    /// Repetition penalty. Only sent to loopback endpoints, and only when `Some`.
    pub repetition_penalty: Option<f32>,
    /// Presence penalty. Only sent to loopback endpoints, and only when `Some`.
    pub presence_penalty: Option<f32>,
    /// Total context window of the model, in tokens.
    pub context_limit_tokens: usize,
    /// Tokens reserved for the reply; the rest of the window is the input budget.
    pub max_output_tokens: usize,
    /// Requests the model's thinking mode. Only sent to loopback endpoints, and only when the
    /// model declares support for the switch.
    pub thinking: bool,
    /// Whether the model's chat template understands `enable_thinking`.
    #[serde(default)]
    pub supports_thinking_toggle: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8080/v1".to_string(),
            api_key: String::new(),
            model: String::new(),
            timeout_seconds: 120,
            // Safer fallback for small models when no HF profile is present.
            temperature: 0.2,
            top_p: None,
            top_k: None,
            repetition_penalty: None,
            presence_penalty: None,
            context_limit_tokens: 16384,
            max_output_tokens: 2560,
            thinking: false,
            supports_thinking_toggle: false,
        }
    }
}

impl ModelConfig {
    /// Tokens available for the prompt: the context window minus the reserved reply tokens.
    pub fn input_budget_tokens(&self) -> usize {
        self.context_limit_tokens.saturating_sub(self.max_output_tokens)
    }
}

impl fmt::Debug for ModelConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelConfig")
            .field("endpoint", &self.endpoint)
            .field("api_key", &if self.api_key.is_empty() { "<empty>" } else { "<redacted>" })
            .field("model", &self.model)
            .field("timeout_seconds", &self.timeout_seconds)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("repetition_penalty", &self.repetition_penalty)
            .field("presence_penalty", &self.presence_penalty)
            .field("context_limit_tokens", &self.context_limit_tokens)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("thinking", &self.thinking)
            .finish()
    }
}

/// Role of one chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

/// One tool-calling reply: the assistant message plus the server's finish reason.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolReply {
    pub message: Value,
    pub finish_reason: Option<String>,
}

impl ToolReply {
    /// Reply text; empty when the server sent only tool calls.
    pub fn content(&self) -> &str {
        self.message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    /// Native tool calls, when the server emitted structured ones.
    pub fn tool_calls(&self) -> &[Value] {
        self.message
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
}

/// One message of a chat completion request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: ChatRole::System, content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: ChatRole::User, content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: ChatRole::Assistant, content: content.into() }
    }
}

/// Client for an OpenAI-compatible `/chat/completions` endpoint.
#[derive(Debug)]
pub struct OpenAiCompatibleProvider {
    config: ModelConfig,
    client: reqwest::Client,
    completions_url: String,
    loopback: bool,
}

impl OpenAiCompatibleProvider {
    /// Validates the endpoint and builds the HTTP client. Performs no network I/O.
    pub fn new(config: ModelConfig) -> Result<Self, AiError> {
        let parsed = url::Url::parse(&config.endpoint)
            .map_err(|err| AiError::EndpointUnreachable(format!("endpoint inválido: {err}")))?;
        let loopback = is_loopback_host(parsed.host_str());
        let timeout_seconds = config.timeout_seconds.max(1);
        // Inactivity bounds, not a whole-request deadline: a stream that keeps sending data may run
        // longer than `timeout_seconds`; only a silent gap of that length (or a connect) aborts it.
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(timeout_seconds))
            .read_timeout(Duration::from_secs(timeout_seconds));
        if loopback {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|err| map_reqwest_error(err, timeout_seconds))?;
        Ok(Self {
            loopback,
            completions_url: format!("{}/chat/completions", config.endpoint.trim_end_matches('/')),
            config,
            client,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Sends `messages` and returns the assistant reply text.
    ///
    /// Fails with [`AiError::ContextOverflow`] before any network call when the estimated prompt
    /// exceeds [`ModelConfig::input_budget_tokens`].
    pub async fn chat_complete(&self, messages: &[ChatMessage]) -> Result<String, AiError> {
        let estimated_tokens = estimate_messages_tokens(messages.iter().map(|m| m.content.as_str()));
        let budget_tokens = self.config.input_budget_tokens();
        if estimated_tokens > budget_tokens {
            return Err(AiError::ContextOverflow { estimated_tokens, budget_tokens });
        }

        let body = request_body(&self.config, messages, self.loopback);
        let reply = self.post_completion(&body).await?;

        let parsed: ChatResponse = serde_json::from_value(reply)
            .map_err(|err| AiError::InvalidResponse(format!("JSON de completions: {err}")))?;
        parsed
            .choices
            .into_iter()
            .find_map(|choice| choice.message.content)
            .ok_or_else(|| AiError::InvalidResponse("la respuesta no trae contenido".to_string()))
    }

    /// Sends raw OpenAI-style `messages` with function `tools` and returns the assistant message
    /// (`choices[0].message`), so the caller can read its `tool_calls`.
    ///
    /// Fails with [`AiError::ContextOverflow`] before any network call when the estimated size of
    /// the message contents, the serialized `tools`, and the serialized `tool_choice` exceeds
    /// [`ModelConfig::input_budget_tokens`].
    pub async fn chat_with_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        tool_choice: Value,
    ) -> Result<ToolReply, AiError> {
        let contents = messages.iter().filter_map(|m| m.get("content").and_then(Value::as_str));
        // The tool schema and tool choice travel in the same request, so they count against the budget.
        let tool_texts: Vec<String> = tools.iter().map(Value::to_string).collect();
        let choice_text = tool_choice.to_string();
        let parts = contents
            .chain(tool_texts.iter().map(String::as_str))
            .chain(std::iter::once(choice_text.as_str()));
        let estimated_tokens = estimate_messages_tokens(parts);
        let budget_tokens = self.config.input_budget_tokens();
        if estimated_tokens > budget_tokens {
            return Err(AiError::ContextOverflow { estimated_tokens, budget_tokens });
        }

        let mut body = tools_request_body(&self.config, messages, tools, tool_choice, self.loopback);
        let reply = self.send_tool_request(&body).await?;
        // A reply cut off at `max_tokens` usually loses its tool call: give it one wider attempt.
        if reply.finish_reason.as_deref() == Some("length") {
            let widened = self
                .config
                .max_output_tokens
                .saturating_mul(2)
                .min(MAX_RETRY_OUTPUT_TOKENS);
            if widened > self.config.max_output_tokens {
                body["max_tokens"] = json!(widened);
                if let Ok(retry) = self.send_tool_request(&body).await {
                    return Ok(retry);
                }
            }
        }
        Ok(reply)
    }

    /// Sends one tool request and splits the assistant message from its finish reason.
    async fn send_tool_request(&self, body: &Value) -> Result<ToolReply, AiError> {
        let parsed = self.post_completion(body).await?;
        let message = parsed
            .pointer("/choices/0/message")
            .filter(|message| message.is_object())
            .cloned()
            .ok_or_else(|| {
                AiError::InvalidResponse("la respuesta no trae choices[0].message".to_string())
            })?;
        let finish_reason = parsed
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(ToolReply { message, finish_reason })
    }

    /// POSTs `body` and returns the completion in the non-streaming JSON shape, retrying transient
    /// failures (see [`MAX_ATTEMPTS`]). A final failed attempt returns its own error unchanged.
    async fn post_completion(&self, body: &Value) -> Result<Value, AiError> {
        let delays = retry_delays();
        let mut attempt = 0;
        loop {
            match self.post_once(body).await {
                Ok(reply) => return Ok(reply),
                Err(Attempt::Fail(err)) => return Err(err),
                Err(Attempt::Retry(_)) if attempt + 1 < MAX_ATTEMPTS => {
                    tokio::time::sleep(delays[attempt]).await;
                    attempt += 1;
                }
                Err(Attempt::Retry(err)) => return Err(err),
            }
        }
    }

    /// One HTTP attempt. Reads `text/event-stream` incrementally and accumulates it; any other
    /// content type is parsed as a full JSON reply.
    async fn post_once(&self, body: &Value) -> Result<Value, Attempt> {
        let timeout_seconds = self.config.timeout_seconds.max(1);
        let transport = |err: reqwest::Error| Attempt::Retry(map_reqwest_error(err, timeout_seconds));
        let mut request = self.client.post(&self.completions_url).json(body);
        if !self.config.api_key.is_empty() {
            request = request.bearer_auth(&self.config.api_key);
        }
        let mut response = request.send().await.map_err(transport)?;
        let status = response.status();
        let is_stream = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim().to_ascii_lowercase().starts_with("text/event-stream"));
        if !status.is_success() {
            let text = response.text().await.map_err(transport)?;
            let snippet: String = text.chars().take(300).collect();
            let err = AiError::RequestFailed(format!("HTTP {}: {snippet}", status.as_u16()));
            return Err(if status.is_server_error() { Attempt::Retry(err) } else { Attempt::Fail(err) });
        }
        if is_stream {
            let mut stream = StreamAccumulator::default();
            while let Some(chunk) = response.chunk().await.map_err(transport)? {
                stream.push(&chunk).map_err(classify_stream_error)?;
                if stream.done {
                    break;
                }
            }
            return stream.finish().map_err(classify_stream_error);
        }
        let text = response.text().await.map_err(transport)?;
        serde_json::from_str(&text).map_err(|err| {
            Attempt::Fail(AiError::InvalidResponse(format!("JSON de completions: {err}")))
        })
    }
}

/// Outcome of a failed HTTP attempt: `Retry` is transient and may be repeated, `Fail` is final.
enum Attempt {
    Retry(AiError),
    Fail(AiError),
}

/// A malformed event is a contract error; any other stream failure is transport and retryable.
fn classify_stream_error(err: AiError) -> Attempt {
    if matches!(err, AiError::InvalidResponse(_)) {
        Attempt::Fail(err)
    } else {
        Attempt::Retry(err)
    }
}

/// Total HTTP attempts per request: the first try plus two retries.
const MAX_ATTEMPTS: usize = 3;

/// Waits before attempts 2 and 3: exponential backoff of 2 s, then 6 s.
#[cfg(not(test))]
const fn retry_delays() -> [Duration; MAX_ATTEMPTS - 1] {
    [Duration::from_secs(2), Duration::from_secs(6)]
}

/// Shortened under test so retry tests run fast.
#[cfg(test)]
const fn retry_delays() -> [Duration; MAX_ATTEMPTS - 1] {
    [Duration::from_millis(1); MAX_ATTEMPTS - 1]
}

/// One tool call being assembled from its indexed fragments.
#[derive(Default)]
struct PartialToolCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Accumulates an SSE chat stream into the same JSON shape a non-streaming reply has.
#[derive(Default)]
struct StreamAccumulator {
    pending: Vec<u8>,
    content: Option<String>,
    tool_calls: BTreeMap<u64, PartialToolCall>,
    finish_reason: Option<String>,
    bytes: usize,
    events: usize,
    done: bool,
}

impl StreamAccumulator {
    /// Feeds raw bytes; complete lines are processed, a partial line waits for the next chunk.
    fn push(&mut self, bytes: &[u8]) -> Result<(), AiError> {
        if self.done {
            return Ok(());
        }
        self.bytes += bytes.len();
        self.pending.extend_from_slice(bytes);
        while let Some(pos) = self.pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=pos).collect();
            self.process_line(&line[..line.len() - 1])?;
            if self.done {
                self.pending.clear();
                break;
            }
        }
        Ok(())
    }

    /// Ends the stream and returns the reply. Ending without `[DONE]` is accepted only when a
    /// `finish_reason` arrived. A stream with no bytes at all is an invalid response; a stream that
    /// sent bytes but no usable event is a retryable transport failure.
    fn finish(mut self) -> Result<Value, AiError> {
        if !self.done && !self.pending.is_empty() {
            // A trailing line cut off by the connection is transport loss, not a contract error.
            let line = std::mem::take(&mut self.pending);
            self.process_line(&line).map_err(|_| {
                AiError::RequestFailed("stream cortado a mitad de un evento".to_string())
            })?;
        }
        if !self.done {
            if self.bytes == 0 {
                return Err(AiError::InvalidResponse(
                    "stream vacío: el modelo no envió eventos".to_string(),
                ));
            }
            if self.events == 0 {
                return Err(AiError::RequestFailed("stream cortado sin eventos".to_string()));
            }
            if self.finish_reason.is_none() {
                return Err(AiError::RequestFailed("stream cortado antes de [DONE]".to_string()));
            }
        }

        let mut message = json!({ "role": "assistant", "content": self.content });
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .into_values()
                .map(|call| {
                    let kind = if call.kind.is_empty() { "function".to_string() } else { call.kind };
                    json!({
                        "id": call.id,
                        "type": kind,
                        "function": { "name": call.name, "arguments": call.arguments }
                    })
                })
                .collect();
            message["tool_calls"] = json!(calls);
        }
        Ok(json!({ "choices": [{ "message": message, "finish_reason": self.finish_reason }] }))
    }

    /// Handles one line: blank lines and `:` comments are skipped, `data:` carries a JSON event.
    fn process_line(&mut self, raw: &[u8]) -> Result<(), AiError> {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() || line.starts_with(b":") {
            return Ok(());
        }
        let Some(payload) = line.strip_prefix(b"data:") else {
            return Ok(());
        };
        let payload = payload.strip_prefix(b" ").unwrap_or(payload);
        if payload == b"[DONE]" {
            self.done = true;
            return Ok(());
        }
        let event: Value = serde_json::from_slice(payload)
            .map_err(|err| AiError::InvalidResponse(format!("evento SSE inválido: {err}")))?;
        self.events += 1;
        self.apply(&event);
        Ok(())
    }

    /// Merges one parsed event: text content, indexed tool-call fragments, and the finish reason.
    fn apply(&mut self, event: &Value) {
        let Some(choice) = event.pointer("/choices/0") else {
            return;
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_string());
        }
        let Some(delta) = choice.get("delta") else {
            return;
        };
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            self.content.get_or_insert_with(String::new).push_str(text);
        }
        for fragment in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let index = fragment.get("index").and_then(Value::as_u64).unwrap_or(0);
            let call = self.tool_calls.entry(index).or_default();
            if let Some(id) = fragment.get("id").and_then(Value::as_str) {
                merge_fragment(&mut call.id, id);
            }
            if let Some(kind) = fragment.get("type").and_then(Value::as_str).filter(|_| call.kind.is_empty()) {
                call.kind = kind.to_string();
            }
            if let Some(function) = fragment.get("function") {
                if let Some(name) = function.get("name").and_then(Value::as_str) {
                    merge_fragment(&mut call.name, name);
                }
                if let Some(arguments) = function.get("arguments").and_then(Value::as_str) {
                    merge_fragment(&mut call.arguments, arguments);
                }
            }
        }
    }
}

/// Merges one streamed tool-call field. Servers send either pure deltas (appended) or cumulative
/// values that repeat what was already received (replaced or ignored), so both are accepted:
/// an empty fragment or one equal to / already contained at the start of `current` is a no-op,
/// a fragment that extends `current` is cumulative and replaces it, anything else is a delta.
fn merge_fragment(current: &mut String, fragment: &str) {
    if fragment.is_empty() || fragment == current.as_str() {
        return;
    }
    if current.is_empty() {
        current.push_str(fragment);
    } else if fragment.starts_with(current.as_str()) || extends_closed_json(current, fragment) {
        // Cumulative value that extends what we had: replace it.
        current.clear();
        current.push_str(fragment);
    } else if current.starts_with(fragment) {
        // Stale or repeated prefix: already accumulated.
    } else {
        // Pure delta.
        current.push_str(fragment);
    }
}

/// Whether `fragment` is a cumulative JSON object that continues `current` after its closing
/// brace was removed, e.g. `{"a":"1"}` then `{"a":"1","b":"2"}`. A plain prefix check misses it.
fn extends_closed_json(current: &str, fragment: &str) -> bool {
    let open = current.trim_end_matches('}');
    current.ends_with('}') && !open.is_empty() && fragment.starts_with(open)
}

/// Hard ceiling for the one wider retry after a truncated reply.
const MAX_RETRY_OUTPUT_TOKENS: usize = 8192;

/// Whether `host` is a loopback address whose server accepts `chat_template_kwargs`.
fn is_loopback_host(host: Option<&str>) -> bool {
    matches!(
        host.map(str::to_ascii_lowercase).as_deref(),
        Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
    )
}

fn map_reqwest_error(err: reqwest::Error, timeout_seconds: u64) -> AiError {
    if err.is_timeout() {
        AiError::Timeout {
            seconds: timeout_seconds,
            detail: err.to_string(),
        }
    } else if err.is_connect() {
        AiError::EndpointUnreachable(err.to_string())
    } else {
        AiError::RequestFailed(err.to_string())
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    max_tokens: usize,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

/// Body of a tool-calling request. `top_p` is added when set. The loopback-only fields
/// (`top_k`, `repetition_penalty`, `presence_penalty`, `chat_template_kwargs`) are added only for
/// loopback endpoints.
fn tools_request_body(
    config: &ModelConfig,
    messages: &[Value],
    tools: &[Value],
    tool_choice: Value,
    loopback: bool,
) -> Value {
    let mut body = json!({
        "model": config.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": config.temperature,
        "max_tokens": config.max_output_tokens,
        "stream": true,
    });
    if let Some(top_p) = config.top_p {
        body["top_p"] = json!(top_p);
    }
    if loopback {
        if let Some(top_k) = config.top_k {
            body["top_k"] = json!(top_k);
        }
        if let Some(repetition_penalty) = config.repetition_penalty {
            body["repetition_penalty"] = json!(repetition_penalty);
        }
        if let Some(presence_penalty) = config.presence_penalty {
            body["presence_penalty"] = json!(presence_penalty);
        }
        if config.supports_thinking_toggle {
            body["chat_template_kwargs"] = json!({ "enable_thinking": config.thinking });
        }
    }
    body
}

fn request_body(config: &ModelConfig, messages: &[ChatMessage], loopback: bool) -> Value {
    let request = ChatRequest {
        model: &config.model,
        messages,
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: loopback.then_some(config.top_k).flatten(),
        repetition_penalty: loopback.then_some(config.repetition_penalty).flatten(),
        presence_penalty: loopback.then_some(config.presence_penalty).flatten(),
        max_tokens: config.max_output_tokens,
        stream: true,
        chat_template_kwargs: (loopback && config.supports_thinking_toggle)
            .then_some(ChatTemplateKwargs { enable_thinking: config.thinking }),
    };
    serde_json::to_value(request).expect("serializing a chat request cannot fail")
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatResponseMessage,
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn config_for(server: &MockServer) -> ModelConfig {
        ModelConfig {
            endpoint: format!("{}/v1", server.uri()),
            model: "test-model".to_string(),
            ..ModelConfig::default()
        }
    }

    fn completion(content: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "role": "assistant", "content": content } }]
        }))
    }

    #[test]
    fn loopback_hosts_are_recognized_and_others_are_not() {
        for endpoint in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:1234/v1",
            "http://LOCALHOST:1234/v1",
            "http://[::1]:8080/v1",
        ] {
            let parsed = url::Url::parse(endpoint).unwrap();
            assert!(is_loopback_host(parsed.host_str()), "{endpoint}");
        }
        for endpoint in [
            "https://api.example.com/v1",
            "http://127.0.0.1.evil.example/v1",
            "http://192.168.1.10:8080/v1",
        ] {
            let parsed = url::Url::parse(endpoint).unwrap();
            assert!(!is_loopback_host(parsed.host_str()), "{endpoint}");
        }
    }

    #[test]
    fn enable_thinking_is_only_in_the_body_for_loopback_endpoints() {
        let config = ModelConfig {
            thinking: true,
            supports_thinking_toggle: true,
            model: "m".to_string(),
            ..ModelConfig::default()
        };
        let messages = [ChatMessage::user("hola")];

        let loopback = request_body(&config, &messages, true);
        assert_eq!(loopback["chat_template_kwargs"], json!({ "enable_thinking": true }));
        let unsupported = ModelConfig { supports_thinking_toggle: false, ..config.clone() };
        assert!(request_body(&unsupported, &messages, true).get("chat_template_kwargs").is_none());

        let remote = request_body(&config, &messages, false);
        assert!(remote.get("chat_template_kwargs").is_none(), "{remote}");
        assert_eq!(remote["model"], "m");
        assert_eq!(remote["stream"], true);
        assert_eq!(remote["max_tokens"], 2560);
        assert_eq!(remote["messages"][0], json!({ "role": "user", "content": "hola" }));
    }

    #[test]
    fn input_budget_reserves_output_tokens_and_saturates() {
        let config = ModelConfig { context_limit_tokens: 1000, max_output_tokens: 300, ..ModelConfig::default() };
        assert_eq!(config.input_budget_tokens(), 700);
        let tight = ModelConfig { context_limit_tokens: 100, max_output_tokens: 300, ..ModelConfig::default() };
        assert_eq!(tight.input_budget_tokens(), 0);
    }

    #[test]
    fn default_limits_match_app_settings() {
        let defaults = ModelConfig::default();
        let app = mt_core::AppSettings::default();
        assert_eq!(defaults.context_limit_tokens, app.context_limit_tokens as usize);
        assert_eq!(defaults.max_output_tokens, app.max_output_tokens as usize);
    }

    #[test]
    fn temperature_defaults_to_0_2_and_sampling_overrides_default_to_none() {
        let defaults = ModelConfig::default();
        assert_eq!(defaults.temperature, 0.2);
        assert_eq!(defaults.top_p, None);
        assert_eq!(defaults.top_k, None);
        assert_eq!(defaults.repetition_penalty, None);
        assert_eq!(defaults.presence_penalty, None);
    }

    #[test]
    fn debug_output_includes_sampling_overrides() {
        let config = ModelConfig {
            top_p: Some(0.9),
            top_k: Some(40),
            repetition_penalty: Some(1.1),
            presence_penalty: Some(0.5),
            ..ModelConfig::default()
        };
        let shown = format!("{config:?}");
        assert!(shown.contains("top_p: Some(0.9)"), "{shown}");
        assert!(shown.contains("top_k: Some(40)"), "{shown}");
        assert!(shown.contains("repetition_penalty: Some(1.1)"), "{shown}");
        assert!(shown.contains("presence_penalty: Some(0.5)"), "{shown}");
    }

    #[test]
    fn top_p_is_sent_on_remote_and_loopback_bodies_only_when_set() {
        let messages = [ChatMessage::user("hola")];
        let tool_messages = [json!({ "role": "user", "content": "hola" })];
        let tools = [save_report_tool()];
        let choice = json!("auto");
        let set = ModelConfig { top_p: Some(0.95), model: "m".to_string(), ..ModelConfig::default() };
        let unset = ModelConfig { model: "m".to_string(), ..ModelConfig::default() };

        for loopback in [true, false] {
            let body = request_body(&set, &messages, loopback);
            let top_p = body["top_p"].as_f64().expect("top_p present");
            assert!((top_p - 0.95).abs() < 1e-6, "{body}");
            assert!(request_body(&unset, &messages, loopback).get("top_p").is_none());

            let body = tools_request_body(&set, &tool_messages, &tools, choice.clone(), loopback);
            let top_p = body["top_p"].as_f64().expect("top_p present");
            assert!((top_p - 0.95).abs() < 1e-6, "{body}");
            assert!(tools_request_body(&unset, &tool_messages, &tools, choice.clone(), loopback).get("top_p").is_none());
        }
    }

    #[test]
    fn top_k_repetition_and_presence_penalties_are_sent_only_to_loopback() {
        let messages = [ChatMessage::user("hola")];
        let tool_messages = [json!({ "role": "user", "content": "hola" })];
        let tools = [save_report_tool()];
        let choice = json!("auto");
        let config = ModelConfig {
            top_k: Some(40),
            repetition_penalty: Some(1.1),
            presence_penalty: Some(0.5),
            supports_thinking_toggle: true,
            model: "m".to_string(),
            ..ModelConfig::default()
        };

        let local = request_body(&config, &messages, true);
        assert_eq!(local["top_k"], 40, "{local}");
        assert!((local["repetition_penalty"].as_f64().unwrap() - 1.1).abs() < 1e-6, "{local}");
        assert!((local["presence_penalty"].as_f64().unwrap() - 0.5).abs() < 1e-6, "{local}");
        assert_eq!(local["chat_template_kwargs"], json!({ "enable_thinking": false }));

        let remote = request_body(&config, &messages, false);
        for key in ["top_k", "repetition_penalty", "presence_penalty", "chat_template_kwargs"] {
            assert!(remote.get(key).is_none(), "{key} leaked to remote: {remote}");
        }

        let local = tools_request_body(&config, &tool_messages, &tools, choice.clone(), true);
        assert_eq!(local["top_k"], 40, "{local}");
        assert!((local["repetition_penalty"].as_f64().unwrap() - 1.1).abs() < 1e-6, "{local}");
        assert!((local["presence_penalty"].as_f64().unwrap() - 0.5).abs() < 1e-6, "{local}");

        let remote = tools_request_body(&config, &tool_messages, &tools, choice, false);
        for key in ["top_k", "repetition_penalty", "presence_penalty"] {
            assert!(remote.get(key).is_none(), "{key} leaked to remote: {remote}");
        }
    }

    #[test]
    fn debug_output_never_shows_the_api_key() {
        let config = ModelConfig { api_key: "sk-secret".to_string(), ..ModelConfig::default() };
        let shown = format!("{config:?}");
        assert!(!shown.contains("sk-secret"), "{shown}");
        assert!(shown.contains("<redacted>"), "{shown}");
    }

    #[tokio::test]
    async fn loopback_request_carries_enable_thinking_and_bearer_auth() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer secret"))
            .and(body_partial_json(json!({
                "chat_template_kwargs": { "enable_thinking": true },
                "messages": [{ "role": "user", "content": "hola" }]
            })))
            .respond_with(completion("respuesta"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            api_key: "secret".to_string(),
            thinking: true,
            supports_thinking_toggle: true,
            ..config_for(&server)
        })
        .unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "respuesta");
    }

    #[tokio::test]
    async fn context_overflow_is_reported_before_any_network_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).respond_with(completion("nunca")).expect(0).mount(&server).await;

        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            context_limit_tokens: 100,
            max_output_tokens: 50,
            ..config_for(&server)
        })
        .unwrap();
        let big = "x".repeat(600);
        let err = provider.chat_complete(&[ChatMessage::user(big)]).await.unwrap_err();
        assert!(
            matches!(err, AiError::ContextOverflow { budget_tokens: 50, .. }),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn error_status_becomes_request_failed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(matches!(&err, AiError::RequestFailed(msg) if msg.contains("500")), "{err:?}");
    }

    #[tokio::test]
    async fn reply_without_content_is_invalid_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "choices": [] })))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(matches!(err, AiError::InvalidResponse(_)), "{err:?}");
    }

    #[tokio::test]
    async fn refused_connection_is_endpoint_unreachable() {
        // Bind then drop a listener to obtain a loopback port with nothing listening on it.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            endpoint: format!("http://127.0.0.1:{port}/v1"),
            ..ModelConfig::default()
        })
        .unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(matches!(err, AiError::EndpointUnreachable(_)), "{err:?}");
    }

    #[tokio::test]
    async fn delayed_server_returns_timeout_error_not_endpoint_unreachable() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({ "choices": [{ "message": { "content": "tarde" } }] }))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;

        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            timeout_seconds: 1,
            ..config_for(&server)
        })
        .unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(
            matches!(err, AiError::Timeout { seconds: 1, .. }),
            "expected Timeout, got {err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains("1 s"), "{msg}");
        assert!(!msg.contains("no disponible"), "{msg}");
    }

    fn save_report_tool() -> serde_json::Value {
        json!({"type": "function", "function": {"name": "save_meeting_report", "parameters": {"type": "object"}}})
    }

    #[test]
    fn tool_request_body_sends_tools_and_enable_thinking_only_for_loopback() {
        let config = ModelConfig {
            thinking: true,
            supports_thinking_toggle: true,
            model: "m".to_string(),
            ..ModelConfig::default()
        };
        let messages = [json!({ "role": "user", "content": "hola" })];
        let tools = [save_report_tool()];
        let choice = json!({ "type": "function", "function": { "name": "save_meeting_report" } });

        let loopback = tools_request_body(&config, &messages, &tools, choice.clone(), true);
        assert_eq!(loopback["chat_template_kwargs"], json!({ "enable_thinking": true }));
        assert_eq!(loopback["tool_choice"], choice);
        assert_eq!(loopback["tools"], json!(tools));

        let remote = tools_request_body(&config, &messages, &tools, choice, false);
        assert!(remote.get("chat_template_kwargs").is_none(), "{remote}");
        assert_eq!(remote["stream"], true);
        assert_eq!(remote["max_tokens"], 2560);
    }

    #[tokio::test]
    async fn tool_request_sends_tools_tool_choice_and_loopback_thinking_and_returns_the_message() {
        let server = MockServer::start().await;
        let tool_choice = json!({ "type": "function", "function": { "name": "save_meeting_report" } });
        let message = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "save_meeting_report", "arguments": "{}" } }]
        });
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({
                "model": "test-model",
                "tools": [save_report_tool()],
                "tool_choice": tool_choice,
                "chat_template_kwargs": { "enable_thinking": true },
                "messages": [{ "role": "user", "content": "hola" }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "choices": [{ "message": message }] })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            thinking: true,
            supports_thinking_toggle: true,
            ..config_for(&server)
        })
        .unwrap();
        let reply = provider
            .chat_with_tools(
                &[json!({ "role": "user", "content": "hola" })],
                &[save_report_tool()],
                tool_choice.clone(),
            )
            .await
            .unwrap();
        assert_eq!(reply.message, message);
    }

    #[tokio::test]
    async fn tool_request_over_budget_fails_before_any_network_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).respond_with(completion("nunca")).expect(0).mount(&server).await;
        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            context_limit_tokens: 100,
            max_output_tokens: 50,
            ..config_for(&server)
        })
        .unwrap();
        let big = json!({ "role": "user", "content": "x".repeat(600) });
        let err = provider
            .chat_with_tools(&[big], &[save_report_tool()], json!("auto"))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AiError::ContextOverflow { budget_tokens: 50, .. }),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn tool_schema_counts_against_the_input_budget_before_any_network_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).respond_with(completion("nunca")).expect(0).mount(&server).await;
        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            context_limit_tokens: 100,
            max_output_tokens: 50,
            ..config_for(&server)
        })
        .unwrap();
        let huge_tool = json!({
            "type": "function",
            "function": { "name": "save_meeting_report", "description": "x".repeat(600), "parameters": { "type": "object" } }
        });
        let err = provider
            .chat_with_tools(&[json!({ "role": "user", "content": "hola" })], &[huge_tool], json!("auto"))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AiError::ContextOverflow { budget_tokens: 50, estimated_tokens } if estimated_tokens > 50),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn tool_choice_counts_against_the_input_budget_before_any_network_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).respond_with(completion("nunca")).expect(0).mount(&server).await;
        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            context_limit_tokens: 100,
            max_output_tokens: 50,
            ..config_for(&server)
        })
        .unwrap();
        let huge_choice = json!({ "type": "function", "function": { "name": "x".repeat(600) } });
        let err = provider
            .chat_with_tools(&[json!({ "role": "user", "content": "hola" })], &[], huge_choice)
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::ContextOverflow { budget_tokens: 50, .. }), "{err:?}");
    }

    /// Feeds `body` to the accumulator split at every given byte offset, like network chunks.
    fn accumulate(body: &str, splits: &[usize]) -> Result<Value, AiError> {
        let bytes = body.as_bytes();
        let mut acc = StreamAccumulator::default();
        let mut start = 0;
        for &cut in splits.iter().chain(std::iter::once(&bytes.len())) {
            acc.push(&bytes[start..cut])?;
            start = cut;
        }
        acc.finish()
    }

    const CONTENT_STREAM: &str = concat!(
        ": keep-alive\n\n",
        "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hola \"}}]}\r\n\r\n",
        "data:{\"choices\":[{\"delta\":{\"content\":\"mundo\"}}]}\n\n",
        ": ping\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"x\"},\"finish_reason\":null}],\"usage\":{\"total_tokens\":3}}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":null},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    );

    #[test]
    fn sse_content_is_accumulated_across_every_chunk_boundary() {
        // Splitting at every byte offset must give the same reply as one whole chunk.
        let whole = accumulate(CONTENT_STREAM, &[]).unwrap();
        assert_eq!(whole["choices"][0]["message"]["content"], "Hola mundo");
        assert_eq!(whole["choices"][0]["finish_reason"], "stop");
        for cut in 1..CONTENT_STREAM.len() {
            let split = accumulate(CONTENT_STREAM, &[cut]).unwrap();
            assert_eq!(split, whole, "split at byte {cut}");
        }
    }

    #[test]
    fn sse_tool_call_fragments_are_assembled_by_index() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"save_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"report\",\"arguments\":\"{\\\"title\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_2\",\"type\":\"function\",\"function\":{\"name\":\"other\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Acta\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let reply = accumulate(body, &[7, 130, 300]).unwrap();
        let message = &reply["choices"][0]["message"];
        assert_eq!(message["content"], Value::Null);
        let calls = message["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "{reply}");
        assert_eq!(calls[0], json!({
            "id": "call_1",
            "type": "function",
            "function": { "name": "save_report", "arguments": "{\"title\":\"Acta\"}" }
        }));
        assert_eq!(calls[1]["id"], "call_2");
        assert_eq!(calls[1]["function"]["arguments"], "{}");
        assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls");
    }

    /// Builds one SSE event carrying a single tool-call fragment at index 0.
    fn tool_fragment_event(id: Option<&str>, name: Option<&str>, arguments: Option<&str>) -> String {
        let mut fragment = json!({ "index": 0 });
        if let Some(id) = id {
            fragment["id"] = json!(id);
        }
        let mut function = json!({});
        if let Some(name) = name {
            function["name"] = json!(name);
        }
        if let Some(arguments) = arguments {
            function["arguments"] = json!(arguments);
        }
        fragment["function"] = function;
        let event = json!({ "choices": [{ "delta": { "tool_calls": [fragment] } }] });
        format!("data: {event}\n\n")
    }

    fn single_call(reply: &Value) -> Value {
        let calls = reply["choices"][0]["message"]["tool_calls"].as_array().expect("tool_calls");
        assert_eq!(calls.len(), 1, "{reply}");
        calls[0].clone()
    }

    #[test]
    fn sse_tool_name_repeated_in_every_chunk_is_not_doubled() {
        let body = [
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("{\"a\":")),
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("\"1\"}")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let reply = accumulate(&body, &[]).unwrap();
        let call = single_call(&reply);
        assert_eq!(call["function"]["name"], "save_meeting_report");
        assert_eq!(call["id"], "call_1");
        assert_eq!(call["function"]["arguments"], "{\"a\":\"1\"}");
    }

    #[test]
    fn sse_cumulative_arguments_end_with_the_last_full_value() {
        let body = [
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("{\"a\":")),
            tool_fragment_event(None, None, Some("{\"a\":\"1\"}")),
            tool_fragment_event(None, None, Some("{\"a\":\"1\",\"b\":\"2\"}")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let reply = accumulate(&body, &[]).unwrap();
        let call = single_call(&reply);
        assert_eq!(call["function"]["arguments"], "{\"a\":\"1\",\"b\":\"2\"}");
        let parsed: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed, json!({ "a": "1", "b": "2" }));
    }

    #[test]
    fn sse_mixed_deltas_then_cumulative_repeat_gives_the_same_arguments() {
        let body = [
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("{\"a\":")),
            tool_fragment_event(None, None, Some("\"1\"}")),
            // The server repeats the full value it already has: must not double it.
            tool_fragment_event(None, None, Some("{\"a\":\"1\"}")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let reply = accumulate(&body, &[]).unwrap();
        let call = single_call(&reply);
        assert_eq!(call["function"]["arguments"], "{\"a\":\"1\"}");
        assert_eq!(call["function"]["name"], "save_meeting_report");
    }

    #[test]
    fn sse_identical_repeated_arguments_chunk_is_ignored() {
        let body = [
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("{}")),
            tool_fragment_event(None, None, Some("{}")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let reply = accumulate(&body, &[]).unwrap();
        assert_eq!(single_call(&reply)["function"]["arguments"], "{}");
    }

    #[test]
    fn sse_repeated_identical_id_is_kept_once_and_growing_id_is_replaced() {
        let repeated = [
            tool_fragment_event(Some("call_1"), None, Some("{")),
            tool_fragment_event(Some("call_1"), None, Some("}")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        assert_eq!(single_call(&accumulate(&repeated, &[]).unwrap())["id"], "call_1");

        let growing = [
            tool_fragment_event(Some("call"), None, None),
            tool_fragment_event(Some("call_1"), None, None),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        assert_eq!(single_call(&accumulate(&growing, &[]).unwrap())["id"], "call_1");
    }

    #[test]
    fn sse_empty_fragments_change_nothing() {
        let body = [
            tool_fragment_event(Some("call_1"), Some("save_meeting_report"), Some("{}")),
            tool_fragment_event(Some(""), Some(""), Some("")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let reply = accumulate(&body, &[]).unwrap();
        let call = single_call(&reply);
        assert_eq!(call["id"], "call_1");
        assert_eq!(call["function"]["name"], "save_meeting_report");
        assert_eq!(call["function"]["arguments"], "{}");
    }

    #[test]
    fn merge_fragment_applies_the_five_rules() {
        let mut current = String::new();
        merge_fragment(&mut current, "");
        assert_eq!(current, "");
        merge_fragment(&mut current, "ab");
        assert_eq!(current, "ab", "first value is set");
        merge_fragment(&mut current, "ab");
        assert_eq!(current, "ab", "identical fragment is ignored");
        merge_fragment(&mut current, "a");
        assert_eq!(current, "ab", "stale prefix is ignored");
        merge_fragment(&mut current, "abc");
        assert_eq!(current, "abc", "cumulative value replaces");
        merge_fragment(&mut current, "d");
        assert_eq!(current, "abcd", "pure delta appends");
    }

    #[test]
    fn sse_stream_without_done_is_accepted_when_finish_reason_arrived() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
        let reply = accumulate(body, &[]).unwrap();
        assert_eq!(reply["choices"][0]["message"]["content"], "ok");
        assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn sse_stream_cut_before_finish_reason_is_a_retryable_failure() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\n";
        let err = accumulate(body, &[]).unwrap_err();
        assert!(matches!(err, AiError::RequestFailed(_)), "{err:?}");
    }

    #[test]
    fn sse_empty_stream_is_invalid_response() {
        let err = accumulate("", &[]).unwrap_err();
        assert!(matches!(err, AiError::InvalidResponse(_)), "{err:?}");
    }

    #[test]
    fn sse_stream_with_only_comments_is_a_retryable_failure() {
        let err = accumulate(": keep-alive\n\n", &[]).unwrap_err();
        assert!(matches!(err, AiError::RequestFailed(_)), "{err:?}");
    }

    #[test]
    fn sse_malformed_event_is_invalid_response() {
        let err = accumulate("data: {not json}\n\n", &[]).unwrap_err();
        assert!(matches!(err, AiError::InvalidResponse(_)), "{err:?}");
    }

    fn sse(body: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_raw(body.as_bytes().to_vec(), "text/event-stream")
    }

    #[tokio::test]
    async fn chat_complete_reads_a_sse_reply_and_sends_stream_true() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_partial_json(json!({ "stream": true })))
            .respond_with(sse(CONTENT_STREAM))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "Hola mundo");
    }

    #[tokio::test]
    async fn chat_with_tools_reads_a_sse_tool_call_reply() {
        let server = MockServer::start().await;
        let first = json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_1", "type": "function", "function": { "name": "save_meeting_report", "arguments": "{\"a\":\"" } }] } }] });
        let last = json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": "1}" } }] }, "finish_reason": "tool_calls" }] });
        let body = format!("data: {first}\n\ndata: {last}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(body_partial_json(json!({ "stream": true })))
            .respond_with(sse(&body))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let reply = provider
            .chat_with_tools(&[json!({ "role": "user", "content": "hola" })], &[save_report_tool()], json!("auto"))
            .await
            .unwrap();
        assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(reply.tool_calls()[0]["id"], "call_1");
        assert_eq!(reply.tool_calls()[0]["function"]["name"], "save_meeting_report");
        assert_eq!(reply.tool_calls()[0]["function"]["arguments"], "{\"a\":\"1}");
    }

    #[tokio::test]
    async fn json_reply_still_parses_when_stream_true_was_sent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_partial_json(json!({ "stream": true })))
            .respond_with(completion("sin stream"))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "sin stream");
    }

    #[tokio::test]
    async fn retries_transient_524_then_succeeds_on_the_third_attempt() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(524).set_body_string("error code: 524"))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(sse(CONTENT_STREAM))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "Hola mundo");
        assert_eq!(server.received_requests().await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn client_error_is_not_retried() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_string("bad request"))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(matches!(&err, AiError::RequestFailed(msg) if msg.starts_with("HTTP 400")), "{err:?}");
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn persistent_500_fails_with_the_final_attempt_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let err = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap_err();
        assert!(matches!(&err, AiError::RequestFailed(msg) if msg.contains("HTTP 500: boom")), "{err:?}");
        assert_eq!(server.received_requests().await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn attempt_that_times_out_is_retried_and_the_next_one_succeeds() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(completion("lento").set_delay(Duration::from_secs(3)))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(sse(CONTENT_STREAM))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            timeout_seconds: 1,
            ..config_for(&server)
        })
        .unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "Hola mundo");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn truncated_stream_is_retried_as_a_whole_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(sse("data: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\n"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(sse(CONTENT_STREAM))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "Hola mundo");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    /// Reads one HTTP request (headers and `Content-Length` body) from a raw socket.
    fn read_http_request(socket: &mut std::net::TcpStream) {
        use std::io::Read;
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            socket.read_exact(&mut byte).unwrap();
            head.push(byte[0]);
        }
        let headers = String::from_utf8_lossy(&head).to_ascii_lowercase();
        let length = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .map_or(0, |value| value.trim().parse::<usize>().unwrap());
        let mut body = vec![0u8; length];
        socket.read_exact(&mut body).unwrap();
    }

    #[tokio::test]
    async fn stream_longer_than_the_timeout_succeeds_while_data_keeps_arriving() {
        // Four content events 300 ms apart take 1.2 s in total, above the 1 s timeout, but no read
        // is ever silent for 1 s, so the inactivity timeout must not fire.
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            read_http_request(&mut socket);
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                .unwrap();
            for piece in ["Hola ", "mundo ", "desde ", "SSE"] {
                let event = json!({ "choices": [{ "delta": { "content": piece } }] });
                socket.write_all(format!("data: {event}\n\n").as_bytes()).unwrap();
                socket.flush().unwrap();
                std::thread::sleep(Duration::from_millis(300));
            }
            let end = json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }] });
            socket
                .write_all(format!("data: {end}\n\ndata: [DONE]\n\n").as_bytes())
                .unwrap();
        });

        let provider = OpenAiCompatibleProvider::new(ModelConfig {
            endpoint: format!("http://127.0.0.1:{port}/v1"),
            model: "test-model".to_string(),
            timeout_seconds: 1,
            ..ModelConfig::default()
        })
        .unwrap();
        let reply = provider.chat_complete(&[ChatMessage::user("hola")]).await.unwrap();
        assert_eq!(reply, "Hola mundo desde SSE");
        server.join().unwrap();
    }

    #[tokio::test]
    async fn tool_reply_without_choices_message_is_invalid_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "choices": [] })))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(config_for(&server)).unwrap();
        let err = provider
            .chat_with_tools(&[json!({ "role": "user", "content": "hola" })], &[], json!("auto"))
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidResponse(_)), "{err:?}");
    }
}
