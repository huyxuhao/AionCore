//! A local model provider for aionrs end-to-end tests.
//!
//! `ProviderStub` is a wiremock server that answers each request with the next
//! scripted [`Reply`] and records every request, so a test can assert on what
//! the real aionrs engine actually sent (tool definitions, messages, tool
//! results). It speaks one of two streaming APIs:
//!
//! - **Anthropic Messages** ([`ProviderStub::start`]) at `POST /v1/messages`.
//!   A provider row with platform `anthropic` makes aionrs use its Anthropic
//!   transport, which posts to `{base_url}/v1/messages`; seed it with
//!   [`seed_anthropic_provider`]. Frames follow aionrs's own tests
//!   (`aion-providers/tests/provider_anthropic_test.rs`).
//! - **OpenAI-compatible Chat Completions** ([`ProviderStub::start_openai_compatible`])
//!   at `POST /v1/chat/completions`. A provider row with platform `custom`
//!   (how AionUi stores OpenAI-compatible presets) makes aionrs use its OpenAI
//!   transport, which posts to `{base_url}/chat/completions`; seed it with
//!   [`seed_openai_compatible_provider`], which stores `{stub}/v1` as the base
//!   URL. Frames follow aionrs's own tests (`aion-providers/src/openai_test.rs`,
//!   `tests/malformed_tool_call.rs`).
//!
//! Use one stub per agent when a test runs more than one agent (each agent's
//! model maps to its own provider row).

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::sync::broadcast;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use aionui_api_types::WebSocketMessage;

/// API key stored on stub provider rows. Not a real key.
pub const STUB_API_KEY: &str = "stub-key";

/// Path aionrs's Anthropic transport posts to.
pub const MESSAGES_PATH: &str = "/v1/messages";

/// Path aionrs's OpenAI transport posts to, for a base URL ending in `/v1`.
pub const CHAT_COMPLETIONS_PATH: &str = "/v1/chat/completions";

/// Token counts reported by one scripted reply.
///
/// Anthropic: `input`, `cache_creation` and `cache_read` go to
/// `message_start.message.usage` (`input_tokens`, `cache_creation_input_tokens`,
/// `cache_read_input_tokens`); `output` goes to `message_delta.usage.output_tokens`.
/// aionrs reports its input count as `input + cache_creation + cache_read`, so
/// use non-zero cache counts when a test must tell the two apart.
///
/// OpenAI-compatible: `input` is sent as `prompt_tokens` (the provider's whole
/// prompt count, cached tokens included), `output` as `completion_tokens`,
/// `cache_read` as `prompt_tokens_details.cached_tokens`, in a trailing
/// usage-only chunk. That API has no cache-creation count: `cache_creation`
/// must be 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_creation: u64,
    pub cache_read: u64,
}

/// The streaming API a stub speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Protocol {
    Anthropic,
    OpenAiCompatible,
}

#[derive(Debug, Clone)]
enum ReplyKind {
    Text(String),
    ToolUse { id: String, name: String, input: Value },
    HttpError { status: u16, body: Value },
}

/// One scripted provider response, rendered in the stub's protocol when it is
/// pushed.
#[derive(Debug, Clone)]
pub struct Reply {
    kind: ReplyKind,
    usage: Option<Usage>,
    delay: Option<Duration>,
}

impl Reply {
    /// A streamed assistant text reply that ends the turn.
    /// `usage: None` leaves every usage field out of the stream.
    pub fn text(text: &str, usage: Option<Usage>) -> Self {
        Self {
            kind: ReplyKind::Text(text.to_owned()),
            usage,
            delay: None,
        }
    }

    /// A streamed reply that asks to call one tool.
    /// `input` is sent as the tool call's JSON arguments.
    pub fn tool_use(id: &str, name: &str, input: Value, usage: Option<Usage>) -> Self {
        Self {
            kind: ReplyKind::ToolUse {
                id: id.to_owned(),
                name: name.to_owned(),
                input,
            },
            usage,
            delay: None,
        }
    }

    /// A plain HTTP error with a JSON body. Use a 4xx for a failure aionrs
    /// does not retry; aionrs retries 5xx responses.
    pub fn http_error(status: u16, body: Value) -> Self {
        Self {
            kind: ReplyKind::HttpError { status, body },
            usage: None,
            delay: None,
        }
    }

    /// Delay the whole response by `delay`.
    pub fn with_delay(self, delay: Duration) -> Self {
        Self {
            delay: Some(delay),
            ..self
        }
    }

    fn render(&self, protocol: Protocol) -> ResponseTemplate {
        let template = match (&self.kind, protocol) {
            (ReplyKind::HttpError { status, body }, _) => ResponseTemplate::new(*status).set_body_json(body),
            (ReplyKind::Text(text), Protocol::Anthropic) => anthropic_stream(&[
                ("message_start", message_start(self.usage)),
                (
                    "content_block_start",
                    json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                ),
                (
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
                ),
                ("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
                ("message_delta", message_delta("end_turn", self.usage)),
                ("message_stop", json!({"type": "message_stop"})),
            ]),
            (ReplyKind::ToolUse { id, name, input }, Protocol::Anthropic) => anthropic_stream(&[
                ("message_start", message_start(self.usage)),
                (
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
                    }),
                ),
                (
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": input.to_string()}
                    }),
                ),
                ("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
                ("message_delta", message_delta("tool_use", self.usage)),
                ("message_stop", json!({"type": "message_stop"})),
            ]),
            (ReplyKind::Text(text), Protocol::OpenAiCompatible) => openai_stream(
                &[
                    openai_chunk(json!({"role": "assistant", "content": text}), None),
                    openai_chunk(json!({}), Some("stop")),
                ],
                self.usage,
            ),
            (ReplyKind::ToolUse { id, name, input }, Protocol::OpenAiCompatible) => openai_stream(
                &[
                    openai_chunk(
                        json!({
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": input.to_string()}
                            }]
                        }),
                        None,
                    ),
                    openai_chunk(json!({}), Some("tool_calls")),
                ],
                self.usage,
            ),
        };
        match self.delay {
            Some(delay) => template.set_delay(delay),
            None => template,
        }
    }
}

fn anthropic_stream(events: &[(&str, Value)]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
        .collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn message_start(usage: Option<Usage>) -> Value {
    let mut message = json!({
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "stub-model",
        "stop_reason": null,
        "stop_sequence": null
    });
    if let Some(usage) = usage {
        message["usage"] = json!({
            "input_tokens": usage.input,
            "cache_creation_input_tokens": usage.cache_creation,
            "cache_read_input_tokens": usage.cache_read,
            "output_tokens": 0
        });
    }
    json!({"type": "message_start", "message": message})
}

fn message_delta(stop_reason: &str, usage: Option<Usage>) -> Value {
    let mut event = json!({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": null}
    });
    if let Some(usage) = usage {
        event["usage"] = json!({"output_tokens": usage.output});
    }
    event
}

/// One `chat.completion.chunk` with a single choice.
fn openai_chunk(delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "model": "stub-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    })
}

/// `data:` frames, then the trailing usage-only chunk (`choices: []`) when
/// there is usage, then `[DONE]`.
fn openai_stream(chunks: &[Value], usage: Option<Usage>) -> ResponseTemplate {
    let mut frames: Vec<Value> = chunks.to_vec();
    if let Some(usage) = usage {
        assert_eq!(
            usage.cache_creation, 0,
            "the OpenAI-compatible API has no cache-creation count"
        );
        frames.push(json!({
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "model": "stub-model",
            "choices": [],
            "usage": {
                "prompt_tokens": usage.input,
                "completion_tokens": usage.output,
                "total_tokens": usage.input + usage.output,
                "prompt_tokens_details": {"cached_tokens": usage.cache_read}
            }
        }));
    }
    let mut body: String = frames.iter().map(|frame| format!("data: {frame}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

/// The answer to a request that arrives after the script is used up: a 4xx,
/// so aionrs does not retry it and the test sees the unexpected call.
fn script_exhausted(protocol: Protocol) -> ResponseTemplate {
    let message = "provider stub: no scripted reply left";
    ResponseTemplate::new(400).set_body_json(match protocol {
        Protocol::Anthropic => json!({
            "type": "error",
            "error": {"type": "invalid_request_error", "message": message}
        }),
        Protocol::OpenAiCompatible => json!({
            "error": {"type": "invalid_request_error", "message": message}
        }),
    })
}

/// One request the stub received.
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub path: String,
    /// Header names are lowercase.
    pub headers: Vec<(String, String)>,
    /// The parsed JSON body.
    pub body: Value,
}

/// A tool's name in either wire shape: Anthropic `{name, ...}` or OpenAI
/// `{type: "function", function: {name, ...}}`.
fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("name")
        .or_else(|| tool.get("function").and_then(|function| function.get("name")))
        .and_then(Value::as_str)
}

impl RecordedRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let name = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }

    /// The `tools` array sent to the model; empty when the key is absent
    /// (aionrs leaves it out when no tool is offered).
    pub fn tools(&self) -> Vec<Value> {
        self.body
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    }

    pub fn tool_names(&self) -> BTreeSet<String> {
        self.tools().iter().filter_map(tool_name).map(str::to_owned).collect()
    }

    /// The full definition of one tool, as sent: Anthropic `{name,
    /// description, input_schema}` or OpenAI `{type, function: {name,
    /// description, parameters}}`.
    pub fn tool_def(&self, name: &str) -> Option<Value> {
        self.tools().into_iter().find(|tool| tool_name(tool) == Some(name))
    }
}

/// A scripted provider on a random local port.
pub struct ProviderStub {
    server: MockServer,
    queue: Arc<Mutex<VecDeque<ResponseTemplate>>>,
    protocol: Protocol,
}

impl ProviderStub {
    /// A stub that speaks the Anthropic Messages API.
    pub async fn start() -> Self {
        Self::start_with(Protocol::Anthropic, MESSAGES_PATH).await
    }

    /// A stub that speaks the OpenAI-compatible Chat Completions API.
    pub async fn start_openai_compatible() -> Self {
        Self::start_with(Protocol::OpenAiCompatible, CHAT_COMPLETIONS_PATH).await
    }

    async fn start_with(protocol: Protocol, endpoint: &str) -> Self {
        let server = MockServer::start().await;
        let queue: Arc<Mutex<VecDeque<ResponseTemplate>>> = Arc::new(Mutex::new(VecDeque::new()));
        let responder_queue = Arc::clone(&queue);
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(move |_request: &Request| {
                responder_queue
                    .lock()
                    .expect("provider stub queue lock")
                    .pop_front()
                    .unwrap_or_else(|| script_exhausted(protocol))
            })
            .mount(&server)
            .await;
        Self {
            server,
            queue,
            protocol,
        }
    }

    /// Queue the reply for the next request. Replies are served in order.
    pub fn push(&self, reply: Reply) {
        self.queue
            .lock()
            .expect("provider stub queue lock")
            .push_back(reply.render(self.protocol));
    }

    /// The server's root URL.
    pub fn uri(&self) -> String {
        self.server.uri()
    }

    /// Base URL to store on the provider row: the root for Anthropic, the
    /// root plus `/v1` for OpenAI-compatible (as real presets store it).
    pub fn base_url(&self) -> String {
        match self.protocol {
            Protocol::Anthropic => self.uri(),
            Protocol::OpenAiCompatible => format!("{}/v1", self.uri()),
        }
    }

    /// Every request received so far, in arrival order, on any path.
    /// Panics on a body that is not JSON, so no check can pass on an empty body.
    pub async fn requests(&self) -> Vec<RecordedRequest> {
        self.server
            .received_requests()
            .await
            .expect("wiremock records requests by default")
            .into_iter()
            .map(|request| {
                let path = request.url.path().to_owned();
                let body = serde_json::from_slice(&request.body).unwrap_or_else(|error| {
                    panic!(
                        "provider stub: {} {path} has a body that is not JSON: {error}",
                        request.method
                    )
                });
                let headers = request
                    .headers
                    .iter()
                    .map(|(name, value)| {
                        (
                            name.as_str().to_ascii_lowercase(),
                            String::from_utf8_lossy(value.as_bytes()).into_owned(),
                        )
                    })
                    .collect();
                RecordedRequest { path, headers, body }
            })
            .collect()
    }

    /// Wait until at least `count` requests have arrived; panics after `timeout`.
    /// Callers should still assert the exact count once the flow is over.
    pub async fn wait_for_requests(&self, count: usize, timeout: Duration) -> Vec<RecordedRequest> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let requests = self.requests().await;
            if requests.len() >= count {
                return requests;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "provider stub: expected {count} request(s) within {timeout:?}, got {}",
                requests.len()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// Fail when this machine has an aionrs global config file.
///
/// aionrs merges `aion_config::config::global_config_path()` into every agent
/// it builds (MCP servers, tool settings, prompt caching), and aionrs offers no
/// supported way to point it elsewhere. Tests that compare exact tool
/// definitions call this, so such a machine fails loudly instead of differing
/// silently. The file is never read or changed here.
pub fn assert_no_global_aionrs_config() {
    let path = aion_config::config::global_config_path();
    assert!(
        !path.exists(),
        "an aionrs global config exists at {}; aionrs merges it into every agent, so exact tool \
         definitions cannot be compared on this machine. Run this test where that file does not exist.",
        path.display()
    );
}

async fn seed_provider(app: &axum::Router, token: &str, csrf: &str, body: Value) -> String {
    let request = super::json_with_token("POST", "/api/providers", body, token, csrf);
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CREATED, "seed stub provider");
    let body = super::body_json(response).await;
    body["data"]["id"]
        .as_str()
        .expect("provider id in create response")
        .to_owned()
}

/// Create an enabled `anthropic` provider row whose base URL is the stub,
/// through `POST /api/providers` (so the key is stored encrypted, as the aionrs
/// factory expects). Returns the provider id.
pub async fn seed_anthropic_provider(
    app: &axum::Router,
    token: &str,
    csrf: &str,
    stub: &ProviderStub,
    models: &[&str],
) -> String {
    assert_eq!(stub.protocol, Protocol::Anthropic, "an Anthropic stub");
    seed_provider(
        app,
        token,
        csrf,
        json!({
            "platform": "anthropic",
            "name": "Provider stub",
            "base_url": stub.uri(),
            "api_key": STUB_API_KEY,
            "models": models,
        }),
    )
    .await
}

/// Create an enabled `custom` provider row (an OpenAI-compatible preset, no
/// per-model protocol) whose base URL is the stub's `/v1`, through
/// `POST /api/providers`. Returns the provider id.
pub async fn seed_openai_compatible_provider(
    app: &axum::Router,
    token: &str,
    csrf: &str,
    stub: &ProviderStub,
    models: &[&str],
) -> String {
    assert_eq!(stub.protocol, Protocol::OpenAiCompatible, "an OpenAI-compatible stub");
    seed_provider(
        app,
        token,
        csrf,
        json!({
            "platform": "custom",
            "name": "OpenAI-compatible provider stub",
            "base_url": stub.base_url(),
            "api_key": STUB_API_KEY,
            "models": models,
        }),
    )
    .await
}

/// Wait for the `turn.completed` event of `conversation_id` and return its
/// payload. Subscribe (`services.event_bus.subscribe()`) BEFORE sending the
/// message, or the event can be missed. Panics after `timeout`.
pub async fn wait_for_turn_completed(
    events: &mut broadcast::Receiver<WebSocketMessage<Value>>,
    conversation_id: &str,
    timeout: Duration,
) -> Value {
    let wait = async {
        loop {
            match events.recv().await {
                Ok(event)
                    if event.name == "turn.completed"
                        && event.data.get("conversation_id").and_then(Value::as_str) == Some(conversation_id) =>
                {
                    return event.data;
                }
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => panic!("event bus closed before turn.completed"),
            }
        }
    };
    tokio::time::timeout(timeout, wait)
        .await
        .unwrap_or_else(|_| panic!("no turn.completed for {conversation_id} within {timeout:?}"))
}
