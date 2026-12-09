//! A local model provider for aionrs end-to-end tests.
//!
//! `ProviderStub` is a wiremock server that speaks the Anthropic Messages
//! streaming API at `POST /v1/messages`. It answers each request with the next
//! scripted [`Reply`] and records every request, so a test can assert on what
//! the real aionrs engine actually sent (tool definitions, messages, tool
//! results). The SSE frames follow the aionrs engine's own provider tests
//! (`aion-providers/tests/provider_anthropic_test.rs`).
//!
//! A provider row with platform `anthropic` makes aionrs use its Anthropic
//! transport, which posts to `{base_url}/v1/messages`; seed it with
//! [`seed_anthropic_provider`]. Use one stub per agent when a test runs more
//! than one agent (each agent's model maps to its own provider row).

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

/// Token counts reported by one scripted reply.
///
/// `input`, `cache_creation` and `cache_read` go to `message_start.message.usage`
/// (`input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`);
/// `output` goes to `message_delta.usage.output_tokens`. These are wire values:
/// aionrs reports its input count as `input + cache_creation + cache_read`, so
/// use non-zero cache counts when a test must tell the two apart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_creation: u64,
    pub cache_read: u64,
}

/// One scripted provider response.
#[derive(Clone)]
pub struct Reply {
    template: ResponseTemplate,
}

impl Reply {
    /// A streamed assistant text reply that ends the turn (`end_turn`).
    /// `usage: None` leaves both usage objects out of the stream.
    pub fn text(text: &str, usage: Option<Usage>) -> Self {
        let events = vec![
            ("message_start", message_start(usage)),
            (
                "content_block_start",
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ),
            (
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
            ),
            ("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
            ("message_delta", message_delta("end_turn", usage)),
            ("message_stop", json!({"type": "message_stop"})),
        ];
        Self::stream(&events)
    }

    /// A streamed reply that asks to call one tool (`tool_use`).
    /// `input` is sent as the tool call's JSON arguments.
    pub fn tool_use(id: &str, name: &str, input: Value, usage: Option<Usage>) -> Self {
        let events = vec![
            ("message_start", message_start(usage)),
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
            ("message_delta", message_delta("tool_use", usage)),
            ("message_stop", json!({"type": "message_stop"})),
        ];
        Self::stream(&events)
    }

    /// A plain HTTP error with a JSON body. Use a 4xx for a failure aionrs
    /// does not retry; aionrs retries 5xx responses.
    pub fn http_error(status: u16, body: Value) -> Self {
        Self {
            template: ResponseTemplate::new(status).set_body_json(body),
        }
    }

    /// Delay the whole response by `delay`.
    pub fn with_delay(self, delay: Duration) -> Self {
        Self {
            template: self.template.set_delay(delay),
        }
    }

    fn stream(events: &[(&str, Value)]) -> Self {
        let body: String = events
            .iter()
            .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
            .collect();
        Self {
            template: ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"),
        }
    }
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

/// The answer to a request that arrives after the script is used up: a 4xx,
/// so aionrs does not retry it and the test sees the unexpected call.
fn script_exhausted() -> ResponseTemplate {
    ResponseTemplate::new(400).set_body_json(json!({
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "provider stub: no scripted reply left"}
    }))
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
        self.tools()
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect()
    }

    /// The full definition (`name`, `description`, `input_schema`) of one tool.
    pub fn tool_def(&self, name: &str) -> Option<Value> {
        self.tools()
            .into_iter()
            .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
    }
}

/// A scripted Anthropic Messages provider on a random local port.
pub struct ProviderStub {
    server: MockServer,
    queue: Arc<Mutex<VecDeque<ResponseTemplate>>>,
}

impl ProviderStub {
    pub async fn start() -> Self {
        let server = MockServer::start().await;
        let queue: Arc<Mutex<VecDeque<ResponseTemplate>>> = Arc::new(Mutex::new(VecDeque::new()));
        let responder_queue = Arc::clone(&queue);
        Mock::given(method("POST"))
            .and(path(MESSAGES_PATH))
            .respond_with(move |_request: &Request| {
                responder_queue
                    .lock()
                    .expect("provider stub queue lock")
                    .pop_front()
                    .unwrap_or_else(script_exhausted)
            })
            .mount(&server)
            .await;
        Self { server, queue }
    }

    /// Queue the reply for the next request. Replies are served in order.
    pub fn push(&self, reply: Reply) {
        self.queue
            .lock()
            .expect("provider stub queue lock")
            .push_back(reply.template);
    }

    /// Base URL to store on the provider row.
    pub fn uri(&self) -> String {
        self.server.uri()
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
    let request = super::json_with_token(
        "POST",
        "/api/providers",
        json!({
            "platform": "anthropic",
            "name": "Provider stub",
            "base_url": stub.uri(),
            "api_key": STUB_API_KEY,
            "models": models,
        }),
        token,
        csrf,
    );
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CREATED, "seed stub provider");
    let body = super::body_json(response).await;
    body["data"]["id"]
        .as_str()
        .expect("provider id in create response")
        .to_owned()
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
