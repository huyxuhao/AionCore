//! aionrs against an OpenAI-compatible provider (platform `custom`, Chat
//! Completions), end to end: the real app, the real in-process aionrs engine,
//! and the provider stub in its OpenAI-compatible mode.
//!
//! Every other stub-based test speaks the Anthropic API; these two show that
//! the list of allowed tools and the token totals also hold on the OpenAI path.

mod common;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

use aionui_api_types::WebSocketMessage;
use aionui_app::AppServices;
use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::sync::broadcast;
use tower::ServiceExt;

use common::provider_stub::{
    CHAT_COMPLETIONS_PATH, ProviderStub, Reply, STUB_API_KEY, Usage, assert_no_global_aionrs_config,
    seed_openai_compatible_provider, wait_for_turn_completed,
};
use common::{body_json, build_app_in, json_with_token, setup_and_login};

const MODEL: &str = "stub-model";
const TURN_TIMEOUT: Duration = Duration::from_secs(60);

struct App {
    router: axum::Router,
    _services: AppServices,
    token: String,
    csrf: String,
    events: broadcast::Receiver<WebSocketMessage<Value>>,
    stub: ProviderStub,
    conversation_id: String,
    _dir: tempfile::TempDir,
}

/// An app with an OpenAI-compatible stub provider and one aionrs conversation
/// created with `extra`.
async fn start(extra: Value) -> App {
    let dir = tempfile::tempdir().unwrap();
    let (mut router, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut router, &services, "admin", "StrongP@ss1").await;
    let stub = ProviderStub::start_openai_compatible().await;
    let provider_id = seed_openai_compatible_provider(&router, &token, &csrf, &stub, &[MODEL]).await;
    let response = router
        .clone()
        .oneshot(json_with_token(
            "POST",
            "/api/conversations",
            json!({
                "type": "aionrs",
                "name": "openai compatible",
                "model": {"provider_id": provider_id, "model": MODEL},
                "extra": extra,
            }),
            &token,
            &csrf,
        ))
        .await
        .unwrap();
    let status = response.status();
    let created = body_json(response).await;
    assert_eq!(status, StatusCode::CREATED, "create aionrs conversation: {created}");
    let conversation_id = created["data"]["id"].as_str().expect("conversation id").to_owned();
    let events = services.event_bus.subscribe();
    App {
        router,
        _services: services,
        token,
        csrf,
        events,
        stub,
        conversation_id,
        _dir: dir,
    }
}

impl App {
    /// Send one message and return its `turn.completed` payload.
    async fn turn(&mut self, content: &str) -> Value {
        let response = self
            .router
            .clone()
            .oneshot(json_with_token(
                "POST",
                &format!("/api/conversations/{}/messages", self.conversation_id),
                json!({"content": content}),
                &self.token,
                &self.csrf,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED, "send message");
        let completed = wait_for_turn_completed(&mut self.events, &self.conversation_id, TURN_TIMEOUT).await;
        assert_eq!(completed["status"], "finished", "turn.completed: {completed}");
        completed
    }
}

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

/// The tool definitions an aionrs agent sends when no list is set, recorded
/// in Anthropic's shape on the released code.
fn no_list_golden() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/aionrs_tool_defs_no_list.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// (a) With a list, the request to an OpenAI-compatible provider holds only
/// the listed tools, each as a full `function` definition.
#[tokio::test]
async fn openai_compatible_request_holds_only_the_listed_tools_with_full_schemas() {
    assert_no_global_aionrs_config();
    let mut app = start(json!({"allowed_tools": ["Read", "Grep"]})).await;
    app.stub.push(Reply::text("answer", None));
    app.turn("question").await;

    let requests = app.stub.requests().await;
    assert_eq!(requests.len(), 1, "exactly one provider request");
    let sent = &requests[0];
    // aionrs's OpenAI transport: `{base_url}/chat/completions`, a Bearer key,
    // a stream that asks for usage.
    assert_eq!(sent.path, CHAT_COMPLETIONS_PATH);
    assert_eq!(
        sent.header("authorization").map(str::to_owned),
        Some(format!("Bearer {STUB_API_KEY}"))
    );
    assert_eq!(sent.body["model"], MODEL);
    assert_eq!(sent.body["stream"], true);
    assert_eq!(sent.body["stream_options"]["include_usage"], true);

    assert_eq!(
        sent.tool_names(),
        names(&["Read", "Grep"]),
        "tools outside the list were sent"
    );
    let golden = no_list_golden();
    for name in ["Read", "Grep"] {
        let tool = sent.tool_def(name).unwrap_or_else(|| panic!("{name} was sent"));
        assert_eq!(tool["type"], "function", "{tool}");
        let expected = golden
            .iter()
            .find(|candidate| candidate["name"] == name)
            .unwrap_or_else(|| panic!("{name} is in the no-list golden"));
        assert_eq!(
            tool["function"]["description"], expected["description"],
            "{name}: the full description is sent"
        );
        assert_eq!(
            tool["function"]["parameters"], expected["input_schema"],
            "{name}: the full schema is sent"
        );
    }
}

/// (b) The usage an OpenAI-style stream reports reaches `total_usage` on
/// `turn.completed`, as running totals. Non-zero cached tokens show what each
/// field holds for this provider type.
#[tokio::test]
async fn openai_compatible_usage_reaches_total_usage() {
    let mut app = start(json!({})).await;

    app.stub.push(Reply::text(
        "first answer",
        Some(Usage {
            input: 1200,
            output: 80,
            cache_creation: 0,
            cache_read: 1000,
        }),
    ));
    let first = app.turn("first question").await;
    // `prompt_tokens` goes to input_tokens as it is (the cached tokens are a
    // part of it, not added); `prompt_tokens_details.cached_tokens` goes to
    // cache_read_tokens; there is no cache-creation count.
    assert_eq!(
        first["total_usage"],
        json!({
            "input_tokens": 1200,
            "output_tokens": 80,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 1000,
        })
    );

    app.stub.push(Reply::text(
        "second answer",
        Some(Usage {
            input: 300,
            output: 20,
            cache_creation: 0,
            cache_read: 100,
        }),
    ));
    let second = app.turn("second question").await;
    assert_eq!(
        second["total_usage"],
        json!({
            "input_tokens": 1500,
            "output_tokens": 100,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 1100,
        }),
        "running totals over both turns"
    );
    assert_eq!(app.stub.requests().await.len(), 2, "one request per turn");
}
