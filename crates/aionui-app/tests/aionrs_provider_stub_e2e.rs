//! A real aionrs turn against the local provider stub.
//!
//! Proves the harness the aionrs end-to-end tests build on: an `anthropic`
//! provider row whose base URL is the stub, an aionrs conversation using it,
//! one user message, and exactly one request of the expected shape reaching
//! `POST /v1/messages`. Also pins the tool definitions an aionrs agent sends
//! when the conversation sets no tool list (golden file).
//!
//! Re-record the golden with `AIONCORE_UPDATE_GOLDEN=1` only on code whose
//! no-list behaviour is known to be unchanged. A recording run always fails;
//! rerun without the variable to check the recorded file.

mod common;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

use aionui_app::AppServices;
use axum::http::StatusCode;
use serde_json::{Value, json};
use tower::ServiceExt;

use common::provider_stub::{
    MESSAGES_PATH, ProviderStub, RecordedRequest, Reply, STUB_API_KEY, Usage, assert_no_global_aionrs_config,
    seed_anthropic_provider, wait_for_turn_completed,
};
use common::{body_json, build_app_in, get_with_token, json_with_token, setup_and_login};

const MODEL: &str = "stub-model";
const TURN_TIMEOUT: Duration = Duration::from_secs(60);
const GOLDEN_ENV: &str = "AIONCORE_UPDATE_GOLDEN";

struct TurnRun {
    app: axum::Router,
    _services: AppServices,
    token: String,
    stub: ProviderStub,
    conversation_id: String,
    completed: Value,
    _dir: tempfile::TempDir,
}

/// Create an aionrs conversation on a fresh stub, send `user_text`, let the
/// stub answer `reply_text`, and wait for the turn to complete.
async fn run_one_text_turn(extra: Value, user_text: &str, reply_text: &str) -> TurnRun {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;

    let stub = ProviderStub::start().await;
    stub.push(Reply::text(
        reply_text,
        Some(Usage {
            input: 12,
            output: 3,
            cache_creation: 0,
            cache_read: 0,
        }),
    ));
    let provider_id = seed_anthropic_provider(&app, &token, &csrf, &stub, &[MODEL]).await;

    let response = app
        .clone()
        .oneshot(json_with_token(
            "POST",
            "/api/conversations",
            json!({
                "type": "aionrs",
                "name": "provider stub",
                "model": {"provider_id": provider_id, "model": MODEL},
                "extra": extra,
            }),
            &token,
            &csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED, "create aionrs conversation");
    let conversation_id = body_json(response).await["data"]["id"]
        .as_str()
        .expect("conversation id")
        .to_owned();

    let mut events = services.event_bus.subscribe();
    let response = app
        .clone()
        .oneshot(json_with_token(
            "POST",
            &format!("/api/conversations/{conversation_id}/messages"),
            json!({"content": user_text}),
            &token,
            &csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED, "send message");
    let completed = wait_for_turn_completed(&mut events, &conversation_id, TURN_TIMEOUT).await;

    TurnRun {
        app,
        _services: services,
        token,
        stub,
        conversation_id,
        completed,
        _dir: dir,
    }
}

fn paths(requests: &[RecordedRequest]) -> Vec<&str> {
    requests.iter().map(|request| request.path.as_str()).collect()
}

#[tokio::test]
async fn aionrs_turn_sends_one_request_to_provider_stub() {
    let run = run_one_text_turn(json!({}), "stub smoke question", "stub smoke answer").await;

    assert_eq!(run.completed["status"], "finished", "turn.completed: {}", run.completed);

    let requests = run.stub.requests().await;
    assert_eq!(
        requests.len(),
        1,
        "exactly one provider request, got {:?}",
        paths(&requests)
    );
    let request = &requests[0];
    assert_eq!(request.path, MESSAGES_PATH);
    assert_eq!(request.header("x-api-key"), Some(STUB_API_KEY));
    assert_eq!(request.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(request.body["model"], MODEL);
    assert_eq!(request.body["stream"], true);
    let messages = request.body["messages"].to_string();
    assert!(
        messages.contains("stub smoke question"),
        "the user message reaches the provider: {messages}"
    );
    assert!(
        !request.tool_names().is_empty(),
        "an aionrs agent without a list is offered tools"
    );

    // The streamed reply is what the conversation shows.
    let response = run
        .app
        .clone()
        .oneshot(get_with_token(
            &format!("/api/conversations/{}/messages", run.conversation_id),
            &run.token,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let listed = body_json(response).await.to_string();
    assert!(
        listed.contains("stub smoke answer"),
        "the stub's reply is stored as the assistant message: {listed}"
    );
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/aionrs_tool_defs_no_list.json")
}

fn names(tools: &Value) -> BTreeSet<String> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("name").and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
}

/// With no tool list, the tool definitions sent to the provider (names and
/// full schemas) are exactly the recorded ones.
#[tokio::test]
async fn aionrs_no_list_tool_defs_match_golden() {
    assert_no_global_aionrs_config();
    let run = run_one_text_turn(json!({}), "which tools do you have", "none needed").await;
    let requests = run.stub.requests().await;
    assert_eq!(
        requests.len(),
        1,
        "exactly one provider request, got {:?}",
        paths(&requests)
    );
    let sent = Value::Array(requests[0].tools());

    let path = golden_path();
    if std::env::var_os(GOLDEN_ENV).is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&sent).unwrap())).unwrap();
        // A recording run compares nothing, so it must never count as a pass.
        panic!(
            "golden recorded at {}; rerun without {GOLDEN_ENV} to check it",
            path.display()
        );
    }

    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {} (record it with {GOLDEN_ENV}=1): {e}", path.display())),
    )
    .unwrap();
    assert_eq!(names(&sent), names(&golden), "tool names sent without a list");
    assert_eq!(sent, golden, "tool definitions sent without a list");
}
