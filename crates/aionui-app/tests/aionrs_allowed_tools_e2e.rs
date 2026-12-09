//! A list of allowed tools on an aionrs conversation (`extra.allowed_tools`),
//! end to end: the real app, the real in-process aionrs engine, and the
//! provider stub in place of the model. Every assertion is on what the engine
//! actually sent to the provider, or on what really happened on disk.
//!
//! Conversation scope only; the team forms are in a separate file.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use aionui_api_types::WebSocketMessage;
use aionui_app::{AppConfig, AppServices, create_router};
use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::sync::broadcast;
use tower::ServiceExt;

use common::provider_stub::{ProviderStub, RecordedRequest, Reply, seed_anthropic_provider, wait_for_turn_completed};
use common::{body_json, get_with_token, json_with_token, login_existing, setup_and_login};

const MODEL: &str = "stub-model";
const TURN_TIMEOUT: Duration = Duration::from_secs(60);
const USER: &str = "admin";
const PASSWORD: &str = "StrongP@ss1";

/// An app on a file database and data folder under `root`, so a second app
/// can be started on the same data (a restart).
struct App {
    router: axum::Router,
    services: AppServices,
    token: String,
    csrf: String,
    events: broadcast::Receiver<WebSocketMessage<Value>>,
}

async fn start_app(root: &Path, first_start: bool) -> App {
    let config = AppConfig {
        data_dir: root.join("data"),
        work_dir: root.join("work"),
        ..Default::default()
    };
    std::fs::create_dir_all(&config.data_dir).unwrap();
    std::fs::create_dir_all(&config.work_dir).unwrap();
    let database = aionui_db::init_database(&root.join("aionui.db")).await.unwrap();
    let services = AppServices::from_config(database, &config).await.unwrap();
    let mut router = create_router(&services).await.expect("build router");
    let (token, csrf) = if first_start {
        setup_and_login(&mut router, &services, USER, PASSWORD).await
    } else {
        login_existing(&mut router, USER, PASSWORD).await
    };
    let events = services.event_bus.subscribe();
    App {
        router,
        services,
        token,
        csrf,
        events,
    }
}

impl App {
    async fn call(&self, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
        let request = if method == "GET" {
            get_with_token(uri, &self.token)
        } else {
            json_with_token(method, uri, body, &self.token, &self.csrf)
        };
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        (status, body_json(response).await)
    }

    async fn provider(&self, stub: &ProviderStub) -> String {
        seed_anthropic_provider(&self.router, &self.token, &self.csrf, stub, &[MODEL]).await
    }

    /// Create an aionrs conversation in `workspace`, `yolo` so that an allowed
    /// tool runs without an approval, with `extra` merged in.
    async fn aionrs_conversation(&self, provider_id: &str, workspace: &Path, extra: Value) -> String {
        std::fs::create_dir_all(workspace).unwrap();
        let mut full_extra = json!({ "workspace": workspace.to_string_lossy(), "session_mode": "yolo" });
        full_extra
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, created) = self
            .call(
                "POST",
                "/api/conversations",
                json!({
                    "type": "aionrs",
                    "name": "allowed tools",
                    "model": { "provider_id": provider_id, "model": MODEL },
                    "extra": full_extra,
                }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "create aionrs conversation: {created}");
        created["data"]["id"].as_str().expect("conversation id").to_owned()
    }

    /// Send one message and wait for its `turn.completed`.
    async fn turn(&mut self, conversation_id: &str, content: &str) -> Value {
        let (status, sent) = self
            .call(
                "POST",
                &format!("/api/conversations/{conversation_id}/messages"),
                json!({ "content": content }),
            )
            .await;
        assert_eq!(status, StatusCode::ACCEPTED, "send message: {sent}");
        let turn_id = sent["data"]["turn_id"].as_str().expect("turn id").to_owned();
        let event = wait_for_turn_completed(&mut self.events, conversation_id, TURN_TIMEOUT).await;
        assert_eq!(
            event["turn_id"],
            turn_id.as_str(),
            "turn.completed of another turn: {event}"
        );
        event
    }

    async fn conversation_count(&self) -> u64 {
        let (status, listed) = self.call("GET", "/api/conversations", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "list conversations: {listed}");
        listed["data"]["total"].as_u64().expect("total")
    }

    async fn stored_extra(&self, conversation_id: &str) -> Value {
        let (status, fetched) = self
            .call("GET", &format!("/api/conversations/{conversation_id}"), Value::Null)
            .await;
        assert_eq!(status, StatusCode::OK, "get conversation: {fetched}");
        fetched["data"]["extra"].clone()
    }

    async fn kill_agent(&self, conversation_id: &str) {
        self.services
            .worker_task_manager
            .kill_and_wait(conversation_id, Some(aionui_common::AgentKillReason::UserCancelTimeout))
            .await;
    }
}

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

/// Exactly `count` requests reached the stub; returns them.
async fn requests(stub: &ProviderStub, count: usize) -> Vec<RecordedRequest> {
    let requests = stub.requests().await;
    let tools: Vec<BTreeSet<String>> = requests.iter().map(RecordedRequest::tool_names).collect();
    assert_eq!(
        requests.len(),
        count,
        "provider requests (tool names per request): {tools:?}"
    );
    requests
}

/// The tool definitions an aionrs agent sends when no list is set, recorded
/// on the released code by the stub branch.
fn no_list_golden() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/aionrs_tool_defs_no_list.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// What aionrs tells the model about a refused call.
fn refusal_text(tool: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/aionrs_tool_refused.txt");
    std::fs::read_to_string(path)
        .unwrap()
        .trim_end()
        .replace("{tool}", tool)
}

/// Every `tool_result` block in a request's messages.
fn tool_results(request: &RecordedRequest) -> Vec<Value> {
    request.body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|block| block["type"] == "tool_result")
        .cloned()
        .collect()
}

// ── T1: the tool definitions sent to the provider ────────────────────────

#[tokio::test]
async fn t1_only_listed_tools_are_sent_with_their_full_definitions() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read", "Grep"] }),
        )
        .await;

    stub.push(Reply::text("answer", None));
    app.turn(&conv, "question").await;

    let sent = &requests(&stub, 1).await[0];
    assert_eq!(
        sent.tool_names(),
        names(&["Read", "Grep"]),
        "tools outside the list were sent"
    );
    let golden = no_list_golden();
    for name in ["Read", "Grep"] {
        let expected = golden
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap_or_else(|| panic!("{name} is in the no-list golden"));
        assert_eq!(sent.tool_def(name).as_ref(), Some(expected), "definition of {name}");
    }
}

// ── T2: a call outside the list does not run ─────────────────────────────

/// One turn: the model calls `tool` with `input`, then answers in text.
/// Returns the `tool_result` the engine sent back with its second request.
async fn turn_with_tool_call(app: &mut App, stub: &ProviderStub, conv: &str, tool: &str, input: Value) -> Value {
    let before = stub.requests().await.len();
    stub.push(Reply::tool_use("call-1", tool, input, None));
    stub.push(Reply::text("done", None));
    let completed = app.turn(conv, "do it").await;
    assert_eq!(completed["status"], "finished", "turn.completed: {completed}");
    let requests = requests(stub, before + 2).await;
    let results = tool_results(&requests[before + 1]);
    assert_eq!(
        results.len(),
        1,
        "one tool_result in the follow-up request: {results:?}"
    );
    results[0].clone()
}

async fn assert_refused_call_does_not_run(tool: &str, input_for: fn(&Path) -> Value, effect_of: fn(&Path) -> PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;

    // Control: with the tool allowed, the same call really runs.
    let control_stub = ProviderStub::start().await;
    let control_provider = app.provider(&control_stub).await;
    let control_ws = dir.path().join("control");
    let control = app
        .aionrs_conversation(
            &control_provider,
            &control_ws,
            json!({ "allowed_tools": ["ExecCommand", "Write"] }),
        )
        .await;
    let result = turn_with_tool_call(&mut app, &control_stub, &control, tool, input_for(&control_ws)).await;
    assert!(
        effect_of(&control_ws).exists(),
        "control: the allowed {tool} call did not run: {result}"
    );
    assert_eq!(result["is_error"], false, "control tool_result: {result}");

    // Limited: the same call is refused before it runs.
    let stub = ProviderStub::start().await;
    let provider = app.provider(&stub).await;
    let ws = dir.path().join("limited");
    let conv = app
        .aionrs_conversation(&provider, &ws, json!({ "allowed_tools": ["Read"] }))
        .await;
    let result = turn_with_tool_call(&mut app, &stub, &conv, tool, input_for(&ws)).await;

    assert!(!effect_of(&ws).exists(), "the refused {tool} call ran");
    assert_eq!(result["is_error"], true, "tool_result: {result}");
    assert_eq!(result["content"], refusal_text(tool).as_str(), "tool_result: {result}");
    assert_eq!(requests(&stub, 2).await[0].tool_names(), names(&["Read"]));
}

fn marker(ws: &Path) -> PathBuf {
    ws.join("marker.txt")
}

fn refused_file(ws: &Path) -> PathBuf {
    ws.join("refused.txt")
}

#[tokio::test]
async fn t2_refused_exec_command_does_not_run() {
    assert_refused_call_does_not_run(
        "ExecCommand",
        |ws| json!({ "cmd": format!("echo x > \"{}\"", marker(ws).display()) }),
        marker,
    )
    .await;
}

#[tokio::test]
async fn t2_refused_write_does_not_run() {
    assert_refused_call_does_not_run(
        "Write",
        |ws| json!({ "file_path": refused_file(ws), "content": "x" }),
        refused_file,
    )
    .await;
}

// ── T5: the list survives a rebuild ──────────────────────────────────────

#[tokio::test]
async fn t5a_list_survives_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let stub = ProviderStub::start().await;
    let conv;
    {
        let mut app = start_app(dir.path(), true).await;
        let provider_id = app.provider(&stub).await;
        conv = app
            .aionrs_conversation(
                &provider_id,
                &dir.path().join("ws"),
                json!({ "allowed_tools": ["Read", "Grep"] }),
            )
            .await;
        stub.push(Reply::text("first", None));
        app.turn(&conv, "first").await;
        assert_eq!(requests(&stub, 1).await[0].tool_names(), names(&["Read", "Grep"]));
        app.kill_agent(&conv).await;
    }

    // A second app on the same database file and data folder.
    let mut restarted = start_app(dir.path(), false).await;
    stub.push(Reply::text("second", None));
    restarted.turn(&conv, "second").await;

    let requests = requests(&stub, 2).await;
    assert_eq!(requests[1].tool_names(), names(&["Read", "Grep"]), "after the restart");
    assert!(
        requests[1].body["messages"].to_string().contains("first"),
        "the rebuilt agent resumed the saved session"
    );
}

#[tokio::test]
async fn t5b_list_survives_a_model_change() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read", "Grep"] }),
        )
        .await;
    stub.push(Reply::text("first", None));
    app.turn(&conv, "first").await;
    assert_eq!(requests(&stub, 1).await[0].tool_names(), names(&["Read", "Grep"]));

    let other_stub = ProviderStub::start().await;
    let other_provider = app.provider(&other_stub).await;
    let (status, patched) = app
        .call(
            "PATCH",
            &format!("/api/conversations/{conv}"),
            json!({ "model": { "provider_id": other_provider, "model": MODEL } }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "model change: {patched}");
    other_stub.push(Reply::text("second", None));
    app.turn(&conv, "second").await;

    requests(&stub, 1).await;
    assert_eq!(
        requests(&other_stub, 1).await[0].tool_names(),
        names(&["Read", "Grep"]),
        "after the model change"
    );
}

// ── T6: the list cannot be changed afterwards ────────────────────────────

#[tokio::test]
async fn t6_patch_with_the_key_is_refused_and_nothing_changes() {
    let dir = tempfile::tempdir().unwrap();
    let app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let limited = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("limited"),
            json!({ "allowed_tools": ["Read"] }),
        )
        .await;
    let unlimited = app
        .aionrs_conversation(&provider_id, &dir.path().join("unlimited"), json!({}))
        .await;

    for (conv, value) in [
        (&limited, json!(["ExecCommand"])),
        (&limited, Value::Null),
        (&unlimited, json!(["ExecCommand"])),
        (&unlimited, Value::Null),
    ] {
        let (status, body) = app
            .call(
                "PATCH",
                &format!("/api/conversations/{conv}"),
                json!({ "extra": { "allowed_tools": value } }),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "PATCH allowed_tools={value}: {body}");
        assert_eq!(
            body,
            json!({
                "success": false,
                "error": "extra.allowed_tools is immutable post-creation",
                "code": "BAD_REQUEST"
            })
        );
    }

    assert_eq!(app.stored_extra(&limited).await["allowed_tools"], json!(["Read"]));
    assert!(
        app.stored_extra(&unlimited).await.get("allowed_tools").is_none(),
        "a list appeared on a conversation created without one"
    );
    requests(&stub, 0).await;
}

// ── T8: bad input is refused at creation, each with its own error ────────

#[tokio::test]
async fn t8_bad_lists_are_refused_and_nothing_is_created() {
    let dir = tempfile::tempdir().unwrap();
    let app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let too_many: Vec<String> = (0..201).map(|i| format!("tool_{i}")).collect();
    let too_long = "a".repeat(129);

    let aionrs = |list: Value| {
        json!({
            "type": "aionrs",
            "name": "bad list",
            "model": { "provider_id": provider_id, "model": MODEL },
            "extra": { "workspace": ws.to_string_lossy(), "allowed_tools": list },
        })
    };
    let cases = [
        (
            aionrs(Value::Null),
            "extra.allowed_tools must be an array of strings, not null",
        ),
        (aionrs(json!("Read")), "extra.allowed_tools must be an array of strings"),
        (
            aionrs(json!(too_many)),
            "extra.allowed_tools has 201 names; at most 200 are allowed",
        ),
        (aionrs(json!([""])), "extra.allowed_tools entry 0 is empty"),
        (
            aionrs(json!([too_long])),
            "extra.allowed_tools entry 0 is longer than 128 characters",
        ),
        (
            aionrs(json!(["bad\u{7}name"])),
            "extra.allowed_tools entry 0 contains a control character",
        ),
        (
            json!({
                "type": "acp",
                "name": "not aionrs",
                "extra": { "workspace": ws.to_string_lossy(), "backend": "gemini", "allowed_tools": ["Read"] },
            }),
            "extra.allowed_tools is only accepted for aionrs conversations; this conversation is acp",
        ),
    ];

    for (body, message) in cases {
        let (status, response) = app.call("POST", "/api/conversations", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{message}: {response}");
        assert_eq!(
            response,
            json!({ "success": false, "error": message, "code": "BAD_REQUEST" })
        );
    }
    assert_eq!(
        app.conversation_count().await,
        0,
        "a refused request created a conversation"
    );
    requests(&stub, 0).await;
}

// ── T9: fail closed ──────────────────────────────────────────────────────

/// (a) A stored list of the wrong shape, written straight into the database:
/// the agent is not built, no request reaches the provider, and the failure
/// is visible in the conversation.
#[tokio::test]
async fn t9a_unreadable_stored_list_fails_the_build() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read"] }),
        )
        .await;
    sqlx::query("UPDATE conversations SET extra = json_set(extra, '$.allowed_tools', 'Read') WHERE id = ?")
        .bind(&conv)
        .execute(app.services.database.pool())
        .await
        .unwrap();
    stub.push(Reply::text("must not be asked", None));

    app.turn(&conv, "question").await;

    requests(&stub, 0).await;
    let (status, messages) = app
        .call("GET", &format!("/api/conversations/{conv}/messages"), Value::Null)
        .await;
    assert_eq!(status, StatusCode::OK);
    let failures: Vec<&Value> = messages["data"]["items"]
        .as_array()
        .expect("message items")
        .iter()
        .filter(|message| message["type"] == "tips" && message["status"] == "error")
        .collect();
    assert_eq!(failures.len(), 1, "one failure tip: {messages}");
    assert_eq!(failures[0]["content"]["source"], "send_failed", "{}", failures[0]);
}

/// (b) A wrong type in another key at creation: the typed parse falls back to
/// defaults, but the list still applies.
#[tokio::test]
async fn t9b_bad_other_key_at_creation_keeps_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read"], "max_turns": "x" }),
        )
        .await;

    stub.push(Reply::text("answer", None));
    app.turn(&conv, "question").await;

    assert_eq!(requests(&stub, 1).await[0].tool_names(), names(&["Read"]));
}

/// (c) A wrong type in another key given later by PATCH, then a rebuild: the
/// list still applies.
#[tokio::test]
async fn t9c_bad_other_key_by_patch_keeps_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read"] }),
        )
        .await;
    stub.push(Reply::text("first", None));
    app.turn(&conv, "first").await;
    assert_eq!(requests(&stub, 1).await[0].tool_names(), names(&["Read"]));

    let (status, patched) = app
        .call(
            "PATCH",
            &format!("/api/conversations/{conv}"),
            json!({ "extra": { "max_turns": "x" } }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "PATCH max_turns: {patched}");
    app.kill_agent(&conv).await;
    stub.push(Reply::text("second", None));
    app.turn(&conv, "second").await;

    assert_eq!(requests(&stub, 2).await[1].tool_names(), names(&["Read"]));
}
