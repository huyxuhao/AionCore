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
    // aionrs marks the LAST tool of each request for prompt caching
    // (aion-providers/src/projector.rs:130-135 at 8e61a90), so the marker
    // moves with the list; compare the definitions without it.
    let golden = no_list_golden();
    for name in ["Read", "Grep"] {
        let expected = golden
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap_or_else(|| panic!("{name} is in the no-list golden"));
        let actual = sent.tool_def(name).unwrap_or_else(|| panic!("{name} was sent"));
        assert_eq!(
            without_cache_control(&actual),
            without_cache_control(expected),
            "definition of {name}"
        );
    }
    let sent_tools = sent.tools();
    let marked: Vec<&Value> = sent_tools
        .iter()
        .filter(|tool| tool.get("cache_control").is_some())
        .map(|tool| &tool["name"])
        .collect();
    assert_eq!(
        marked,
        vec![&sent_tools.last().expect("tools were sent")["name"]],
        "exactly the last tool carries the cache marker, as in the golden"
    );
}

fn without_cache_control(tool: &Value) -> Value {
    let mut tool = tool.clone();
    if let Some(object) = tool.as_object_mut() {
        object.remove("cache_control");
    }
    tool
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
        stub.push(Reply::text("answer one", None));
        app.turn(&conv, "question-before-restart").await;
        assert_eq!(requests(&stub, 1).await[0].tool_names(), names(&["Read", "Grep"]));
        app.kill_agent(&conv).await;
    }

    // A second app on the same database file and data folder.
    let mut restarted = start_app(dir.path(), false).await;
    stub.push(Reply::text("answer two", None));
    restarted.turn(&conv, "question-after-restart").await;

    let requests = requests(&stub, 2).await;
    assert_eq!(requests[1].tool_names(), names(&["Read", "Grep"]), "after the restart");
    assert!(
        requests[1].body["messages"]
            .to_string()
            .contains("question-before-restart"),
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

    let aionrs = |list: Value| aionrs_create_body(&provider_id, &ws, list);
    let cases = [
        (
            aionrs(Value::Null),
            "extra.allowed_tools must be an array of strings, not null",
        ),
        (aionrs(json!("Read")), "extra.allowed_tools must be an array of strings"),
        (
            aionrs(json!(["Read", 5])),
            "extra.allowed_tools entry 1 is not a string",
        ),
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

fn aionrs_create_body(provider_id: &str, workspace: &Path, list: Value) -> Value {
    json!({
        "type": "aionrs",
        "name": "list",
        "model": { "provider_id": provider_id, "model": MODEL },
        "extra": { "workspace": workspace.to_string_lossy(), "allowed_tools": list },
    })
}

/// The limits themselves are allowed: 200 names, and a name of exactly 128
/// characters, are accepted and stored as sent.
#[tokio::test]
async fn t8_lists_at_the_limits_are_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let most_names: Vec<String> = (0..200).map(|i| format!("tool_{i}")).collect();
    let longest_name = "a".repeat(128);

    for list in [json!(most_names), json!([longest_name])] {
        let body = aionrs_create_body(&provider_id, &ws, list.clone());
        let (status, created) = app.call("POST", "/api/conversations", body).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "a list at the limit was refused: {created}"
        );
        assert_eq!(created["data"]["extra"]["allowed_tools"], list);
    }
    assert_eq!(app.conversation_count().await, 2);
    requests(&stub, 0).await;
}

// ── T9: fail closed ──────────────────────────────────────────────────────

/// Write `sql_value` (an SQLite JSON expression) as the stored
/// `extra.allowed_tools`, straight into the database.
async fn store_list_directly(app: &App, conversation_id: &str, sql_value: &str) {
    let statement =
        format!("UPDATE conversations SET extra = json_set(extra, '$.allowed_tools', {sql_value}) WHERE id = ?");
    sqlx::query(&statement)
        .bind(conversation_id)
        .execute(app.services.database.pool())
        .await
        .unwrap();
}

async fn failure_tips(app: &App, conversation_id: &str) -> Vec<Value> {
    let (status, messages) = app
        .call(
            "GET",
            &format!("/api/conversations/{conversation_id}/messages"),
            Value::Null,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    messages["data"]["items"]
        .as_array()
        .expect("message items")
        .iter()
        .filter(|message| message["type"] == "tips" && message["status"] == "error")
        .cloned()
        .collect()
}

/// (a) A stored list of the wrong shape, written straight into the database:
/// the agent is not built, no request reaches the provider, and the failure
/// is visible in the conversation. Control: a valid list written the same way
/// builds and asks the provider once, so the failure is the bad list's.
#[tokio::test]
async fn t9a_unreadable_stored_list_fails_the_build() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;

    let control_stub = ProviderStub::start().await;
    let control_provider = app.provider(&control_stub).await;
    let control = app
        .aionrs_conversation(
            &control_provider,
            &dir.path().join("control"),
            json!({ "allowed_tools": ["Read"] }),
        )
        .await;
    store_list_directly(&app, &control, r#"json('["Read"]')"#).await;
    control_stub.push(Reply::text("control answer", None));
    app.turn(&control, "question").await;
    requests(&control_stub, 1).await;
    assert!(failure_tips(&app, &control).await.is_empty(), "control: no failure");

    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read"] }),
        )
        .await;
    store_list_directly(&app, &conv, "'Read'").await;
    stub.push(Reply::text("must not be asked", None));
    app.turn(&conv, "question").await;

    requests(&stub, 0).await;
    let failures = failure_tips(&app, &conv).await;
    assert_eq!(failures.len(), 1, "one failure tip: {failures:?}");
    assert_eq!(failures[0]["content"]["source"], "send_failed", "{}", failures[0]);
}

/// Put into `extra.system_prompt` next to the list. It reaches the model only
/// when the typed parse of `extra` succeeds; the fall-back to defaults drops
/// it. So its absence shows that the fall-back really happened.
const TYPED_KEY_MARKER: &str = "typed-extra-marker-7f3a";

fn system_has_marker(request: &RecordedRequest) -> bool {
    request.body["system"].to_string().contains(TYPED_KEY_MARKER)
}

/// (b) A wrong type in another key at creation: the typed parse falls back to
/// defaults (the marker in another typed key is dropped), but the list still
/// applies. Control: the same extra without the bad key keeps the marker.
#[tokio::test]
async fn t9b_bad_other_key_at_creation_keeps_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;

    let control = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("control"),
            json!({ "allowed_tools": ["Read"], "system_prompt": TYPED_KEY_MARKER }),
        )
        .await;
    stub.push(Reply::text("control answer", None));
    app.turn(&control, "question").await;
    assert!(
        system_has_marker(&requests(&stub, 1).await[0]),
        "control: the typed key reaches the model"
    );

    let conv = app
        .aionrs_conversation(
            &provider_id,
            &dir.path().join("ws"),
            json!({ "allowed_tools": ["Read"], "system_prompt": TYPED_KEY_MARKER, "max_turns": "x" }),
        )
        .await;
    stub.push(Reply::text("answer", None));
    app.turn(&conv, "question").await;

    let sent = &requests(&stub, 2).await[1];
    assert!(!system_has_marker(sent), "the typed parse did not fall back");
    assert_eq!(sent.tool_names(), names(&["Read"]));
}

/// (c) A wrong type in another key given later by PATCH, then a rebuild: the
/// typed parse falls back (the marker disappears), and the list still applies.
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
            json!({ "allowed_tools": ["Read"], "system_prompt": TYPED_KEY_MARKER }),
        )
        .await;
    stub.push(Reply::text("first", None));
    app.turn(&conv, "first").await;
    let first = requests(&stub, 1).await.remove(0);
    assert!(system_has_marker(&first), "before the PATCH the typed key applies");
    assert_eq!(first.tool_names(), names(&["Read"]));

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

    let second = requests(&stub, 2).await.remove(1);
    assert!(!system_has_marker(&second), "the typed parse did not fall back");
    assert_eq!(second.tool_names(), names(&["Read"]));
}

// ── An empty list ────────────────────────────────────────────────────────

/// SPEC §4.1 point 1: a list, even an empty one, limits the agent. No tool is
/// offered (aionrs leaves out the `tools` key), and a call is refused.
#[tokio::test]
async fn t1_empty_list_offers_no_tool_and_refuses_calls() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let ws = dir.path().join("ws");
    let conv = app
        .aionrs_conversation(&provider_id, &ws, json!({ "allowed_tools": [] }))
        .await;
    let note = ws.join("note.txt");
    std::fs::write(&note, "hello").unwrap();

    let result = turn_with_tool_call(&mut app, &stub, &conv, "Read", json!({ "file_path": note })).await;

    let first = requests(&stub, 2).await.remove(0);
    assert!(
        first.body.get("tools").is_none(),
        "tools were offered: {:?}",
        first.tool_names()
    );
    assert_eq!(result["is_error"], true, "tool_result: {result}");
    assert_eq!(
        result["content"],
        refusal_text("Read").as_str(),
        "tool_result: {result}"
    );
}

// ── Approvals stay as they are ───────────────────────────────────────────

/// Pending approval requests of a conversation: `GET .../confirmations`
/// (aionui-conversation routes.rs:140, 443-454). aionrs raises one through
/// `BackendProtocolSink` (aionui-ai-agent capability/backend_protocol_sink.rs:65-82),
/// which stores the confirmation and broadcasts an `acp_permission` stream frame.
async fn confirmations(app: &App, conversation_id: &str) -> Vec<Value> {
    let (status, listed) = app
        .call(
            "GET",
            &format!("/api/conversations/{conversation_id}/confirmations"),
            Value::Null,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "list confirmations: {listed}");
    listed["data"].as_array().cloned().unwrap_or_default()
}

/// Script one ExecCommand call that writes `marker(ws)`, then a text answer,
/// and send the message. Returns the send response.
async fn send_exec_call(app: &App, stub: &ProviderStub, conv: &str, ws: &Path) -> Value {
    stub.push(Reply::tool_use(
        "call-1",
        "ExecCommand",
        json!({ "cmd": format!("echo x > \"{}\"", marker(ws).display()) }),
        None,
    ));
    stub.push(Reply::text("done", None));
    let (status, sent) = app
        .call(
            "POST",
            &format!("/api/conversations/{conv}/messages"),
            json!({ "content": "do it" }),
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "send: {sent}");
    sent
}

/// In a mode that asks before running a tool (`session_mode: default`): an
/// allowed tool still raises today's approval request; a tool outside the
/// list is refused without any approval being asked.
#[tokio::test]
async fn t11_refused_tool_asks_no_approval_and_allowed_tool_still_does() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_app(dir.path(), true).await;

    // Control: allowed, so the approval request is raised; approve it once.
    let control_stub = ProviderStub::start().await;
    let control_provider = app.provider(&control_stub).await;
    let control_ws = dir.path().join("control");
    let control = app
        .aionrs_conversation(
            &control_provider,
            &control_ws,
            json!({ "allowed_tools": ["ExecCommand"], "session_mode": "default" }),
        )
        .await;
    let sent = send_exec_call(&app, &control_stub, &control, &control_ws).await;
    let deadline = tokio::time::Instant::now() + TURN_TIMEOUT;
    let pending = loop {
        let pending = confirmations(&app, &control).await;
        if !pending.is_empty() {
            break pending;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "control: no approval request was raised"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert_eq!(pending.len(), 1, "control approvals: {pending:?}");
    assert_eq!(pending[0]["action"], "ExecCommand", "{}", pending[0]);
    let call_id = pending[0]["call_id"].as_str().expect("call_id").to_owned();
    let (status, confirmed) = app
        .call(
            "POST",
            &format!("/api/conversations/{control}/confirmations/{call_id}/confirm"),
            json!({ "msg_id": sent["data"]["msg_id"], "data": { "value": "proceed_once" } }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "confirm: {confirmed}");
    wait_for_turn_completed(&mut app.events, &control, TURN_TIMEOUT).await;
    assert!(marker(&control_ws).exists(), "control: the approved call did not run");
    requests(&control_stub, 2).await;

    // Limited: the same call, but the tool is not on the list.
    let stub = ProviderStub::start().await;
    let provider_id = app.provider(&stub).await;
    let ws = dir.path().join("limited");
    let conv = app
        .aionrs_conversation(
            &provider_id,
            &ws,
            json!({ "allowed_tools": ["Read"], "session_mode": "default" }),
        )
        .await;
    send_exec_call(&app, &stub, &conv, &ws).await;
    let deadline = tokio::time::Instant::now() + TURN_TIMEOUT;
    'turn: loop {
        let pending = confirmations(&app, &conv).await;
        assert!(
            pending.is_empty(),
            "an approval was asked for a refused tool: {pending:?}"
        );
        while let Ok(event) = app.events.try_recv() {
            if event.data["conversation_id"] != conv.as_str() {
                continue;
            }
            assert_ne!(
                event.data["type"], "acp_permission",
                "an approval frame was sent for a refused tool: {:?}",
                event.data
            );
            if event.name == "turn.completed" {
                break 'turn;
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the limited turn did not complete"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(!marker(&ws).exists(), "the refused call ran");
    let requests = requests(&stub, 2).await;
    let results = tool_results(&requests[1]);
    assert_eq!(results.len(), 1, "tool results: {results:?}");
    assert_eq!(results[0]["content"], refusal_text("ExecCommand").as_str());
}
