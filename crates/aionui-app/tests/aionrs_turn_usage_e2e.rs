//! `turn.completed.total_usage` for aionrs conversations, end to end: the
//! real app, the real in-process aionrs engine, and the provider stub in place
//! of the model. Totals are the engine's own running totals; on the Anthropic
//! wire the engine counts cache tokens inside `input_tokens`.
//!
//! That no other frame or event changes is `turn_events_unchanged_e2e.rs`.

mod common;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aionui_api_types::WebSocketMessage;
use aionui_app::AppServices;
use axum::http::StatusCode;
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::broadcast;
use tokio_tungstenite::tungstenite;
use tower::ServiceExt;

use common::provider_stub::{ProviderStub, Reply, Usage, seed_anthropic_provider, wait_for_turn_completed};
use common::{body_json, build_app_in, get_with_token, json_with_token, setup_and_login};

const MODEL: &str = "stub-model";
const TURN_TIMEOUT: Duration = Duration::from_secs(60);

struct Rig {
    app: axum::Router,
    services: AppServices,
    token: String,
    csrf: String,
    stub: ProviderStub,
    provider_id: String,
    /// Subscribed before any message is sent, so no event is missed.
    events: broadcast::Receiver<WebSocketMessage<Value>>,
    dir: tempfile::TempDir,
}

async fn rig() -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;
    let stub = ProviderStub::start().await;
    let provider_id = seed_anthropic_provider(&app, &token, &csrf, &stub, &[MODEL]).await;
    let events = services.event_bus.subscribe();
    Rig {
        app,
        services,
        token,
        csrf,
        stub,
        provider_id,
        events,
        dir,
    }
}

impl Rig {
    fn workspace(&self) -> PathBuf {
        self.dir.path().join("workspace")
    }

    async fn call(&self, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
        let request = if method == "GET" {
            get_with_token(uri, &self.token)
        } else {
            json_with_token(method, uri, body, &self.token, &self.csrf)
        };
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        (status, body_json(response).await)
    }

    async fn aionrs_conversation(&self) -> String {
        std::fs::create_dir_all(self.workspace()).unwrap();
        let (status, created) = self
            .call(
                "POST",
                "/api/conversations",
                json!({
                    "type": "aionrs",
                    "name": "usage",
                    "model": { "provider_id": self.provider_id, "model": MODEL },
                    // yolo: the Read call of the failed-call test runs without an approval.
                    "extra": { "workspace": self.workspace().to_string_lossy(), "session_mode": "yolo" },
                }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "create aionrs conversation: {created}");
        created["data"]["id"].as_str().expect("conversation id").to_owned()
    }

    /// Send one message; returns the turn id the server opened for it.
    async fn send(&self, conversation_id: &str, content: &str) -> String {
        let (status, sent) = self
            .call(
                "POST",
                &format!("/api/conversations/{conversation_id}/messages"),
                json!({ "content": content }),
            )
            .await;
        assert_eq!(status, StatusCode::ACCEPTED, "send message: {sent}");
        sent["data"]["turn_id"].as_str().expect("turn id").to_owned()
    }

    /// The next `turn.completed` of `conversation_id`; it must be `turn_id`'s.
    async fn completed(&mut self, conversation_id: &str, turn_id: &str) -> Value {
        let event = wait_for_turn_completed(&mut self.events, conversation_id, TURN_TIMEOUT).await;
        assert_eq!(event["turn_id"], turn_id, "turn.completed of another turn: {event}");
        event
    }
}

fn usage(input: u64, output: u64, cache_creation: u64, cache_read: u64) -> Usage {
    Usage {
        input,
        output,
        cache_creation,
        cache_read,
    }
}

fn totals(input: u64, output: u64, cache_creation: u64, cache_read: u64) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "cache_creation_tokens": cache_creation,
        "cache_read_tokens": cache_read,
    })
}

#[tokio::test]
async fn total_usage_holds_the_counts_of_the_turn() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 20, 30))));
    let turn = rig.send(&conv, "first question").await;

    // input_tokens = 100 + 20 + 30: the engine counts cache tokens inside input.
    assert_eq!(rig.completed(&conv, &turn).await["total_usage"], totals(150, 7, 20, 30));
}

#[tokio::test]
async fn total_usage_adds_up_over_two_turns() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 20, 30))));
    let first = rig.send(&conv, "first question").await;
    rig.completed(&conv, &first).await;
    rig.stub.push(Reply::text("second answer", Some(usage(10, 3, 0, 0))));
    let second = rig.send(&conv, "second question").await;

    assert_eq!(
        rig.completed(&conv, &second).await["total_usage"],
        totals(160, 10, 20, 30)
    );
}

#[tokio::test]
async fn total_usage_goes_on_after_the_agent_is_rebuilt() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 20, 30))));
    let first = rig.send(&conv, "first question").await;
    rig.completed(&conv, &first).await;
    rig.services
        .worker_task_manager
        .kill_and_wait(&conv, Some(aionui_common::AgentKillReason::UserCancelTimeout))
        .await;
    rig.stub.push(Reply::text("second answer", Some(usage(10, 3, 0, 0))));
    let second = rig.send(&conv, "second question").await;

    assert_eq!(
        rig.completed(&conv, &second).await["total_usage"],
        totals(160, 10, 20, 30)
    );
    // The rebuilt agent resumed the saved session: its request carries turn 1.
    let requests = rig.stub.requests().await;
    assert_eq!(requests.len(), 2);
    assert!(requests[1].body["messages"].to_string().contains("first question"));
}

#[tokio::test]
async fn failed_turn_has_no_figure_and_its_finished_call_counts_later() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;
    let note = rig.workspace().join("note.txt");
    std::fs::write(&note, "hello").unwrap();

    rig.stub.push(Reply::tool_use(
        "call-1",
        "Read",
        json!({ "file_path": note }),
        Some(usage(50, 5, 0, 0)),
    ));
    rig.stub.push(Reply::http_error(
        400,
        json!({ "type": "error", "error": { "type": "invalid_request_error", "message": "stub failure" } }),
    ));
    let failed = rig.send(&conv, "read the note").await;
    let failed_event = rig.completed(&conv, &failed).await;
    assert!(
        failed_event.get("total_usage").is_none(),
        "failed turn carried a figure: {failed_event}"
    );

    rig.stub.push(Reply::text("done", Some(usage(10, 2, 0, 0))));
    let next = rig.send(&conv, "try again").await;

    // Call 1 of the failed turn is counted, the failed call is not.
    assert_eq!(rig.completed(&conv, &next).await["total_usage"], totals(60, 7, 0, 0));
    assert_eq!(
        rig.stub.requests().await.len(),
        3,
        "the failed call must not be retried"
    );
}

#[tokio::test]
async fn no_provider_usage_means_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("answer", None));
    let turn = rig.send(&conv, "question").await;

    let event = rig.completed(&conv, &turn).await;
    assert!(event.get("total_usage").is_none(), "unexpected figure: {event}");
}

#[tokio::test]
async fn cancelled_turn_has_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;

    rig.stub
        .push(Reply::text("too late", Some(usage(100, 7, 0, 0))).with_delay(Duration::from_secs(10)));
    let cancelled = rig.send(&conv, "slow question").await;
    rig.stub.wait_for_requests(1, TURN_TIMEOUT).await;
    let (status, body) = rig
        .call(
            "POST",
            &format!("/api/conversations/{conv}/cancel"),
            json!({ "turn_id": cancelled }),
        )
        .await;
    assert!(status.is_success(), "cancel: {body}");
    let event = rig.completed(&conv, &cancelled).await;
    assert!(
        event.get("total_usage").is_none(),
        "cancelled turn carried a figure: {event}"
    );

    rig.stub.push(Reply::text("answer", Some(usage(10, 3, 0, 0))));
    let next = rig.send(&conv, "question").await;
    // The cancelled call never ended, so it is in no total.
    assert_eq!(rig.completed(&conv, &next).await["total_usage"], totals(10, 3, 0, 0));
}

#[tokio::test]
async fn fork_starts_from_the_parents_totals() {
    let mut rig = rig().await;
    let parent = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 20, 30))));
    let first = rig.send(&parent, "first question").await;
    rig.completed(&parent, &first).await;
    let (_, messages) = rig
        .call("GET", &format!("/api/conversations/{parent}/messages"), Value::Null)
        .await;
    let last_message = messages["data"]["items"]
        .as_array()
        .and_then(|items| items.last())
        .expect("parent has messages")["id"]
        .clone();
    let (status, forked) = rig
        .call(
            "POST",
            &format!("/api/conversations/{parent}/fork"),
            json!({ "message_id": last_message }),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "fork: {forked}");
    let fork = forked["data"]["id"].as_str().expect("fork id").to_owned();

    rig.stub.push(Reply::text("fork answer", Some(usage(10, 3, 0, 0))));
    let turn = rig.send(&fork, "fork question").await;

    assert_eq!(
        rig.completed(&fork, &turn).await["total_usage"],
        totals(160, 10, 20, 30)
    );
}

/// Serve the rig's router on loopback so real WebSocket clients can connect.
async fn serve(rig: &Rig) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = rig.app.clone();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    addr
}

/// Record every WebSocket frame delivered to `token`'s user.
async fn ws_recorder(addr: SocketAddr, token: &str) -> Arc<Mutex<Vec<Value>>> {
    let request = tungstenite::http::Request::builder()
        .uri(format!("ws://{addr}/ws"))
        .header("Host", addr.to_string())
        .header("Connection", "Upgrade")
        .header("Upgrade", "websocket")
        .header("Sec-WebSocket-Version", "13")
        .header("Sec-WebSocket-Key", tungstenite::handshake::client::generate_key())
        .header("Authorization", format!("Bearer {token}"))
        .body(())
        .unwrap();
    let (ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    let (_sink, mut stream) = ws.split();
    let frames: Arc<Mutex<Vec<Value>>> = Arc::default();
    let recorded = frames.clone();
    tokio::spawn(async move {
        while let Some(Ok(tungstenite::Message::Text(text))) = stream.next().await {
            if let Ok(frame) = serde_json::from_str::<Value>(&text) {
                recorded.lock().unwrap().push(frame);
            }
        }
    });
    frames
}

fn frames_of(frames: &Arc<Mutex<Vec<Value>>>, conversation_id: &str) -> Vec<Value> {
    frames
        .lock()
        .unwrap()
        .iter()
        .filter(|frame| frame["data"]["conversation_id"] == conversation_id)
        .cloned()
        .collect()
}

#[tokio::test]
async fn turn_completed_reaches_only_the_owner() {
    let mut rig = rig().await;
    let (bob_token, _) = setup_and_login(&mut rig.app, &rig.services, "bob", "StrongP@ss2").await;
    let addr = serve(&rig).await;
    let owner_frames = ws_recorder(addr, &rig.token).await;
    let bob_frames = ws_recorder(addr, &bob_token).await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("answer", Some(usage(100, 7, 0, 0))));
    let turn = rig.send(&conv, "question").await;
    rig.completed(&conv, &turn).await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    let delivered: Vec<Value> = frames_of(&owner_frames, &conv)
        .into_iter()
        .filter(|frame| frame["name"] == "turn.completed")
        .collect();
    assert_eq!(delivered.len(), 1, "owner frames: {delivered:?}");
    assert_eq!(delivered[0]["data"]["total_usage"], totals(100, 7, 0, 0));
    let leaked = frames_of(&bob_frames, &conv);
    assert!(
        leaked.is_empty(),
        "another user received frames of this conversation: {leaked:?}"
    );
}
