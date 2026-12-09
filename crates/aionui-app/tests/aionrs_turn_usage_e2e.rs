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

use aionui_ai_agent::AgentInstance;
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
use common::team_harness::{LiveTeam, TeamAgentSpec, wait_for_request_containing, wait_until_quiet};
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
        self.aionrs_conversation_with(json!({})).await
    }

    /// An aionrs conversation with `extra` merged into the default extra.
    async fn aionrs_conversation_with(&self, extra: Value) -> String {
        std::fs::create_dir_all(self.workspace()).unwrap();
        // yolo: the Read calls of these tests run without an approval.
        let mut full_extra = json!({ "workspace": self.workspace().to_string_lossy(), "session_mode": "yolo" });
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
                    "name": "usage",
                    "model": { "provider_id": self.provider_id, "model": MODEL },
                    "extra": full_extra,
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
    // Held until the end, so the new agent cannot reuse this one's address.
    let old_agent = rig
        .services
        .worker_task_manager
        .get_task(&conv)
        .expect("the agent of turn 1");
    rig.services
        .worker_task_manager
        .kill_and_wait(&conv, Some(aionui_common::AgentKillReason::UserCancelTimeout))
        .await;
    assert!(
        rig.services.worker_task_manager.get_task(&conv).is_none(),
        "the killed agent is gone"
    );
    rig.stub.push(Reply::text("second answer", Some(usage(10, 3, 0, 0))));
    let second = rig.send(&conv, "second question").await;

    assert_eq!(
        rig.completed(&conv, &second).await["total_usage"],
        totals(160, 10, 20, 30)
    );
    let new_agent = rig
        .services
        .worker_task_manager
        .get_task(&conv)
        .expect("the agent of turn 2");
    match (&old_agent, &new_agent) {
        (AgentInstance::Aionrs(old), AgentInstance::Aionrs(new)) => {
            assert!(!Arc::ptr_eq(old, new), "turn 2 ran on the agent of turn 1");
        }
        _ => panic!("both turns must run on aionrs agents"),
    }
    // The rebuilt agent resumed the saved session: its request carries turn 1.
    let requests = rig.stub.requests().await;
    assert_eq!(requests.len(), 2);
    assert!(requests[1].body["messages"].to_string().contains("first question"));
}

/// The last message of each request, shortened, for failure messages.
async fn describe_requests(stub: &ProviderStub) -> Vec<String> {
    stub.requests()
        .await
        .iter()
        .map(|request| {
            let last = request.body["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .map(Value::to_string)
                .unwrap_or_default();
            last.chars().take(300).collect()
        })
        .collect()
}

/// Run one turn that aionrs ends by sending an error frame from its own sink
/// and then returning `Ok` with its totals, so AionCore stores a figure for
/// it. The relay ends the turn on the error frame, so `turn.completed` must
/// carry no figure. Then a normal turn: its totals hold the stopped turn's
/// finished provider calls.
async fn assert_error_then_ok_turn_has_no_figure(rig: &mut Rig, conv: &str, calls: usize, next_totals: Value) {
    let stopped = rig.send(conv, "go").await;
    let stopped_event = rig.completed(conv, &stopped).await;
    assert!(
        stopped_event.get("total_usage").is_none(),
        "a turn that ended on an error frame carried a figure: {stopped_event}"
    );
    assert_eq!(
        rig.stub.requests().await.len(),
        calls,
        "provider calls of the stopped turn: {:#?}",
        describe_requests(&rig.stub).await
    );

    // The stopped run still sends its own Finish after the error frame; let it
    // land before the next turn subscribes.
    tokio::time::sleep(Duration::from_millis(500)).await;
    rig.stub.push(Reply::text("done", Some(usage(10, 2, 0, 0))));
    let next = rig.send(conv, "answer now").await;

    assert_eq!(rig.completed(conv, &next).await["total_usage"], next_totals);
    assert_eq!(rig.stub.requests().await.len(), calls + 1);
}

/// Turn budget reached at the top of the run loop (aionrs `engine.rs:515-527`
/// at 8e61a90): an empty answer is retried once (`turn.rs:22-31, 211-217`),
/// and with `max_turns: 1` the retry meets the budget, so aionrs sends
/// "Stopped after reaching the turn budget…" as an error and returns `Ok`.
#[tokio::test]
async fn turn_stopped_at_the_turn_budget_has_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation_with(json!({ "max_turns": 1 })).await;

    rig.stub.push(Reply::text("", Some(usage(50, 5, 0, 0))));

    assert_error_then_ok_turn_has_no_figure(&mut rig, &conv, 1, totals(60, 7, 0, 0)).await;
}

/// Turn budget reached after a tool round: aionrs asks once more without
/// tools (`turn.rs:297-298`, `engine.rs:633-637`); an empty answer to that
/// makes it send a fallback error and return `Ok` (`engine.rs:898-957`).
#[tokio::test]
async fn turn_whose_budget_finalization_fails_has_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation_with(json!({ "max_turns": 1 })).await;
    let note = rig.workspace().join("note.txt");
    std::fs::write(&note, "hello").unwrap();

    rig.stub.push(Reply::tool_use(
        "call-1",
        "Read",
        json!({ "file_path": note }),
        Some(usage(50, 5, 0, 0)),
    ));
    rig.stub.push(Reply::text("", Some(usage(20, 2, 0, 0))));

    assert_error_then_ok_turn_has_no_figure(&mut rig, &conv, 2, totals(80, 9, 0, 0)).await;
}

/// A turn that never starts (its provider is gone, so the agent cannot be
/// built) carries no figure, even on a conversation that has totals.
#[tokio::test]
async fn turn_that_never_starts_has_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;
    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 0, 0))));
    let first = rig.send(&conv, "first question").await;
    assert_eq!(rig.completed(&conv, &first).await["total_usage"], totals(100, 7, 0, 0));

    let (status, deleted) = rig
        .call("DELETE", &format!("/api/providers/{}", rig.provider_id), Value::Null)
        .await;
    assert!(status.is_success(), "delete provider: {deleted}");
    rig.services
        .worker_task_manager
        .kill_and_wait(&conv, Some(aionui_common::AgentKillReason::UserCancelTimeout))
        .await;
    let never = rig.send(&conv, "second question").await;

    let event = rig.completed(&conv, &never).await;
    assert!(
        event.get("total_usage").is_none(),
        "a turn that never started carried a figure: {event}"
    );
    assert_eq!(
        rig.stub.requests().await.len(),
        1,
        "no provider call for a turn that never started"
    );
}

/// A turn that is only a local slash command (`/help` runs inside aionrs)
/// returns all-zero totals, so it carries no figure, even on a conversation
/// that has totals.
#[tokio::test]
async fn local_command_turn_has_no_figure() {
    let mut rig = rig().await;
    let conv = rig.aionrs_conversation().await;
    rig.stub.push(Reply::text("first answer", Some(usage(100, 7, 0, 0))));
    let first = rig.send(&conv, "first question").await;
    assert_eq!(rig.completed(&conv, &first).await["total_usage"], totals(100, 7, 0, 0));

    let help = rig.send(&conv, "/help").await;

    let event = rig.completed(&conv, &help).await;
    assert!(
        event.get("total_usage").is_none(),
        "a local command carried a figure: {event}"
    );
    assert_eq!(rig.stub.requests().await.len(), 1, "a local command calls no provider");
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
    let (bob_token, bob_csrf) = setup_and_login(&mut rig.app, &rig.services, "bob", "StrongP@ss2").await;
    let addr = serve(&rig).await;
    let owner_frames = ws_recorder(addr, &rig.token).await;
    let bob_frames = ws_recorder(addr, &bob_token).await;
    let conv = rig.aionrs_conversation().await;

    rig.stub.push(Reply::text("answer", Some(usage(100, 7, 0, 0))));
    let turn = rig.send(&conv, "question").await;
    rig.completed(&conv, &turn).await;

    // Positive control: bob's socket does receive his own conversation's
    // frames, so "bob got nothing" below is about isolation, not a dead socket.
    let bob_stub = ProviderStub::start().await;
    let bob_provider = seed_anthropic_provider(&rig.app, &bob_token, &bob_csrf, &bob_stub, &[MODEL]).await;
    let bob_workspace = rig.dir.path().join("bob-workspace");
    std::fs::create_dir_all(&bob_workspace).unwrap();
    let bob_call = |method: &str, uri: String, body: Value| json_with_token(method, &uri, body, &bob_token, &bob_csrf);
    let created = body_json(
        rig.app
            .clone()
            .oneshot(bob_call(
                "POST",
                "/api/conversations".to_owned(),
                json!({
                    "type": "aionrs",
                    "name": "bob",
                    "model": { "provider_id": bob_provider, "model": MODEL },
                    "extra": { "workspace": bob_workspace.to_string_lossy() },
                }),
            ))
            .await
            .unwrap(),
    )
    .await;
    let bob_conv = created["data"]["id"].as_str().expect("bob's conversation").to_owned();
    bob_stub.push(Reply::text("bob's answer", Some(usage(20, 2, 0, 0))));
    let response = rig
        .app
        .clone()
        .oneshot(bob_call(
            "POST",
            format!("/api/conversations/{bob_conv}/messages"),
            json!({ "content": "bob's question" }),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED, "bob's send");
    wait_for_turn_completed(&mut rig.events, &bob_conv, TURN_TIMEOUT).await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    let completed_of = |frames: &Arc<Mutex<Vec<Value>>>, conversation_id: &str| -> Vec<Value> {
        frames_of(frames, conversation_id)
            .into_iter()
            .filter(|frame| frame["name"] == "turn.completed")
            .collect()
    };
    let delivered = completed_of(&owner_frames, &conv);
    assert_eq!(delivered.len(), 1, "owner frames: {delivered:?}");
    assert_eq!(delivered[0]["data"]["total_usage"], totals(100, 7, 0, 0));
    let bob_own = completed_of(&bob_frames, &bob_conv);
    assert_eq!(bob_own.len(), 1, "bob's own turn.completed: {bob_own:?}");
    assert_eq!(bob_own[0]["data"]["total_usage"], totals(20, 2, 0, 0));

    let leaked_to_bob = frames_of(&bob_frames, &conv);
    assert!(
        leaked_to_bob.is_empty(),
        "bob received frames of the owner's conversation: {leaked_to_bob:?}"
    );
    let leaked_to_owner = frames_of(&owner_frames, &bob_conv);
    assert!(
        leaked_to_owner.is_empty(),
        "the owner received frames of bob's conversation: {leaked_to_owner:?}"
    );
}

// ── SPEC test 6: a team member's turn ────────────────────────────────────

const TEAM_TIMEOUT: Duration = Duration::from_secs(180);
const MEMBER_DELAY: Duration = Duration::from_millis(1500);
const QUIET: Duration = Duration::from_secs(4);

/// Record every `turn.completed` payload from `events` as it arrives, so a
/// busy bus cannot drop one before the test reads it.
fn record_turn_completions(mut events: broadcast::Receiver<WebSocketMessage<Value>>) -> Arc<Mutex<Vec<Value>>> {
    let completions: Arc<Mutex<Vec<Value>>> = Arc::default();
    let recorded = completions.clone();
    tokio::spawn(async move {
        loop {
            match events.recv().await {
                Ok(event) if event.name == "turn.completed" => recorded.lock().unwrap().push(event.data),
                Ok(_) => {}
                // Kept as a marker the test asserts on: a panic here would
                // not fail the test.
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    recorded.lock().unwrap().push(json!({ "lagged": skipped }));
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    completions
}

fn completions_of(completions: &Arc<Mutex<Vec<Value>>>, conversation_id: &str) -> Vec<Value> {
    completions
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event["conversation_id"] == conversation_id)
        .cloned()
        .collect()
}

/// A team member's turn carries the totals of the member's own conversation,
/// not the lead's. The lead messages the member through the real team bridge;
/// the two agents have their own provider stubs with different counts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn team_member_turn_carries_its_own_totals() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead"), TeamAgentSpec::teammate("Member")]).await;
    let lead = team.agent("Lead");
    let member = team.agent("Member");
    let completions = record_turn_completions(team.services.event_bus.subscribe());

    lead.stub.push(Reply::tool_use(
        "call_ping",
        "team_send_message",
        json!({ "to": member.slot_id, "message": "ping-from-lead" }),
        Some(usage(100, 10, 0, 0)),
    ));
    lead.stub.push(Reply::text("lead done", Some(usage(5, 1, 0, 0))));
    // Delayed so the lead's turn ends before the member's does.
    member
        .stub
        .push(Reply::text("member done", Some(usage(30, 3, 0, 0))).with_delay(MEMBER_DELAY));
    for _ in 0..6 {
        lead.stub.push(Reply::text("lead done", None));
        member.stub.push(Reply::text("member done", None));
    }

    team.start_session().await;
    team.send_to_lead("start").await;
    wait_for_request_containing(&member.stub, "ping-from-lead", TEAM_TIMEOUT).await;
    wait_until_quiet(&[&lead.stub, &member.stub], QUIET, TEAM_TIMEOUT).await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    let member_requests = member.stub.requests().await.len();
    let lead_requests = lead.stub.requests().await.len();
    let lagged: Vec<Value> = completions
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.get("lagged").is_some())
        .cloned()
        .collect();
    assert!(lagged.is_empty(), "the event bus dropped events: {lagged:?}");
    let member_events = completions_of(&completions, &member.conversation_id);
    let lead_events = completions_of(&completions, &lead.conversation_id);
    assert_eq!(member_requests, 1, "member requests");
    assert_eq!(member_events.len(), 1, "member turn.completed: {member_events:?}");
    assert_eq!(member_events[0]["total_usage"], totals(30, 3, 0, 0));
    // Lead: the user's message (a tool call, then text after its result), and
    // the team's settle wake after the member's turn (aionui-team
    // event_loop.rs:384-391), answered with text and no usage, so the lead's
    // totals stay as they were.
    assert_eq!(
        lead_requests,
        3,
        "lead requests: {:#?}",
        describe_requests(&lead.stub).await
    );
    assert_eq!(lead_events.len(), 2, "lead turn.completed: {lead_events:?}");
    for event in &lead_events {
        assert_eq!(
            event["total_usage"],
            totals(105, 11, 0, 0),
            "lead totals ({lead_requests} lead requests): {lead_events:?}"
        );
    }

    team.stop().await;
}
