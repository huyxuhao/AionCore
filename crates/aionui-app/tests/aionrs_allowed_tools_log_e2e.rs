//! What an operator sees in the logs when an aionrs agent has a list of
//! allowed tools. A separate test binary, because it installs the
//! process-wide tracing subscriber.
//!
//! The capture uses the production filters: aionrs's log layer enables only
//! the `aion_*` targets at info (`aionui-app/src/bootstrap/tracing_init.rs`),
//! AionCore's own lines are read at info.

mod common;

use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{Value, json};
use tower::ServiceExt;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use common::provider_stub::{ProviderStub, Reply, seed_anthropic_provider, wait_for_turn_completed};
use common::{body_json, build_app_in, json_with_token, setup_and_login};

/// The aionrs log layer's filter at the default level (`build_aionrs_level`).
const AIONRS_LAYER_FILTER: &str = "aion_agent=info,aion_config=info,aion_compact=info,aion_mcp=info,\
                                   aion_providers=info,aion_protocol=info,aion_tools=info,aion_skills=info,aion_memory=info";

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Captured {
    type Writer = Captured;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

impl Captured {
    fn lines(&self) -> Vec<Value> {
        String::from_utf8_lossy(&self.0.lock().unwrap())
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }
}

fn capture() -> &'static Captured {
    static CAPTURED: OnceLock<Captured> = OnceLock::new();
    CAPTURED.get_or_init(|| {
        let captured = Captured::default();
        let aionrs_layer = tracing_subscriber::fmt::layer()
            .json()
            .with_writer(captured.clone())
            .with_filter(EnvFilter::new(AIONRS_LAYER_FILTER));
        let core_layer = tracing_subscriber::fmt::layer()
            .json()
            .with_writer(captured.clone())
            .with_filter(EnvFilter::new("aionui_ai_agent=info"));
        tracing_subscriber::registry()
            .with(aionrs_layer)
            .with(core_layer)
            .init();
        captured
    })
}

fn message(line: &Value) -> &str {
    line["fields"]["message"].as_str().unwrap_or_default()
}

/// The conversation id of the span the line was written in, if any.
fn span_conversation_id(line: &Value) -> Option<&str> {
    line["spans"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(std::iter::once(&line["span"]))
        .find_map(|span| span["conversation_id"].as_str())
}

#[tokio::test]
async fn list_and_refused_call_are_logged_without_names_or_arguments_at_info() {
    let captured = capture();
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;
    let stub = ProviderStub::start().await;
    let provider_id = seed_anthropic_provider(&app, &token, &csrf, &stub, &["stub-model"]).await;

    let response = app
        .clone()
        .oneshot(json_with_token(
            "POST",
            "/api/conversations",
            json!({
                "type": "aionrs",
                "name": "logged",
                "model": {"provider_id": provider_id, "model": "stub-model"},
                "extra": {"session_mode": "yolo", "allowed_tools": ["Read", "no_such_tool"]},
            }),
            &token,
            &csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED);
    let conversation = body_json(response).await["data"]["id"].as_str().unwrap().to_owned();

    stub.push(Reply::tool_use(
        "call-1",
        "ExecCommand",
        json!({"cmd": "echo secret-argument-value"}),
        None,
    ));
    stub.push(Reply::text("done", None));
    let mut events = services.event_bus.subscribe();
    let response = app
        .clone()
        .oneshot(json_with_token(
            "POST",
            &format!("/api/conversations/{conversation}/messages"),
            json!({"content": "run it"}),
            &token,
            &csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    wait_for_turn_completed(&mut events, &conversation, Duration::from_secs(60)).await;
    assert_eq!(
        stub.requests().await.len(),
        2,
        "the call was refused and the turn ended"
    );

    let lines = captured.lines();
    let ours: Vec<&Value> = lines
        .iter()
        .filter(|line| {
            line["fields"]["conversation_id"] == conversation.as_str()
                || span_conversation_id(line) == Some(conversation.as_str())
        })
        .collect();

    // The list applies: one info line with the count, no names.
    let applied = ours
        .iter()
        .find(|line| message(line) == "Aionrs tool allow-list applied")
        .unwrap_or_else(|| panic!("allow-list info line: {ours:#?}"));
    assert_eq!(applied["level"], "INFO");
    assert_eq!(applied["fields"]["allowed_tool_count"], 2);
    assert!(
        !applied.to_string().contains("no_such_tool"),
        "no tool names at info: {applied}"
    );

    // A listed name that matches no registered tool: one warn line.
    let unmatched = ours
        .iter()
        .find(|line| message(line) == "allowed_tools names match no registered tool")
        .unwrap_or_else(|| panic!("unmatched-names warn line: {ours:#?}"));
    assert_eq!(unmatched["level"], "WARN");
    assert!(unmatched["fields"]["unmatched"].to_string().contains("no_such_tool"));
    assert!(!unmatched["fields"]["unmatched"].to_string().contains("Read"));

    // The refused call: aionrs's own warn line, in the aionrs log layer, with
    // the tool name and, through the run span, the conversation id.
    let denied = lines
        .iter()
        .find(|line| line["fields"]["event"] == "agent.tool_policy.denied")
        .unwrap_or_else(|| panic!("refusal line in the aionrs log layer: {lines:#?}"));
    assert_eq!(denied["level"], "WARN");
    assert_eq!(denied["target"], "aion_agent");
    assert_eq!(denied["fields"]["tool"], "ExecCommand");
    assert_eq!(
        span_conversation_id(denied),
        Some(conversation.as_str()),
        "the refusal line carries the conversation id: {denied}"
    );

    // Never arguments.
    for line in &lines {
        assert!(
            !line.to_string().contains("secret-argument-value"),
            "a log line holds the tool arguments: {line}"
        );
    }
}

/// A team agent built with a list that does not name `team_send_message`
/// gets one warn line; an agent whose list names it does not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn team_agent_list_without_team_send_message_is_warned() {
    use common::team_harness::{LiveTeam, TeamAgentSpec};

    let captured = capture();
    let team = LiveTeam::create(vec![
        TeamAgentSpec::lead("Lead").with_extra(json!({"allowed_tools": ["Read"]})),
        TeamAgentSpec::teammate("Member").with_extra(json!({"allowed_tools": ["team_send_message"]})),
    ])
    .await;
    // Starting the session builds the lead's agent; a direct message wakes
    // (and so builds) the member's.
    let member_agent = team.agent("Member");
    member_agent.stub.push(Reply::text("hello back", None));
    team.start_session().await;
    let response = team
        .router
        .clone()
        .oneshot(json_with_token(
            "POST",
            &format!("/api/teams/{}/agents/{}/messages", team.team_id, member_agent.slot_id),
            json!({"content": "hello member"}),
            &team.token,
            &team.csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "message to the member");
    let lead = team.agent("Lead").conversation_id.clone();
    let member = member_agent.conversation_id.clone();

    let warned = |conversation: &str| {
        captured
            .lines()
            .into_iter()
            .filter(|line| {
                line["fields"]["conversation_id"] == conversation
                    && message(line).starts_with("Team agent allowed_tools does not include team_send_message")
            })
            .count()
    };
    let applied = |conversation: &str| {
        captured.lines().iter().any(|line| {
            line["fields"]["conversation_id"] == conversation && message(line) == "Aionrs tool allow-list applied"
        })
    };
    // Both agents were built with their lists (the allow-list line is logged at build time).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !(applied(&lead) && applied(&member)) {
        if tokio::time::Instant::now() >= deadline {
            let related: Vec<String> = captured
                .lines()
                .iter()
                .filter(|line| {
                    let text = line.to_string();
                    text.contains(&lead) || text.contains(&member) || message(line).contains("allow-list")
                })
                .map(|line| format!("{} {} {}", line["level"], line["target"], line["fields"]))
                .collect();
            panic!("both team agents were built; related lines: {related:#?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    assert!(warned(&lead) >= 1, "the lead's list lacks team_send_message: warned");
    let warn_line = captured
        .lines()
        .into_iter()
        .find(|line| line["fields"]["conversation_id"] == lead.as_str() && message(line).starts_with("Team agent"))
        .unwrap();
    assert_eq!(warn_line["level"], "WARN");
    assert_eq!(warned(&member), 0, "the member's list names team_send_message: no warn");

    team.stop().await;
}
