//! Every event of a turn, frame by frame, against goldens recorded on code
//! that predates `total_usage`: one turn of another agent type (a scripted
//! ACP agent) and one aionrs turn on the provider stub. A change that adds
//! `total_usage` to `turn.completed` must leave everything else as it was.
//!
//! Ids and times are masked before comparing. Re-record the goldens with
//! `AIONCORE_UPDATE_GOLDEN=1` only on code whose events are known to be
//! unchanged.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use aionui_ai_agent::protocol::events::{FinishEventData, StartEventData, TextEventData};
use aionui_ai_agent::types::{BuildTaskOptions, SendMessageData};
use aionui_ai_agent::{
    AgentError, AgentInstance, AgentSendError, AgentStreamEvent, IAgentTask, IMockAgent, IWorkerTaskManager,
    WorkerTaskManagerImpl,
};
use aionui_api_types::WebSocketMessage;
use aionui_app::{AppConfig, AppServices, create_router};
use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::sync::broadcast;
use tower::ServiceExt;

use common::provider_stub::{ProviderStub, Reply, Usage, seed_anthropic_provider};
use common::{body_json, build_app_in, json_with_token, setup_and_login};

const MODEL: &str = "stub-model";
const TURN_TIMEOUT: Duration = Duration::from_secs(60);
const GOLDEN_ENV: &str = "AIONCORE_UPDATE_GOLDEN";

/// Keys whose values differ between runs (ids, times, paths).
const MASKED: [&str; 13] = [
    "id",
    "conversation_id",
    "msg_id",
    "turn_id",
    "user_id",
    "session_id",
    "call_id",
    "tool_use_id",
    "backend_turn_id",
    "created_at",
    "updated_at",
    "elapsed_ms",
    "workspace",
];

fn normalise(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                if MASKED.contains(&key.as_str()) && !item.is_null() {
                    *item = json!("<masked>");
                } else {
                    normalise(item);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(normalise),
        _ => {}
    }
}

/// Every event on the app's event bus from now until the `turn.completed` of
/// `conversation_id`, as `{name, data}` values. Nothing is filtered: the bus
/// carries every frame any WebSocket client can receive, so a frame added
/// anywhere during the turn, with or without a conversation id, shows up here.
async fn collect_turn_events(
    events: &mut broadcast::Receiver<WebSocketMessage<Value>>,
    conversation_id: &str,
) -> Vec<Value> {
    let mut seen = Vec::new();
    let collect = async {
        loop {
            let event = events.recv().await.expect("event bus open");
            let done = event.name == "turn.completed" && event.data["conversation_id"] == conversation_id;
            seen.push(json!({ "name": event.name, "data": event.data }));
            if done {
                break;
            }
        }
    };
    tokio::time::timeout(TURN_TIMEOUT, collect)
        .await
        .expect("turn completed");
    seen
}

/// The finish frame of `message.stream` is shared by every agent type and
/// keeps its shape: `{"session_id": null}` for these turns.
fn assert_finish_frames_unchanged(seen: &[Value]) {
    let finishes: Vec<&Value> = seen
        .iter()
        .filter(|event| event["name"] == "message.stream" && event["data"]["type"] == "finish")
        .collect();
    assert_eq!(finishes.len(), 1, "one finish frame per turn: {seen:?}");
    assert_eq!(finishes[0]["data"]["data"], json!({ "session_id": null }));
}

fn assert_matches_golden(file: &str, mut seen: Vec<Value>) {
    seen.iter_mut().for_each(normalise);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(file);
    if std::env::var_os(GOLDEN_ENV).is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&seen).unwrap())).unwrap();
        panic!("golden recorded at {}; rerun without {GOLDEN_ENV}", path.display());
    }
    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {} (record it with {GOLDEN_ENV}=1): {e}", path.display())),
    )
    .unwrap();
    assert_eq!(Value::Array(seen), golden, "events differ from {}", path.display());
}

async fn create_conversation(app: &axum::Router, token: &str, csrf: &str, body: Value) -> String {
    let response = app
        .clone()
        .oneshot(json_with_token("POST", "/api/conversations", body, token, csrf))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED, "create conversation");
    body_json(response).await["data"]["id"]
        .as_str()
        .expect("conversation id")
        .to_owned()
}

async fn send(app: &axum::Router, token: &str, csrf: &str, conversation_id: &str, content: &str) {
    let response = app
        .clone()
        .oneshot(json_with_token(
            "POST",
            &format!("/api/conversations/{conversation_id}/messages"),
            json!({ "content": content }),
            token,
            csrf,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED, "send message");
}

/// An aionrs turn: every event is unchanged, `turn.completed` once a
/// `total_usage` key (if any) is removed.
#[tokio::test]
async fn aionrs_turn_events_are_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;
    let stub = ProviderStub::start().await;
    let provider_id = seed_anthropic_provider(&app, &token, &csrf, &stub, &[MODEL]).await;
    let conversation_id = create_conversation(
        &app,
        &token,
        &csrf,
        json!({
            "type": "aionrs",
            "name": "events",
            "model": { "provider_id": provider_id, "model": MODEL },
            "extra": {},
        }),
    )
    .await;
    let mut events = services.event_bus.subscribe();

    stub.push(Reply::text(
        "answer",
        Some(Usage {
            input: 100,
            output: 7,
            cache_creation: 20,
            cache_read: 30,
        }),
    ));
    send(&app, &token, &csrf, &conversation_id, "question").await;
    let mut seen = collect_turn_events(&mut events, &conversation_id).await;

    assert_finish_frames_unchanged(&seen);
    let completed = seen.last_mut().expect("turn.completed collected");
    completed["data"].as_object_mut().unwrap().remove("total_usage");
    assert_matches_golden("aionrs_turn_events.json", seen);
}

/// Stand-in for every agent type other than aionrs: each message is answered
/// with Start, one Text and Finish, the frames a minimal ACP turn produces.
struct ScriptedAcpAgent {
    conversation_id: String,
    tx: broadcast::Sender<AgentStreamEvent>,
}

#[async_trait::async_trait]
impl IAgentTask for ScriptedAcpAgent {
    fn agent_type(&self) -> aionui_common::AgentType {
        aionui_common::AgentType::Acp
    }
    fn conversation_id(&self) -> &str {
        &self.conversation_id
    }
    fn workspace(&self) -> &str {
        "/tmp/test"
    }
    fn status(&self) -> Option<aionui_common::ConversationStatus> {
        None
    }
    fn last_activity_at(&self) -> aionui_common::TimestampMs {
        aionui_common::now_ms()
    }
    fn subscribe(&self) -> broadcast::Receiver<AgentStreamEvent> {
        self.tx.subscribe()
    }
    async fn send_message(&self, _data: SendMessageData) -> Result<(), AgentSendError> {
        let _ = self
            .tx
            .send(AgentStreamEvent::Start(StartEventData { session_id: None }));
        let _ = self.tx.send(AgentStreamEvent::Text(TextEventData {
            content: "answer".to_owned(),
        }));
        let _ = self
            .tx
            .send(AgentStreamEvent::Finish(FinishEventData { session_id: None }));
        Ok(())
    }
    async fn cancel(&self) -> Result<(), AgentError> {
        Ok(())
    }
    fn kill(&self, _reason: Option<aionui_common::AgentKillReason>) -> Result<(), AgentError> {
        Ok(())
    }
}

#[async_trait::async_trait]
impl IMockAgent for ScriptedAcpAgent {}

/// An app whose every agent is a [`ScriptedAcpAgent`], with its data in `root`.
async fn scripted_agent_app(root: &Path) -> (axum::Router, AppServices) {
    let config = AppConfig {
        data_dir: root.join("data"),
        work_dir: root.join("work"),
        ..Default::default()
    };
    std::fs::create_dir_all(&config.data_dir).unwrap();
    std::fs::create_dir_all(&config.work_dir).unwrap();
    let factory: Arc<
        dyn Fn(BuildTaskOptions) -> futures_util::future::BoxFuture<'static, Result<AgentInstance, AgentError>>
            + Send
            + Sync,
    > = Arc::new(|opts| {
        Box::pin(async move {
            let (tx, _) = broadcast::channel(16);
            Ok(AgentInstance::Mock(Arc::new(ScriptedAcpAgent {
                conversation_id: opts.conversation_id().to_owned(),
                tx,
            })))
        })
    });
    let task_manager: Arc<dyn IWorkerTaskManager> = Arc::new(WorkerTaskManagerImpl::new(factory));
    let services = AppServices::from_config(aionui_db::init_database_memory().await.unwrap(), &config)
        .await
        .unwrap()
        .with_worker_task_manager(task_manager);
    let router = create_router(&services).await.expect("build router");
    (router, services)
}

/// A turn of another agent type: every event is unchanged, and its
/// `turn.completed` has no `total_usage`.
#[tokio::test]
async fn other_agent_type_turn_events_are_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = scripted_agent_app(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;
    let conversation_id = create_conversation(
        &app,
        &token,
        &csrf,
        json!({ "type": "acp", "name": "events", "extra": { "backend": "gemini" } }),
    )
    .await;
    let mut events = services.event_bus.subscribe();

    send(&app, &token, &csrf, &conversation_id, "question").await;
    let seen = collect_turn_events(&mut events, &conversation_id).await;

    assert_finish_frames_unchanged(&seen);
    let completed = seen.last().expect("turn.completed collected");
    assert!(
        completed["data"].get("total_usage").is_none(),
        "turn.completed of another agent type carried total_usage: {completed}"
    );
    assert_matches_golden("other_agent_turn_events.json", seen);
}
