//! A live aionrs team on the real team bridge, for end-to-end tests.
//!
//! [`LiveTeam::create`] starts the app on `127.0.0.1:0` with
//! `AppServices::from_config_with_backend_binary_path(.., CARGO_BIN_EXE_aioncore)`,
//! so each aionrs member reaches the team tools through a real
//! `aioncore mcp-team-stdio` child process. Every agent gets its own
//! [`ProviderStub`] and provider row (one model per agent, which is how the team
//! picks an agent's provider), all agents share one aionrs assistant, and the
//! team is created through `POST /api/teams`. Data and workspaces live in a
//! temp folder.
//!
//! Typical use: `create` → script each agent's stub (slot ids are known now) →
//! [`LiveTeam::start_session`] → [`LiveTeam::send_to_lead`] → assert on the
//! stubs → [`LiveTeam::stop`] (ends the agents and their bridge processes).

use std::time::Duration;

use aionui_app::{AppConfig, AppServices, create_router_with_runtime};
use aionui_team::TeamSessionService;
use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tower::ServiceExt;

use super::provider_stub::{ProviderStub, RecordedRequest, seed_anthropic_provider};
use super::{body_json, delete_with_token, get_with_token, json_with_token, setup_and_login};

/// Id of the aionrs assistant every agent of a [`LiveTeam`] is bound to.
pub const TEAM_ASSISTANT_ID: &str = "stub-team-assistant";

/// One agent of the team to create.
pub struct TeamAgentSpec {
    pub name: String,
    /// `lead` or `teammate`.
    pub role: String,
    /// Extra JSON fields merged into this agent's entry of `POST /api/teams`
    /// (an object; `json!({})` for none).
    pub extra: Value,
}

impl TeamAgentSpec {
    pub fn lead(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            role: "lead".to_owned(),
            extra: json!({}),
        }
    }

    pub fn teammate(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            role: "teammate".to_owned(),
            extra: json!({}),
        }
    }

    pub fn with_extra(mut self, extra: Value) -> Self {
        self.extra = extra;
        self
    }
}

/// One created agent, with its own provider stub.
pub struct LiveTeamAgent {
    pub name: String,
    pub role: String,
    pub slot_id: String,
    pub conversation_id: String,
    pub model: String,
    pub stub: ProviderStub,
}

pub struct LiveTeam {
    pub router: axum::Router,
    pub services: AppServices,
    /// The router's own team service, for calls a test makes in-process.
    pub team_service: std::sync::Arc<TeamSessionService>,
    pub token: String,
    pub csrf: String,
    pub team_id: String,
    /// The created team as returned by `POST /api/teams`.
    pub team: Value,
    /// In the order of the specs.
    pub agents: Vec<LiveTeamAgent>,
    server: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl LiveTeam {
    /// Start the app, seed one stub provider per agent and the aionrs
    /// assistant, and create the team. The session is not started yet.
    pub async fn create(specs: Vec<TeamAgentSpec>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let config = AppConfig {
            port: listener.local_addr().unwrap().port(),
            data_dir: dir.path().join("data"),
            work_dir: dir.path().join("work"),
            ..AppConfig::default()
        };
        std::fs::create_dir_all(&config.data_dir).unwrap();
        std::fs::create_dir_all(&config.work_dir).unwrap();
        let db = aionui_db::init_database_memory().await.unwrap();
        let services = AppServices::from_config_with_backend_binary_path(
            db,
            &config,
            std::path::PathBuf::from(env!("CARGO_BIN_EXE_aioncore")),
        )
        .await
        .unwrap();
        let (mut router, runtime) = create_router_with_runtime(&services).await.expect("build router");
        let team_service = runtime.team_service;
        let serve_router = router.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, serve_router).await.unwrap();
        });
        let (token, csrf) = setup_and_login(&mut router, &services, "admin", "StrongP@ss1").await;

        let mut stubs = Vec::with_capacity(specs.len());
        for (index, _) in specs.iter().enumerate() {
            let stub = ProviderStub::start().await;
            let model = format!("stub-model-{index}");
            seed_anthropic_provider(&router, &token, &csrf, &stub, &[model.as_str()]).await;
            stubs.push((model, stub));
        }

        // Created after a provider exists, so it resolves to the aionrs agent.
        let response = router
            .clone()
            .oneshot(json_with_token(
                "POST",
                "/api/assistants",
                json!({"id": TEAM_ASSISTANT_ID, "name": "Stub team assistant"}),
                &token,
                &csrf,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED, "create team assistant");

        let agents_json: Vec<Value> = specs
            .iter()
            .zip(&stubs)
            .map(|(spec, (model, _))| {
                let mut agent = json!({
                    "name": spec.name,
                    "role": spec.role,
                    "model": model,
                    "assistant_id": TEAM_ASSISTANT_ID,
                });
                let extra = spec
                    .extra
                    .as_object()
                    .expect("TeamAgentSpec.extra must be a JSON object");
                for (key, value) in extra {
                    agent[key] = value.clone();
                }
                agent
            })
            .collect();
        let response = router
            .clone()
            .oneshot(json_with_token(
                "POST",
                "/api/teams",
                json!({"name": "Stub team", "agents": agents_json}),
                &token,
                &csrf,
            ))
            .await
            .unwrap();
        let status = response.status();
        let body = body_json(response).await;
        assert_eq!(status, StatusCode::CREATED, "create team: {body}");
        let team = body["data"].clone();
        let team_id = team["id"].as_str().expect("team id").to_owned();

        let created = team["assistants"].as_array().expect("team agents").clone();
        let agents = specs
            .into_iter()
            .zip(stubs)
            .map(|(spec, (model, stub))| {
                let entry = created
                    .iter()
                    .find(|agent| agent["name"] == spec.name.as_str())
                    .unwrap_or_else(|| panic!("agent {} in team response: {team}", spec.name));
                LiveTeamAgent {
                    slot_id: entry["slot_id"].as_str().expect("slot_id").to_owned(),
                    conversation_id: entry["conversation_id"].as_str().expect("conversation_id").to_owned(),
                    name: spec.name,
                    role: spec.role,
                    model,
                    stub,
                }
            })
            .collect();

        Self {
            router,
            services,
            team_service,
            token,
            csrf,
            team_id,
            team,
            agents,
            server,
            _dir: dir,
        }
    }

    pub fn agent(&self, name: &str) -> &LiveTeamAgent {
        self.agents
            .iter()
            .find(|agent| agent.name == name)
            .unwrap_or_else(|| panic!("no team agent named {name}"))
    }

    pub fn lead(&self) -> &LiveTeamAgent {
        self.agents
            .iter()
            .find(|agent| agent.role == "lead")
            .expect("team has a lead")
    }

    /// `POST /api/teams/{id}/session`: start the team session. The lead's
    /// aionrs agent (and its bridge process) is built now; a member's is built
    /// when it is first woken.
    pub async fn start_session(&self) {
        let response = self
            .router
            .clone()
            .oneshot(json_with_token(
                "POST",
                &format!("/api/teams/{}/session", self.team_id),
                json!({}),
                &self.token,
                &self.csrf,
            ))
            .await
            .unwrap();
        let status = response.status();
        let body = body_json(response).await;
        assert_eq!(status, StatusCode::OK, "start team session: {body}");
    }

    /// `POST /api/teams/{id}/messages`: a user message to the lead.
    pub async fn send_to_lead(&self, content: &str) -> Value {
        let response = self
            .router
            .clone()
            .oneshot(json_with_token(
                "POST",
                &format!("/api/teams/{}/messages", self.team_id),
                json!({"content": content, "files": []}),
                &self.token,
                &self.csrf,
            ))
            .await
            .unwrap();
        let status = response.status();
        let body = body_json(response).await;
        assert_eq!(status, StatusCode::OK, "send team message: {body}");
        body["data"].clone()
    }

    /// `GET /api/teams/{id}/mailbox`: the team's mailbox messages.
    pub async fn mailbox(&self) -> Vec<Value> {
        let response = self
            .router
            .clone()
            .oneshot(get_with_token(
                &format!("/api/teams/{}/mailbox?limit=200", self.team_id),
                &self.token,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "list team mailbox");
        body_json(response).await["data"]
            .as_array()
            .cloned()
            .unwrap_or_default()
    }

    /// Stop the team session and every agent task, so no bridge process
    /// outlives the test (aionrs starts them with kill-on-drop).
    pub async fn stop(self) {
        let response = self
            .router
            .clone()
            .oneshot(delete_with_token(
                &format!("/api/teams/{}/session", self.team_id),
                &self.token,
                &self.csrf,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "stop team session");
        self.services.worker_task_manager.clear().await;
        self.server.abort();
    }
}

/// Wait until none of `stubs` has received a new request for `quiet`, so a
/// test can assert exact request counts once the flow is over. Panics after
/// `timeout`.
pub async fn wait_until_quiet(stubs: &[&ProviderStub], quiet: Duration, timeout: Duration) {
    async fn total(stubs: &[&ProviderStub]) -> usize {
        let mut count = 0;
        for stub in stubs {
            count += stub.requests().await.len();
        }
        count
    }
    let deadline = tokio::time::Instant::now() + timeout;
    let mut last = total(stubs).await;
    let mut unchanged_since = tokio::time::Instant::now();
    loop {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let now = total(stubs).await;
        if now != last {
            last = now;
            unchanged_since = tokio::time::Instant::now();
        } else if unchanged_since.elapsed() >= quiet {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "provider stubs still receiving requests after {timeout:?} ({last} so far)"
        );
    }
}

/// Wait until `stub` has a request whose body contains `needle`; return all
/// requests so far. Panics after `timeout`.
pub async fn wait_for_request_containing(stub: &ProviderStub, needle: &str, timeout: Duration) -> Vec<RecordedRequest> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let requests = stub.requests().await;
        if requests.iter().any(|request| request.body.to_string().contains(needle)) {
            return requests;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no provider request containing {needle:?} within {timeout:?}; {} request(s) so far",
            requests.len()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
