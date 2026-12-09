//! A list of allowed tools on aionrs team agents, end to end: the real app,
//! real aionrs agents, the real `aioncore mcp-team-stdio` bridge, and one
//! provider stub per agent. Also the fork of a limited conversation.
//!
//! Every assertion is on what the engine actually sent to the provider, on
//! the stored conversation, or on the team's state.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use aionui_ai_agent::AgentInstance;
use aionui_team::TeamError;
use aionui_team::session::SpawnAgentRequest;
use axum::http::StatusCode;
use serde_json::{Value, json};
use tower::ServiceExt;

use common::provider_stub::{ProviderStub, RecordedRequest, Reply, seed_anthropic_provider, wait_for_turn_completed};
use common::team_harness::{LiveTeam, TEAM_ASSISTANT_ID, TeamAgentSpec, wait_for_request_containing, wait_until_quiet};
use common::{body_json, build_app_in, get_with_token, json_with_token, setup_and_login};

const TIMEOUT: Duration = Duration::from_secs(180);
const QUIET: Duration = Duration::from_secs(4);
const MEMBER_DELAY: Duration = Duration::from_millis(1500);
const SEND: &str = "team_send_message";
const SPAWN: &str = "team_spawn_agent";
const PING: &str = "ping-from-lead";
const PONG: &str = "pong-from-member";
/// An ACP agent id seeded by the migrations (as in `team_e2e.rs`).
const ACP_AGENT_ID: &str = "2d23ff1c";
const ACP_ASSISTANT_ID: &str = "acp-team-assistant";

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn with_list(list: &[&str]) -> Value {
    json!({ "allowed_tools": list })
}

fn body_text(request: &RecordedRequest) -> String {
    request.body["messages"].to_string()
}

/// The `tool_result` block answering `tool_use_id`, from any recorded request.
fn tool_result(requests: &[RecordedRequest], tool_use_id: &str) -> Option<Value> {
    requests
        .iter()
        .flat_map(|request| request.body["messages"].as_array().cloned().unwrap_or_default())
        .flat_map(|message| message["content"].as_array().cloned().unwrap_or_default())
        .find(|block| block["type"] == "tool_result" && block["tool_use_id"] == tool_use_id)
}

async fn call(team: &LiveTeam, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let request = if method == "GET" {
        get_with_token(uri, &team.token)
    } else {
        json_with_token(method, uri, body, &team.token, &team.csrf)
    };
    let response = team.router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    (status, body_json(response).await)
}

async fn stored_list(team: &LiveTeam, conversation_id: &str) -> Value {
    let (status, conversation) = call(
        team,
        "GET",
        &format!("/api/conversations/{conversation_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "get conversation: {conversation}");
    conversation["data"]["extra"]["allowed_tools"].clone()
}

async fn team_agent_names(team: &LiveTeam) -> Vec<String> {
    let (status, fetched) = call(team, "GET", &format!("/api/teams/{}", team.team_id), Value::Null).await;
    assert_eq!(status, StatusCode::OK, "get team: {fetched}");
    fetched["data"]["assistants"]
        .as_array()
        .expect("team agents")
        .iter()
        .map(|agent| agent["name"].as_str().unwrap_or_default().to_owned())
        .collect()
}

async fn conversation_rows(team: &LiveTeam) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM conversations")
        .fetch_one(team.services.database.pool())
        .await
        .unwrap()
}

/// A team-selectable assistant bound to an ACP agent (not aionrs), seeded the
/// way `team_e2e.rs` does: the agent's command is the test executable, so it
/// counts as installed; nothing is ever launched here.
async fn seed_acp_assistant(team: &LiveTeam) {
    let command = std::env::current_exe().unwrap().to_string_lossy().into_owned();
    let source_info = json!({ "binary_name": command }).to_string();
    sqlx::query(
        "UPDATE agent_metadata \
         SET agent_source = 'custom', agent_source_info = ?, command = ?, args = '[]', env = '[]', \
         updated_at = unixepoch('now','subsec') * 1000 \
         WHERE agent_id = ?",
    )
    .bind(&source_info)
    .bind(&command)
    .bind(ACP_AGENT_ID)
    .execute(team.services.database.pool())
    .await
    .expect("seed ACP agent");
    team.services
        .agent_registry
        .reload_one(ACP_AGENT_ID)
        .await
        .expect("reload ACP agent");
    let capabilities = json!({ "mcp_capabilities": { "http": true, "sse": true }, "shell": true }).to_string();
    sqlx::query(
        "UPDATE agent_metadata SET agent_capabilities = ?, updated_at = unixepoch('now','subsec') * 1000 \
         WHERE agent_type = 'acp' AND backend = 'claude'",
    )
    .bind(capabilities)
    .execute(team.services.database.pool())
    .await
    .expect("mark ACP backend team-capable");
    let (status, created) = call(
        team,
        "POST",
        "/api/assistants",
        json!({ "id": ACP_ASSISTANT_ID, "name": "ACP team assistant", "agent_id": ACP_AGENT_ID }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "create ACP assistant: {created}");
}

// ── T4: team agents with lists ───────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t4_team_agents_stay_within_their_lists_and_still_relay_messages() {
    let team = LiveTeam::create(vec![
        TeamAgentSpec::lead("Lead").with_extra(with_list(&[SEND])),
        TeamAgentSpec::teammate("Member").with_extra(with_list(&[SEND])),
    ])
    .await;
    let lead = team.agent("Lead");
    let member = team.agent("Member");

    // AionCore writes each agent's list into its conversation.
    for agent in [lead, member] {
        assert_eq!(
            stored_list(&team, &agent.conversation_id).await,
            json!([SEND]),
            "{}",
            agent.name
        );
    }

    lead.stub.push(Reply::tool_use(
        "call_ping",
        SEND,
        json!({"to": member.slot_id, "message": PING}),
        None,
    ));
    member.stub.push(
        Reply::tool_use("call_pong", SEND, json!({"to": lead.slot_id, "message": PONG}), None).with_delay(MEMBER_DELAY),
    );
    member
        .stub
        .push(Reply::text("member done", None).with_delay(MEMBER_DELAY));
    for _ in 0..6 {
        lead.stub.push(Reply::text("lead done", None));
        member.stub.push(Reply::text("member done", None));
    }

    team.start_session().await;
    team.send_to_lead("start the relay").await;
    wait_for_request_containing(&member.stub, PING, TIMEOUT).await;
    wait_for_request_containing(&lead.stub, PONG, TIMEOUT).await;
    wait_until_quiet(&[&lead.stub, &member.stub], QUIET, TIMEOUT).await;
    let lead_requests = lead.stub.requests().await;
    let member_requests = member.stub.requests().await;

    // The same exact flow as the unlimited team smoke test.
    assert_eq!(member_requests.len(), 2, "member requests");
    assert_eq!(lead_requests.len(), 4, "lead requests");
    assert!(body_text(&member_requests[0]).contains(PING));
    assert!(body_text(&lead_requests[2]).contains(PONG));

    // Each agent is offered exactly its list, the MCP team tool with its full schema.
    for (who, requests) in [("lead", &lead_requests), ("member", &member_requests)] {
        for (index, request) in requests.iter().enumerate() {
            assert_eq!(request.tool_names(), names(&[SEND]), "{who} request {index}");
        }
        let tool = requests[0].tool_def(SEND).expect("team_send_message definition");
        let properties = &tool["input_schema"]["properties"];
        assert!(
            properties.get("to").is_some() && properties.get("message").is_some(),
            "{who}: full schema: {tool}"
        );
    }
    for (who, requests, call_id) in [
        ("lead", &lead_requests, "call_ping"),
        ("member", &member_requests, "call_pong"),
    ] {
        let result = tool_result(requests, call_id).unwrap_or_else(|| panic!("{who}: tool_result"));
        assert_ne!(
            result.get("is_error"),
            Some(&Value::Bool(true)),
            "{who}: the listed team tool ran: {result}"
        );
    }

    let mailbox = team.mailbox().await;
    let delivered = |from: &str, to: &str, text: &str| {
        mailbox.iter().any(|message| {
            message["from_agent_id"] == from
                && message["to_agent_id"] == to
                && message["content"]
                    .as_str()
                    .is_some_and(|content| content.contains(text))
        })
    };
    assert!(delivered(&lead.slot_id, &member.slot_id, PING), "{mailbox:?}");
    assert!(delivered(&member.slot_id, &lead.slot_id, PONG), "{mailbox:?}");

    team.stop().await;
}

/// An empty list limits a team agent to no tool at all, the team tools
/// included (nothing is added silently).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t4b_an_empty_team_list_offers_no_tool_at_all() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead").with_extra(with_list(&[]))]).await;
    let lead = team.lead();
    assert_eq!(stored_list(&team, &lead.conversation_id).await, json!([]));

    lead.stub.push(Reply::text("answer", None));
    team.start_session().await;
    team.send_to_lead("question").await;
    wait_for_request_containing(&lead.stub, "question", TIMEOUT).await;
    wait_until_quiet(&[&lead.stub], QUIET, TIMEOUT).await;

    let requests = lead.stub.requests().await;
    assert_eq!(requests.len(), 1);
    assert!(
        requests[0].body.get("tools").is_none(),
        "no tool definitions are sent: {:?}",
        requests[0].tool_names()
    );

    team.stop().await;
}

/// `POST /api/teams/{id}/agents` with a valid list: the added member's
/// conversation stores it, and the member is offered only those tools.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t4c_an_agent_added_with_a_list_is_limited_to_it() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead")]).await;
    // The added member gets its own provider and stub, through its own model.
    let added_stub = ProviderStub::start().await;
    seed_anthropic_provider(
        &team.router,
        &team.token,
        &team.csrf,
        &added_stub,
        &["stub-model-added"],
    )
    .await;
    for _ in 0..6 {
        added_stub.push(Reply::text("added answer", None));
    }
    // The lead may be woken when the member's turn ends.
    for _ in 0..4 {
        team.lead().stub.push(Reply::text("lead done", None));
    }
    team.start_session().await;

    let (status, added) = call(
        &team,
        "POST",
        &format!("/api/teams/{}/agents", team.team_id),
        json!({
            "name": "Added",
            "role": "teammate",
            "model": "stub-model-added",
            "assistant_id": TEAM_ASSISTANT_ID,
            "allowed_tools": [SEND],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "add agent: {added}");
    let slot_id = added["data"]["slot_id"].as_str().expect("slot_id").to_owned();
    let conversation_id = added["data"]["conversation_id"]
        .as_str()
        .expect("conversation_id")
        .to_owned();
    assert_eq!(stored_list(&team, &conversation_id).await, json!([SEND]));

    // Adding a member to a running team sends it a welcome message, which
    // wakes it once; wait for that turn, so the direct message below is a
    // second, separate turn.
    wait_for_request_containing(&added_stub, "You were manually added", TIMEOUT).await;
    wait_until_quiet(&[&added_stub], QUIET, TIMEOUT).await;
    let (status, sent) = call(
        &team,
        "POST",
        &format!("/api/teams/{}/agents/{slot_id}/messages", team.team_id),
        json!({"content": "hello added member"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "message to the added member: {sent}");
    wait_for_request_containing(&added_stub, "hello added member", TIMEOUT).await;
    wait_until_quiet(&[&added_stub, &team.lead().stub], QUIET, TIMEOUT).await;

    let requests = added_stub.requests().await;
    assert_eq!(requests.len(), 2, "the welcome turn and the message turn");
    assert!(body_text(&requests[0]).contains("You were manually added"));
    assert!(body_text(&requests[1]).contains("hello added member"));
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(
            request.tool_names(),
            names(&[SEND]),
            "request {index}: only its list is offered"
        );
    }

    team.stop().await;
}

// ── T5c: the list survives a team runtime rebuild ────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t5c_team_agent_list_survives_a_runtime_restart() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead").with_extra(with_list(&[SEND]))]).await;
    let lead = team.lead();

    lead.stub.push(Reply::text("first answer", None));
    team.start_session().await;
    team.send_to_lead("first question").await;
    wait_for_request_containing(&lead.stub, "first question", TIMEOUT).await;
    wait_until_quiet(&[&lead.stub], QUIET, TIMEOUT).await;
    // Held until the end, so the rebuilt agent cannot reuse this one's address.
    let old_agent = team
        .services
        .worker_task_manager
        .get_task(&lead.conversation_id)
        .expect("the agent of the first turn");

    // Force-rebuild the member runtime through the shared attach path.
    let (status, restarted) = call(
        &team,
        "POST",
        &format!("/api/teams/{}/agents/{}/runtime/restart", team.team_id, lead.slot_id),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "runtime restart: {restarted}");
    assert_eq!(stored_list(&team, &lead.conversation_id).await, json!([SEND]));

    lead.stub.push(Reply::text("second answer", None));
    team.send_to_lead("second question").await;
    wait_for_request_containing(&lead.stub, "second question", TIMEOUT).await;
    wait_until_quiet(&[&lead.stub], QUIET, TIMEOUT).await;

    let requests = lead.stub.requests().await;
    assert_eq!(requests.len(), 2, "one request per turn");
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(request.tool_names(), names(&[SEND]), "request {index}");
    }
    assert!(
        body_text(&requests[1]).contains("first answer"),
        "the rebuilt agent resumed its session"
    );
    let new_agent = team
        .services
        .worker_task_manager
        .get_task(&lead.conversation_id)
        .expect("the agent of the second turn");
    match (&old_agent, &new_agent) {
        (AgentInstance::Aionrs(old), AgentInstance::Aionrs(new)) => {
            assert!(!Arc::ptr_eq(old, new), "the second turn ran on a rebuilt agent");
        }
        _ => panic!("both turns must run on aionrs agents"),
    }
    drop(old_agent);

    team.stop().await;
}

// ── T7: a fork, and members spawned by a limited lead ────────────────────

#[tokio::test]
async fn t7a_a_fork_keeps_the_list() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, services) = build_app_in(dir.path()).await;
    let (token, csrf) = setup_and_login(&mut app, &services, "admin", "StrongP@ss1").await;
    let stub = ProviderStub::start().await;
    let provider_id = seed_anthropic_provider(&app, &token, &csrf, &stub, &["stub-model"]).await;
    let send = |method: &'static str, uri: String, body: Value| {
        let app = app.clone();
        let token = token.clone();
        let csrf = csrf.clone();
        async move {
            let request = if method == "GET" {
                get_with_token(&uri, &token)
            } else {
                json_with_token(method, &uri, body, &token, &csrf)
            };
            let response = app.oneshot(request).await.unwrap();
            let status = response.status();
            (status, body_json(response).await)
        }
    };

    let (status, created) = send(
        "POST",
        "/api/conversations".into(),
        json!({
            "type": "aionrs",
            "name": "limited",
            "model": {"provider_id": provider_id, "model": "stub-model"},
            "extra": {"allowed_tools": ["Read", "Grep"]},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let parent = created["data"]["id"].as_str().unwrap().to_owned();

    let mut events = services.event_bus.subscribe();
    stub.push(Reply::text("first answer", None));
    let (status, sent) = send(
        "POST",
        format!("/api/conversations/{parent}/messages"),
        json!({"content": "first question"}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{sent}");
    wait_for_turn_completed(&mut events, &parent, TIMEOUT).await;

    let (status, messages) = send("GET", format!("/api/conversations/{parent}/messages"), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let fork_point = messages["data"]["items"]
        .as_array()
        .expect("message items")
        .iter()
        .max_by_key(|message| message["created_at"].as_i64().unwrap_or_default())
        .and_then(|message| message["id"].as_str())
        .expect("latest message id")
        .to_owned();
    let (status, forked) = send(
        "POST",
        format!("/api/conversations/{parent}/fork"),
        json!({"message_id": fork_point}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "fork: {forked}");
    assert_eq!(forked["data"]["extra"]["allowed_tools"], json!(["Read", "Grep"]));
    let fork = forked["data"]["id"].as_str().unwrap().to_owned();

    stub.push(Reply::text("fork answer", None));
    let (status, sent) = send(
        "POST",
        format!("/api/conversations/{fork}/messages"),
        json!({"content": "fork question"}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{sent}");
    wait_for_turn_completed(&mut events, &fork, TIMEOUT).await;

    let requests = stub.requests().await;
    assert_eq!(requests.len(), 2, "one request per turn");
    assert_eq!(requests[1].tool_names(), names(&["Read", "Grep"]), "the fork's agent");
    assert!(
        body_text(&requests[1]).contains("first answer"),
        "the fork's agent started from the parent's session"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t7b_a_member_spawned_by_a_limited_lead_gets_the_leads_list() {
    let lead_list = [SEND, SPAWN];
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead").with_extra(with_list(&lead_list))]).await;
    let lead = team.lead();

    lead.stub.push(Reply::tool_use(
        "call_spawn",
        SPAWN,
        json!({"name": "Helper", "assistant_id": TEAM_ASSISTANT_ID}),
        None,
    ));
    // The spawned member uses the lead's model, so its requests reach this
    // stub too; any further wake gets text.
    for _ in 0..8 {
        lead.stub.push(Reply::text("done", None));
    }

    team.start_session().await;
    team.send_to_lead("spawn a helper").await;
    wait_for_request_containing(&lead.stub, "You have been spawned as a teammate", TIMEOUT).await;
    wait_until_quiet(&[&lead.stub], QUIET, TIMEOUT).await;

    let requests = lead.stub.requests().await;
    let result = tool_result(&requests, "call_spawn").expect("tool_result for the spawn");
    assert_ne!(result.get("is_error"), Some(&Value::Bool(true)), "spawn: {result}");

    let (status, fetched) = call(&team, "GET", &format!("/api/teams/{}", team.team_id), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let helper = fetched["data"]["assistants"]
        .as_array()
        .unwrap()
        .iter()
        .find(|agent| agent["name"] == "Helper")
        .unwrap_or_else(|| panic!("the spawned member: {fetched}"))
        .clone();
    let helper_conversation = helper["conversation_id"].as_str().unwrap();
    assert_eq!(
        stored_list(&team, helper_conversation).await,
        json!(lead_list),
        "the spawned member's conversation holds the lead's list"
    );

    // The spawned member's own requests stay within that list.
    let helper_requests: Vec<&RecordedRequest> = requests
        .iter()
        .filter(|request| body_text(request).contains("You have been spawned as a teammate"))
        .collect();
    assert!(!helper_requests.is_empty(), "the spawned member ran");
    for request in helper_requests {
        let offered = request.tool_names();
        assert!(
            !offered.is_empty() && offered.is_subset(&names(&lead_list)),
            "{offered:?}"
        );
    }

    team.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t7c_a_limited_lead_cannot_spawn_a_member_that_is_not_aionrs() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead").with_extra(with_list(&[SEND, SPAWN]))]).await;
    seed_acp_assistant(&team).await;
    let lead = team.lead();
    let rows_before = conversation_rows(&team).await;

    lead.stub.push(Reply::tool_use(
        "call_spawn",
        SPAWN,
        json!({"name": "Outsider", "assistant_id": ACP_ASSISTANT_ID}),
        None,
    ));
    for _ in 0..4 {
        lead.stub.push(Reply::text("done", None));
    }

    team.start_session().await;
    team.send_to_lead("spawn an outsider").await;
    let requests = wait_for_request_containing(&lead.stub, "call_spawn", TIMEOUT).await;
    wait_until_quiet(&[&lead.stub], QUIET, TIMEOUT).await;
    let requests = if requests.len() < 2 {
        lead.stub.requests().await
    } else {
        requests
    };

    // Through the model's tool call: the team bridge passes every team-tool
    // error on as one generic text (it never forwards the upstream message;
    // `commands/cmd_team_stdio.rs`), so the reason is checked below.
    let result = tool_result(&requests, "call_spawn").expect("tool_result for the spawn");
    assert_eq!(
        result["content"], "local team tool returned an error",
        "the spawn tool call failed: {result}"
    );
    assert_eq!(
        team_agent_names(&team).await,
        vec!["Lead".to_owned()],
        "the team is unchanged"
    );
    assert_eq!(
        conversation_rows(&team).await,
        rows_before,
        "no conversation was created"
    );

    // The same spawn, in-process, shows why it is refused: the lead's list
    // went to the new member's conversation, and `create()` refuses a list on
    // an agent that is not aionrs. (So the ACP assistant passed every earlier
    // spawn check.)
    let refused = team
        .team_service
        .spawn_agent_in_session(
            &team.team_id,
            &lead.slot_id,
            SpawnAgentRequest {
                name: "Outsider".into(),
                assistant_id: Some(ACP_ASSISTANT_ID.into()),
            },
        )
        .await;
    match refused {
        Err(TeamError::InvalidRequest(message)) => assert_eq!(
            message,
            "failed to create conversation: Bad request: extra.allowed_tools is only accepted for aionrs \
             conversations; this conversation is acp"
        ),
        other => panic!("the spawn must be refused for the list: {other:?}"),
    }
    assert_eq!(
        team_agent_names(&team).await,
        vec!["Lead".to_owned()],
        "the team is unchanged"
    );
    assert_eq!(
        conversation_rows(&team).await,
        rows_before,
        "no conversation was created"
    );

    team.stop().await;
}

// ── T8: team forms of bad input ──────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn t8_bad_team_lists_are_refused_with_their_own_errors() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead")]).await;
    seed_acp_assistant(&team).await;
    let lead_model = team.lead().model.clone();
    let rows_before = conversation_rows(&team).await;
    let too_many: Vec<String> = (0..201).map(|i| format!("tool_{i}")).collect();

    let teams_before = {
        let (status, listed) = call(&team, "GET", "/api/teams", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        listed["data"].as_array().unwrap().len()
    };
    let agent = |name: &str, role: &str, assistant: &str, extra: Value| {
        let mut entry = json!({"name": name, "role": role, "model": lead_model, "assistant_id": assistant});
        entry
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        entry
    };

    // POST /api/teams: the bad list is on the second agent; nothing is created.
    let create_cases = [
        (
            json!(null),
            "agents[1].allowed_tools must be an array of strings, not null",
        ),
        (json!("Read"), "agents[1].allowed_tools must be an array of strings"),
        (
            json!(too_many),
            "agents[1].allowed_tools has 201 names; at most 200 are allowed",
        ),
        (json!(["Read", 7]), "agents[1].allowed_tools entry 1 is not a string"),
        (json!([""]), "agents[1].allowed_tools entry 0 is empty"),
        (
            json!(["a".repeat(129)]),
            "agents[1].allowed_tools entry 0 is longer than 128 characters",
        ),
        (
            json!(["bad\u{7}name"]),
            "agents[1].allowed_tools entry 0 contains a control character",
        ),
    ];
    for (list, message) in create_cases {
        let body = json!({"name": "Bad team", "agents": [
            agent("Lead", "lead", TEAM_ASSISTANT_ID, json!({})),
            agent("Member", "teammate", TEAM_ASSISTANT_ID, json!({"allowed_tools": list})),
        ]});
        let (status, response) = call(&team, "POST", "/api/teams", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{message}: {response}");
        assert_eq!(
            response,
            json!({"success": false, "error": message, "code": "BAD_REQUEST"})
        );
    }

    // A list on a team agent that is not aionrs.
    let body = json!({"name": "Bad team", "agents": [
        agent("Lead", "lead", ACP_ASSISTANT_ID, json!({"allowed_tools": ["Read"]})),
    ]});
    let (status, response) = call(&team, "POST", "/api/teams", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert_eq!(
        response,
        json!({
            "success": false,
            "error": "failed to create conversation: Bad request: extra.allowed_tools is only accepted for aionrs conversations; this conversation is acp",
            "code": "BAD_REQUEST"
        })
    );

    let (status, listed) = call(&team, "GET", "/api/teams", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        listed["data"].as_array().unwrap().len(),
        teams_before,
        "no team was created"
    );

    // POST /api/teams/{id}/agents, flat and nested forms.
    let add_uri = format!("/api/teams/{}/agents", team.team_id);
    let add_cases = [
        (
            agent("Extra", "teammate", TEAM_ASSISTANT_ID, json!({"allowed_tools": null})),
            "allowed_tools must be an array of strings, not null",
        ),
        (
            agent("Extra", "teammate", TEAM_ASSISTANT_ID, json!({"allowed_tools": [""]})),
            "allowed_tools entry 0 is empty",
        ),
        (
            json!({"assistant": agent("Extra", "teammate", TEAM_ASSISTANT_ID, json!({"allowed_tools": "Read"}))}),
            "allowed_tools must be an array of strings",
        ),
        (
            agent(
                "Extra",
                "teammate",
                ACP_ASSISTANT_ID,
                json!({"allowed_tools": ["Read"]}),
            ),
            "failed to create conversation: Bad request: extra.allowed_tools is only accepted for aionrs conversations; this conversation is acp",
        ),
    ];
    for (body, message) in add_cases {
        let (status, response) = call(&team, "POST", &add_uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{message}: {response}");
        assert_eq!(
            response,
            json!({"success": false, "error": message, "code": "BAD_REQUEST"})
        );
    }

    assert_eq!(
        team_agent_names(&team).await,
        vec!["Lead".to_owned()],
        "no agent was added"
    );
    assert_eq!(
        conversation_rows(&team).await,
        rows_before,
        "no conversation was created"
    );
    assert!(team.lead().stub.requests().await.is_empty());
    team.stop().await;
}
