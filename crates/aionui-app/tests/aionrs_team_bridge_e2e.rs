//! A real aionrs team on the real team bridge.
//!
//! Two aionrs agents (lead and member), each on its own provider stub, reach
//! the team tools through real `aioncore mcp-team-stdio` child processes. A
//! user message wakes the lead; the lead's stub asks for `team_send_message`
//! to the member; the member's stub answers with `team_send_message` to the
//! lead. Proves the team harness and the bridge on the real engine.

mod common;

use std::time::Duration;

use serde_json::{Value, json};

use common::provider_stub::{RecordedRequest, Reply};
use common::team_harness::{LiveTeam, TeamAgentSpec, wait_for_request_containing, wait_until_quiet};

const TIMEOUT: Duration = Duration::from_secs(180);
const MEMBER_DELAY: Duration = Duration::from_millis(1500);
const QUIET: Duration = Duration::from_secs(4);
const PING: &str = "ping-from-lead";
const PONG: &str = "pong-from-member";

fn body_text(request: &RecordedRequest) -> String {
    request.body["messages"].to_string()
}

/// For a failure message: the last message of each request, shortened.
fn describe(requests: &[RecordedRequest]) -> Vec<String> {
    requests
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

/// The `tool_result` block answering `tool_use_id`, from any recorded request.
fn tool_result(requests: &[RecordedRequest], tool_use_id: &str) -> Option<Value> {
    requests
        .iter()
        .flat_map(|request| request.body["messages"].as_array().cloned().unwrap_or_default())
        .flat_map(|message| message["content"].as_array().cloned().unwrap_or_default())
        .find(|block| block["type"] == "tool_result" && block["tool_use_id"] == tool_use_id)
}

fn assert_offered_team_send_message(who: &str, request: &RecordedRequest) {
    let tool = request
        .tool_def("team_send_message")
        .unwrap_or_else(|| panic!("{who} is offered team_send_message; got {:?}", request.tool_names()));
    let properties = &tool["input_schema"]["properties"];
    assert!(
        properties.get("to").is_some() && properties.get("message").is_some(),
        "{who} gets the full team_send_message schema: {tool}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn aionrs_team_message_travels_lead_to_member_and_back() {
    let team = LiveTeam::create(vec![TeamAgentSpec::lead("Lead"), TeamAgentSpec::teammate("Member")]).await;
    let lead = team.agent("Lead");
    let member = team.agent("Member");

    // Each agent sends one message, then answers any later wake with text.
    // The member's replies are delayed so the turns run in a fixed order: the
    // lead's first turn ends before the member answers, and the lead's second
    // turn ends before the member's turn does.
    lead.stub.push(Reply::tool_use(
        "call_ping",
        "team_send_message",
        json!({"to": member.slot_id, "message": PING}),
        None,
    ));
    member.stub.push(
        Reply::tool_use(
            "call_pong",
            "team_send_message",
            json!({"to": lead.slot_id, "message": PONG}),
            None,
        )
        .with_delay(MEMBER_DELAY),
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

    // The member's agent is woken with the lead's message, the lead's agent
    // with the member's answer; then the team goes quiet.
    wait_for_request_containing(&member.stub, PING, TIMEOUT).await;
    wait_for_request_containing(&lead.stub, PONG, TIMEOUT).await;
    wait_until_quiet(&[&lead.stub, &member.stub], QUIET, TIMEOUT).await;
    let lead_requests = lead.stub.requests().await;
    let member_requests = member.stub.requests().await;

    // Exact counts: no extra call (an extra call would get one of the spare
    // text replies and show up here as one request too many). Lead: the user
    // message (tool call + its result), the member's answer, and the settle
    // wake after the member's turn. Member: the lead's message (tool call +
    // its result).
    assert_eq!(
        member_requests.len(),
        2,
        "member requests: {:#?}",
        describe(&member_requests)
    );
    assert_eq!(lead_requests.len(), 4, "lead requests: {:#?}", describe(&lead_requests));
    assert!(
        body_text(&member_requests[0]).contains(PING),
        "the member is woken with the lead's message"
    );
    assert!(
        !body_text(&lead_requests[1]).contains(PONG),
        "the lead's first turn ends before the member answers"
    );
    assert!(
        body_text(&lead_requests[2]).contains(PONG),
        "the lead is woken with the member's answer"
    );

    assert_offered_team_send_message("lead", &lead_requests[0]);
    assert_offered_team_send_message("member", &member_requests[0]);

    for (who, requests, call) in [
        ("lead", &lead_requests, "call_ping"),
        ("member", &member_requests, "call_pong"),
    ] {
        let result =
            tool_result(requests, call).unwrap_or_else(|| panic!("{who}: tool_result for its team_send_message"));
        assert_ne!(
            result.get("is_error"),
            Some(&Value::Bool(true)),
            "{who}: team_send_message ran through the bridge: {result}"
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
    assert!(
        delivered(&lead.slot_id, &member.slot_id, PING),
        "lead → member in the mailbox: {mailbox:?}"
    );
    assert!(
        delivered(&member.slot_id, &lead.slot_id, PONG),
        "member → lead in the mailbox: {mailbox:?}"
    );

    team.stop().await;
}
