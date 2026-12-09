use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::TeamMcpStdioConfig;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionMcpTransport {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
    Sse {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
    StreamableHttp {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMcpServer {
    pub id: String,
    pub name: String,
    pub transport: SessionMcpTransport,
}

/// The fork spec a forked conversation carries in `conversations.extra.fork`
/// until its backend session materializes: the parent lineage (UI display) plus
/// the snapshot the first open needs to fork the backend session. Written ONLY
/// by the server-side fork API (`create()` strips a client-supplied `fork` key);
/// once the fork completes and a session id is persisted, this degrades to pure
/// lineage display data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkSpec {
    /// The conversation this one was forked from (lineage display; soft
    /// reference — the parent may be deleted later).
    pub parent_conversation_id: String,
    /// The fork-point message in the PARENT conversation (inclusive).
    pub parent_message_id: String,
    /// The parent's backend session id, snapshotted AT FORK TIME (the parent
    /// may rotate/advance afterwards; the fork must not chase it).
    pub parent_session_id: String,
    /// Backend turn anchor for an at-turn fork (codex `lastTurnId`); `None` =
    /// fork at HEAD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_id: Option<String>,
}

/// ACP-specific fields extracted from `extra` in build task options.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AcpBuildExtra {
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub cli_path: Option<String>,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub custom_agent_id: Option<String>,
    #[serde(default)]
    pub preset_context: Option<String>,
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub preset_assistant_id: Option<String>,
    #[serde(default)]
    pub session_mode: Option<String>,
    #[serde(default)]
    pub current_model_id: Option<String>,
    #[serde(default)]
    pub thought_level: Option<String>,
    #[serde(default)]
    pub cron_job_id: Option<String>,
    #[serde(default)]
    pub team_mcp_stdio_config: Option<TeamMcpStdioConfig>,
    #[serde(default)]
    pub mcp_server_ids: Option<Vec<String>>,
    #[serde(default)]
    pub session_mcp_servers: Vec<SessionMcpServer>,
    #[serde(default)]
    pub user_id: Option<String>,
    /// Present only on a forked conversation (see [`ForkSpec`]). Consumed by
    /// the first session open when no backend session id is bound yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<ForkSpec>,
}

/// Aionrs-specific fields extracted from `extra` in build task options.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AionrsBuildExtra {
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub preset_rules: Option<String>,
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub max_turns: Option<usize>,
    #[serde(default)]
    pub max_tool_call_malformed_turns: Option<usize>,
    #[serde(default)]
    pub max_tool_call_failure_turns: Option<usize>,
    #[serde(default)]
    pub session_mode: Option<String>,
    #[serde(default)]
    pub team_mcp_stdio_config: Option<TeamMcpStdioConfig>,
    #[serde(default)]
    pub mcp_server_ids: Option<Vec<String>>,
    #[serde(default)]
    pub session_mcp_servers: Vec<SessionMcpServer>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    /// Present only on a forked conversation (see [`ForkSpec`]). Consumed by
    /// the aionrs factory on first open when no session exists for this
    /// conversation yet: the parent's session (keyed by
    /// `parent_session_id` = parent conversation id) is copied into this
    /// conversation's session id, cut at `last_turn_id` when the fork was
    /// taken mid-history (`None` = fork at HEAD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<ForkSpec>,
}

/// `conversation.extra` key holding an aionrs agent's list of allowed tools.
///
/// Absent: the agent may use every registered tool. Present (even empty): the
/// agent is offered, and may run, only the tools with these exact names.
pub const ALLOWED_TOOLS_KEY: &str = "allowed_tools";

/// Most names an allowed-tools list may hold.
pub const ALLOWED_TOOLS_MAX_NAMES: usize = 200;

/// Longest allowed tool name, in characters.
pub const ALLOWED_TOOLS_MAX_NAME_CHARS: usize = 128;

/// Validate an allowed-tools value and return its names.
///
/// The error is a reason without a subject (for example `"entry 0 is empty"`);
/// callers prefix it with the field they report (`extra.allowed_tools`, ...).
/// Reasons name positions, never tool names.
pub fn parse_allowed_tools(value: &serde_json::Value) -> Result<Vec<String>, String> {
    let entries = match value {
        serde_json::Value::Null => return Err("must be an array of strings, not null".to_owned()),
        serde_json::Value::Array(entries) => entries,
        _ => return Err("must be an array of strings".to_owned()),
    };
    if entries.len() > ALLOWED_TOOLS_MAX_NAMES {
        return Err(format!(
            "has {} names; at most {ALLOWED_TOOLS_MAX_NAMES} are allowed",
            entries.len()
        ));
    }
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let name = entry.as_str().ok_or_else(|| format!("entry {index} is not a string"))?;
            if name.is_empty() {
                return Err(format!("entry {index} is empty"));
            }
            if name.chars().count() > ALLOWED_TOOLS_MAX_NAME_CHARS {
                return Err(format!(
                    "entry {index} is longer than {ALLOWED_TOOLS_MAX_NAME_CHARS} characters"
                ));
            }
            if name.chars().any(char::is_control) {
                return Err(format!("entry {index} contains a control character"));
            }
            Ok(name.to_owned())
        })
        .collect()
}

/// Read the allowed-tools list from a stored `conversation.extra`, on its own.
///
/// `Ok(None)` when the key is absent. An unreadable value is an error, never
/// "no list": callers must fail closed.
pub fn allowed_tools_from_extra(extra: &serde_json::Value) -> Result<Option<Vec<String>>, String> {
    extra.get(ALLOWED_TOOLS_KEY).map(parse_allowed_tools).transpose()
}

/// ACP model information returned by the ACP backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpModelInfo {
    pub model_id: String,
    pub model_name: Option<String>,
    pub provider: Option<String>,
}

/// Controls what happens when a slash command produces an empty turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlashCommandCompletionBehavior {
    Normal,
    NeutralTipOnEmpty,
}

/// A slash command item available in a conversation session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlashCommandItem {
    pub command: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_behavior: Option<SlashCommandCompletionBehavior>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_turn_tip_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_turn_tip_params: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acp_build_extra_defaults_thought_level_to_none() {
        let parsed: AcpBuildExtra = serde_json::from_str(r#"{"backend":"codex"}"#).unwrap();
        assert!(parsed.thought_level.is_none());
    }

    #[test]
    fn acp_build_extra_parses_thought_level_seed() {
        let parsed: AcpBuildExtra = serde_json::from_str(r#"{"backend":"codex","thought_level":"high"}"#).unwrap();
        assert_eq!(parsed.thought_level.as_deref(), Some("high"));
    }

    #[test]
    fn acp_build_extra_ignores_legacy_guide_config_field() {
        let legacy_key = concat!("guide", "_mcp_config");
        let parsed: AcpBuildExtra = serde_json::from_value(serde_json::json!({
            "backend": "claude",
            legacy_key: {"port": 1234, "token": "legacy", "binary_path": "/bin/aioncore"}
        }))
        .unwrap();

        assert_eq!(parsed.backend.as_deref(), Some("claude"));
        let serialized = serde_json::to_value(&parsed).unwrap();
        assert!(
            serialized.get(legacy_key).is_none(),
            "legacy guide config must be ignored, not re-serialized"
        );
    }

    #[test]
    fn aionrs_build_extra_ignores_legacy_fields() {
        let legacy_key = concat!("guide", "_mcp_config");
        let parsed: AionrsBuildExtra = serde_json::from_value(serde_json::json!({
            "backend": "aionrs",
            "max_tokens": 8192,
            legacy_key: {"port": 1234, "token": "legacy", "binary_path": "/bin/aioncore"}
        }))
        .unwrap();

        assert_eq!(parsed.backend.as_deref(), Some("aionrs"));
        let serialized = serde_json::to_value(&parsed).unwrap();
        assert!(
            serialized.get(legacy_key).is_none(),
            "legacy guide config must be ignored, not re-serialized"
        );
        assert!(
            serialized.get("max_tokens").is_none(),
            "legacy max_tokens must be ignored, not re-serialized"
        );
    }

    #[test]
    fn allowed_tools_accepts_names_in_order_and_an_empty_list() {
        use serde_json::json;
        assert_eq!(
            parse_allowed_tools(&json!(["Read", "team_send_message", "Read"])),
            Ok(vec![
                "Read".to_owned(),
                "team_send_message".to_owned(),
                "Read".to_owned()
            ])
        );
        assert_eq!(parse_allowed_tools(&json!([])), Ok(Vec::new()));
        let max: Vec<String> = (0..ALLOWED_TOOLS_MAX_NAMES).map(|i| format!("tool_{i}")).collect();
        assert_eq!(parse_allowed_tools(&json!(max)).map(|names| names.len()), Ok(200));
        let longest = "é".repeat(ALLOWED_TOOLS_MAX_NAME_CHARS);
        assert!(
            parse_allowed_tools(&json!([longest])).is_ok(),
            "128 characters (not bytes) is the limit"
        );
    }

    #[test]
    fn allowed_tools_refuses_each_bad_shape_with_its_own_reason() {
        use serde_json::json;
        let too_many: Vec<String> = (0..201).map(|i| format!("tool_{i}")).collect();
        let cases = [
            (json!(null), "must be an array of strings, not null"),
            (json!("Read"), "must be an array of strings"),
            (json!({"Read": true}), "must be an array of strings"),
            (json!(too_many), "has 201 names; at most 200 are allowed"),
            (json!(["Read", 7]), "entry 1 is not a string"),
            (json!([""]), "entry 0 is empty"),
            (json!(["a".repeat(129)]), "entry 0 is longer than 128 characters"),
            (json!(["Read", "bad\u{7}name"]), "entry 1 contains a control character"),
            (json!(["new\nline"]), "entry 0 contains a control character"),
        ];
        for (value, reason) in cases {
            assert_eq!(parse_allowed_tools(&value), Err(reason.to_owned()), "{value}");
        }
    }

    #[test]
    fn allowed_tools_from_extra_reads_the_key_on_its_own() {
        use serde_json::json;
        assert_eq!(allowed_tools_from_extra(&json!({"skills": []})), Ok(None));
        assert_eq!(allowed_tools_from_extra(&json!("not an object")), Ok(None));
        assert_eq!(
            allowed_tools_from_extra(&json!({"allowed_tools": ["Read"], "max_turns": "not a number"})),
            Ok(Some(vec!["Read".to_owned()])),
            "a bad value in another key does not affect the list"
        );
        assert_eq!(
            allowed_tools_from_extra(&json!({"allowed_tools": "Read"})),
            Err("must be an array of strings".to_owned()),
            "an unreadable stored list is an error, never no list"
        );
        assert_eq!(
            allowed_tools_from_extra(&json!({"allowed_tools": null})),
            Err("must be an array of strings, not null".to_owned())
        );
    }
}
