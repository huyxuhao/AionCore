use std::sync::Arc;

use aionui_api_types::{ConversationRuntimeSummary, TurnTokenUsage, WebSocketMessage};
use aionui_common::{ErrorChain, now_ms};
use aionui_db::{ConversationRowUpdate, IConversationRepository};
use aionui_realtime::EventBroadcaster;
use serde_json::json;
use tracing::{debug, error};

use crate::runtime_persistence::{RuntimePersistenceCoordinator, RuntimeWriteKind};

#[derive(Clone)]
pub struct RuntimeCompletionPublisher {
    user_id: String,
    repo: Arc<dyn IConversationRepository>,
    broadcaster: Arc<dyn EventBroadcaster>,
    persistence: RuntimePersistenceCoordinator,
}

impl RuntimeCompletionPublisher {
    pub fn new(
        user_id: String,
        repo: Arc<dyn IConversationRepository>,
        broadcaster: Arc<dyn EventBroadcaster>,
        persistence: RuntimePersistenceCoordinator,
    ) -> Self {
        Self {
            user_id,
            repo,
            broadcaster,
            persistence,
        }
    }

    /// `total_usage` is added to the payload only when `Some`; otherwise the key
    /// is absent (not `null`), so the event stays as it was for every turn
    /// that has no figure.
    #[tracing::instrument(skip_all, fields(conversation_id = %conversation_id, turn_id = %turn_id))]
    pub async fn publish(
        &self,
        conversation_id: &str,
        turn_id: &str,
        runtime: Option<ConversationRuntimeSummary>,
        total_usage: Option<TurnTokenUsage>,
    ) {
        if !self
            .persistence
            .allows(conversation_id, RuntimeWriteKind::ConversationFinished)
        {
            debug!(
                conversation_id,
                turn_id, "turn completion skipped by runtime persistence policy"
            );
            return;
        }

        match self.repo.get(&self.user_id, conversation_id).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                debug!(
                    conversation_id,
                    turn_id, "turn completion skipped because conversation row is missing"
                );
                return;
            }
            Err(error) => {
                error!(
                    conversation_id,
                    turn_id,
                    error = %ErrorChain(&error),
                    "turn completion skipped because conversation row lookup failed"
                );
                return;
            }
        }

        let update = ConversationRowUpdate {
            status: Some("finished".to_owned()),
            updated_at: Some(now_ms()),
            ..Default::default()
        };
        if let Err(error) = self.repo.update(&self.user_id, conversation_id, &update).await {
            error!(
                conversation_id,
                turn_id,
                error = %ErrorChain(&error),
                "Failed to update conversation status"
            );
            return;
        }

        let mut payload = json!({
            "user_id": self.user_id,
            "conversation_id": conversation_id,
            "session_id": conversation_id,
            "turn_id": turn_id,
            "status": "finished",
            "canSendMessage": true,
            "runtime": runtime,
        });
        if let Some(total_usage) = total_usage {
            payload["total_usage"] = json!(total_usage);
        }
        self.broadcaster
            .broadcast(WebSocketMessage::new("turn.completed", payload));

        debug!(conversation_id, turn_id, status = "finished", "Turn completed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_state::ConversationRuntimeStateService;
    use aionui_db::models::ConversationRow;
    use aionui_db::{IUserRepository, SqliteConversationRepository, SqliteUserRepository, init_database_memory};
    use aionui_realtime::BroadcastEventBus;

    const TODAY_KEYS: [&str; 7] = [
        "canSendMessage",
        "conversation_id",
        "runtime",
        "session_id",
        "status",
        "turn_id",
        "user_id",
    ];

    async fn publish_and_capture(total_usage: Option<TurnTokenUsage>) -> serde_json::Value {
        let db = init_database_memory().await.unwrap();
        let user = SqliteUserRepository::new(db.pool().clone())
            .create_user("user-1", "hash")
            .await
            .unwrap();
        let repo = Arc::new(SqliteConversationRepository::new(db.pool().clone()));
        repo.create(&ConversationRow {
            id: "conv-1".into(),
            user_id: user.id.clone(),
            name: "test".into(),
            r#type: "aionrs".into(),
            extra: "{}".into(),
            model: None,
            status: Some("running".into()),
            source: Some("aionui".into()),
            channel_chat_id: None,
            pinned: false,
            pinned_at: None,
            created_at: now_ms(),
            updated_at: now_ms(),
            project_id: None,
            folder_id: None,
            name_source: None,
        })
        .await
        .unwrap();
        let bus = Arc::new(BroadcastEventBus::new(8));
        let mut rx = bus.subscribe();
        let persistence = RuntimePersistenceCoordinator::new(Arc::new(ConversationRuntimeStateService::default()));
        let publisher = RuntimeCompletionPublisher::new(user.id, repo, bus, persistence);

        publisher.publish("conv-1", "turn-1", None, total_usage).await;

        let event = rx.try_recv().expect("turn.completed broadcast");
        assert_eq!(event.name, "turn.completed");
        event.data
    }

    fn keys(payload: &serde_json::Value) -> Vec<&str> {
        let mut keys: Vec<&str> = payload.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }

    #[tokio::test]
    async fn publish_without_usage_keeps_todays_payload_keys() {
        let payload = publish_and_capture(None).await;

        assert_eq!(keys(&payload), TODAY_KEYS);
        assert!(payload.get("total_usage").is_none());
    }

    #[tokio::test]
    async fn publish_with_usage_adds_only_total_usage() {
        let usage = TurnTokenUsage {
            input_tokens: 150,
            output_tokens: 7,
            cache_creation_tokens: 20,
            cache_read_tokens: 30,
        };
        let payload = publish_and_capture(Some(usage)).await;

        let mut expected = TODAY_KEYS.to_vec();
        expected.push("total_usage");
        expected.sort_unstable();
        assert_eq!(keys(&payload), expected);
        assert_eq!(
            payload["total_usage"],
            json!({
                "input_tokens": 150,
                "output_tokens": 7,
                "cache_creation_tokens": 20,
                "cache_read_tokens": 30,
            })
        );
    }
}
