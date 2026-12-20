//! Bounded, turn-aware chat context.
//!
//! Ported behaviour from the original `buildChatModelContext`, with an added
//! guard: tool-result messages stay attached to the turn that produced them.

use crate::{config::AgentConfig, storage::ConversationMessage};

const MAX_COMPLETED_TURNS: usize = 8;

fn serialized_size(message: &ConversationMessage) -> usize {
    serde_json::to_string(message).map(|s| s.len()).unwrap_or(0)
}

pub fn build_chat_context(
    messages: &[ConversationMessage],
    config: &AgentConfig,
) -> Vec<ConversationMessage> {
    let mut completed_turns: Vec<Vec<ConversationMessage>> = Vec::new();
    let mut pending_user: Option<ConversationMessage> = None;

    for message in messages {
        if message.role == "user" {
            // A later send supersedes older unanswered client history.
            pending_user = Some(message.clone());
            continue;
        }
        if message.role == "assistant" {
            if let Some(user) = pending_user.take() {
                completed_turns.push(vec![user, message.clone()]);
            } else if let Some(last) = completed_turns.last_mut() {
                last.push(message.clone());
            }
        }
        // Tool-role messages (if persisted) attach to the last completed turn
        // only when no new user turn is pending, preventing cross-turn drift.
        if message.role == "tool" && pending_user.is_none() {
            if let Some(last) = completed_turns.last_mut() {
                last.push(message.clone());
            }
        }
    }

    // The current pending request is always kept, even when it alone exceeds
    // the context budget.
    let mut selected: Vec<ConversationMessage> = Vec::new();
    let mut total_chars = 0usize;
    if let Some(user) = pending_user {
        total_chars = serialized_size(&user);
        selected.push(user);
    }
    let mut message_count = selected.len();

    // Walk backward over at most the latest eight completed turns. Trimming is
    // turn-atomic: never keep an assistant or tool message after dropping the
    // user message that started its turn.
    let start = completed_turns.len().saturating_sub(MAX_COMPLETED_TURNS);
    let recent_turns = completed_turns.into_iter().skip(start);
    for turn in recent_turns.rev() {
        if message_count + turn.len() > config.max_context_messages {
            break;
        }
        let turn_chars: usize = turn.iter().map(serialized_size).sum();
        if !selected.is_empty() && total_chars + turn_chars > config.max_context_chars {
            break;
        }
        total_chars += turn_chars;
        message_count += turn.len();
        let mut combined = turn;
        combined.extend(selected);
        selected = combined;
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(id: &str, role: &str, text: &str) -> ConversationMessage {
        ConversationMessage {
            id: id.into(),
            role: role.into(),
            text: text.into(),
            tool_calls: vec![],
        }
    }

    fn ids(messages: &[ConversationMessage]) -> Vec<&str> {
        messages.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn drops_unanswered_stale_user_messages() {
        let history = vec![
            message("old", "user", "draft a response"),
            message("hi1", "user", "hi"),
            message("hi2", "user", "hello"),
            message("latest", "user", "show me the inbox"),
        ];
        assert_eq!(
            ids(&build_chat_context(&history, &AgentConfig::default())),
            vec!["latest"]
        );
    }

    #[test]
    fn keeps_last_eight_completed_turns_plus_current() {
        let mut history = Vec::new();
        for i in 0..10 {
            history.push(message(&format!("u{i}"), "user", &format!("q{i}")));
            history.push(message(&format!("a{i}"), "assistant", &format!("a{i}")));
        }
        history.push(message("current", "user", "new question"));
        let result = build_chat_context(&history, &AgentConfig::default());
        let result_ids = ids(&result);
        assert_eq!(result_ids.len(), 17);
        assert_eq!(result_ids[0], "u2");
        assert_eq!(*result_ids.last().unwrap(), "current");
    }

    #[test]
    fn bounds_context_but_keeps_newest_message() {
        let history = vec![
            message("old", "user", &"x".repeat(45_000)),
            message("answer", "assistant", "old answer"),
            message("latest", "user", "latest question"),
        ];
        assert_eq!(
            ids(&build_chat_context(&history, &AgentConfig::default())),
            vec!["latest"]
        );
    }

    #[test]
    fn does_not_mutate_input() {
        let history = vec![message("a", "user", "q"), message("b", "user", "latest")];
        let before = history.clone();
        let _ = build_chat_context(&history, &AgentConfig::default());
        assert_eq!(history, before);
    }

    #[test]
    fn trims_whole_turns_and_never_keeps_an_orphan_answer() {
        // The newest completed turn has a huge user message and a tiny
        // assistant reply. A per-message budget walk would keep the reply
        // (which fits) and drop the question; the atomic walk must skip the
        // whole turn and keep the older complete turn instead.
        let history = vec![
            message("a-user", "user", "older question"),
            message("a-assistant", "assistant", "older answer"),
            message("b-user", "user", &"x".repeat(1_000)),
            message("b-assistant", "assistant", "ok"),
            message("latest", "user", "current question"),
        ];
        let config = AgentConfig {
            max_context_chars: 400,
            ..Default::default()
        };
        let result = build_chat_context(&history, &config);
        // The oversized turn blocks older context, matching the upstream
        // "stop at the first turn that does not fit" rule. The old
        // per-message walk kept `b-assistant` without `b-user`.
        assert_eq!(ids(&result), vec!["latest"]);
    }
}
