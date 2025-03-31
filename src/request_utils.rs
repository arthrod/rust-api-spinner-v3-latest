// src/request_utils.rs
use crate::models::{self, ContentPart, MessageContent}; // Removed unused ChatCompletionRequest, ChatMessage, Role, TextPart

/// Determines if the original finish reason from the provider should be preserved.
/// Checks for an explicit flag in the request or auto-detects based on prompt content or model name.
pub fn should_preserve_finish_reasons(request: &models::ChatCompletionRequest) -> bool {
    // Check explicit flag first
    if let Some(true) = request.preserve_finish_reasons {
        return true;
    }

    // Auto-detect based on message content (case-insensitive checks)
    let markers = [
        "[memory bank",
        "[umb",
        "handoff",
        "update memory bank",
    ];
    for message in &request.messages {
        if let MessageContent::Text(text) = &message.content {
            let lower_text = text.to_lowercase();
            if markers.iter().any(|&marker| lower_text.contains(marker)) {
                return true;
            }
        } else if let MessageContent::Parts(parts) = &message.content {
            for part in parts {
                if let ContentPart::Text(text_part) = part {
                    let lower_text = text_part.text.to_lowercase();
                    if markers.iter().any(|&marker| lower_text.contains(marker)) {
                        return true;
                    }
                }
            }
        }
    }

    // Check model name for client-specific models (case-insensitive)
    let lower_model = request.model.to_lowercase();
    if lower_model.contains("roo") || lower_model.contains("cline") {
        return true;
    }

    // Default to false
    false
}


#[cfg(test)]
mod tests {
    use super::should_preserve_finish_reasons; // Import specific function
    use crate::models::{ChatMessage, ChatCompletionRequest, MessageContent, Role, ContentPart, TextPart}; // Kept used models

    // Helper to create a test request for the detection function
    fn create_preserve_test_request(
        model: &str,
        messages: Vec<ChatMessage>,
        preserve_flag: Option<bool>,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.to_string(),
            messages,
            temperature: None,
            top_p: None,
            n: None,
            stream: None,
            stop: None,
            max_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            user: None,
            preserve_finish_reasons: preserve_flag,
        }
    }

    #[test]
    fn test_preserve_flag_true() {
        let req = create_preserve_test_request("test-model", vec![], Some(true));
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_flag_false() {
        let req = create_preserve_test_request("test-model", vec![], Some(false));
        assert!(!should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_flag_none_no_markers() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: MessageContent::Text("Hello there".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(!should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_memory_bank() {
        let messages = vec![ChatMessage {
            role: Role::System,
            content: MessageContent::Text("System prompt [MEMORY BANK ACTIVE]".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_umb() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: MessageContent::Text("Please run [UMB]".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_handoff() {
        let messages = vec![ChatMessage {
            role: Role::Assistant,
            content: MessageContent::Text("HANDOFF COMPLETE TO: code".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_update_memory_bank() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: MessageContent::Text("Action: Update Memory Bank".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_case_insensitive() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: MessageContent::Text("perform [MeMoRy BaNk] read".to_string()),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_marker_in_parts() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Text(TextPart { r#type: "text".to_string(), text: "First part.".to_string() }),
                ContentPart::Text(TextPart { r#type: "text".to_string(), text: "Then [UMB] happens.".to_string() })
            ]),
            tool_calls: None,
        }];
        let req = create_preserve_test_request("test-model", messages, None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_model_roo() {
        let req = create_preserve_test_request("claude-3-opus-roo-v1", vec![], None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_model_cline() {
        let req = create_preserve_test_request("gpt-4-turbo-cline", vec![], None);
        assert!(should_preserve_finish_reasons(&req));
    }

    #[test]
    fn test_preserve_model_case_insensitive() {
        let req = create_preserve_test_request("My-Roo-Model", vec![], None);
        assert!(should_preserve_finish_reasons(&req));
    }
}