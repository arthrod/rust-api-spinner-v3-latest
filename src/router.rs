// api_spinner/src/router.rs
// Handles incoming API requests and routes them appropriately.

use crate::{
    models::{self, ContentPart, MessageContent}, // Removed ApiKeyInfo from here, Added MessageContent, ContentPart
    providers::ProviderError,
    routing, // Added import
    AppState,
};
// Removed unused imports: Body, Request, FromRequest
use axum::http::HeaderMap; // To extract request headers
use axum::{
    extract::State,
    http::StatusCode,
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response}, // Corrected sse import
    Json,
};
// Removed incorrect sse function import
use futures_util::{StreamExt, stream}; // Add stream for iter
use serde_json::json;
// Removed unused Infallible import
// Removed unused SerdeError import

// Removed unused: use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{debug, error, info, warn};


/// Determines if the original finish reason from the provider should be preserved.
/// Checks for an explicit flag in the request or auto-detects based on prompt content or model name.
fn should_preserve_finish_reasons(request: &models::ChatCompletionRequest) -> bool {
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

/// Handler for the /v1/chat/completions endpoint.
pub async fn chat_completions_handler(
    State(state): State<AppState>,
    // Use multiple extractors: HeaderMap and Json
    headers: HeaderMap,
    Json(mut payload): Json<models::ChatCompletionRequest>, // Make payload mutable
) -> Response {
    // Log headers using the extracted HeaderMap
    debug!("Received request headers: {:?}", headers);

    // Auto-detect if we should preserve finish reasons and update payload if needed
    let preserve = should_preserve_finish_reasons(&payload);
    if preserve && payload.preserve_finish_reasons.is_none() {
        payload.preserve_finish_reasons = Some(true);
        debug!("Auto-detected need to preserve finish reasons.");
    }

    info!(
        "Received chat completion request for model: {}",
        payload.model
    );
    debug!("Current AppState has {} API keys loaded.", state.api_keys.len());

    if state.api_keys.is_empty() {
        error!("No API keys loaded.");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": "No API keys configured", "type": "configuration_error"}})),
        ).into_response();
    }

    // --- Select Key using Routing Module ---
    let selected_key_result = routing::select_key(&state, &payload).await;

    let selected_key = match selected_key_result {
        Ok(key_info) => {
            info!(
                "Selected key '{}' (Provider: {}) using strategy '{}'",
                key_info.id, key_info.provider, state.routing_strategy
            );
            key_info
        }
        Err(response) => {
            // select_key already logged the specific error (no keys, all rate limited)
            return response;
        }
    };

    // --- Call Provider Adapter ---
    let provider_name = selected_key.provider.to_string(); // Clone provider name
    let http_client = &state.http_client;

    let Some(adapter) = state.providers.get(&provider_name) else { // Use reference for lookup
        error!("Internal Error: Provider '{}' selected but not found in configured providers map.", provider_name);
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": format!("Internal configuration error: Provider '{}' adapter not found.", provider_name), "type": "internal_error"}})),
        ).into_response();
    };

    // --- Call appropriate adapter method based on stream flag ---
    if payload.stream == Some(true) {
        // --- Streaming Request ---
        info!("Dispatching to streaming adapter method.");
        let preserve = payload.preserve_finish_reasons.unwrap_or(false); // Get the flag value

        // Get the stream from the adapter
        let mut provider_stream = adapter.chat_completions_stream(&payload, &selected_key.key, http_client, preserve).await;

        // --- Check the first item for immediate error ---
        let first_item = provider_stream.next().await;

        // Use a block to return the response from the match
        match first_item {
            Some(Err(e)) => {
                // If the first item is an error, handle it immediately and return an HTTP error response
                error!(key_id = %selected_key.id, provider = %provider_name, error = %e, "Initial stream error from provider");
                // Update rate limiter even on initial error if it was a rate limit error
                if matches!(e, ProviderError::RateLimitExceeded) {
                    state.rate_limiter.update_usage(&selected_key.id, 0); // Count request
                    warn!(key_id = %selected_key.id, "Rate limit hit on initial stream attempt.");
                }
                handle_provider_error(e) // Return the Response directly
            }
            Some(Ok(first_chunk)) => {
                // First item is valid, proceed with SSE
                info!("Successfully initiated stream using key '{}'", selected_key.id);
                // Update rate limiter (request count only for streams)
                state.rate_limiter.update_usage(&selected_key.id, 0);
                warn!(key_id = %selected_key.id, "Usage info not processed for streaming response in main handler. Updated request count only.");

                // Reconstruct the stream starting with the first chunk we already took
                let remaining_stream = stream::iter(std::iter::once(Ok(first_chunk))).chain(provider_stream);
                
                // Clone the model name from the request to use in the final done chunk
                let model_name = payload.model.clone();
                
                // Create a stream that will add a properly formatted done chunk at the end
                let sse_stream = remaining_stream
                    .map(move |result| -> Result<Event, ProviderError> {
                        match result {
                            Ok(chunk) => {
                                match serde_json::to_string(&chunk) {
                                    Ok(json_str) => {
                                        // Log the exact JSON string being sent in the SSE event
                                        debug!(json_data = %json_str, "SSE Stream: Sending JSON data");
                                        // Ensure proper SSE formatting with data: prefix and double newlines
                                        Ok(Event::default().data(json_str).event("message"))
                                    }
                                    Err(e) => {
                                        error!(error = %e, "Failed to serialize ChatCompletionChunk for SSE");
                                        Err(ProviderError::Other(format!("Failed to serialize stream chunk: {}", e)))
                                    }
                                }
                            }
                            Err(e) => {
                                let key_id_for_log = selected_key.id.clone();
                                let provider_for_log = provider_name.clone();
                                error!(key_id = %key_id_for_log, provider = %provider_for_log, error = %e, "Error received during stream");
                                Err(e) // Propagate the original ProviderError
                            }
                        }
                    })
                    .chain(stream::once(async move {
                        // Create a proper termination chunk with the same model name as the request
                        let done_chunk = models::ChatCompletionChunk::done(&model_name);
                        
                        match serde_json::to_string(&done_chunk) {
                            Ok(json_str) => {
                                debug!(json_data = %json_str, "SSE Stream: Sending final DONE chunk");
                                Ok(Event::default().data(json_str).event("message"))
                            }
                            Err(e) => {
                                error!(error = %e, "Failed to serialize final DONE chunk");
                                Err(ProviderError::Other(format!("Failed to serialize final DONE chunk: {}", e)))
                            }
                        }
                    }));

                // Return the SSE response with keep-alive settings
                Sse::new(sse_stream)
                    .keep_alive(KeepAlive::new()
                        .interval(std::time::Duration::from_secs(15))
                        .text("keep-alive"))
                    .into_response()
            }
            None => {
                // Stream ended immediately without error or data - unusual but possible
                warn!(key_id = %selected_key.id, provider = %provider_name, "Provider stream ended immediately without data or error.");
                // Update rate limiter anyway as an attempt was made
                state.rate_limiter.update_usage(&selected_key.id, 0);
                // Return an empty successful response (or perhaps an error?) - let's return empty OK for now
                (StatusCode::OK, Json(json!({"message": "Stream ended immediately"}))).into_response()
            }
        }
    } else {
        // --- Non-Streaming Request ---
        info!("Dispatching to non-streaming adapter method.");
        let preserve = payload.preserve_finish_reasons.unwrap_or(false); // Get the flag value
        match adapter.chat_completions(&payload, &selected_key.key, http_client, preserve).await {
            Ok(non_stream_response) => {
                // Handle successful non-streaming response
                if let Some(usage) = &non_stream_response.usage {
                    let tokens_used = usage.prompt_tokens + usage.completion_tokens;
                    state.rate_limiter.update_usage(&selected_key.id, tokens_used);
                    info!(key_id = %selected_key.id, prompt_tokens = usage.prompt_tokens, completion_tokens = usage.completion_tokens, "Updated rate limit usage");
                } else {
                    state.rate_limiter.update_usage(&selected_key.id, 0);
                    warn!(key_id = %selected_key.id, "Usage info missing in provider response. Updated request count only.");
                }
                info!("Successfully processed non-streaming request using key '{}'", selected_key.id);
                // Use the correct variable name here
                (StatusCode::OK, Json(non_stream_response)).into_response()
            }
            Err(e) => {
                // Handle provider errors for non-streaming call
                error!(key_id = %selected_key.id, provider = %provider_name, error = %e, "Non-streaming provider adapter failed");
                handle_provider_error(e)
            }
        }
    }
} // End of chat_completions_handler

/// Helper function to map ProviderError to an Axum Response
fn handle_provider_error(e: ProviderError) -> Response {
    match e {
        ProviderError::RateLimitExceeded => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "Upstream provider rate limit exceeded.", "type": "provider_rate_limit"}})),
        ).into_response(),
        ProviderError::InvalidApiKey => (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "Invalid API Key provided for the upstream provider.", "type": "authentication_error"}})),
        ).into_response(),
        ProviderError::ApiError { status, body } => {
            warn!(upstream_status = %status, upstream_body = %body, "Upstream provider API error");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "The upstream provider returned an error.", "type": "provider_error"}})),
            ).into_response()
        },
         ProviderError::UnsupportedFeature(message) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("The requested feature is not supported by the selected provider: {}", message),
                    "type": "invalid_request_error"
                }
            })),
        ).into_response(),
        ProviderError::HttpRequest(_) | ProviderError::ParseError(_) | ProviderError::ConfigError(_) | ProviderError::Other(_) => {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "An internal error occurred while processing the request.", "type": "internal_error"}})),
            ).into_response()
        }
    }
} // End of handle_provider_error


#[cfg(test)]
mod tests {
    use super::should_preserve_finish_reasons; // Import specific function instead of wildcard
    // Removed duplicate super::*
    use crate::models::{ChatMessage, ChatCompletionRequest, MessageContent, Role, ContentPart, TextPart}; // Kept used models
    // Removed unused test_utils imports
    // Removed unused ApiKeyInfo
    // Removed unused ProviderAdapter
    // Removed unused header, HeaderValue
    // Removed unused HashMap
    // Removed unused Ordering, Arc
    // Removed unused StatusCode
    // Removed unused json


    // --- Unit tests for should_preserve_finish_reasons ---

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

    // Test helpers are now in test_utils
}
