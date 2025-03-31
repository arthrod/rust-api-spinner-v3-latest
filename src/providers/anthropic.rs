use crate::models::{ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Role, ChatCompletionChoice, Usage, FinishReason, ChatCompletionChunk}; // Added CustomFinishReason, ChatCompletionChunk
use crate::providers::{ProviderAdapter, ProviderError};
use async_trait::async_trait;
use futures_util::stream::Stream; // Added Stream
use reqwest::{Client, header}; // Removed unused StatusCode
use std::pin::Pin; // Added Pin
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tracing::{error, info, instrument};
// use uuid::Uuid; // Removed unused Uuid

use crate::models::MessageContent;
// --- Anthropic Specific Request/Response Structs (Based on Messages API) ---

#[derive(Serialize, Debug)]
struct AnthropicMessageRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    system: Option<String>, // System prompt
    max_tokens: u32, // Required by Anthropic
    // TODO: Add other parameters like temperature, top_p, top_k, stop_sequences, stream later
    // temperature: Option<f32>,
    // top_p: Option<f32>,
    // top_k: Option<u32>,
    // stop_sequences: Option<Vec<String>>,
    // stream: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone)] // Added Clone
struct AnthropicMessage {
    _role: String, // "user" or "assistant"
    content: String, // Simple text content for now
    // TODO: Support complex content later (e.g., list of blocks)
}

#[derive(Deserialize, Debug)]
struct AnthropicMessageResponse {
    id: String,
    #[serde(rename = "type")]
    _response_type: String, // e.g., "message"
    _role: String, // Should be "assistant"
    content: Vec<AnthropicContentBlock>,
    model: String,
    stop_reason: Option<String>, // e.g., "end_turn", "max_tokens", "stop_sequence"
    _stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Deserialize, Debug)]
struct AnthropicContentBlock {
    #[serde(rename = "type")]
    block_type: String, // e.g., "text"
    text: String,
}

#[derive(Deserialize, Debug)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[derive(Deserialize, Debug)]
struct AnthropicErrorResponse {
    #[serde(rename = "type")]
    _error_type: String, // e.g., "error"
    error: AnthropicErrorDetail,
}

#[derive(Deserialize, Debug)] // Added Deserialize derive
struct AnthropicErrorDetail {
    #[serde(rename = "type")]
    detail_type: String, // e.g., "invalid_request_error", "authentication_error", "permission_error", "not_found_error", "rate_limit_error", "api_error", "overloaded_error"
    message: String,
}


// --- Adapter Implementation ---

#[derive(Debug, Clone)]
pub struct AnthropicAdapter;

impl AnthropicAdapter {
    pub fn new() -> Self {
        Self
    }

    // Helper to translate OpenAI messages to Anthropic messages
    // Also extracts the system message
    fn translate_messages_to_anthropic(messages: &[ChatMessage]) -> (Option<String>, Vec<AnthropicMessage>) {
        let mut system_message: Option<String> = None;
        let mut anthropic_messages = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    // Anthropic prefers a single top-level 'system' parameter
                    let system_text = match &msg.content {
                        MessageContent::Text(s) => s.clone(),
                        _ => {
                            tracing::warn!("System message has non-text content, using placeholder for Anthropic.");
                            "[Unsupported System Content]".to_string()
                        }
                    };
                    if system_message.is_none() {
                         system_message = Some(system_text.clone()); // Assign extracted text
                    } else {
                        // Append to existing system message if multiple are found (though not ideal for Anthropic)
                        system_message = system_message.map(|s| format!("{}\n{}", s, &system_text)); // Use extracted text reference in format!
                        tracing::warn!("Multiple system messages found; concatenating for Anthropic 'system' parameter.");
                    }
                }
                Role::User | Role::Assistant => {
                    // Determine role string based on actual role
                    let role_str = if msg.role == Role::User { "user" } else { "assistant" };
                    // Extract text content, skip if not text
                    let content_text = match &msg.content {
                         MessageContent::Text(s) => s.clone(),
                         _ => {
                              tracing::warn!("{} message has non-text content, skipping for Anthropic.", role_str);
                              continue; // Skip this message if content is not text
                         }
                    };
                    // Push the message with extracted text content
                    anthropic_messages.push(AnthropicMessage {
                        _role: role_str.to_string(), // Corrected field name
                        content: content_text, // Use the extracted String
                    });
                }
                 Role::Tool => {
                    // TODO: Handle tool messages later if Anthropic supports them in this API version
                    tracing::warn!("Tool messages are not yet supported for Anthropic adapter and will be ignored.");
                }
            }
        }
        (system_message, anthropic_messages)
    }

     // Helper to translate Anthropic response to OpenAI response
    fn translate_anthropic_response(anthropic_response: AnthropicMessageResponse, _request_model: &str) -> Result<ChatCompletionResponse, ProviderError> { // _request_model unused but kept for trait signature

        // Combine content blocks into a single string (simple approach)
        let original_message = anthropic_response.content
            .iter()
            .filter(|block| block.block_type == "text")
            .map(|block| block.text.clone())
            .collect::<Vec<String>>()
            .join("\n"); // Join multiple text blocks if they exist
            
        // Check if the message is empty or contains only tool calls (XML-like tags)
        let contains_only_tool_calls = !original_message.is_empty() &&
            original_message.trim().starts_with("<") &&
            (original_message.contains("<read_file>") ||
             original_message.contains("<read_files>") ||
             original_message.contains("<thinking>") ||
             original_message.contains("<execute_command>") ||
             original_message.contains("<search_files>") ||
             original_message.contains("<list_files>"));
        
        // If the message is empty or contains only tool calls, add a placeholder message
        let message_text = if original_message.is_empty() || contains_only_tool_calls {
            // Add a placeholder message to ensure there's always some text content
            // This prevents the client from showing the "no assistant messages" error
            if original_message.is_empty() {
                "I'm processing your request.".to_string()
            } else {
                "I'm processing your request. Please wait while I access the necessary information.\n\n".to_string() + &original_message
            }
        } else {
            original_message
        };

        let finish_reason = match anthropic_response.stop_reason.as_deref() {
            Some("end_turn") | Some("stop_sequence") => FinishReason::Stop,
            Some("max_tokens") => FinishReason::Length,
            _ => FinishReason::Stop, // Default or consider error? Anthropic might have other reasons.
        };

        // Ensure casting to u64
        let usage = Usage {
             prompt_tokens: anthropic_response.usage.input_tokens as u64,
             completion_tokens: anthropic_response.usage.output_tokens as u64,
             total_tokens: (anthropic_response.usage.input_tokens + anthropic_response.usage.output_tokens) as u64,
        };

        Ok(ChatCompletionResponse {
            id: anthropic_response.id, // Use Anthropic's ID
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp() as u64, // Approximation
            model: anthropic_response.model, // Use the model reported by Anthropic
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: Role::Assistant, // Anthropic response role is always assistant
                    content: MessageContent::Text(message_text), // Correctly wrap String in Text variant
                    tool_calls: None, // Add missing field
                },
                finish_reason: Some(finish_reason.to_string()), // Convert to String
                logprobs: None, // Add missing field
            }],
            usage: Some(usage),
            system_fingerprint: None, // Add missing field
        })
    }
}

#[async_trait]
impl ProviderAdapter for AnthropicAdapter {
    #[instrument(skip(self, request, api_key, http_client), fields(model = %request.model))]
    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Arc<Client>,
        _preserve_finish_reasons: bool, // Added flag, marked unused
    ) -> Result<ChatCompletionResponse, ProviderError> {
        info!("Calling Anthropic adapter");

        // 1. Translate Request
        let (system_prompt, anthropic_messages) = Self::translate_messages_to_anthropic(&request.messages);

        // Anthropic requires messages
        if anthropic_messages.is_empty() {
             error!("Cannot call Anthropic API with empty messages.");
             return Err(ProviderError::Other("Cannot call Anthropic API with empty messages.".to_string()));
        }
        // Anthropic requires max_tokens
        let max_tokens = request.max_tokens.map(|t| t as u32).unwrap_or(1024); // Default if not provided

        let anthropic_request = AnthropicMessageRequest {
            model: request.model.clone(),
            messages: anthropic_messages,
            system: system_prompt,
            max_tokens,
            // TODO: Map other parameters like temperature, etc.
        };

        // 2. Construct URL and Headers
        let url = "https://api.anthropic.com/v1/messages";
        let mut headers = header::HeaderMap::new();
        headers.insert("x-api-key", header::HeaderValue::from_str(api_key).map_err(|e| ProviderError::ConfigError(format!("Invalid API key format: {}", e)))?);
        headers.insert("anthropic-version", header::HeaderValue::from_static("2023-06-01")); // Required header
        headers.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("application/json"));

        // 3. Make HTTP Request
        let response = http_client
            .post(url)
            .headers(headers)
            .json(&anthropic_request)
            .send()
            .await
            .map_err(|e| {
                error!("Anthropic request failed: {}", e);
                ProviderError::HttpRequest(e)
            })?;

        // 4. Handle Response
        let status = response.status();
        let response_bytes = response.bytes().await.map_err(|e| {
             error!("Failed to read Anthropic response bytes: {}", e);
             ProviderError::HttpRequest(e)
        })?;


        if status.is_success() {
            let parsed_response: AnthropicMessageResponse =
                serde_json::from_slice(&response_bytes).map_err(|e| {
                    error!("Failed to parse Anthropic success response: {}", e);
                    // Provide more context on parsing failure
                    let body_string = String::from_utf8_lossy(&response_bytes);
                    error!("Response body: {}", body_string);
                    ProviderError::Other(format!("Failed to parse Anthropic success response: {}. Body: {}", e, body_string))
                })?;
            info!("Anthropic call successful");
            // 5. Translate Response back to OpenAI format
            Self::translate_anthropic_response(parsed_response, &request.model)

        } else {
            // Attempt to parse Anthropic's specific error structure
            let error_body_str = String::from_utf8_lossy(&response_bytes);
            error!(%status, body = %error_body_str, "Anthropic API returned error");

            let parsed_error: Result<AnthropicErrorResponse, _> = serde_json::from_slice(&response_bytes);

            if let Ok(anthropic_error) = parsed_error {
                 match anthropic_error.error.detail_type.as_str() {
                    "rate_limit_error" => Err(ProviderError::RateLimitExceeded),
                    "authentication_error" | "permission_error" => Err(ProviderError::InvalidApiKey),
                    "invalid_request_error" => Err(ProviderError::ApiError { status, body: format!("Invalid Request: {}", anthropic_error.error.message) }),
                    // Consider mapping other Anthropic errors more specifically if needed
                    _ => Err(ProviderError::ApiError { status, body: format!("{} ({})", anthropic_error.error.message, anthropic_error.error.detail_type) }),
                }
            } else {
                // Fallback if parsing the specific error fails
                 Err(ProviderError::ApiError {
                    status,
                    body: error_body_str.to_string(),
                })
            }
        }
    }

    // Add the stream method signature to match the trait, using default implementation
    async fn chat_completions_stream(
        &self,
        _request: &ChatCompletionRequest,
        _api_key: &str,
        _http_client: &Arc<Client>,
        _preserve_finish_reasons: bool, // Added flag, marked unused
    ) -> Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProviderError>> + Send>> {
        // Use the default trait implementation
        <Self as ProviderAdapter>::chat_completions_stream(self, _request, _api_key, _http_client, _preserve_finish_reasons).await
    }
}

// TODO: Add tests for translation logic and potentially mock API calls