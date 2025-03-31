// --- Adapter Implementation ---
// Removed unused imports

const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

#[derive(Debug, Clone)]
pub struct GeminiAdapter {
    pub base_url: String,
}


impl GeminiAdapter {
    pub fn new() -> Self {
        Self {
            base_url: GEMINI_DEFAULT_BASE_URL.to_string(),
        }
    }

    
    pub fn new_with_base_url(base_url: String) -> Self {
        Self { base_url }
    }

    // Helper function to map OpenAI model names to Gemini model names
    fn map_model_name(&self, openai_model: &str) -> String {
        // If the model already starts with "gemini-", assume it's already a Gemini model
        if openai_model.starts_with("gemini-") {
            return openai_model.to_string();
        }

        // Map common OpenAI models to Gemini equivalents
        match openai_model {
            "gpt-3.5-turbo" => "gemini-1.5-flash",
            "gpt-4" | "gpt-4-turbo" => "gemini-1.5-pro",
            "gpt-4-vision" => "gemini-1.5-pro", // Vision-capable model
            _ => {
                // Default to gemini-1.5-flash for unknown models
                tracing::warn!(model = %openai_model, "Unknown OpenAI model name, defaulting to gemini-1.5-flash");
                "gemini-1.5-flash".to_string()
            }
        }.to_string()
    }

    // Helper function to map Gemini finish reasons to OpenAI finish reasons
    fn map_finish_reason(&self, gemini_reason: Option<&str>) -> Option<String> {
        match gemini_reason {
            Some("STOP") => Some("stop".to_string()),
            Some("MAX_TOKENS") => Some("length".to_string()),
            Some("SAFETY") => Some("content_filter".to_string()),
            Some("RECITATION") => Some("content_filter".to_string()), // Map recitation to content_filter
            Some("OTHER") => Some("stop".to_string()),                // Map OTHER to stop
            Some(other) => {
                tracing::warn!(reason = %other, "Unknown Gemini finish reason, mapping to 'stop'");
                Some("stop".to_string())
            },
            None => None,
        }
    }
}

// Implement OpenAI-compatible endpoint for Gemini
use async_trait::async_trait;
use futures_util::{Stream, StreamExt, stream, future}; // For stream manipulation
use reqwest::{Client, header::{HeaderMap, HeaderValue, CONTENT_TYPE}}; // Added HeaderMap, HeaderValue, CONTENT_TYPE
use serde_json::{Value, json, Map}; // For potential error body parsing and JSON manipulation
use tracing::{debug, error, info, warn};
use std::sync::Arc; // Added Arc
use std::pin::Pin;

use crate::{
    models::{ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk, ChunkChoice, ChatMessageDelta, FinishReason, MessageContent, ContentPart},
    providers::{ProviderAdapter, ProviderError},
};

const GEMINI_OPENAI_COMPAT_PATH: &str = "/v1beta/openai/chat/completions";

#[async_trait]
impl ProviderAdapter for GeminiAdapter {
    fn get_id(&self) -> String {
        "gemini".to_string() // Keep the provider ID as "gemini"
    }

    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Client,
        preserve_finish_reasons: bool,
    ) -> Result<ChatCompletionResponse, ProviderError> {
        // Implementation to call non-streaming endpoint
        // Fix URL construction to avoid duplicate "/v1beta" path segments
        let url = if self.base_url.ends_with("/v1beta") {
            format!("{}/openai/chat/completions", self.base_url)
        } else if self.base_url.ends_with("/v1") || self.base_url.ends_with("/v1/") {
            // Handle case where base URL ends with /v1 or /v1/
            format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
        } else {
            format!("{}{}", self.base_url, GEMINI_OPENAI_COMPAT_PATH)
        };
        info!(target_url = %url, model = %request.model, "Dispatching non-streaming request to Gemini OpenAI-Compat endpoint");

        // Map the model name if needed
        let gemini_model = self.map_model_name(&request.model);
        info!(original_model = %request.model, gemini_model = %gemini_model, "Mapped model name for Gemini");

        // Create a new JSON object with only the supported fields
        let mut request_map = Map::new();
        request_map.insert("model".to_string(), json!(gemini_model));
        
        // Process messages to ensure they have the correct format
        let processed_messages = request.messages.iter().map(|msg| {
            let mut msg_map = serde_json::Map::new();
            msg_map.insert("role".to_string(), json!(msg.role));
            
            // Handle content based on its type
            match &msg.content {
                MessageContent::Text(text) => {
                    msg_map.insert("content".to_string(), json!(text));
                },
                MessageContent::Parts(parts) => {
                    // Convert Parts to a simple text string for compatibility
                    let text = parts.iter().filter_map(|part| {
                        match part {
                            ContentPart::Text(text_part) => Some(text_part.text.clone()),
                            _ => None, // Skip non-text parts for now
                        }
                    }).collect::<Vec<String>>().join("\n");
                    
                    msg_map.insert("content".to_string(), json!(text));
                }
            }
            
            // Add tool_calls if present
            if let Some(tool_calls) = &msg.tool_calls {
                msg_map.insert("tool_calls".to_string(), json!(tool_calls));
            }
            
            serde_json::Value::Object(msg_map)
        }).collect::<Vec<serde_json::Value>>();
        
        request_map.insert("messages".to_string(), json!(processed_messages));
        request_map.insert("stream".to_string(), json!(false)); // Explicitly false for non-streaming
        
        // Add optional fields only if they exist
        if let Some(temp) = request.temperature {
            request_map.insert("temperature".to_string(), json!(temp));
        }
        if let Some(top_p) = request.top_p {
            request_map.insert("top_p".to_string(), json!(top_p));
        }
        if let Some(n) = request.n {
            request_map.insert("n".to_string(), json!(n));
        }
        if let Some(stop) = &request.stop {
            request_map.insert("stop".to_string(), json!(stop));
        }
        if let Some(max_tokens) = request.max_tokens {
            request_map.insert("max_tokens".to_string(), json!(max_tokens));
        }
        if let Some(presence_penalty) = request.presence_penalty {
            request_map.insert("presence_penalty".to_string(), json!(presence_penalty));
        }
        if let Some(user) = &request.user {
            request_map.insert("user".to_string(), json!(user));
        }
        
        // Convert the map to a JSON Value
        let json_value = Value::Object(request_map);
        
        // Serialize to string
        let json_payload_string = serde_json::to_string(&json_value)
            .map_err(|e| {
                error!(error = %e, "Failed to serialize request to JSON string");
                ProviderError::Other(format!("Internal serialization error: {}", e))
            })?;

        // Log the payload for debugging
        debug!(payload = %json_payload_string, "Sending request payload to Gemini");

        let response = http_client
            .post(&url)
            .bearer_auth(api_key)
            .header(CONTENT_TYPE, "application/json") // Set content type manually
            .body(json_payload_string) // Send the serialized string as the body
            .send()
            .await
            .map_err(|e| {
                error!(error = %e, "HTTP request failed");
                ProviderError::HttpRequest(e)
            })?;

        let status = response.status();
        let response_body_bytes = response.bytes().await.map_err(|e| {
            error!(error = %e, "Failed to read response body bytes");
            ProviderError::HttpRequest(e)
        })?;

        if !status.is_success() {
            let body_string = String::from_utf8_lossy(&response_body_bytes).to_string();
            error!(status = %status, body = %body_string, "Gemini OpenAI-Compat API returned error");

            // Try to parse the error response to get more details
            let error_response: Result<Value, _> = serde_json::from_slice(&response_body_bytes);
            
            // Create a more OpenAI-like error response
            return Err(match status.as_u16() {
                401 | 403 => ProviderError::InvalidApiKey,
                429 => ProviderError::RateLimitExceeded,
                _ => {
                    // Extract error message if possible
                    let error_message = if let Ok(error_json) = error_response {
                        if let Some(error_obj) = error_json.get("error") {
                            if let Some(message) = error_obj.get("message") {
                                message.as_str().unwrap_or("Unknown error").to_string()
                            } else {
                                "Unknown error".to_string()
                            }
                        } else {
                            "Unknown error".to_string()
                        }
                    } else {
                        body_string.clone()
                    };
                    
                    ProviderError::ApiError {
                        status,
                        body: format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"api_error\",\"param\":null,\"code\":null}}}}", 
                            error_message.replace("\"", "\\\""))
                    }
                },
            });
        }

        // Deserialize the successful response
        let mut response: ChatCompletionResponse = serde_json::from_slice(&response_body_bytes)
            .map_err(|e| {
                error!(error = %e, "Failed to deserialize successful response");
                ProviderError::ParseError(e)
            })?;
        
        // Map finish reasons if not preserving them
        if !preserve_finish_reasons {
            for choice in &mut response.choices {
                if let Some(finish_reason_str) = choice.finish_reason.as_deref() {
                    choice.finish_reason = self.map_finish_reason(Some(finish_reason_str));
                }
            }
        }
        
        // Ensure the model field matches what was requested
        response.model = request.model.clone();
        
        Ok(response)
    }

    async fn chat_completions_stream(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Client,
        preserve_finish_reasons: bool,
    ) -> Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProviderError>> + Send>> {
        // Implementation to call streaming endpoint
        // Fix URL construction to avoid duplicate "/v1beta" path segments
        let url = if self.base_url.ends_with("/v1beta") {
            format!("{}/openai/chat/completions", self.base_url)
        } else if self.base_url.ends_with("/v1") || self.base_url.ends_with("/v1/") {
            // Handle case where base URL ends with /v1 or /v1/
            format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
        } else {
            format!("{}{}", self.base_url, GEMINI_OPENAI_COMPAT_PATH)
        };
        info!(target_url = %url, model = %request.model, "Dispatching streaming request to Gemini OpenAI-Compat endpoint");

        // Map the model name if needed
        let gemini_model = self.map_model_name(&request.model);
        info!(original_model = %request.model, gemini_model = %gemini_model, "Mapped model name for Gemini");

        // Create a new JSON object with only the supported fields
        let mut request_map = Map::new();
        request_map.insert("model".to_string(), json!(gemini_model));
        
        // Process messages to ensure they have the correct format
        let processed_messages = request.messages.iter().map(|msg| {
            let mut msg_map = serde_json::Map::new();
            msg_map.insert("role".to_string(), json!(msg.role));
            
            // Handle content based on its type
            match &msg.content {
                MessageContent::Text(text) => {
                    msg_map.insert("content".to_string(), json!(text));
                },
                MessageContent::Parts(parts) => {
                    // Convert Parts to a simple text string for compatibility
                    let text = parts.iter().filter_map(|part| {
                        match part {
                            ContentPart::Text(text_part) => Some(text_part.text.clone()),
                            _ => None, // Skip non-text parts for now
                        }
                    }).collect::<Vec<String>>().join("\n");
                    
                    msg_map.insert("content".to_string(), json!(text));
                }
            }
            
            // Add tool_calls if present
            if let Some(tool_calls) = &msg.tool_calls {
                msg_map.insert("tool_calls".to_string(), json!(tool_calls));
            }
            
            serde_json::Value::Object(msg_map)
        }).collect::<Vec<serde_json::Value>>();
        
        request_map.insert("messages".to_string(), json!(processed_messages));
        request_map.insert("stream".to_string(), json!(true)); // Explicitly true for streaming
        
        // Add optional fields only if they exist
        if let Some(temp) = request.temperature {
            request_map.insert("temperature".to_string(), json!(temp));
        }
        if let Some(top_p) = request.top_p {
            request_map.insert("top_p".to_string(), json!(top_p));
        }
        if let Some(n) = request.n {
            request_map.insert("n".to_string(), json!(n));
        }
        if let Some(stop) = &request.stop {
            request_map.insert("stop".to_string(), json!(stop));
        }
        if let Some(max_tokens) = request.max_tokens {
            request_map.insert("max_tokens".to_string(), json!(max_tokens));
        }
        if let Some(presence_penalty) = request.presence_penalty {
            request_map.insert("presence_penalty".to_string(), json!(presence_penalty));
        }
        if let Some(user) = &request.user {
            request_map.insert("user".to_string(), json!(user));
        }
        
        // Convert the map to a JSON Value
        let json_value = Value::Object(request_map);
        
        // Serialize to string
        let json_payload_string = match serde_json::to_string(&json_value) {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "Failed to serialize request to JSON string");
                return Box::pin(stream::once(async {
                    Err(ProviderError::Other(format!("Internal serialization error: {}", e)))
                }));
            }
        };

        // Log the payload for debugging
        debug!(payload = %json_payload_string, "Sending streaming request payload to Gemini");

        // Create the request
        let request_builder = http_client
            .post(&url)
            .bearer_auth(api_key)
            .header(CONTENT_TYPE, "application/json") // Set content type manually
            .body(json_payload_string); // Send the serialized string as the body

        // Send the request and get the response
        let response = match request_builder.send().await {
            Ok(resp) => resp,
            Err(e) => {
                error!(error = %e, "HTTP request failed");
                return Box::pin(stream::once(async {
                    Err(ProviderError::HttpRequest(e))
                }));
            }
        };

        let status = response.status();
        if !status.is_success() {
            // Try to read the error body
            let body_bytes = match response.bytes().await {
                Ok(bytes) => bytes,
                Err(e) => {
                    error!(error = %e, "Failed to read error response body");
                    return Box::pin(stream::once(async {
                        Err(ProviderError::HttpRequest(e))
                    }));
                }
            };

            let body_string = String::from_utf8_lossy(&body_bytes).to_string();
            error!(status = %status, body = %body_string, "Gemini OpenAI-Compat API returned error for streaming request");

            // Try to parse the error response to get more details
            let error_response: Result<Value, _> = serde_json::from_slice(&body_bytes);
            
            let error = match status.as_u16() {
                401 | 403 => ProviderError::InvalidApiKey,
                429 => ProviderError::RateLimitExceeded,
                _ => {
                    // Extract error message if possible
                    let error_message = if let Ok(error_json) = error_response {
                        if let Some(error_obj) = error_json.get("error") {
                            if let Some(message) = error_obj.get("message") {
                                message.as_str().unwrap_or("Unknown error").to_string()
                            } else {
                                "Unknown error".to_string()
                            }
                        } else {
                            "Unknown error".to_string()
                        }
                    } else {
                        body_string.clone()
                    };
                    
                    ProviderError::ApiError {
                        status,
                        body: format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"api_error\",\"param\":null,\"code\":null}}}}", 
                            error_message.replace("\"", "\\\""))
                    }
                },
            };

            return Box::pin(stream::once(async { Err(error) }));
        }

        // Store the original model name for later use
        let original_model = request.model.clone();
        let preserve = preserve_finish_reasons;
        let adapter_clone = self.clone();

        // For successful responses, create a stream from the SSE events
        let stream = response
            .bytes_stream()
            .map(move |result| {
                result.map_err(|e| {
                    error!(error = %e, "Error reading stream bytes");
                    ProviderError::HttpRequest(e)
                })
            })
            .scan(
                (String::new(), false), // (buffer, has_sent_final_chunk)
                move |(buffer, has_sent_final_chunk), bytes_result| {
                    future::ready(match bytes_result {
                        Ok(bytes) => {
                            // Append new data to our buffer
                            buffer.push_str(&String::from_utf8_lossy(&bytes));
                            
                            // Process any complete events in the buffer
                            let mut events = Vec::new();
                            let mut start_idx = 0;
                            
                            // Find complete events (separated by double newlines)
                            while let Some(end_idx) = buffer[start_idx..].find("\n\n") {
                                let event_text = &buffer[start_idx..start_idx + end_idx];
                                start_idx += end_idx + 2; // Move past this event and the double newline
                                
                                // Process this event if it's not empty
                                if !event_text.trim().is_empty() {
                                    // Find the data line
                                    for line in event_text.lines() {
                                        if line.starts_with("data: ") {
                                            let data = &line["data: ".len()..];
                                            if data == "[DONE]" {
                                                debug!("Received [DONE] marker");
                                                *has_sent_final_chunk = true;
                                                // No need to process this specially, we'll add our own done chunk
                                            } else {
                                                events.push(data.to_string());
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            
                            // Keep any partial event in the buffer
                            if start_idx > 0 {
                                *buffer = buffer[start_idx..].to_string();
                            }
                            
                            Some(events)
                        },
                        Err(e) => Some(vec![Err(e)]),
                    })
                }
            )
            .flat_map(move |events_or_error| {
                match events_or_error {
                    Some(events) => {
                        // Process each event into a chat chunk
                        let mut processed_events = Vec::new();
                        
                        for event_result in events {
                            match event_result {
                                Ok(json_str) => {
                                    match serde_json::from_str::<ChatCompletionChunk>(&json_str) {
                                        Ok(mut chunk) => {
                                            // Set the model to the original requested model
                                            chunk.model = original_model.clone();
                                            
                                            // Map finish reasons if needed
                                            if !preserve {
                                                for choice in &mut chunk.choices {
                                                    if let Some(finish_reason_str) = choice.finish_reason.as_deref() {
                                                        choice.finish_reason = adapter_clone.map_finish_reason(Some(finish_reason_str));
                                                    }
                                                }
                                            }
                                            
                                            debug!(chunk = ?chunk, "Parsed SSE chunk successfully");
                                            processed_events.push(Ok(chunk));
                                        },
                                        Err(e) => {
                                            error!(error = %e, json = %json_str, "Failed to parse SSE JSON data");
                                            processed_events.push(Err(ProviderError::ParseError(e)));
                                        }
                                    }
                                },
                                Err(e) => {
                                    processed_events.push(Err(e));
                                }
                            }
                        }
                        
                        stream::iter(processed_events)
                    },
                    None => stream::empty(),
                }
            });

        // Add a final "done" chunk to ensure proper stream termination
        let final_stream = stream.chain(stream::once(async move {
            // Create a proper termination chunk with the same model name as the request
            let done_chunk = ChatCompletionChunk {
                id: format!("chatcmpl-done-{}", uuid::Uuid::new_v4()),
                object: "chat.completion.chunk".to_string(),
                created: chrono::Utc::now().timestamp() as u64,
                model: original_model,
                choices: vec![
                    ChunkChoice {
                        index: 0,
                        delta: ChatMessageDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(FinishReason::Stop.to_string()),
                        logprobs: None,
                    }
                ],
                usage: None,
                system_fingerprint: None,
            };
            
            debug!(chunk = ?done_chunk, "Sending final DONE chunk");
            Ok(done_chunk)
        }));

        Box::pin(final_stream)
    }
}