// api_spinner/src/openai_direct.rs
// Handles direct OpenAI API requests without format translation.
// Completely isolated code path for /v1/chat/completions

use crate::AppState;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response, sse::{Event, KeepAlive, Sse}},
    Json,
};
use futures_util::{StreamExt, TryStreamExt};
use reqwest::header;
use serde_json::{json, Value};
use tracing::{debug, error, info, warn};
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::time::{sleep, Duration};

/// Handler for the direct OpenAI API endpoint:
/// - /v1/chat/completions
/// 
/// This endpoint accepts requests in OpenAI's native format and forwards them
/// to the OpenAI API using api_spinner's key management and rate limiting infrastructure.
pub async fn openai_direct_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    info!("Received direct OpenAI API request for /v1/chat/completions");
    debug!("Received request headers: {:?}", headers);
    debug!("Received request payload: {:?}", payload);

    if state.api_keys.is_empty() {
        error!("No API keys loaded.");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": "No API keys configured",
                    "type": "internal_error"
                }
            })),
        ).into_response();
    }

    // Extract model from payload
    let model = match payload.get("model") {
        Some(model_value) => {
            match model_value.as_str() {
                Some(model_str) => model_str.to_string(),
                None => {
                    error!("Model field is not a string");
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "message": "Model field must be a string",
                                "type": "invalid_request_error"
                            }
                        })),
                    ).into_response();
                }
            }
        },
        None => {
            error!("Model field is missing from request");
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "message": "Model field is required",
                        "type": "invalid_request_error"
                    }
                })),
            ).into_response();
        }
    };

    // Determine provider category from model name
    let provider_category = if model.starts_with("gpt-") {
        "openai"
    } else if model.starts_with("claude-") {
        "anthropic"
    } else if model.starts_with("gemini-") || model.starts_with("models/gemini-") {
        "gemini"
    } else {
        "unknown"
    };

    // Filter keys for the appropriate provider
    let relevant_keys: Vec<&crate::keys::ApiKeyInfo> = state.api_keys
        .iter()
        .filter(|key_info| {
            key_info.provider == provider_category || key_info.provider == "any"
        })
        .collect();

    if relevant_keys.is_empty() {
        warn!("No API keys configured for provider: {}", provider_category);
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": "No API keys configured for this model provider",
                    "type": "internal_error"
                }
            })),
        ).into_response();
    }

    // Estimate tokens for rate limiting
    let estimated_input_tokens = estimate_tokens_from_payload(&payload);
    let estimated_output_tokens = payload.get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(512);
    let estimated_total_tokens = estimated_input_tokens + estimated_output_tokens;

    // Select a key using round-robin strategy
    let selected_key = match select_key_round_robin(&state, &relevant_keys, estimated_total_tokens, provider_category).await {
        Ok(key) => key,
        Err(response) => return response,
    };

    info!(
        "Selected key '{}' (Provider: {}) for direct OpenAI request",
        selected_key.id, selected_key.provider
    );

    // Check if this is a streaming request
    let is_streaming = payload.get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if is_streaming {
        handle_streaming_request(&state, &selected_key, payload).await
    } else {
        handle_non_streaming_request(&state, &selected_key, payload).await
    }
}

/// Selects a key using the round-robin strategy.
async fn select_key_round_robin(
    state: &AppState,
    relevant_keys: &Vec<&crate::keys::ApiKeyInfo>,
    estimated_total_tokens: u64,
    provider_category: &str,
) -> Result<crate::keys::ApiKeyInfo, Response> {
    // Use provider category as the key for the routing index
    let index_key = provider_category.to_string();
    
    // Get or create the routing index for this provider
    let routing_index_entry = state.routing_index.entry(index_key.clone()).or_insert(AtomicUsize::new(0));
    
    // Get the starting index for this request
    let start_index = routing_index_entry.fetch_add(1, Ordering::SeqCst) % relevant_keys.len();
    let mut current_index = start_index;
    
    loop {
        let key_info = relevant_keys[current_index];
        
        // Check if the key is within rate limits
        if state.rate_limiter.check_limit(&key_info.id, estimated_total_tokens) {
            info!(selected_key_id = %key_info.id, strategy = "round-robin", "Selected key");
            return Ok(key_info.clone());
        }
        
        // Move to the next key
        current_index = (current_index + 1) % relevant_keys.len();
        
        // If we've checked all keys and none are available, return an error
        if current_index == start_index {
            warn!("All relevant API keys are currently rate-limited.");
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "message": "All API keys are currently rate-limited. Please try again later.",
                        "type": "rate_limit_exceeded"
                    }
                })),
            ).into_response());
        }
    }
}

/// Handles a non-streaming request to the OpenAI API.
async fn handle_non_streaming_request(
    state: &AppState,
    selected_key: &crate::keys::ApiKeyInfo,
    payload: Value,
) -> Response {
    const MAX_RETRIES: u32 = 3;
    const INITIAL_BACKOFF_MS: u64 = 500; // Start with 500ms backoff

    // Determine the base URL based on the provider
    let base_url = match selected_key.provider.as_str() {
        "openai" => "https://api.openai.com".to_string(),
        "anthropic" => "https://api.anthropic.com".to_string(),
        "gemini" => std::env::var("GEMINI_DIRECT_URL").unwrap_or_else(|_| {
            debug!("GEMINI_DIRECT_URL not set, using default");
            "https://generativelanguage.googleapis.com".to_string()
        }),
        _ => "https://api.openai.com".to_string(), // Default to OpenAI
    };

    // Construct the API URL
    let url = match selected_key.provider.as_str() {
        "openai" => format!("{}/v1/chat/completions", base_url),
        "anthropic" => format!("{}/v1/messages", base_url),
        "gemini" => {
            // Use the OpenAI-compatible endpoint for Gemini
            format!("{}/v1beta/openai/chat/completions", base_url)
        },
        _ => format!("{}/v1/chat/completions", base_url),
    };

    let http_client = &state.http_client;

    let mut last_error: Option<String> = None;

    for attempt in 0..=MAX_RETRIES {
        // Clone payload for each attempt as it might be consumed by json()
        let current_payload = payload.clone();

        // Build the request for this attempt
        let mut request_builder = http_client.post(&url);
        match selected_key.provider.as_str() {
            "openai" => {
                request_builder = request_builder
                    .header("Authorization", format!("Bearer {}", selected_key.key))
                    .header("Content-Type", "application/json");
            },
            "anthropic" => {
                request_builder = request_builder
                    .header("x-api-key", &selected_key.key)
                    .header("anthropic-version", "2023-06-01")
                    .header("Content-Type", "application/json");
            },
            "gemini" => {
                request_builder = request_builder
                    .header("Authorization", format!("Bearer {}", selected_key.key))
                    .header("Content-Type", "application/json");
            },
            _ => {
                request_builder = request_builder
                    .header("Authorization", format!("Bearer {}", selected_key.key))
                    .header("Content-Type", "application/json");
            }
        }

        // Send the request
        let response_result = request_builder
            .json(&current_payload)
            .send()
            .await;

        match response_result {
            Ok(response) => {
                let status = response.status();

                // Check for retryable status codes (5xx)
                if status.is_server_error() {
                    last_error = Some(format!("Upstream API returned status {}", status));
                    warn!(attempt, max_retries = MAX_RETRIES, status = %status, key_id = %selected_key.id, "Received server error, preparing to retry...");
                    // Proceed to sleep and retry logic at the end of the loop
                }
                // Check for success or non-retryable client errors (4xx, except 429 which is handled later)
                else if status.is_success() || (status.is_client_error() && status != StatusCode::TOO_MANY_REQUESTS) {
                    // Read the body (this might fail, but we won't retry this specific failure)
                    let body_bytes_result = response.bytes().await;
                    match body_bytes_result {
                        Ok(body_bytes) => {
                            // Update rate limiter on success
                            if status.is_success() {
                                // Try to parse the response to get token usage
                                if let Ok(response_json) = serde_json::from_slice::<Value>(&body_bytes) {
                                    if let Some(usage) = response_json.get("usage") {
                                        let total_tokens = usage.get("total_tokens")
                                            .and_then(|v| v.as_u64())
                                            .or_else(|| {
                                                let prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                                                let completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                                                Some(prompt_tokens + completion_tokens)
                                            })
                                            .unwrap_or(0);

                                        state.rate_limiter.update_usage(&selected_key.id, total_tokens);
                                        info!(key_id = %selected_key.id, tokens = total_tokens, "Updated rate limit usage");
                                    } else {
                                        state.rate_limiter.update_usage(&selected_key.id, 0);
                                        warn!(key_id = %selected_key.id, "No usage info in provider response. Updated request count only.");
                                    }
                                } else {
                                    state.rate_limiter.update_usage(&selected_key.id, 0);
                                    warn!(key_id = %selected_key.id, "Failed to parse provider response for token usage. Updated request count only.");
                                }
                            } else if status == StatusCode::TOO_MANY_REQUESTS {
                                // Mark the key as rate limited
                                state.rate_limiter.update_usage(&selected_key.id, 0);
                                warn!(key_id = %selected_key.id, "Rate limit hit for provider API key.");
                            }

                            // Return the successful or non-retryable error response directly
                            let mut response_builder = Response::builder().status(status);
                            response_builder = response_builder.header(header::CONTENT_TYPE, "application/json");
                            match response_builder.body(axum::body::Body::from(body_bytes)) {
                                Ok(response) => return response,
                                Err(e) => {
                                    error!("Failed to build response: {}", e);
                                    // Return an internal server error if building the final response fails
                                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({
                                        "error": {"message": "Failed to build response", "type": "internal_error"}
                                    }))).into_response();
                                }
                            }
                        },
                        Err(e) => {
                             // Failed to read response body - treat as non-retryable internal error
                            error!("Failed to read provider API response body: {}", e);
                            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({
                                "error": {"message": "Failed to read provider API response", "type": "internal_error"}
                            }))).into_response();
                        }
                    }
                }
                // Handle 429 Too Many Requests specifically (already handled above, but as belt-and-suspenders)
                 else if status == StatusCode::TOO_MANY_REQUESTS {
                    state.rate_limiter.update_usage(&selected_key.id, 0);
                    warn!(key_id = %selected_key.id, "Rate limit hit for provider API key (non-streaming).");
                    // Read body for error message
                    let body_bytes = response.bytes().await.unwrap_or_default(); // Try to get body, ignore error if read fails
                    let error_message = String::from_utf8_lossy(&body_bytes).to_string();
                    return (status, Json(json!({
                        "error": {"message": error_message, "type": "rate_limit_exceeded"}
                    }))).into_response();
                }
                 // Should not be reached if logic above is correct, but handle any other status
                 else {
                     warn!(status = %status, "Unhandled status code from provider");
                     let body_bytes = response.bytes().await.unwrap_or_default();
                     let mut response_builder = Response::builder().status(status);
                     response_builder = response_builder.header(header::CONTENT_TYPE, "application/json");
                     match response_builder.body(axum::body::Body::from(body_bytes)) {
                         Ok(response) => return response,
                         Err(e) => {
                             error!("Failed to build response for unhandled status: {}", e);
                             return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({
                                 "error": {"message": "Unhandled provider status and failed to build response", "type": "internal_error"}
                             }))).into_response();
                         }
                     }
                 }
            },
            Err(e) => {
                 // Check if the reqwest error is potentially transient
                if e.is_connect() || e.is_timeout() || e.is_request() { // Consider e.is_request() for potential retries too
                    last_error = Some(format!("Request error: {}", e));
                    warn!(attempt, max_retries = MAX_RETRIES, error = %e, key_id = %selected_key.id, "Request failed, preparing to retry...");
                     // Proceed to sleep and retry logic
                } else {
                     // Non-retryable reqwest error
                    error!("Failed to forward request to provider API (non-retryable): {}", e);
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({
                        "error": {"message": "Failed to forward request to provider API", "type": "internal_error"}
                    }))).into_response();
                }
            }
        }

        // If we haven't returned yet, it means we need to retry (if attempts remain)
        if attempt < MAX_RETRIES {
            let backoff_duration = Duration::from_millis(INITIAL_BACKOFF_MS * 2u64.pow(attempt));
            info!(attempt, duration = ?backoff_duration, "Sleeping before retry...");
            sleep(backoff_duration).await;
        } else {
             // Max retries reached, return the last encountered error
             error!(error = %last_error.as_deref().unwrap_or("Unknown error after retries"), key_id = %selected_key.id, "Max retries reached. Failing request.");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({
                 "error": {
                     "message": format!("Failed to contact provider API after {} retries: {}", MAX_RETRIES + 1, last_error.unwrap_or_else(|| "Unknown error".to_string())),
                     "type": "upstream_error"
                 }
             }))).into_response();
         }
    }

     // Should be unreachable if the loop logic is correct
     unreachable!("Exited retry loop unexpectedly");
}

/// Handles a streaming request to the OpenAI API.
async fn handle_streaming_request(
    state: &AppState,
    selected_key: &crate::keys::ApiKeyInfo,
    payload: Value,
) -> Response {
    // Determine the base URL based on the provider
    let base_url = match selected_key.provider.as_str() {
        "openai" => "https://api.openai.com".to_string(),
        "anthropic" => "https://api.anthropic.com".to_string(),
        "gemini" => std::env::var("GEMINI_DIRECT_URL").unwrap_or_else(|_| {
            debug!("GEMINI_DIRECT_URL not set, using default");
            "https://generativelanguage.googleapis.com".to_string()
        }),
        _ => "https://api.openai.com".to_string(), // Default to OpenAI
    };

    // Construct the API URL
    let url = match selected_key.provider.as_str() {
        "openai" => format!("{}/v1/chat/completions", base_url),
        "anthropic" => format!("{}/v1/messages", base_url),
        "gemini" => {
            // Use the OpenAI-compatible streaming endpoint for Gemini
            format!("{}/v1beta/openai/chat/completions?stream=true", base_url)
        },
        _ => format!("{}/v1/chat/completions", base_url),
    };

    // Forward the request to the provider API
    let http_client = &state.http_client;
    let mut request_builder = http_client.post(&url);

    // Add appropriate headers based on the provider
    match selected_key.provider.as_str() {
        "openai" => {
            request_builder = request_builder
                .header("Authorization", format!("Bearer {}", selected_key.key))
                .header("Content-Type", "application/json");
        },
        "anthropic" => {
            request_builder = request_builder
                .header("x-api-key", &selected_key.key)
                .header("anthropic-version", "2023-06-01")
                .header("Content-Type", "application/json");
        },
        "gemini" => {
            // For Gemini's OpenAI-compatible endpoint, use Authorization header
            request_builder = request_builder
                .header("Authorization", format!("Bearer {}", selected_key.key))
                .header("Content-Type", "application/json");
        },
        _ => {
            request_builder = request_builder
                .header("Authorization", format!("Bearer {}", selected_key.key))
                .header("Content-Type", "application/json");
        }
    }

    // Send the request
    let response_result = request_builder
        .json(&payload)
        .send()
        .await;

    let response = match response_result {
        Ok(resp) => resp,
        Err(e) => {
            error!("Failed to forward streaming request to provider API: {}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": "Failed to forward streaming request to provider API",
                        "type": "internal_error"
                    }
                })),
            ).into_response();
        }
    };

    // Check for initial error response
    let status = response.status();
    if !status.is_success() {
        let error_body = match response.text().await {
            Ok(body) => body,
            Err(e) => format!("Failed to read error body: {}", e),
        };
        error!(%status, %error_body, "Provider stream API returned initial error");
        
        // Update rate limiter if rate limited
        if status == StatusCode::TOO_MANY_REQUESTS {
            state.rate_limiter.update_usage(&selected_key.id, 0);
            warn!(key_id = %selected_key.id, "Rate limit hit for provider API key (streaming).");
        }
        
        return (
            status,
            Json(json!({
                "error": {
                    "message": error_body,
                    "type": if status == StatusCode::TOO_MANY_REQUESTS { "rate_limit_exceeded" } else { "internal_error" }
                }
            })),
        ).into_response();
    }

    // Update rate limiter for the request (token count will be updated later if available)
    state.rate_limiter.update_usage(&selected_key.id, 0);
    info!(key_id = %selected_key.id, "Updated request count for streaming request");

    // Create a stream that forwards the SSE events directly
    let stream = async_stream::stream! {
        let mut response_stream = response.bytes_stream().map_err(|e| {
            error!("Error reading provider response stream: {}", e);
            format!("Error reading provider response stream: {}", e)
        });

        while let Some(bytes_result) = response_stream.next().await {
            match bytes_result {
                Ok(bytes) => {
                    let raw_string = String::from_utf8_lossy(&bytes);
                    debug!(raw_bytes = ?bytes, raw_string = %raw_string, "Provider direct stream: Raw data received");
                    
                    // Process the raw SSE data to ensure it's properly formatted
                    // SSE data should be in the format "data: <json>\n\n"
                    let lines = raw_string.split("\r\n\r\n");
                    for line in lines {
                        if line.is_empty() {
                            continue;
                        }
                        
                        // Extract the JSON part from the SSE data
                        if let Some(json_str) = line.strip_prefix("data: ") {
                            // Forward the JSON data as a proper SSE event
                            yield Ok(Event::default().data(json_str));
                        }
                    }
                },
                Err(e) => {
                    error!(error = %e, "Error reading provider direct response stream chunk");
                    yield Err(e);
                    break;
                }
            }
        }
    };

    // Return the SSE response
    Sse::new(stream)
        .keep_alive(KeepAlive::new()
            .interval(std::time::Duration::from_secs(15))
            .text("keep-alive"))
        .into_response()
}

/// Estimates the number of tokens in a request payload.
fn estimate_tokens_from_payload(payload: &Value) -> u64 {
    let mut token_count: u64 = 0;
    
    // Check for messages array
    if let Some(messages) = payload.get("messages").and_then(|m| m.as_array()) {
        for message in messages {
            if let Some(content) = message.get("content") {
                if let Some(content_str) = content.as_str() {
                    // Estimate tokens for text content using simple method
                    token_count += estimate_tokens(content_str);
                } else if let Some(content_array) = content.as_array() {
                    // Handle content array (for multimodal messages)
                    for part in content_array {
                        if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                             // Estimate tokens for text content using simple method
                            token_count += estimate_tokens(text);
                        }
                    }
                }
            }
        }
    }
    
    // Add a base count for the request structure itself
    token_count += 20;
    
    token_count
}

/// Estimates the number of tokens in a string.
/// This is a simple approximation - about 4 characters per token for English text.
fn estimate_tokens(text: &str) -> u64 {
    (text.len() as f64 / 4.0).ceil() as u64
}