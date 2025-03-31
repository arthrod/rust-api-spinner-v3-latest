// api_spinner/src/gemini_direct.rs
// Handles direct Gemini API requests without format translation.

use crate::{
    AppState,
    routing,
};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    Json,
};
use futures_util::StreamExt;
use futures_util::TryStreamExt; // Added for map_err
use reqwest::header;
use serde_json::{json, Value};
use tracing::{debug, error, info, warn};

// Maximum number of messages to keep in the conversation history
const MAX_HISTORY_MESSAGES: usize = 10;

/// Handler for the direct Gemini API endpoints:
/// - /v1beta/models/{model}:generateContent
/// - /v1beta/models/{model}:streamGenerateContent
/// 
/// This endpoint accepts requests in Gemini's native format and forwards them
/// to the Gemini API with history management to prevent payload size issues,
/// using api_spinner's key management and rate limiting infrastructure.
pub async fn gemini_direct_handler(
    State(state): State<AppState>,
    Path(path): Path<String>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    info!("Received direct Gemini API request with path: {}", path);
    debug!("Received request headers: {:?}", headers);
    debug!("Received request payload: {:?}", payload);

    // Parse the path to determine the model and endpoint type
    // Expected formats:
    // - "model_name:generateContent"
    // - "model_name:streamGenerateContent"
    let parts: Vec<&str> = path.split(':').collect();
    if parts.len() != 2 {
        error!("Invalid path format: {}", path);
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "code": 400,
                    "message": "Invalid path format. Expected 'model_name:generateContent' or 'model_name:streamGenerateContent'",
                    "status": "INVALID_ARGUMENT"
                }
            })),
        ).into_response();
    }

    let model = parts[0].to_string();
    let endpoint_type = parts[1];
    
    info!("Parsed model: {}, endpoint type: {}", model, endpoint_type);

    if state.api_keys.is_empty() {
        error!("No API keys loaded.");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "code": 500,
                    "message": "No API keys configured",
                    "status": "INTERNAL"
                }
            })),
        ).into_response();
    }

    // Create a ChatCompletionRequest-like structure for key selection
    // We only need the model field for routing
    let routing_request = crate::models::ChatCompletionRequest {
        model: model.clone(),
        messages: Vec::new(), // Not used for routing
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
        preserve_finish_reasons: None,
    };

    // Select a key using the existing routing logic
    let selected_key_result = routing::select_key(&state, &routing_request).await;

    let selected_key = match selected_key_result {
        Ok(key_info) => {
            // Verify the key is for Gemini provider
            if key_info.provider != "gemini" && key_info.provider != "any" {
                error!("Selected key '{}' is for provider '{}', not Gemini", key_info.id, key_info.provider);
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "code": 500,
                            "message": "No Gemini API keys available",
                            "status": "INTERNAL"
                        }
                    })),
                ).into_response();
            }

            info!(
                "Selected key '{}' (Provider: {}) using strategy '{}'",
                key_info.id, key_info.provider, state.routing_strategy
            );
            key_info
        }
        Err(response) => {
            // Convert the OpenAI-style error to Gemini format
            let status = if response.status() == StatusCode::TOO_MANY_REQUESTS {
                StatusCode::TOO_MANY_REQUESTS
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            
            return (
                status,
                Json(json!({
                    "error": {
                        "code": status.as_u16(),
                        "message": "All API keys are currently rate-limited. Please try again later.",
                        "status": if status == StatusCode::TOO_MANY_REQUESTS { "RESOURCE_EXHAUSTED" } else { "INTERNAL" }
                    }
                })),
            ).into_response();
        }
    };

    // Apply history management to the payload
    let managed_payload = manage_conversation_history(payload);

    // Handle based on endpoint type
    match endpoint_type {
        "generateContent" => {
            handle_generate_content(&state, model, selected_key, managed_payload).await
        },
        "streamGenerateContent" => {
            handle_stream_generate_content(&state, model, selected_key, managed_payload).await
        },
        _ => {
            error!("Unsupported endpoint type: {}", endpoint_type);
            (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "code": 400,
                        "message": format!("Unsupported endpoint type: {}", endpoint_type),
                        "status": "INVALID_ARGUMENT"
                    }
                })),
            ).into_response()
        }
    }
}

/// Manages the conversation history to prevent payload size issues.
/// Limits the number of messages in the conversation history to MAX_HISTORY_MESSAGES.
pub fn manage_conversation_history(payload: Value) -> Value {
    // Check if the payload has a "contents" field which is an array
    if let Some(contents) = payload.get("contents").and_then(|c| c.as_array()) {
        // If the contents array is already small enough, return the payload as is
        if contents.len() <= MAX_HISTORY_MESSAGES {
            return payload;
        }

        // Create a new contents array with limited history
        // Keep the first message (usually system prompt) and the last (MAX_HISTORY_MESSAGES - 1) messages
        let mut new_contents = Vec::with_capacity(MAX_HISTORY_MESSAGES);
        
        // Add the first message if it exists (usually system prompt)
        if !contents.is_empty() {
            new_contents.push(contents[0].clone());
        }
        
        // Add the most recent messages
        let start_idx = contents.len().saturating_sub(MAX_HISTORY_MESSAGES - 1);
        for i in start_idx..contents.len() {
            new_contents.push(contents[i].clone());
        }
        
        // Create a new payload with the limited history
        let mut new_payload = payload.clone();
        new_payload["contents"] = json!(new_contents);
        
        info!(
            "Reduced conversation history from {} to {} messages",
            contents.len(),
            new_contents.len()
        );
        
        return new_payload;
    }
    
    // If there's no contents field or it's not an array, return the payload as is
    payload
}

/// Handles the non-streaming generateContent endpoint
async fn handle_generate_content(
    state: &AppState,
    model: String,
    selected_key: crate::keys::ApiKeyInfo,
    payload: Value,
) -> Response {
    // Construct the Gemini API URL - Use environment variable if available
    let base_url = std::env::var("GEMINI_DIRECT_URL").unwrap_or_else(|_| {
        debug!("GEMINI_DIRECT_URL not set, using default");
        "https://generativelanguage.googleapis.com".to_string()
    });
    
    let url = format!(
        "{}/v1beta/models/{}:generateContent?key={}",
        base_url, model, selected_key.key
    );

    // Forward the request to Gemini API
    let http_client = &state.http_client;
    let response = match http_client
        .post(&url)
        .json(&payload)
        .send()
        .await {
            Ok(resp) => resp,
            Err(e) => {
                error!("Failed to forward request to Gemini API: {}", e);
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "code": 500,
                            "message": "Failed to forward request to Gemini API",
                            "status": "INTERNAL"
                        }
                    })),
                ).into_response();
            }
        };

    // Get the response status and body
    let status = response.status();
    let body_bytes = match response.bytes().await {
        Ok(bytes) => bytes,
        Err(e) => {
            error!("Failed to read Gemini API response: {}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "code": 500,
                        "message": "Failed to read Gemini API response",
                        "status": "INTERNAL"
                    }
                })),
            ).into_response();
        }
    };

    // Update rate limiter
    if status.is_success() {
        // Try to parse the response to get token usage
        if let Ok(response_json) = serde_json::from_slice::<Value>(&body_bytes) {
            if let Some(usage_metadata) = response_json.get("usageMetadata") {
                if let Some(total_tokens) = usage_metadata.get("totalTokenCount") {
                    if let Some(token_count) = total_tokens.as_u64() {
                        state.rate_limiter.update_usage(&selected_key.id, token_count);
                        info!(key_id = %selected_key.id, tokens = token_count, "Updated rate limit usage");
                    }
                }
            } else {
                // If no usage metadata, just count the request
                state.rate_limiter.update_usage(&selected_key.id, 0);
                warn!(key_id = %selected_key.id, "No usage metadata in Gemini response. Updated request count only.");
            }
        } else {
            // If can't parse JSON, just count the request
            state.rate_limiter.update_usage(&selected_key.id, 0);
            warn!(key_id = %selected_key.id, "Failed to parse Gemini response for token usage. Updated request count only.");
        }
    } else if status == StatusCode::TOO_MANY_REQUESTS {
        // Mark the key as rate limited
        state.rate_limiter.update_usage(&selected_key.id, 0);
        warn!(key_id = %selected_key.id, "Rate limit hit for Gemini API key.");
    }

    // Return the response directly to the client
    let mut response_builder = Response::builder()
        .status(status);
    
    // Add Content-Type header
    response_builder = response_builder.header(header::CONTENT_TYPE, "application/json");
    
    // Build the response
    match response_builder.body(axum::body::Body::from(body_bytes)) {
        Ok(response) => response,
        Err(e) => {
            error!("Failed to build response: {}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "code": 500,
                        "message": "Failed to build response",
                        "status": "INTERNAL"
                    }
                })),
            ).into_response()
        }
    }
}

/// Handles the streaming streamGenerateContent endpoint
async fn handle_stream_generate_content(
    state: &AppState,
    model: String,
    selected_key: crate::keys::ApiKeyInfo,
    payload: Value,
) -> Response {
    // Construct the Gemini API URL for streaming - Use environment variable if available
    let base_url = std::env::var("GEMINI_DIRECT_URL").unwrap_or_else(|_| {
        debug!("GEMINI_DIRECT_URL not set, using default");
        "https://generativelanguage.googleapis.com".to_string()
    });
    
    let url = format!(
        "{}/v1beta/models/{}:streamGenerateContent?key={}&alt=sse",
        base_url, model, selected_key.key
    );

    // Forward the request to Gemini API
    let http_client = &state.http_client;
    let response_result = http_client
        .post(&url)
        .json(&payload)
        .send()
        .await;

    let response = match response_result {
        Ok(resp) => resp,
        Err(e) => {
            error!("Failed to forward streaming request to Gemini API: {}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "code": 500,
                        "message": "Failed to forward streaming request to Gemini API",
                        "status": "INTERNAL"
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
        error!(%status, %error_body, "Gemini stream API returned initial error");
        
        // Update rate limiter if rate limited
        if status == StatusCode::TOO_MANY_REQUESTS {
            state.rate_limiter.update_usage(&selected_key.id, 0);
            warn!(key_id = %selected_key.id, "Rate limit hit for Gemini API key (streaming).");
        }
        
        return (
            status,
            Json(json!({
                "error": {
                    "code": status.as_u16(),
                    "message": error_body,
                    "status": if status == StatusCode::TOO_MANY_REQUESTS { "RESOURCE_EXHAUSTED" } else { "INTERNAL" }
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
            error!("Error reading Gemini response stream: {}", e);
            format!("Error reading Gemini response stream: {}", e)
        });

        while let Some(bytes_result) = response_stream.next().await {
            match bytes_result {
                Ok(bytes) => {
                    let raw_string = String::from_utf8_lossy(&bytes);
                    debug!(raw_bytes = ?bytes, raw_string = %raw_string, "Gemini direct stream: Raw data received");
                    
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
                    error!(error = %e, "Error reading Gemini direct response stream chunk");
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