use crate::{
    keys::{ApiKeyInfo, ProviderCategory},
    models::{self, ChatCompletionRequest}, // Import models module itself
    AppState,
};
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use std::sync::atomic::{AtomicUsize, Ordering}; // Keep AtomicUsize and Ordering
use tracing::{info, warn};
// Removed unused imports: RateLimiter, DashMap, HashMap, Arc, Mutex

/// Selects an API key based on the configured routing strategy and rate limits.
///
/// # Arguments
///
/// * `state` - The application state.
/// * `request` - The incoming chat completion request.
///
/// # Returns
///
/// * `Ok(ApiKeyInfo)` - The selected API key if one is available.
/// * `Err(Response)` - An Axum response indicating an error (e.g., no keys, all keys rate-limited).
pub async fn select_key(
    state: &AppState,
    request: &ChatCompletionRequest,
) -> Result<ApiKeyInfo, Response> {
    let provider_category = ProviderCategory::from_model_name(&request.model);

    let relevant_keys: Vec<&ApiKeyInfo> = state.api_keys
        .iter()
        .filter(|key_info| {
            let passes_filter = match provider_category {
                 ProviderCategory::Unknown => {
                    // Revert: Select keys whose provider is NOT known (and not "any")
                    !["openai", "anthropic", "gemini", "openrouter", "any"]
                        .contains(&key_info.provider.as_str())
                }
                 _ => {
                    // Select keys matching the specific provider OR the "any" provider
                    let provider_str = provider_category.to_string();
                    key_info.provider == provider_str || key_info.provider == "any"
                }
            };
            passes_filter
        })
        .collect();

    if relevant_keys.is_empty() {
        warn!(
            "No API keys configured for provider category: {:?}",
            provider_category
        );
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json("No API keys configured for this model provider."),
        )
            .into_response());
    }

    // Estimate tokens needed for the request *before* selecting strategy
    let estimated_input_tokens = request.messages.iter().fold(0, |acc, msg| {
        let content_tokens = match &msg.content {
            models::MessageContent::Text(text) => models::estimate_tokens(text.as_str()), // Explicit .as_str()
            // Assuming non-text content doesn't contribute significantly to token count for routing purposes
            _ => 0,
        };
        acc + content_tokens
    });
    let estimated_output_tokens = request.max_tokens.map(|t| t as u64).unwrap_or(512); // Use request's max_tokens or default
    let estimated_total_tokens = estimated_input_tokens + estimated_output_tokens;

    info!(strategy = state.routing_strategy.as_str(), "Selecting key using routing strategy");

    match state.routing_strategy.as_str() {
        "least-used-requests" => {
            // Pass estimated tokens to helper
            select_key_least_used(state, &relevant_keys, estimated_total_tokens).await
        }
        "round-robin" | _ => { // Default to round-robin
             // Pass estimated tokens and provider category to helper
            select_key_round_robin(state, &relevant_keys, estimated_total_tokens, &provider_category).await
        }
    }
}

/// Selects a key using the round-robin strategy.
async fn select_key_round_robin(
    state: &AppState,
    relevant_keys: &Vec<&ApiKeyInfo>,
    estimated_total_tokens: u64,
    provider_category: &ProviderCategory, // Added provider_category argument
) -> Result<ApiKeyInfo, Response> {
    // Use "__any__" as the key for Unknown category, otherwise use the provider string
    let index_key = match provider_category {
        ProviderCategory::Unknown => "__any__".to_string(),
        _ => provider_category.to_string(),
    };
    // Clone index_key as it's moved into entry() but needed for logging
    let routing_index_entry = state.routing_index.entry(index_key.clone()).or_insert(AtomicUsize::new(0));
    info!(index_key = %index_key.clone(), "Using index key for round-robin"); // Clone for logging too

    // fetch_add increments the counter and returns the *previous* value, which is the correct start index for this request.
    // Use SeqCst for stronger memory ordering guarantees, although Relaxed is likely sufficient.
    let start_index = routing_index_entry.fetch_add(1, Ordering::SeqCst) % relevant_keys.len();
    // Log the index we are starting the check from
    info!(start_index = start_index, "Starting round-robin check from index");

    let mut current_index = start_index; // Initialize loop counter with the correct start index

    loop {
        let key_info = relevant_keys[current_index];
        // Removed redundant token estimation logic (now done in select_key)

        // Corrected field name: limiter_state -> rate_limiter.
        // Use estimated tokens for check_limit. Assuming check_limit returns true if OK.
        if state.rate_limiter.check_limit(&key_info.id, estimated_total_tokens) {
            // If check_limit returns true (limit OK), we select the key.
            // The fetch_add above already incremented the index for the *next* call.
            info!(selected_key_id = %key_info.id, strategy = "round-robin", "Selected key");

            return Ok(key_info.clone()); // Clone the key_info to return an owned value
        }

        // Move to the next key index
        current_index = (current_index + 1) % relevant_keys.len();

        // If we've looped back to the start, all keys are rate-limited
        if current_index == start_index {
            warn!("All relevant API keys are currently rate-limited.");
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json("All API keys are currently rate-limited. Please try again later."),
            )
                .into_response());
        }
    }
}

/// Selects a key using the least-used-requests strategy.
async fn select_key_least_used(
    state: &AppState,
    relevant_keys: &Vec<&ApiKeyInfo>,
    estimated_total_tokens: u64, // Added estimated_total_tokens argument
) -> Result<ApiKeyInfo, Response> {
    // Corrected field name: limiter_state -> rate_limiter. No read lock needed.
    let request_counts_lock = state.request_counts.clone(); // Clone Arc for use

    let mut least_used_key: Option<&ApiKeyInfo> = None;
    let mut min_count = usize::MAX;

    for key_info in relevant_keys {
        // Corrected field name: limiter_state -> rate_limiter and api_key -> key
        // Also using check_limit directly on rate_limiter
        // Assuming check_limit returns true if NOT limited.
        // TODO: Verify RateLimiter::check_limit return logic.
        // Removed redundant token estimation logic

        if state.rate_limiter.check_limit(&key_info.id, estimated_total_tokens) { // Use estimated tokens passed as argument
             let count = request_counts_lock
                .entry(key_info.id.clone()) // Use id for map key
                .or_insert(AtomicUsize::new(0))
                .load(Ordering::Relaxed);
             info!(key_id = %key_info.id, count = count, strategy = "least-used-requests", "Considering key");


            // Update if count is lower OR equal (to pick the last one in case of tie)
            if count <= min_count {
                min_count = count;
                least_used_key = Some(key_info);
            }
        }
    }

    match least_used_key {
        Some(key_info) => {
            // Increment count for the selected key
            request_counts_lock
                .entry(key_info.id.clone()) // Corrected: api_key -> id
                .or_insert(AtomicUsize::new(0))
                .fetch_add(1, Ordering::Relaxed);
            info!(selected_key_id = %key_info.id, strategy = "least-used-requests", "Selected key");

            Ok(key_info.clone()) // Clone the key_info to return an owned value
        }
        None => {
            warn!("All relevant API keys are currently rate-limited (least-used strategy).");
            Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json("All API keys are currently rate-limited. Please try again later."),
            )
                .into_response())
        }
    }
}