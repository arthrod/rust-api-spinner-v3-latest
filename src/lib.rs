// api_spinner/src/lib.rs
// Exports the public API of the library.

// Re-export the models module
pub mod models;

// Export the providers module
pub mod providers;

// Export the keys module
pub mod keys;

// Export the limiter module
pub mod limiter;

// Export the router module
pub mod router;

// Export the routing module
pub mod routing;

// Export the gemini_direct module
pub mod gemini_direct;

// Export the openai_direct module
pub mod openai_direct;

// Make test utilities public for integration tests
pub mod test_utils;

// Re-export the AppState struct
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use dashmap::DashMap;
use reqwest::Client;

use crate::keys::ApiKeyInfo;
use crate::limiter::RateLimiter;
use crate::providers::ProviderAdapter;

/// Represents the shared application state.
#[derive(Clone)]
pub struct AppState {
    /// The loaded API keys.
    pub api_keys: Arc<Vec<ApiKeyInfo>>,
    /// The rate limiter.
    pub rate_limiter: Arc<RateLimiter>,
    /// The HTTP client.
    pub http_client: Arc<Client>,
    /// The provider adapters.
    pub providers: Arc<HashMap<String, Arc<dyn ProviderAdapter>>>,
    /// Round-robin routing state
    pub routing_index: Arc<DashMap<String, AtomicUsize>>,
    /// Request counts for load balancing
    pub request_counts: Arc<DashMap<String, AtomicUsize>>,
    /// Routing strategy
    pub routing_strategy: String,
}

/// Creates a new HTTP client with appropriate settings.
pub fn create_http_client() -> Client {
    Client::builder()
        .timeout(std::time::Duration::from_secs(300)) // 5 minute timeout
        .build()
        .expect("Failed to create HTTP client")
}