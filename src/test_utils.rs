//! Common utilities for testing.

// #![cfg(test)] // Removed: This prevented utils from being used by tests in other modules

use crate::{
    keys::ApiKeyInfo,
    limiter::RateLimiter,
    models::{
        self, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
        MessageContent,
        ChatMessage, FinishReason, CustomFinishReason, Role, Usage,
    },
    providers::ProviderAdapter,
    router::chat_completions_handler,
    AppState,
};
use axum::{
    routing::post,
    Router,
};
use axum_test::TestServer;
use dashmap::DashMap;
use reqwest::Client;
use std::{
    collections::HashMap,
    sync::{
        atomic::AtomicUsize, // Removed Ordering
        Arc, Mutex,
    },
};


// --- Test Helpers (Moved from router.rs) ---

/// Helper to create a basic request JSON string.
pub fn create_test_request_json(model: &str) -> String {
    serde_json::to_string(&models::ChatCompletionRequest {
        model: model.to_string(),
        messages: vec![models::ChatMessage {
            role: Role::User,
            content: MessageContent::Text("Hello".to_string()), // Wrap in Text variant
            tool_calls: None,
        }],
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
        preserve_finish_reasons: None, // Added missing field
    })
    .unwrap()
}


/// Helper to create a basic ChatCompletionRequest struct.
pub fn create_test_chat_request(model: String, messages: Vec<ChatMessage>) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model,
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
        preserve_finish_reasons: None, // Added missing field
    }
}


/// Helper to create a basic response struct.
pub fn create_test_response(model: &str) -> models::ChatCompletionResponse {
    models::ChatCompletionResponse {
        id: "chatcmpl-test".to_string(),
        object: "chat.completion".to_string(),
        created: 1234567890,
        model: model.to_string(),
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content: MessageContent::Text("Hi there!".to_string()), // Wrap in Text variant
                tool_calls: None,
            },
            finish_reason: Some(CustomFinishReason::Standard(FinishReason::Stop).to_string()), // Added .to_string()
            logprobs: None,
        }],
        usage: Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
        }),
        system_fingerprint: None,
    }
}

/// Helper to build AppState with configurable keys, providers, strategy, and initial counts.
pub fn build_test_app_state_custom(
    keys: Vec<ApiKeyInfo>,
    providers: HashMap<String, Arc<dyn ProviderAdapter>>,
    strategy: Option<String>,
    initial_counts: Option<HashMap<String, usize>>,
    initial_indices: Option<HashMap<String, usize>>, // Added for round-robin state
) -> AppState {
    let api_keys = Arc::new(keys.clone());
    let rate_limiter = Arc::new(RateLimiter::new(&keys));
    let http_client = Arc::new(Client::new());
    let routing_index = Arc::new(DashMap::<String, AtomicUsize>::new());
    let request_counts = Arc::new(DashMap::<String, AtomicUsize>::new());

    if let Some(counts) = initial_counts {
        for (key_id, count) in counts {
            request_counts.insert(key_id, AtomicUsize::new(count));
        }
    }

    if let Some(indices) = initial_indices {
        for (provider_category, index) in indices {
             routing_index.insert(provider_category, AtomicUsize::new(index));
        }
    }


    let routing_strategy = strategy.unwrap_or_else(|| "round-robin".to_string());

    AppState {
        api_keys,
        rate_limiter,
        http_client,
        providers: Arc::new(providers),
        routing_index,
        request_counts,
        routing_strategy,
    }
}

/// Simpler helper to build AppState for tests not needing custom counts/indices/strategy.
pub fn build_test_app_state(
    keys: Vec<ApiKeyInfo>,
    providers: HashMap<String, Arc<dyn ProviderAdapter>>,
) -> AppState {
    build_test_app_state_custom(keys, providers, None, None, None)
}

/// Helper to build the test server.
pub async fn build_test_server(state: AppState) -> TestServer {
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state);
    TestServer::new(app).unwrap()
}


// --- Mock Adapter Definition (Moved from providers/mod.rs) ---

use crate::providers::ProviderError; // Keep ProviderError import here
use async_trait::async_trait;
use futures_util::Stream;
use std::pin::Pin;

use crate::models::ChatCompletionChunk;

// Simple mock adapter for testing routing logic
// #[derive(Debug)] // Removed Debug derive
pub struct MockAdapter {
    // Mutex for interior mutability, allowing modification even through &self
    response_builder: Mutex<Box<dyn Fn() -> Result<ChatCompletionResponse, ProviderError> + Send + Sync>>,
    last_key_used: Mutex<Option<String>>,
}

// Manually implement Debug
impl std::fmt::Debug for MockAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockAdapter")
         .field("response_builder", &"<closure>") // Don't print the closure
         .field("last_key_used", &self.last_key_used.lock().unwrap())
         .finish()
    }
}

impl MockAdapter {
    pub fn new(
        response_builder: impl Fn() -> Result<ChatCompletionResponse, ProviderError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            response_builder: Mutex::new(Box::new(response_builder)),
            last_key_used: Mutex::new(None),
        }
    }

    // Helper to get the last key used by this mock adapter (for testing routing)
    pub fn get_last_key_used(&self) -> Option<String> {
        self.last_key_used.lock().unwrap().clone()
    }

     // Helper to reset the last key used (for testing round-robin)
     pub fn reset_last_key_used(&self) {
        *self.last_key_used.lock().unwrap() = None;
     }
}

#[async_trait]
impl ProviderAdapter for MockAdapter {
    async fn chat_completions(
        &self,
        _request: &ChatCompletionRequest,
        api_key: &str,
        _http_client: &Arc<Client>,
        _preserve_finish_reasons: bool,
    ) -> Result<ChatCompletionResponse, ProviderError> {
        // Record the key used
        *self.last_key_used.lock().unwrap() = Some(api_key.to_string());
        // Call the stored closure to get the response
        let builder = self.response_builder.lock().unwrap();
        builder()
    }

    // Added missing implementation for chat_completions_stream
    async fn chat_completions_stream(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        _http_client: &Arc<Client>,
        _preserve_finish_reasons: bool,
    ) -> Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProviderError>> + Send>> {
        // Record the key used
        *self.last_key_used.lock().unwrap() = Some(api_key.to_string());

        // Create a dummy success chunk
        let dummy_chunk = Ok(models::ChatCompletionChunk {
            id: "dummy_stream_chunk".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: request.model.clone(),
            choices: vec![models::ChunkChoice {
                index: 0,
                delta: models::ChatMessageDelta {
                    role: Some(models::Role::Assistant),
                    content: Some("Stream chunk...".to_string()),
                    tool_calls: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
            system_fingerprint: None,
        });

        // Return a stream that yields the dummy chunk first, then perhaps ends or errors.
        // For testing, just yielding one chunk is often enough.
        Box::pin(futures_util::stream::iter(vec![dummy_chunk]))
    }
}

// Helper functions for accessing MockAdapter state in tests
pub fn get_last_key(adapter: &Arc<MockAdapter>) -> Option<String> {
    adapter.get_last_key_used()
}

pub fn reset_last_key(adapter: &Arc<MockAdapter>) {
    adapter.reset_last_key_used()
}