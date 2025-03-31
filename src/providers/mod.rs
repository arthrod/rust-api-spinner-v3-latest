// api_spinner/src/providers/mod.rs
// Defines the provider module structure and common traits.

// Re-export provider modules
pub mod openai;
pub mod gemini;
pub mod anthropic;
pub mod openrouter;

use async_trait::async_trait;
use axum::http::StatusCode;
use futures_util::Stream;
use reqwest::Client;
use std::fmt::{Display, Formatter};
use std::pin::Pin;
use std::sync::Arc;

use crate::models::{ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk};

/// Represents errors that can occur when interacting with a provider.
#[derive(Debug)]
pub enum ProviderError {
    /// The provider's rate limit was exceeded.
    RateLimitExceeded,
    /// The API key provided was invalid.
    InvalidApiKey,
    /// The provider's API returned an error.
    ApiError {
        /// The HTTP status code.
        status: StatusCode,
        /// The error body.
        body: String,
    },
    /// The provider doesn't support a requested feature.
    UnsupportedFeature(String),
    /// An HTTP request error occurred.
    HttpRequest(reqwest::Error),
    /// An error occurred while parsing the response.
    ParseError(serde_json::Error),
    /// An error occurred with the configuration.
    ConfigError(String),
    /// Any other error.
    Other(String),
}

impl Display for ProviderError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::RateLimitExceeded => write!(f, "Rate limit exceeded"),
            ProviderError::InvalidApiKey => write!(f, "Invalid API key"),
            ProviderError::ApiError { status, body } => {
                write!(f, "API error ({}): {}", status, body)
            }
            ProviderError::UnsupportedFeature(feature) => {
                write!(f, "Unsupported feature: {}", feature)
            }
            ProviderError::HttpRequest(e) => write!(f, "HTTP request error: {}", e),
            ProviderError::ParseError(e) => write!(f, "Parse error: {}", e),
            ProviderError::ConfigError(e) => write!(f, "Configuration error: {}", e),
            ProviderError::Other(e) => write!(f, "Other error: {}", e),
        }
    }
}

impl std::error::Error for ProviderError {}

// Implement From<reqwest::Error> for ProviderError
impl From<reqwest::Error> for ProviderError {
    fn from(error: reqwest::Error) -> Self {
        ProviderError::HttpRequest(error)
    }
}

// Implement From<serde_json::Error> for ProviderError
impl From<serde_json::Error> for ProviderError {
    fn from(error: serde_json::Error) -> Self {
        ProviderError::ParseError(error)
    }
}

/// Trait for provider adapters.
#[async_trait]
pub trait ProviderAdapter: Send + Sync + std::fmt::Debug {
    /// Handles a chat completions request.
    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Arc<Client>,
        preserve_finish_reasons: bool,
    ) -> Result<ChatCompletionResponse, ProviderError>;

    /// Handles a streaming chat completions request.
    async fn chat_completions_stream(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Arc<Client>,
        preserve_finish_reasons: bool,
    ) -> Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProviderError>> + Send>>;
}
