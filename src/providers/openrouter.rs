use crate::models::{ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk}; // Added ChatCompletionChunk
use crate::providers::{ProviderAdapter, ProviderError};
use async_trait::async_trait;
use futures_util::stream::Stream; // Added Stream
use reqwest::{Client, StatusCode, header};
use serde::Deserialize;
use std::pin::Pin; // Added Pin
use std::sync::Arc;
use tracing::{error, info, instrument};

// OpenRouter uses an OpenAI-compatible API for chat completions,
// so we can reuse the existing ChatCompletionRequest and ChatCompletionResponse models.
// It requires specific headers for authentication and routing.

// --- Adapter Implementation ---

#[derive(Debug, Clone)]
pub struct OpenRouterAdapter;

impl OpenRouterAdapter {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl ProviderAdapter for OpenRouterAdapter {
    #[instrument(skip(self, request, api_key, http_client), fields(model = %request.model))]
    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest, // Reusing the OpenAI compatible request struct
        api_key: &str,
        http_client: &Arc<Client>,
        _preserve_finish_reasons: bool, // Added flag, marked unused
    ) -> Result<ChatCompletionResponse, ProviderError> {
        info!("Calling OpenRouter adapter for model: {}", request.model);

        // 1. Construct URL and Headers
        let url = "https://openrouter.ai/api/v1/chat/completions"; // Standard OpenRouter endpoint

        let mut headers = header::HeaderMap::new();
        headers.insert(header::AUTHORIZATION, header::HeaderValue::from_str(&format!("Bearer {}", api_key))
            .map_err(|e| ProviderError::ConfigError(format!("Invalid API key format for OpenRouter: {}", e)))?);
        // Optional but recommended headers for OpenRouter analytics/tracking
        headers.insert("HTTP-Referer", header::HeaderValue::from_static("https://github.com/rooveterinary/api_spinner")); // Replace with your actual site/app URL
        headers.insert("X-Title", header::HeaderValue::from_static("API Spinner")); // Replace with your actual app name

        // OpenRouter expects the model name within the JSON body, which ChatCompletionRequest already includes.

        // 2. Make HTTP Request
        let response = http_client
            .post(url)
            .headers(headers)
            .json(request) // Send the OpenAI-compatible request directly
            .send()
            .await
            .map_err(|e| {
                error!("OpenRouter request failed: {}", e);
                ProviderError::HttpRequest(e)
            })?;

        // 3. Handle Response
        let status = response.status();
        let response_bytes = response.bytes().await.map_err(|e| {
             error!("Failed to read OpenRouter response bytes: {}", e);
             ProviderError::HttpRequest(e)
        })?;

        if status.is_success() {
            // Assuming OpenRouter returns an OpenAI-compatible response
            let parsed_response: ChatCompletionResponse =
                serde_json::from_slice(&response_bytes).map_err(|e| {
                    error!("Failed to parse OpenRouter success response: {}", e);
                    let body_string = String::from_utf8_lossy(&response_bytes);
                    error!("Response body: {}", body_string);
                    ProviderError::Other(format!("Failed to parse OpenRouter success response: {}. Body: {}", e, body_string))
                })?;
            info!("OpenRouter call successful for model: {}", parsed_response.model);
            Ok(parsed_response)

        } else {
            let error_body_str = String::from_utf8_lossy(&response_bytes);
            error!(%status, body = %error_body_str, "OpenRouter API returned error");

            // Attempt to parse potential OpenAI-like error structure from OpenRouter
            #[derive(Deserialize, Debug)] // Keep one derive line
            struct OpenRouterErrorWrapper {
                error: Option<OpenRouterErrorDetail>,
            }
            #[derive(Deserialize, Debug)] // Keep one derive line
            struct OpenRouterErrorDetail {
                message: String,
                #[serde(rename = "type")]
                error_type: Option<String>,
                code: Option<serde_json::Value>, // Can be string or int
            }

            let parsed_error_wrapper: Result<OpenRouterErrorWrapper, _> = serde_json::from_slice(&response_bytes);

            if let Ok(wrapper) = parsed_error_wrapper {
                if let Some(detail) = wrapper.error {
                    let code_str = detail.code.map(|c| c.to_string()).unwrap_or_else(|| "unknown".to_string());
                    let type_str = detail.error_type.unwrap_or_else(|| "unknown".to_string());

                    error!(message=%detail.message, error_type=%type_str, code=%code_str, "Parsed OpenRouter error details");

                    // Map common errors
                    if status == StatusCode::TOO_MANY_REQUESTS || code_str.contains("rate_limit") {
                        return Err(ProviderError::RateLimitExceeded);
                    }
                    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN || code_str == "invalid_api_key" {
                         return Err(ProviderError::InvalidApiKey);
                    }
                     // Specific OpenRouter error for context length
                    if code_str == "context_length_exceeded" {
                         return Err(ProviderError::Other(format!("Context length exceeded: {}", detail.message)));
                    }
                     // Specific OpenRouter error for model not found / permission
                    if status == StatusCode::NOT_FOUND || code_str == "model_not_found" {
                         return Err(ProviderError::Other(format!("Model not found or not enabled: {}", detail.message)));
                    }

                    // General API error with details
                    return Err(ProviderError::ApiError {
                        status,
                        body: format!("{} (Type: {}, Code: {})", detail.message, type_str, code_str),
                    });
                }
            }

            // Fallback if parsing fails or structure is different
            Err(ProviderError::ApiError {
                status,
                body: error_body_str.to_string(),
            })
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

// TODO: Add tests, potentially mocking OpenRouter responses/errors