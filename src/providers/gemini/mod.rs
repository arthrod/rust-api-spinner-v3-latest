pub mod stream; // Make stream module public
pub mod translate; // Make translate module public
#[cfg(test)]
mod translate_test;
mod types;
mod utils;
mod model_name_fix;

use crate::models::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use crate::providers::{ProviderAdapter, ProviderError};
use async_trait::async_trait;
use futures_util::{stream::once, Stream};
use reqwest::{Client, StatusCode};
use std::pin::Pin;
use std::sync::Arc;
use tracing::{error, info, instrument};

// Updated to use Gemini's OpenAI-compatible endpoint
const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

// Different API paths for different model versions
// const GEMINI_OPENAI_PATH_BETA: &str = "/v1beta/openai/chat/completions"; // Removed unused
// const GEMINI_OPENAI_PATH_MAIN: &str = "/v1/openai/chat/completions"; // Removed unused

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
}

#[async_trait]
impl ProviderAdapter for GeminiAdapter {
    #[instrument(skip_all)]
    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Arc<Client>,
        _preserve_finish_reasons: bool,
    ) -> Result<ChatCompletionResponse, ProviderError> {
        // Fix model name using the logic from model_name_fix module
        let effective_model = model_name_fix::fix_model_name(&request.model);
        
        // Construct the Gemini API URL
        let url = format!(
            "{}/v1beta/models/{}:generateContent?key={}",
            self.base_url, effective_model, api_key
        );

        // Translate the OpenAI-style request to Gemini format
        let gemini_request = translate::translate_request(request);
        
        // Serialize the translated request
        let request_value = match serde_json::to_value(&gemini_request) {
            Ok(value) => value,
            Err(e) => {
                error!("Failed to serialize Gemini request: {}", e);
                return Err(ProviderError::Other(format!("Failed to serialize Gemini request: {}", e)));
            }
        };
        
        let request_json = serde_json::to_string(&request_value).unwrap_or_default();
        info!("Sending request to Gemini native endpoint: {}", url);
        info!("Request payload (Gemini format): {}", request_json);

        let response = http_client
            .post(&url)
            .json(&request_value)
            .send()
            .await
            .map_err(|e| {
                error!("Gemini request failed: {}", e);
                ProviderError::HttpRequest(e)
            })?;

        let status = response.status();
        let response_bytes = response.bytes().await.map_err(|e| {
            error!("Failed to read Gemini response bytes: {}", e);
            error!("Response status code: {}", status);
            ProviderError::HttpRequest(e)
        })?;

        let response_text = String::from_utf8_lossy(&response_bytes).to_string();
        info!("Response status code: {}", status);
        info!("Response body: {}", response_text);

        if status.is_success() {
            // Parse the response as a serde_json::Value first
            let mut response_json: serde_json::Value = serde_json::from_str(&response_text).map_err(|e| {
                error!("Failed to parse Gemini success response as JSON: {}", e);
                ProviderError::Other(format!("Failed to parse Gemini success response as JSON: {}", e))
            })?;
            
            // Check if the response has an id field, and add one if it doesn't
            if response_json.get("id").is_none() {
                info!("Adding missing id field to Gemini response");
                response_json["id"] = serde_json::Value::String(format!("gemini-{}", uuid::Uuid::new_v4()));
            }
            
            // Translate the Gemini response back to OpenAI format, passing the model name
            let parsed_response = translate::translate_response(&response_json, false, &effective_model).map_err(|e| {
                 error!("Failed to translate Gemini response: {}", e);
                 ProviderError::Other(format!("Failed to translate Gemini response: {}", e))
            })?;
            
            info!("Gemini call successful and translated");
            Ok(parsed_response)
        } else {
            error!(%status, error_body = %response_text, "Gemini API returned error");
            match status {
                StatusCode::TOO_MANY_REQUESTS => Err(ProviderError::RateLimitExceeded),
                StatusCode::FORBIDDEN | StatusCode::UNAUTHORIZED => {
                    Err(ProviderError::InvalidApiKey)
                }
                _ => Err(ProviderError::ApiError {
                    status,
                    body: response_text,
                }),
            }
        }
    }

    #[instrument(skip_all)]
    async fn chat_completions_stream(
        &self,
        request: &ChatCompletionRequest,
        _api_key: &str,
        _http_client: &Arc<Client>,
        _preserve_finish_reasons: bool,
    ) -> Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProviderError>> + Send>> {
        // For now, just return an error as we're focusing on the non-streaming part
        let error_message = format!(
            "Streaming is not fully implemented for Gemini adapter when using model: {}. Use non-streaming requests instead.",
            request.model
        );
        
        Box::pin(once(async { Err(ProviderError::Other(error_message)) }))
    }
}
