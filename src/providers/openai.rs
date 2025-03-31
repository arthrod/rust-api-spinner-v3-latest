use super::{ProviderAdapter, ProviderError};
use crate::models::{ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk}; // Added ChatCompletionChunk
use async_trait::async_trait;
use futures_util::stream::Stream; // Added Stream
use reqwest::{header, Client, StatusCode}; // Added header and StatusCode
use std::pin::Pin; // Added Pin
use std::sync::Arc; // Added Arc

#[derive(Clone, Debug)]
pub struct OpenaiAdapter {
    base_url: Option<String>,
}

impl OpenaiAdapter {
    pub fn new() -> Self {
        Self { base_url: None }
    }

    #[cfg(test)]
    pub fn new_with_base_url(url: String) -> Self {
        Self { base_url: Some(url) }
    }
}

#[async_trait]
impl ProviderAdapter for OpenaiAdapter {
    async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        http_client: &Arc<Client>,
        _preserve_finish_reasons: bool, // Added flag, marked unused
    ) -> Result<ChatCompletionResponse, ProviderError> {
        let provider_name = "openai";
        tracing::debug!(provider = provider_name, "Sending request to OpenAI");

        let base = self.base_url.as_deref().unwrap_or("https://api.openai.com");
        let url = format!("{}/v1/chat/completions", base);

        let response = http_client
            .post(&url) // Pass url by reference
            .header(header::CONTENT_TYPE, "application/json")
            .bearer_auth(api_key)
            .json(request)
            .send()
            .await?;

        let status = response.status();
        let body_bytes = response.bytes().await?;

        if status.is_success() {
            match serde_json::from_slice::<ChatCompletionResponse>(&body_bytes) {
                Ok(resp) => {
                    tracing::debug!(provider = provider_name, "Received successful response from OpenAI");
                    Ok(resp)
                },
                Err(e) => {
                    tracing::error!(provider = provider_name, error = %e, "Failed to parse successful OpenAI response");
                    let body_string = String::from_utf8_lossy(&body_bytes);
                    tracing::debug!(provider = provider_name, "Response body snippet: {}", &body_string[..std::cmp::min(body_string.len(), 500)]);
                    Err(ProviderError::ParseError(e))
                }
            }
        } else {
            let body_string = String::from_utf8_lossy(&body_bytes).to_string();
            tracing::warn!(provider = provider_name, status = %status, body = %body_string, "OpenAI API returned an error");

            match status {
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => Err(ProviderError::InvalidApiKey),
                StatusCode::TOO_MANY_REQUESTS => Err(ProviderError::RateLimitExceeded),
                _ => Err(ProviderError::ApiError { status, body: body_string }),
            }
        }
    }

    // Add the stream method signature to match the trait, even if not implemented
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


#[cfg(test)]
mod tests {
    use crate::models::Role; // Added CustomFinishReason

    use super::*;
    use crate::models::{ChatCompletionChoice, ChatMessage, Usage, FinishReason, MessageContent}; // Added MessageContent
    use mockito::Server;
    use reqwest::Client;
    use std::sync::Arc;

    // Helper to create a basic request
    fn create_test_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "gpt-3.5-turbo".to_string(),
            messages: vec![ChatMessage {
                role: Role::User,
                content: MessageContent::Text("Hello".to_string()),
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
            preserve_finish_reasons: None, // Added field
        }
    }

    // Helper to create a basic response
    fn create_test_response() -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "chatcmpl-test".to_string(),
            object: "chat.completion".to_string(),
            created: 1234567890,
            model: "gpt-3.5-turbo-0125".to_string(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: Role::Assistant,
                    content: MessageContent::Text("Hi there!".to_string()),
                    tool_calls: None,
                },
                finish_reason: Some(FinishReason::Stop.to_string()), // Convert to String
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

    #[tokio::test]
    async fn test_openai_chat_completions_success() {
        let mut server = Server::new_async().await;
        let adapter = OpenaiAdapter::new_with_base_url(server.url()); // Use new constructor
        let client = Arc::new(Client::new());
        let request = create_test_request();
        let expected_response = create_test_response();

        let mock = server
            .mock("POST", "/v1/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(serde_json::to_string(&expected_response).unwrap())
            .create_async()
            .await;

        // Call the adapter method directly, passing false for preserve_finish_reasons
        let result = adapter.chat_completions(&request, "test-key", &client, false).await;

        // Assert on the result from the adapter
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), expected_response);

        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_openai_chat_completions_rate_limit() {
        let mut server = Server::new_async().await;
        let adapter = OpenaiAdapter::new_with_base_url(server.url());
        let client = Arc::new(Client::new());
        let request = create_test_request();

        let mock = server
            .mock("POST", "/v1/chat/completions")
            .with_status(429)
            .with_body("Rate limit exceeded")
            .create_async()
            .await;

        // Call the adapter method directly, passing false for preserve_finish_reasons
        let result = adapter.chat_completions(&request, "test-key", &client, false).await;

        // Assert on the result from the adapter
        assert!(matches!(result, Err(ProviderError::RateLimitExceeded)));
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_openai_chat_completions_auth_error() {
        let mut server = Server::new_async().await;
        let adapter = OpenaiAdapter::new_with_base_url(server.url()); // Use new constructor
        let client = Arc::new(Client::new());
        let request = create_test_request();

        let mock = server
            .mock("POST", "/v1/chat/completions")
            .with_status(401) // Use 401 for auth error
            .with_body("Invalid API key")
            .create_async()
            .await;

        // Call the adapter method directly with an invalid key, passing false for preserve_finish_reasons
        let result = adapter.chat_completions(&request, "invalid-key", &client, false).await;

        // Assert on the result from the adapter
        assert!(matches!(result, Err(ProviderError::InvalidApiKey)));
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_openai_chat_completions_api_error() {
        let mut server = Server::new_async().await;
        let adapter = OpenaiAdapter::new_with_base_url(server.url());
        let client = Arc::new(Client::new());
        let request = create_test_request();
        let error_body = "{\"error\": \"Internal server error\"}";

        let mock = server
            .mock("POST", "/v1/chat/completions")
            .with_status(500) // Use 500 for generic API error
            .with_body(error_body)
            .create_async()
            .await;

        // Call the adapter method directly, passing false for preserve_finish_reasons
        let result = adapter.chat_completions(&request, "test-key", &client, false).await;

        // Assert on the result from the adapter
        assert!(matches!(result, Err(ProviderError::ApiError { status: s, body: b }) if s == StatusCode::INTERNAL_SERVER_ERROR && b == error_body));
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_openai_chat_completions_parse_error() {
        let mut server = Server::new_async().await;
        let adapter = OpenaiAdapter::new_with_base_url(server.url()); // Use new constructor
        let client = Arc::new(Client::new());
        let request = create_test_request();
        let invalid_json_body = "{\"invalid_json\": ";

        let mock = server
            .mock("POST", "/v1/chat/completions")
            .with_status(200) // Success status but invalid body
            .with_header("content-type", "application/json")
            .with_body(invalid_json_body)
            .create_async()
            .await;

        // Call the adapter method directly, passing false for preserve_finish_reasons
        let result = adapter.chat_completions(&request, "test-key", &client, false).await;

        // Assert on the result from the adapter
        assert!(matches!(result, Err(ProviderError::ParseError(_))));
        mock.assert_async().await;
    }

}
