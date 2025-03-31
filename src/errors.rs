// src/errors.rs
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use tracing::warn;

use crate::providers::ProviderError;

/// Helper function to map ProviderError to an Axum Response
pub fn handle_provider_error(e: ProviderError) -> Response {
    match e {
        ProviderError::RateLimitExceeded => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "Upstream provider rate limit exceeded.", "type": "provider_rate_limit"}})),
        ).into_response(),
        ProviderError::InvalidApiKey => (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "Invalid API Key provided for the upstream provider.", "type": "authentication_error"}})),
        ).into_response(),
        ProviderError::ApiError { status, body } => {
            warn!(upstream_status = %status, upstream_body = %body, "Upstream provider API error");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "The upstream provider returned an error.", "type": "provider_error"}})),
            ).into_response()
        },
         ProviderError::UnsupportedFeature(message) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("The requested feature is not supported by the selected provider: {}", message),
                    "type": "invalid_request_error"
                }
            })),
        ).into_response(),
        ProviderError::HttpRequest(_) | ProviderError::ParseError(_) | ProviderError::ConfigError(_) | ProviderError::Other(_) => {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "An internal error occurred while processing the request.", "type": "internal_error"}})),
            ).into_response()
        }
    }
}