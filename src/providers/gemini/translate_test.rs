// api_spinner/src/providers/gemini/translate_test.rs

#[cfg(test)]
mod tests {
    use crate::models::{FinishReason, CustomFinishReason, Role};
    use crate::providers::gemini::stream::StreamState;
    use crate::providers::gemini::translate::{translate_gemini_response, translate_gemini_chunk_to_openai};
    use crate::providers::gemini::types::{
        GeminiGenerateContentResponse, GeminiCandidate, GeminiContent, GeminiPart, GeminiUsageMetadata,
    };

    // --- Tests for translate_gemini_response ---

    fn create_test_gemini_response(finish_reason: Option<&str>, text: &str) -> GeminiGenerateContentResponse {
        GeminiGenerateContentResponse {
            candidates: Some(vec![GeminiCandidate {
                content: Some(GeminiContent {
                    parts: Some(vec![GeminiPart { text: text.to_string() }]),
                    role: "model".to_string(),
                }),
                finish_reason: finish_reason.map(String::from),
                index: Some(0),
                token_count: None,
            }]),
            usage_metadata: Some(GeminiUsageMetadata {
                prompt_token_count: Some(10),
                candidates_token_count: Some(5),
                total_token_count: Some(15),
                prompt_tokens_details: None,
            }),
            model_version: None,
        }
    }

    #[test]
    fn test_translate_response_preserve_false() {
        let gemini_resp = create_test_gemini_response(Some("STOP"), "Response text");
        let result = translate_gemini_response(gemini_resp, "test-model", false).unwrap();
        assert_eq!(result.choices[0].finish_reason, Some(CustomFinishReason::Standard(FinishReason::Stop).to_string()));
    }

    #[test]
    fn test_translate_response_preserve_true() {
        let gemini_resp = create_test_gemini_response(Some("STOP"), "Response text");
        let result = translate_gemini_response(gemini_resp, "test-model", true).unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("STOP".to_string()));
    }

    #[test]
    fn test_translate_response_preserve_true_unknown() {
        let gemini_resp = create_test_gemini_response(Some("WEIRD_REASON"), "Response text");
        let result = translate_gemini_response(gemini_resp, "test-model", true).unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("WEIRD_REASON".to_string()));
    }

    #[test]
    fn test_translate_response_preserve_false_unknown() {
        let gemini_resp = create_test_gemini_response(Some("WEIRD_REASON"), "Response text");
        let result = translate_gemini_response(gemini_resp, "test-model", false).unwrap();
        // Defaults to Stop when not preserving and reason is unknown
        assert_eq!(result.choices[0].finish_reason, Some(CustomFinishReason::Standard(FinishReason::Stop).to_string()));
    }

    #[test]
    fn test_translate_response_preserve_false_none() {
        let gemini_resp = create_test_gemini_response(None, "Response text"); // No finish reason
        let result = translate_gemini_response(gemini_resp, "test-model", false).unwrap();
        // Defaults to Stop when not preserving and reason is None
        assert_eq!(result.choices[0].finish_reason, Some(CustomFinishReason::Standard(FinishReason::Stop).to_string()));
    }

    #[test]
    fn test_translate_response_preserve_true_none() {
        let gemini_resp = create_test_gemini_response(None, "Response text"); // No finish reason
        let result = translate_gemini_response(gemini_resp, "test-model", true).unwrap();
        // Defaults to original "stop" when preserving and reason is None
        assert_eq!(result.choices[0].finish_reason, Some("stop".to_string()));
    }

    // --- Tests for translate_gemini_chunk_to_openai ---

    fn create_test_gemini_chunk(finish_reason: Option<&str>, text: Option<&str>) -> GeminiGenerateContentResponse {
        GeminiGenerateContentResponse {
            candidates: Some(vec![GeminiCandidate {
                content: text.map(|t| GeminiContent {
                    parts: Some(vec![GeminiPart { text: t.to_string() }]),
                    // Role is required for GeminiContent, using empty string when needed for tests
                    role: "".to_string(),
                }),
                finish_reason: finish_reason.map(String::from),
                index: Some(0),
                token_count: None,
            }]),
            usage_metadata: None,
            model_version: None,
        }
    }

    #[test]
    fn test_translate_chunk_preserve_false() {
        let gemini_chunk = create_test_gemini_chunk(Some("STOP"), Some("Chunk text"));
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, false).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some(CustomFinishReason::Standard(FinishReason::Stop).to_string()));
        assert_eq!(result.choices[0].delta.role, Some(Role::Assistant)); // First chunk
    }

    #[test]
    fn test_translate_chunk_preserve_true() {
        let gemini_chunk = create_test_gemini_chunk(Some("STOP"), Some("Chunk text"));
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, true).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("STOP".to_string()));
        assert_eq!(result.choices[0].delta.role, Some(Role::Assistant)); // First chunk
    }

    #[test]
    fn test_translate_chunk_preserve_true_unknown() {
        let gemini_chunk = create_test_gemini_chunk(Some("WEIRD_REASON"), Some("Chunk text"));
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, true).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("WEIRD_REASON".to_string()));
    }

    #[test]
    fn test_translate_chunk_preserve_false_unknown() {
        let gemini_chunk = create_test_gemini_chunk(Some("WEIRD_REASON"), Some("Chunk text"));
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, false).unwrap().unwrap();
        // Should be None when not preserving and reason is unknown
        assert_eq!(result.choices[0].finish_reason, None);
    }

    #[test]
    fn test_translate_chunk_only_reason_preserve_true() {
        let gemini_chunk = create_test_gemini_chunk(Some("MAX_TOKENS"), None); // Only finish reason
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, true).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("MAX_TOKENS".to_string()));
        assert!(result.choices[0].delta.content.is_none()); // No content delta
        assert_eq!(result.choices[0].delta.role, Some(Role::Assistant)); // First chunk
    }

    #[test]
    fn test_translate_chunk_only_reason_preserve_false() {
        let gemini_chunk = create_test_gemini_chunk(Some("MAX_TOKENS"), None); // Only finish reason
        let mut state = StreamState::new();
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, false).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some(CustomFinishReason::Standard(FinishReason::Length).to_string()));
        assert!(result.choices[0].delta.content.is_none()); // No content delta
        assert_eq!(result.choices[0].delta.role, Some(Role::Assistant)); // First chunk
    }

    #[test]
    fn test_translate_chunk_subsequent_no_role() {
        let gemini_chunk = create_test_gemini_chunk(None, Some("More text"));
        let mut state = StreamState::new();
        state.mark_chunk_processed(); // Mark as not the first chunk
        let result = translate_gemini_chunk_to_openai(gemini_chunk, "test-model", &mut state, false).unwrap().unwrap();
        assert_eq!(result.choices[0].delta.role, None); // Subsequent chunks have no role
        assert_eq!(result.choices[0].delta.content, Some("More text".to_string()));
    }
}
