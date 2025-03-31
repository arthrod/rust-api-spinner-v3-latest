use super::types::GeminiGenerateContentResponse;
use crate::models::ChatCompletionChunk; // Removed unused: FinishReason, ChunkChoice, ChatMessageDelta, Role
use crate::providers::ProviderError;
use super::translate::translate_gemini_chunk_to_openai; // Will be moved here
use tracing::{debug, error}; // Added debug
use serde_json;
// Removed unused: use uuid::Uuid;

/// State to track the streaming process, specifically if it's the first chunk.
#[derive(Debug, Clone, Copy)]
pub struct StreamState {
    pub is_first_chunk: bool, // Made public for access in translate
}

impl StreamState {
    /// Creates a new StreamState, initializing for the start of a stream.
    pub fn new() -> Self {
        Self { is_first_chunk: true }
    }

    /// Marks that the first chunk has been processed.
    pub fn mark_chunk_processed(&mut self) {
        self.is_first_chunk = false;
    }
}

/// Processes a buffer containing Server-Sent Events (SSE) data from the Gemini API stream.
///
/// Parses complete messages (`data: {...}\r\n\r\n`) from the buffer, translates them
/// into OpenAI `ChatCompletionChunk` format, and manages the `StreamState`.
/// Any incomplete message remains in the buffer.
///
/// # Arguments
///
/// * `buffer` - A mutable string buffer containing incoming SSE data.
/// * `model` - The model name string to include in the translated chunks.
/// * `state` - Mutable reference to the `StreamState` to track the first chunk.
///
/// # Returns
///
/// A vector of `Result<ChatCompletionChunk, ProviderError>`, containing the successfully
/// parsed and translated chunks or any errors encountered during parsing/translation.
pub fn process_stream_buffer(
    buffer: &mut String,
    model: &str,
    state: &mut StreamState,
    preserve_finish_reasons: bool, // Added flag
) -> Vec<Result<ChatCompletionChunk, ProviderError>> {
    let mut chunks = Vec::new();
    let mut start = 0;

    // Iterate through the buffer looking for complete SSE messages (ending in "\r\n\r\n")
    while let Some(end) = buffer[start..].find("\r\n\r\n") {
        let message_end = start + end;
        let message = &buffer[start..message_end]; // Get the message part

        // Process lines starting with "data:"
        if message.starts_with("data:") {
            let json_str = message[5..].trim(); // Extract JSON part
            if !json_str.is_empty() {
                match serde_json::from_str::<GeminiGenerateContentResponse>(json_str) {
                    Ok(gemini_chunk) => {
                        debug!(parsed_chunk = ?gemini_chunk, "Gemini stream: Parsed GeminiGenerateContentResponse");
                        // Translate the Gemini chunk to OpenAI format, passing the mutable state and flag
                        match translate_gemini_chunk_to_openai(gemini_chunk, model, state, preserve_finish_reasons) {
                            Ok(Some(chunk)) => chunks.push(Ok(chunk)),
                            Ok(None) => {} // Skip if translation results in None (e.g., empty content)
                            Err(e) => chunks.push(Err(e)), // Propagate translation errors
                        }
                    }
                    Err(e) => {
                        // Handle JSON parsing errors
                        error!(%json_str, error = %e, "Failed to parse Gemini stream chunk JSON");
                        chunks.push(Err(ProviderError::ParseError(e)));
                    }
                }
            }
        }
        // Move the start position past the processed message and the trailing "\r\n\r\n" (4 bytes)
        start = message_end + 4;
    }

    // Remove the processed part from the buffer, keeping any trailing incomplete message
    if start > 0 {
        *buffer = buffer[start..].to_string();
    }

    chunks
}