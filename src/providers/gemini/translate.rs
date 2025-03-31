// api_spinner/src/providers/gemini/translate.rs

use super::types::{
    GeminiGenerateContentResponse, GeminiContent, GeminiPart, // Removed GeminiCandidate, GeminiUsageMetadata
};
use super::utils::{strip_xml_tags, contains_tool_call_xml};
use super::stream::StreamState; // Import StreamState
use crate::models::{
    ChatMessage, Role, MessageContent, ContentPart, ChatCompletionChunk, ChunkChoice,
    ChatMessageDelta, FinishReason, ChatCompletionResponse, ChatCompletionChoice, Usage,
    CustomFinishReason, // Added import
    ChatCompletionRequest,
};
use crate::providers::ProviderError;
use uuid::Uuid;
use tracing::{debug, info}; // Added info macro
use serde_json::{json, Value};

/// Translates a single Gemini stream chunk (parsed from SSE) into an OpenAI `ChatCompletionChunk`.
///
/// Handles extracting text, mapping finish reasons, and managing the `StreamState`
/// to correctly set the role in the first chunk. Also applies XML tag stripping.
///
/// # Arguments
///
/// * `gemini_chunk` - The parsed `GeminiGenerateContentResponse` from a stream event.
/// * `request_model` - The model name string requested by the user.
/// * `state` - Mutable reference to the `StreamState` for tracking the first chunk.
///
/// # Returns
///
/// A `Result` containing an `Option<ChatCompletionChunk>`:
/// * `Ok(Some(chunk))` if translation was successful.
/// * `Ok(None)` if the chunk contained no translatable content (e.g., empty candidate).
/// * `Err(ProviderError)` if an error occurred during translation.
pub fn translate_gemini_chunk_to_openai(
    gemini_chunk: GeminiGenerateContentResponse,
    request_model: &str,
    state: &mut StreamState, // Added state parameter
    preserve_finish_reasons: bool, // Added flag
) -> Result<Option<ChatCompletionChunk>, ProviderError> {
    // Log input chunk and state
    debug!(input_chunk = ?gemini_chunk, input_state = ?state, preserve_reasons = preserve_finish_reasons, "Gemini stream translate: Input");

    if let Some(candidate) = gemini_chunk.candidates.and_then(|mut c| c.pop()) {
        if let Some(content) = candidate.content {
            // Handle optional parts: unwrap to Vec (or default empty Vec) then iterate
            let delta_text = content.parts.as_ref().map_or(String::new(), |parts_vec| {
                parts_vec
                    .iter()
                    .map(|p| p.text.as_str()) // Assuming p.text is String
                    .collect::<Vec<&str>>()
                    .join("")
           });

           // Determine the finish reason based on the flag
           let finish_reason_enum = if preserve_finish_reasons {
               // Preserve the original string if present
               candidate.finish_reason.map(CustomFinishReason::Original)
           } else {
               // Map to standard OpenAI enum
               match candidate.finish_reason.as_deref() {
                   Some("STOP") => Some(CustomFinishReason::Standard(FinishReason::Stop)),
                   Some("MAX_TOKENS") => Some(CustomFinishReason::Standard(FinishReason::Length)),
                   Some("SAFETY") | Some("RECITATION") | Some("OTHER") => Some(CustomFinishReason::Standard(FinishReason::ContentFilter)),
                   _ => None, // No finish reason if not mappable and not preserving
               }
           };

           // Convert CustomFinishReason to String
           let finish_reason = finish_reason_enum.map(|reason| reason.to_string());

           let is_first = state.is_first_chunk;
           if state.is_first_chunk {
                state.mark_chunk_processed();
            }

            // Check if the text contains tool call XML
            let stripped_delta_text = if contains_tool_call_xml(&delta_text) {
                // Skip XML stripping for tool calls
                debug!(%delta_text, "Gemini stream translate: XML stripping bypassed for tool call");
                delta_text.clone()
            } else {
                // Apply XML tag stripping
                let stripped = strip_xml_tags(&delta_text);
                debug!(%delta_text, %stripped, "Gemini stream translate: Before/After XML stripping");
                stripped
            };

            // Determine the final text, ensuring the first chunk isn't completely empty
            // Use the stripped text for the empty check, but send the original text
            let final_delta_text = if is_first && stripped_delta_text.trim().is_empty() && finish_reason.is_none() {
                 " ".to_string() // Send a single space if first chunk's stripped text is empty
            } else {
                // If it contains tool call XML, use the original text, otherwise use the stripped text
                if contains_tool_call_xml(&delta_text) {
                    delta_text
                } else {
                    stripped_delta_text
                }
            };
            debug!(%final_delta_text, "Gemini stream translate: Final delta text");


            let chunk = ChatCompletionChunk {
                id: format!("gemini-chunk-{}", Uuid::new_v4()),
                object: "chat.completion.chunk".to_string(),
                created: chrono::Utc::now().timestamp() as u64,
                model: request_model.to_string(),
                system_fingerprint: None,
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: ChatMessageDelta {
                        role: if is_first { Some(Role::Assistant) } else { None },
                        // Send Some("") if delta_text is empty but it's not the first chunk or there's a finish reason
                        content: if !final_delta_text.is_empty() || is_first { Some(final_delta_text) } else { None },
                        tool_calls: None,
                    },
                    finish_reason,
                    logprobs: None,
                }],
                usage: None,
            };
            debug!(output_chunk = ?chunk, "Gemini stream translate: Output chunk");
            return Ok(Some(chunk));
        } else if candidate.finish_reason.is_some() {
            // Handle case where there's only a finish reason
            let is_first = state.is_first_chunk; // Capture state before modifying
            if state.is_first_chunk {
                state.mark_chunk_processed(); // Update state for "only finish reason" chunks as well
            }

            let finish_reason_enum = if preserve_finish_reasons {
                // Preserve the original string
                candidate.finish_reason.map(CustomFinishReason::Original)
            } else {
                 // Map to standard OpenAI enum
                 match candidate.finish_reason.as_deref() {
                    Some("STOP") => Some(CustomFinishReason::Standard(FinishReason::Stop)),
                    Some("MAX_TOKENS") => Some(CustomFinishReason::Standard(FinishReason::Length)),
                    Some("SAFETY") | Some("RECITATION") | Some("OTHER") => Some(CustomFinishReason::Standard(FinishReason::ContentFilter)),
                    _ => None, // No finish reason if not mappable and not preserving
                }
            };

            if let Some(reason_enum) = finish_reason_enum {
                let reason_str = reason_enum.to_string();
                let chunk = ChatCompletionChunk {
                    id: format!("gemini-chunk-{}", Uuid::new_v4()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: request_model.to_string(),
                    system_fingerprint: None,
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: ChatMessageDelta {
                            role: if is_first { Some(Role::Assistant) } else { None }, // Use captured is_first value
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(reason_str),
                        logprobs: None,
                    }],
                    usage: None,
                };
                return Ok(Some(chunk));
            }
        }
    }
    Ok(None) // No translatable content found
}


/// Translates a slice of OpenAI `ChatMessage` into a vector of Gemini `GeminiContent`.
///
/// Filters out System messages and Tool messages, mapping User and Assistant roles.
/// Concatenates text parts if `MessageContent::Parts` is used.
///
/// # Arguments
///
/// * `messages` - A slice of `ChatMessage` to translate.
///
/// # Returns
///
/// A `Vec<GeminiContent>` suitable for a Gemini API request, with a prepended instruction message.
pub fn translate_messages_to_contents(messages: &[ChatMessage]) -> Vec<GeminiContent> {
    // Define the instruction message to enforce clean XML output
    let instruction_text = "You are an AI assistant. When asked to use a tool, respond ONLY with the XML required to call that tool. Do not include any conversational text, markdown formatting, or explanations before or after the XML block.".to_string();
    let instruction_message = GeminiContent {
        role: "user".to_string(), // Use 'user' role for the instruction
        parts: Some(vec![GeminiPart { text: instruction_text }]),
    };

    // Translate the original messages, filtering System and Tool roles
    let mut translated_messages: Vec<GeminiContent> = messages
        .iter()
        .filter_map(|msg| {
            let role = match msg.role {
                Role::System => None, // Gemini doesn't use a distinct System role in the main contents array
                Role::User => Some("user".to_string()),
                Role::Assistant => Some("model".to_string()),
                Role::Tool => None, // Tool roles are handled differently or not supported directly in contents
            };
            role.map(|r| {
                let text_content = match &msg.content {
                    MessageContent::Text(s) => s.clone(),
                    MessageContent::Parts(parts_vec) => {
                        // Concatenate text parts, ignore others (like images for basic Gemini)
                        parts_vec.iter().filter_map(|part| {
                            if let ContentPart::Text(text_part) = part {
                                Some(text_part.text.as_str())
                            } else {
                                None
                            }
                        }).collect::<Vec<&str>>().join("\n")
                    }
                };
                GeminiContent {
                    role: r,
                    parts: Some(vec![GeminiPart { text: text_content }]), // Wrap in Some()
                }
            })
        })
        .collect();

    // Prepend the instruction message
    translated_messages.insert(0, instruction_message);

    translated_messages
}

/// Translates a complete Gemini `GeminiGenerateContentResponse` into an OpenAI `ChatCompletionResponse`.
///
/// Extracts the primary candidate's content, applies XML tag stripping, maps the finish reason,
/// and constructs the usage information from metadata if available.
///
/// # Arguments
///
/// * `gemini_response` - The complete response object from the Gemini API.
/// * `request_model` - The model name string requested by the user.
///
/// # Returns
///
/// A `Result` containing the translated `ChatCompletionResponse` or a `ProviderError`.
pub fn translate_gemini_response(
    gemini_response: GeminiGenerateContentResponse,
    request_model: &str,
    preserve_finish_reasons: bool, // Added flag
) -> Result<ChatCompletionResponse, ProviderError> {
    debug!(?gemini_response, preserve_reasons = preserve_finish_reasons, "Raw Gemini response received for translation");
    let candidate = gemini_response.candidates.and_then(|mut c| c.pop())
        .ok_or_else(|| ProviderError::Other("No candidates found in Gemini response".to_string()))?;

    let model_content = candidate.content
        .ok_or_else(|| ProviderError::Other("No content found in Gemini candidate".to_string()))?;
    debug!(?model_content, "Extracted model content from candidate");
    // Handle optional parts: unwrap to Vec (or default empty Vec) then iterate
    let message_text = model_content.parts.as_ref().map_or(String::new(), |parts_vec| {
        parts_vec
            .iter()
            .map(|p| p.text.as_str()) // Assuming p.text is String
            .collect::<Vec<&str>>()
            .join("")
    });

    debug!(%message_text, "Concatenated message text");
    // Check if the text contains tool call XML
    let final_message_text = if contains_tool_call_xml(&message_text) {
        // Skip XML stripping for tool calls
        debug!(%message_text, "Gemini response translate: XML stripping bypassed for tool call");
        message_text
    } else {
        // Apply XML tag stripping using the utility function
        let stripped = strip_xml_tags(&message_text);
        debug!(%message_text, %stripped, "Gemini response translate: Before/After XML stripping");
        stripped
    };


    // Determine the finish reason based on the flag
    let finish_reason_enum = if preserve_finish_reasons {
        // Preserve the original string, default to "stop" if None
        candidate.finish_reason.map_or_else(
            || Some(CustomFinishReason::Original("stop".to_string())), // Default original
            |reason| Some(CustomFinishReason::Original(reason))
        )
    } else {
        // Map to standard OpenAI enum, default to Stop
        match candidate.finish_reason.as_deref() {
            Some("STOP") => Some(CustomFinishReason::Standard(FinishReason::Stop)),
            Some("MAX_TOKENS") => Some(CustomFinishReason::Standard(FinishReason::Length)),
            Some("SAFETY") | Some("RECITATION") | Some("OTHER") => Some(CustomFinishReason::Standard(FinishReason::ContentFilter)),
            _ => Some(CustomFinishReason::Standard(FinishReason::Stop)), // Default standard
        }
    };

    // Convert CustomFinishReason to String
    let finish_reason = finish_reason_enum.map(|reason| reason.to_string());

    let usage = if let Some(metadata) = gemini_response.usage_metadata {
         Usage {
             prompt_tokens: metadata.prompt_token_count.unwrap_or(0) as u64,
             completion_tokens: metadata.candidates_token_count.unwrap_or(0) as u64,
             total_tokens: metadata.total_token_count.unwrap_or(0) as u64,
         }
     } else {
         // Fallback if usageMetadata is missing
         let completion_tokens_fallback = candidate.token_count.unwrap_or(0) as u64;
         Usage {
             prompt_tokens: 0, // Cannot determine prompt tokens from candidate alone
             completion_tokens: completion_tokens_fallback,
             total_tokens: completion_tokens_fallback, // Best guess
         }
     };

    Ok(ChatCompletionResponse {
        id: format!("gemini-{}", Uuid::new_v4()),
        object: "chat.completion".to_string(),
        created: chrono::Utc::now().timestamp() as u64,
        model: request_model.to_string(),
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content: MessageContent::Text(final_message_text), // Use the appropriate text based on tool call detection
                tool_calls: None,
            },
            finish_reason,
            logprobs: None,
        }],
        usage: Some(usage),
        system_fingerprint: None,
    })
}

/// Translates an OpenAI ChatCompletionRequest to a Gemini API request format (Value).
/// Made public to be accessible from mod.rs
pub fn translate_request(request: &ChatCompletionRequest) -> Value {
    let contents = translate_messages_to_contents(&request.messages);
    json!({
        "contents": contents,
        // Add other Gemini-specific parameters here if needed
        // For example, generationConfig, safetySettings, tools
    })
}

/// Translates a Gemini API response (as serde_json::Value) to an OpenAI ChatCompletionResponse.
/// Made public to be accessible from mod.rs
/// Accepts the request model name to correctly populate the response.
pub fn translate_response(response_value: &Value, preserve_finish_reasons: bool, model_name: &str) -> Result<ChatCompletionResponse, String> {
    info!("Translating Gemini response to OpenAI format. Model: {}, Preserve finish reasons: {}", model_name, preserve_finish_reasons);

    // Deserialize the main structure
    let gemini_response: GeminiGenerateContentResponse = serde_json::from_value(response_value.clone())
        .map_err(|e| format!("Failed to deserialize Gemini response: {}", e))?;

    // Use the existing translate_gemini_response logic, passing the correct model name
    translate_gemini_response(gemini_response, model_name, preserve_finish_reasons)
        .map_err(|e| format!("Error during translation: {:?}", e))
}