use serde::{Deserialize, Serialize};

#[derive(Serialize, Debug)]
pub struct GeminiGenerateContentRequest {
    pub contents: Vec<GeminiContent>,
    // TODO: Add generationConfig (temperature, maxOutputTokens etc.) mapping later
    // generationConfig: Option<GeminiGenerationConfig>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GeminiContent {
    pub role: String, // "user" or "model"
    #[serde(default)] // Add default attribute to handle missing 'parts' field
    pub parts: Option<Vec<GeminiPart>>, // Make parts optional
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GeminiPart {
    pub text: String,
}

#[derive(Deserialize, Debug)]
pub struct GeminiGenerateContentResponse {
    pub candidates: Option<Vec<GeminiCandidate>>,
    // TODO: Handle promptFeedback for safety ratings later
    // promptFeedback: Option<GeminiPromptFeedback>,
    #[serde(rename = "usageMetadata")]
    pub usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(rename = "modelVersion")]
    pub model_version: Option<String>,
}

#[derive(Deserialize, Debug)]
pub struct GeminiCandidate {
    pub content: Option<GeminiContent>,
    pub index: Option<u32>, // Added index field
    #[serde(rename = "finishReason")]
    pub finish_reason: Option<String>, 
    // TODO: Handle safetyRatings later
    // safetyRatings: Option<Vec<GeminiSafetyRating>>,
    // TODO: Handle citationMetadata later
    // citationMetadata: Option<GeminiCitationMetadata>,
    #[serde(rename = "tokenCount")]
    pub token_count: Option<u32>, // Note: This is often output token count
}


#[derive(Deserialize, Debug)]
pub struct GeminiUsageMetadata {
    #[serde(rename = "promptTokenCount")]
    pub prompt_token_count: Option<u32>,
    #[serde(rename = "candidatesTokenCount")]
    pub candidates_token_count: Option<u32>,
    #[serde(rename = "totalTokenCount")]
    pub total_token_count: Option<u32>,
    #[serde(rename = "promptTokensDetails")]
    pub prompt_tokens_details: Option<Vec<GeminiTokensDetails>>, // Added promptTokensDetails
}

#[derive(Deserialize, Debug)]
pub struct GeminiTokensDetails {
    pub modality: Option<String>,
    #[serde(rename = "tokenCount")]
    pub token_count: Option<u32>,
}