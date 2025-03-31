// api_spinner/src/keys.rs
// Removed: use crate::models::ApiKeyInfo;
use dotenvy::dotenv;
use serde::{Deserialize, Serialize}; // Added Serialize for potential use
use std::env;
use thiserror::Error; // Added for custom error types

// --- Provider Category Enum ---
#[derive(Debug, Clone, PartialEq, Eq, Hash)] // Added Hash
pub enum ProviderCategory {
    OpenAI,
    Anthropic,
    Gemini,
    OpenRouter, // Added OpenRouter
    Any, // Represents keys usable for multiple/any provider type
    Unknown, // For models where the provider can't be determined
}

impl ProviderCategory {
    /// Determines the provider category from a model name string.
    pub fn from_model_name(model_name: &str) -> Self {
        if model_name.starts_with("gpt-") {
            ProviderCategory::OpenAI
        } else if model_name.starts_with("claude-") {
            ProviderCategory::Anthropic
        } else if model_name.starts_with("gemini-") {
            ProviderCategory::Gemini
        // Removed broad contains("/") check for OpenRouter - needs specific prefix or config
        // } else if model_name.contains("/") {
        //     ProviderCategory::OpenRouter
        } else {
            ProviderCategory::Unknown // Default to Unknown if no prefix matches
        }
    }
}

impl ToString for ProviderCategory {
    fn to_string(&self) -> String {
        match self {
            ProviderCategory::OpenAI => "openai".to_string(),
            ProviderCategory::Anthropic => "anthropic".to_string(),
            ProviderCategory::Gemini => "gemini".to_string(),
            ProviderCategory::OpenRouter => "openrouter".to_string(),
            ProviderCategory::Any => "any".to_string(),
            ProviderCategory::Unknown => "unknown".to_string(),
        }
    }
}

// --- API Key Info Structure ---
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)] // Added Default
pub struct ApiKeyInfo {
    pub id: String,        // Unique identifier for this key (e.g., "openai_key_1")
    pub key: String,       // The actual API key secret (should be treated carefully)
    pub provider: String,  // e.g., "openai", "gemini"
    // Rate Limits (Requests Per Minute)
    #[serde(default)]
    pub limit_rpm_1m: Option<u32>,
    #[serde(default)]
    pub limit_rpm_5m: Option<u32>,
    #[serde(default)]
    pub limit_rpm_60m: Option<u32>,
    // Rate Limits (Tokens Per Minute)
    #[serde(default)]
    pub limit_tpm_1m: Option<u32>,
    #[serde(default)]
    pub limit_tpm_5m: Option<u32>,
    #[serde(default)]
    pub limit_tpm_60m: Option<u32>,

    // Rate Limits (Requests Per Day) - Added
    #[serde(default)]
    pub limit_rpd_1d: Option<u32>,
    // Rate Limits (Tokens Per Day) - Added
    #[serde(default)]
    pub limit_tpd_1d: Option<u32>,

    // TODO: Add fields for configured rate limits (RPM, TPM for different windows)
    // pub limits_rpm_1m: Option<u32>,
    // pub limits_tpm_1m: Option<u32>,
    // pub limits_rpm_5m: Option<u32>,
    // ... etc
    // TODO: Add fields for model tier/group if needed for routing
    // pub tier: Option<String>,
}



// --- Error Handling ---
#[derive(Error, Debug)] // Removed Send and Sync from derive
pub enum KeyError {
    #[error("Configuration environment variable '{0}' not found")]
    ConfigVarNotFound(String),
    #[error("Invalid JSON configuration: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("API key environment variable '{0}' not found for alias '{1}'")]
    ApiKeyVarNotFound(String, String),
    #[error("Environment variable error: {0}")]
    EnvVarError(#[from] env::VarError),
}

// --- Configuration Structure ---
#[derive(Deserialize, Debug)]
struct KeyConfigEntry {
    alias: String,
    provider: String,
    env_var: String,
    // Optional Rate Limits from config
    #[serde(default)]
    limit_rpm_1m: Option<u32>,
    #[serde(default)]
    limit_rpm_5m: Option<u32>,
    #[serde(default)]
    limit_rpm_60m: Option<u32>,
    #[serde(default)]
    limit_tpm_1m: Option<u32>,
    #[serde(default)]
    limit_tpm_5m: Option<u32>,
    #[serde(default)]
    limit_tpm_60m: Option<u32>,
    // Added daily limits
    #[serde(default)]
    limit_rpd_1d: Option<u32>,
    #[serde(default)]
    limit_tpd_1d: Option<u32>,
}

// --- Key Loading Function ---
/// Loads API key information from environment variables based on JSON configuration.
///
/// Reads the configuration from the `API_SPINNER_KEY_CONFIG` environment variable.
/// The configuration should be a JSON array of objects, each specifying:
/// - `alias`: A unique identifier for the key.
/// - `provider`: The name of the LLM provider (e.g., "openai", "anthropic").
/// - `env_var`: The name of the environment variable holding the actual API key.
/// - Optional rate limits (e.g., `limit_rpm_1m`, `limit_tpm_1m`).
///
/// Example `API_SPINNER_KEY_CONFIG`:
/// ```json
/// [
///   {"alias": "openai_default", "provider": "openai", "env_var": "OPENAI_KEY_DEFAULT", "limit_rpm_1m": 100, "limit_tpm_1m": 10000},
///   {"alias": "anthropic_haiku", "provider": "anthropic", "env_var": "ANTHROPIC_KEY_HAIKU", "limit_rpm_1m": 50}
/// ]
/// ```
///
/// Returns a `Result` containing a `Vec` of `ApiKeyInfo` structs on success,
/// or a `KeyError` on failure (e.g., missing config, invalid JSON, missing key).
pub fn load_keys() -> Result<Vec<ApiKeyInfo>, KeyError> {
    // Conditionally load .env file unless disabled for testing
    if env::var("API_SPINNER_DISABLE_DOTENV").unwrap_or_default() != "true" {
        dotenv().ok();
    }

    let config_var_name = "API_SPINNER_KEY_CONFIG";
    let config_json = env::var(config_var_name)
        .map_err(|e| match e {
            env::VarError::NotPresent => KeyError::ConfigVarNotFound(config_var_name.to_string()),
            _ => KeyError::EnvVarError(e),
        })?;


    let config_entries: Vec<KeyConfigEntry> = serde_json::from_str(&config_json)
        .map_err(KeyError::InvalidJson)?;

    let mut loaded_keys = Vec::new();

    for entry in config_entries {
        let api_key = env::var(&entry.env_var).map_err(|e| match e {
             env::VarError::NotPresent => KeyError::ApiKeyVarNotFound(entry.env_var.clone(), entry.alias.clone()),
             _ => KeyError::EnvVarError(e),
        })?;


        loaded_keys.push(ApiKeyInfo {
            id: entry.alias, // Using alias as the unique ID
            provider: entry.provider,
            key: api_key,
            // Copy rate limits from config entry
            limit_rpm_1m: entry.limit_rpm_1m,
            limit_rpm_5m: entry.limit_rpm_5m,
            limit_rpm_60m: entry.limit_rpm_60m,
            limit_tpm_1m: entry.limit_tpm_1m,
            limit_tpm_5m: entry.limit_tpm_5m,
            limit_tpm_60m: entry.limit_tpm_60m,
            // Added daily limits
            limit_rpd_1d: entry.limit_rpd_1d,
            limit_tpd_1d: entry.limit_tpd_1d,
        });
    }

    Ok(loaded_keys)
}


// --- Unit Tests ---
#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use serial_test::serial; // Use serial_test to avoid race conditions with env vars

    const TEST_CONFIG_VAR: &str = "API_SPINNER_KEY_CONFIG";
    const KEY1_VAR: &str = "TEST_KEY_1";
    const KEY2_VAR: &str = "TEST_KEY_2";

    // Helper to set up environment for a test
    fn setup_env(config: &str, key1: Option<&str>, key2: Option<&str>) {
        // SAFETY: Modifying environment variables in tests.
        // `serial_test` crate ensures these tests run serially, mitigating data races
        // between tests modifying the same variables. However, interaction with
        // other processes or threads outside the test suite is not prevented.
        // This is generally acceptable for testing purposes.
        unsafe {
            env::set_var(TEST_CONFIG_VAR, config);
            if let Some(k1) = key1 { env::set_var(KEY1_VAR, k1); } else { env::remove_var(KEY1_VAR); }
            if let Some(k2) = key2 { env::set_var(KEY2_VAR, k2); } else { env::remove_var(KEY2_VAR); }
        }
    }

    // Helper to clean up environment after a test
    fn cleanup_env() {
        // SAFETY: See safety comment in `setup_env`.
        unsafe {
            env::remove_var(TEST_CONFIG_VAR);
            env::remove_var(KEY1_VAR);
            env::remove_var(KEY2_VAR);
        }
    }

    #[test]
    #[serial] // Ensures tests run serially
    fn test_load_keys_success() {
        let config = r#"[
            {"alias": "key_one", "provider": "prov1", "env_var": "TEST_KEY_1", "limit_rpm_1m": 100, "limit_tpm_60m": 50000, "limit_rpd_1d": 1000},
            {"alias": "key_two", "provider": "prov2", "env_var": "TEST_KEY_2", "limit_tpm_1m": 10000, "limit_tpd_1d": 1000000}
        ]"#;
        setup_env(config, Some("secret1"), Some("secret2"));

        let result = load_keys();
        assert!(result.is_ok(), "Expected Ok, got Err: {:?}", result.err());
        let keys = result.unwrap();
        assert_eq!(keys.len(), 2);

        assert_eq!(keys[0].id, "key_one");
        assert_eq!(keys[0].provider, "prov1");
        assert_eq!(keys[0].key, "secret1");
        assert_eq!(keys[0].limit_rpm_1m, Some(100));
        assert_eq!(keys[0].limit_tpm_1m, None);
        assert_eq!(keys[0].limit_tpm_60m, Some(50000));
        assert_eq!(keys[0].limit_rpd_1d, Some(1000));
        assert_eq!(keys[0].limit_tpd_1d, None);


        assert_eq!(keys[1].id, "key_two");
        assert_eq!(keys[1].provider, "prov2");
        assert_eq!(keys[1].key, "secret2");
        assert_eq!(keys[1].limit_rpm_1m, None);
        assert_eq!(keys[1].limit_tpm_1m, Some(10000));
        assert_eq!(keys[1].limit_tpm_60m, None);
        assert_eq!(keys[1].limit_rpd_1d, None);
        assert_eq!(keys[1].limit_tpd_1d, Some(1000000));


        cleanup_env();
    }

    #[test]
    #[serial]
    fn test_load_keys_missing_config_var() {
        // SAFETY: Modifying env vars in tests, mitigated by #[serial]
        unsafe { env::set_var("API_SPINNER_DISABLE_DOTENV", "true"); }

        cleanup_env(); // Ensure the config var is not set

        let result = load_keys();
        assert!(result.is_err());
        let err = result.unwrap_err(); // err is now directly a KeyError
        // No downcast needed, match directly on the error
        match err {
            KeyError::ConfigVarNotFound(var_name) => assert_eq!(var_name, TEST_CONFIG_VAR),
            _ => panic!("Expected ConfigVarNotFound error, got {:?}", err),
        }
        // SAFETY: Modifying env vars in tests, mitigated by #[serial]
        unsafe { env::remove_var("API_SPINNER_DISABLE_DOTENV"); }

    }

    #[test]
    #[serial]
    fn test_load_keys_invalid_json() {
        let config = r#"[{"alias": "key_one", "provider": "prov1", "env_var": "TEST_KEY_1"}, invalid_json]"#;
        setup_env(config, Some("secret1"), None);

        let result = load_keys();
        assert!(result.is_err());
        let err = result.unwrap_err(); // err is now directly a KeyError
        // No downcast needed, match directly on the error
        match err {
            KeyError::InvalidJson(_) => {} // Expected error type
            _ => panic!("Expected InvalidJson error, got {:?}", err),
        }


        cleanup_env();
    }

    #[test]
    #[serial]
    fn test_load_keys_missing_api_key_var() {
        let config = r#"[
            {"alias": "key_one", "provider": "prov1", "env_var": "TEST_KEY_1"},
            {"alias": "key_two", "provider": "prov2", "env_var": "TEST_KEY_2"}
        ]"#;
        // KEY2_VAR (TEST_KEY_2) is not set
        setup_env(config, Some("secret1"), None);

        let result = load_keys();
        assert!(result.is_err());
        let err = result.unwrap_err(); // err is now directly a KeyError
        // No downcast needed, match directly on the error
        match err {
            KeyError::ApiKeyVarNotFound(var_name, alias) => {
                assert_eq!(var_name, KEY2_VAR);
                assert_eq!(alias, "key_two");
            }
            _ => panic!("Expected ApiKeyVarNotFound error, got {:?}", err),
        }


        cleanup_env();
    }

     #[test]
     #[serial]
     fn test_load_keys_empty_config() {
         let config = r#"[]"#;
         setup_env(config, None, None);

         let result = load_keys();
         assert!(result.is_ok());
         let keys = result.unwrap();
         assert!(keys.is_empty());


         cleanup_env();
     }
}