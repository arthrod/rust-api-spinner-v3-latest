// api_spinner/src/main.rs

// Import necessary items from the library crate
use api_spinner::{
    keys, limiter, AppState, // Import AppState from lib.rs, Removed providers
    create_http_client, // Re-export functions if needed directly
    gemini_direct, openai_direct, // Import the direct modules
};
use api_spinner::providers::{
    openai::OpenaiAdapter,
    gemini::GeminiAdapter,
    anthropic::AnthropicAdapter,
    openrouter::OpenRouterAdapter,
    ProviderAdapter, // Import the trait directly from the providers module
};
use axum::{routing::post, Router};
// Removed unused: use reqwest::Client;
use std::{collections::HashMap, net::SocketAddr, sync::Arc, env, error::Error}; // Added std::error::Error
use std::sync::atomic::AtomicUsize; // Keep if used directly
use dashmap::DashMap; // Keep if used directly
use tokio::net::TcpListener;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

// Define a type alias for Box<dyn Error> for convenience
type BoxError = Box<dyn Error + Send + Sync>;

#[tokio::main]
async fn main() -> Result<(), BoxError> { // Return Result<(), BoxError>
    // Initialize tracing subscriber
    // Keep unwrap_or_else here as tracing init failure isn't easily recoverable in main
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "api_spinner=debug,tower_http=debug".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    tracing::info!("Starting API Spinner");

    // Load API keys - Propagate error using ?
    let loaded_keys = match keys::load_keys() {
        Ok(keys) => {
            let key_aliases: Vec<String> = keys.iter().map(|k| k.id.clone()).collect();
            tracing::info!("Successfully loaded {} API keys: {:?}", keys.len(), key_aliases);
            Arc::new(keys) // Wrap keys in Arc for shared access
        }
        Err(e) => {
            // Log and return the specific KeyError, casting it to BoxError
            let error_msg = format!("Failed to load API keys: {}", e);
            tracing::error!("{}", error_msg);
            eprintln!("Error: {}. Please check configuration and environment variables.", error_msg);
            // Explicitly cast Box<KeyError> to BoxError (the trait object)
            return Err(Box::new(e) as BoxError);
        }
    };

    // Initialize Rate Limiter
    // Initialize Rate Limiter (pass loaded keys to initialize state)
    let rate_limiter = limiter::initialize_rate_limiter(&loaded_keys);

    // Create shared HTTP client
    let http_client = Arc::new(create_http_client());
    tracing::info!("Created shared HTTP client");

    // Initialize Provider Adapters
    let mut providers_map: HashMap<String, Arc<dyn ProviderAdapter>> = HashMap::new();

    // --- OpenAI ---
    let openai_adapter = OpenaiAdapter::new();
    providers_map.insert("openai".to_string(), Arc::new(openai_adapter));
    tracing::info!("Initialized OpenAI provider adapter");

    // --- Add other providers here ---
    let gemini_adapter = GeminiAdapter::new(); // Corrected instantiation
    providers_map.insert("gemini".to_string(), Arc::new(gemini_adapter));
    tracing::info!("Initialized Gemini provider adapter");

    // --- Anthropic ---
    let anthropic_adapter = AnthropicAdapter::new();
    providers_map.insert("anthropic".to_string(), Arc::new(anthropic_adapter));
    tracing::info!("Initialized Anthropic provider adapter");

    // --- OpenRouter ---
    let openrouter_adapter = OpenRouterAdapter::new();
    providers_map.insert("openrouter".to_string(), Arc::new(openrouter_adapter));
    tracing::info!("Initialized OpenRouter provider adapter");

    let providers_arc = Arc::new(providers_map);

    // Initialize Round Robin state
    let routing_index = Arc::new(DashMap::<String, AtomicUsize>::new());

    // Initialize Request Counts state
    let request_counts = Arc::new(DashMap::<String, AtomicUsize>::new());

    // Read Routing Strategy from environment variable
    // Keep unwrap_or_else here as defaulting is acceptable behavior
    let routing_strategy = env::var("ROUTING_STRATEGY")
        .unwrap_or_else(|_| {
            tracing::warn!("ROUTING_STRATEGY not set, defaulting to 'round-robin'");
            "round-robin".to_string()
        });
    tracing::info!("Using routing strategy: {}", routing_strategy);

    // Create the application state
    let app_state = AppState {
        api_keys: loaded_keys,
        rate_limiter, // Use shorthand since variable name matches field name
        http_client,  // http_client is already wrapped in Arc
        providers: providers_arc, // Add the providers map
        routing_index, // Add round-robin state
        request_counts, // Add request counts state
        routing_strategy, // Add routing strategy
    };

    // Define the application routes
    let app = Router::new()
        // OpenAI-compatible API endpoint
        .route("/v1/chat/completions", post(openai_direct::openai_direct_handler))
        // Direct Gemini API endpoints - use the correct brace syntax for capture
        .route("/v1beta/models/{path}", post(gemini_direct::gemini_direct_handler))
        .with_state(app_state); // Provide the state to the handlers

    // Determine the listening address
    let listen_addr_str = std::env::var("API_SPINNER_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:3000".to_string());
    // Parse the address, log errors, and convert to BoxError before using ?
    let addr: SocketAddr = listen_addr_str.parse().map_err(|e| {
        let error_msg = format!("Failed to parse listen address '{}': {}", listen_addr_str, e);
        tracing::error!("{}", error_msg);
        eprintln!("Error: {}", error_msg);
        Box::new(e) as BoxError // Convert to BoxError inside map_err
    })?;

    // Start the server
    tracing::info!("Listening on {}", addr);
    // Bind the listener, log errors, and convert to BoxError before using ?
    let listener = TcpListener::bind(addr).await.map_err(|e| {
        let error_msg = format!("Failed to bind to address {}: {}", addr, e);
        tracing::error!("{}", error_msg);
        eprintln!("Error: {}", error_msg);
        Box::new(e) as BoxError // Convert to BoxError inside map_err
    })?;

    // Serve, log errors, and convert to BoxError before using ?
    axum::serve(listener, app).await.map_err(|e| {
        let error_msg = format!("Server error: {}", e);
        tracing::error!("{}", error_msg);
        eprintln!("Error: {}", error_msg);
        Box::new(e) as BoxError // Convert to BoxError inside map_err
    })?;

    Ok(()) // Return Ok if everything succeeded
}
