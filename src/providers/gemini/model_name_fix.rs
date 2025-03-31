// This file contains a fix for handling experimental Gemini model names

/// Function to sanitize Gemini model names for API compatibility
// pub fn format_model_name_for_api(model: &str) -> String { // Removed unused function
//     if model.contains("gemini-2.5") {
//         // For Gemini 2.5 models, use the full name format required by the API
//         // The error suggests v1main API version expects a different format
//         format!("models/{}", model)
//     } else if model.contains("-exp-") {
//         // Handle experimental models by stripping the experimental suffix
//         let base_model = model.split("-exp-").collect::<Vec<&str>>()[0];
//         base_model.to_string()
//     } else {
//         // Return the original model name for non-experimental models
//         model.to_string()
//     }
// }

// Helper function to format model names for the API, stripping common experimental suffixes
// Made public to be accessible from mod.rs
pub fn fix_model_name(model: &str) -> String {
    // List of known experimental suffixes to strip
    let suffixes = [
        "-exp-03-25", 
        // Add other suffixes here if needed
    ];
    
    let mut base_model = model.to_string();
    for suffix in suffixes {
        if base_model.ends_with(suffix) {
            base_model = base_model[..base_model.len() - suffix.len()].to_string();
            break; // Assume only one suffix needs stripping
        }
    }
    base_model
}

// Implementation notes:
// To use this function, the model name is formatted before sending to the API
// implementation to format the model name before sending to the API