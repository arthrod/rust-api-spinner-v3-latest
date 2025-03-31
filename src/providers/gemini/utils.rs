// Utility functions for the Gemini provider
use once_cell::sync::Lazy;
use regex::Regex;

/// Checks if a string contains tool call XML patterns.
/// This is used to determine if XML stripping should be skipped.
pub fn contains_tool_call_xml(input: &str) -> bool {
    // Common tool call XML patterns
    let patterns = [
        "<tool_call>", 
        "<function_call>", 
        "<tool>",
        "<function ",
        "<tool ",
        "<use_tool>",
        "<tool_name>"
    ];
    
    // Check if any pattern is present in the input
    patterns.iter().any(|&pattern| input.contains(pattern))
}

// Regex to find Memory Bank headers (e.g., "[MEMORY BANK: ACTIVE]\n\n") anywhere
static MEM_BANK_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\[MEMORY BANK:.*?\]\s*").unwrap());
// Regex to find common conversational prefixes at the start of the string (case-insensitive)
static CONVO_PREFIX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^(Okay|Alright|Sure|Certainly|My apologies|I apologize)[,.]?\s*").unwrap());
// Regex to capture content within <result> tags (non-greedy)
static RESULT_TAG_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"<result>(?s)(.*?)</result>").unwrap());
// Regex to find any XML tag
static XML_TAG_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"<[^>]*>").unwrap());

/// Function to strip XML tags, Memory Bank headers, and conversational prefixes,
/// prioritizing content within <result> tags.
pub fn strip_xml_tags(input: &str) -> String {
    // 1. Remove Memory Bank header anywhere in the string
    let after_mem_bank = MEM_BANK_RE.replace_all(input, "");

    // 2. Remove known conversational prefixes from the beginning
    let after_prefix = CONVO_PREFIX_RE.replace(&after_mem_bank, "");

    // 3. Check for <result> tag content
    if let Some(caps) = RESULT_TAG_RE.captures(&after_prefix) {
        if let Some(result_content) = caps.get(1) {
            let trimmed_result = result_content.as_str().trim();
            if !trimmed_result.is_empty() {
                // Return content from <result> tag if found and not empty
                return trimmed_result.to_string();
            }
        }
    }

    // 4. If no <result> content, strip all remaining XML tags
    let after_xml_strip = XML_TAG_RE.replace_all(&after_prefix, "");

    // 5. Clean up whitespace (trim and collapse multiple spaces)
    let final_result = after_xml_strip
        .trim()
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ");

    // 6. Handle empty result after all stripping
    if final_result.is_empty() {
        "I'm processing your request. Please wait while I access the necessary information.".to_string()
    } else {
        final_result
    }
}

#[cfg(test)]
mod tests {
    use super::*; // Import parent module items (strip_xml_tags)

    const EMPTY_MSG: &str = "I'm processing your request. Please wait while I access the necessary information.";

    #[test]
    fn test_strip_basic() {
        let input = "<tag>Hello</tag> World";
        let expected = "Hello World";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_nested() {
        let input = "<outer><inner>Nested</inner></outer> Text";
        let expected = "Nested Text";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_no_tags() {
        let input = "Just plain text.";
        let expected = "Just plain text.";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_result_tag() {
        let input = "Some text <result>This is the result</result> More text";
        let expected = "This is the result";
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_with_result_tag_at_end() {
        let input = "Some text <result>This is the result</result>";
        let expected = "This is the result";
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_with_empty_result_tag() {
        // If <result> is empty, it should fall back to stripping other tags
        let input = "Some text <result>  </result> <other>More text</other>";
        let expected = "Some text More text";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_memory_bank_header_start() {
        let input = "[MEMORY BANK: ACTIVE]\n\n<thinking>Okay</thinking><result>Actual Result</result>";
        let expected = "Actual Result"; // Should prioritize <result> tag
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_memory_bank_header_middle() {
        let input = "<thinking>Okay</thinking>[MEMORY BANK: ACTIVE]\n\n<result>Actual Result</result>";
        let expected = "Actual Result"; // Should prioritize <result> tag
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_with_memory_bank_header_no_result() {
        let input = "[MEMORY BANK: ACTIVE]\n\n<thinking>Okay</thinking> Just text";
        let expected = "Okay Just text"; // Should strip header and tags
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_convo_prefix_okay() {
        let input = "Okay, <thinking>Let's go</thinking><result>Go!</result>";
        let expected = "Go!";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_convo_prefix_apologies() {
        let input = "My apologies. <thinking>Error</thinking> No result here.";
        let expected = "Error No result here.";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_convo_prefix_case_insensitive() {
        let input = "my apologies, <result>Result</result>";
        let expected = "Result";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_header_and_prefix() {
        let input = "[MEMORY BANK: INACTIVE]\nOkay, <result>The Result</result>";
        let expected = "The Result";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_prefix_and_header() {
        // Prefix only removed if at the start *after* header removal
        let input = "Okay, [MEMORY BANK: INACTIVE]\n<result>The Result</result>";
        let expected = "The Result";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_with_prefix_header_no_result() {
        let input = "My apologies.\n[MEMORY BANK: ACTIVE]\n<thinking>Thinking...</thinking> Some text.";
        let expected = "Thinking... Some text.";
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_empty_after_strip() {
        let input = "<thinking>   </thinking>";
        let expected = EMPTY_MSG;
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_only_memory_bank_header() {
        let input = "[MEMORY BANK: ACTIVE]\n\n";
        let expected = EMPTY_MSG;
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_only_convo_prefix() {
        let input = "Okay, ";
        let expected = EMPTY_MSG;
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_only_header_and_prefix() {
        let input = "[MEMORY BANK: ACTIVE]\nMy apologies.\n";
        let expected = EMPTY_MSG;
        assert_eq!(strip_xml_tags(input), expected);
    }

     #[test]
    fn test_strip_empty_input() {
        let input = "";
        let expected = EMPTY_MSG;
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_result_with_newlines() {
        let input = "Prefix <result>\n  Content\n  Here\n</result> Suffix";
        let expected = "Content\n  Here"; // Regex captures multiline, trim removes outer whitespace
        assert_eq!(strip_xml_tags(input), expected);
    }

    #[test]
    fn test_strip_no_result_tag_keeps_content() {
        let input = "[MEMORY BANK: ACTIVE] Okay <thinking>Step 1</thinking> Some content <action>Do</action>";
        let expected = "Step 1 Some content Do";
        assert_eq!(strip_xml_tags(input), expected);
    }
    
    #[test]
    fn test_contains_tool_call_xml() {
        assert!(contains_tool_call_xml("<tool_call>content</tool_call>"));
        assert!(contains_tool_call_xml("Some text <tool>content</tool>"));
        assert!(contains_tool_call_xml("<function name=\"test\">"));
        assert!(contains_tool_call_xml("<use_tool>test</use_tool>"));
        assert!(!contains_tool_call_xml("Regular text without tool calls"));
        assert!(!contains_tool_call_xml("<thinking>Not a tool call</thinking>"));
    }
}