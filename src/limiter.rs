use crate::keys::ApiKeyInfo; // Corrected import path
use dashmap::DashMap;
use std::{sync::Arc, time::{Duration, Instant}}; // Import time components
use tracing::{debug, info, warn}; // Added debug and warn

// Represents a counter for a specific limit (e.g., RPM for 1 minute)
#[derive(Debug, Clone)]
pub struct RateLimitCounter {
    pub usage: u64,          // Current usage count (requests or tokens)
    pub limit: u32,          // The configured limit for this window
    pub window_start: Instant, // Start time of the current window
    pub window_duration: Duration, // Duration of the window
}

impl RateLimitCounter {
    fn new(limit: u32, window_duration_secs: u64) -> Self {
        Self {
            usage: 0,
            limit,
            window_start: Instant::now(),
            window_duration: Duration::from_secs(window_duration_secs),
        }
    }

    /// Checks if the counter needs resetting based on the current time and resets if necessary.
    /// Returns true if the counter was reset.
    fn reset_if_needed(&mut self) -> bool {
        if self.window_start.elapsed() >= self.window_duration {
            debug!(limit = self.limit, duration_secs = self.window_duration.as_secs(), "Resetting rate limit counter");
            self.usage = 0;
            self.window_start = Instant::now();
            true
        } else {
            false
        }
    }
}


// Holds the rate limit counters for different time windows for a single API key
#[derive(Debug)]
pub struct RateLimitState {
    // Key: window identifier (e.g., "rpm_1m", "tpm_1m"), Value: Counter state
    // Using specific fields might be slightly more performant than HashMap for fixed limits
    rpm_1m: Option<RateLimitCounter>,
    rpm_5m: Option<RateLimitCounter>,
    rpm_60m: Option<RateLimitCounter>,
    tpm_1m: Option<RateLimitCounter>,
    tpm_5m: Option<RateLimitCounter>,
    tpm_60m: Option<RateLimitCounter>,
    // Add more windows if needed (e.g., per day)
    // Added daily limits
    rpd_1d: Option<RateLimitCounter>,
    tpd_1d: Option<RateLimitCounter>,
}

impl RateLimitState {
     /// Creates a new RateLimitState based on configured limits in ApiKeyInfo.
    fn from_key_info(key_info: &ApiKeyInfo) -> Self {
        info!(key_id = %key_info.id, "Creating RateLimitState from ApiKeyInfo");
        Self {
            rpm_1m: key_info.limit_rpm_1m.map(|limit| RateLimitCounter::new(limit, 60)),
            rpm_5m: key_info.limit_rpm_5m.map(|limit| RateLimitCounter::new(limit, 5 * 60)),
            rpm_60m: key_info.limit_rpm_60m.map(|limit| RateLimitCounter::new(limit, 60 * 60)),
            tpm_1m: key_info.limit_tpm_1m.map(|limit| RateLimitCounter::new(limit, 60)),
            tpm_5m: key_info.limit_tpm_5m.map(|limit| RateLimitCounter::new(limit, 5 * 60)),
            tpm_60m: key_info.limit_tpm_60m.map(|limit| RateLimitCounter::new(limit, 60 * 60)),
            // Added daily limits initialization (24 hours = 86400 seconds)
            rpd_1d: key_info.limit_rpd_1d.map(|limit| RateLimitCounter::new(limit, 24 * 60 * 60)),
            tpd_1d: key_info.limit_tpd_1d.map(|limit| RateLimitCounter::new(limit, 24 * 60 * 60)),
        }
    }
}


// Main struct holding the rate limit state for all API keys
#[derive(Debug)] // Removed Default derive, initialization requires key info now
pub struct RateLimiter {
    // Key: API key alias (e.g., "openai_default"), Value: State for that key
    key_states: DashMap<String, RateLimitState>,
}

impl RateLimiter {
    /// Creates a new RateLimiter and initializes state from ApiKeyInfo.
    pub fn new(key_configs: &[ApiKeyInfo]) -> Self {
        info!("Initializing new RateLimiter with {} key configurations", key_configs.len());
        let key_states = DashMap::new();
        for key_info in key_configs {
            key_states.insert(key_info.id.clone(), RateLimitState::from_key_info(key_info));
        }
        Self { key_states }
    }

    /// Placeholder function to check if a request is allowed.
    /// Always returns true for now. Needs implementation.
    pub fn check_limit(&self, key_alias: &str, tokens_needed: u64) -> bool {
        info!(key_alias = %key_alias, tokens_needed = tokens_needed, "RateLimiter::check_limit called (placeholder - always returns true)");

        if let Some(mut state_entry) = self.key_states.get_mut(key_alias) {
            let state = state_entry.value_mut(); // Get mutable reference to the state

            // --- Check RPM Limits ---
            if let Some(counter) = state.rpm_1m.as_mut() {
                debug!(key_alias = %key_alias, limit = "rpm_1m", usage_before_reset = counter.usage, window_start = ?counter.window_start, elapsed = ?counter.window_start.elapsed(), "Checking counter state before reset");
                let was_reset = counter.reset_if_needed();
                debug!(key_alias = %key_alias, limit = "rpm_1m", usage_after_reset = counter.usage, was_reset = was_reset, "Checking counter state after reset");
                let check_usage = counter.usage; // Read usage before check
                let check_limit = counter.limit as u64;
                debug!(key_alias = %key_alias, limit = "rpm_1m", current_usage = check_usage, limit_val = check_limit, "Performing check: {} + 1 > {}", check_usage, check_limit);
                if check_usage + 1 > check_limit { // Check RPM (request count)
                    warn!(key_alias = %key_alias, limit = "rpm_1m", usage = check_usage, limit_val = check_limit, "Rate limit exceeded");
                    return false;
                }
            }
             if let Some(counter) = state.rpm_5m.as_mut() {
                counter.reset_if_needed();
                if counter.usage + 1 > counter.limit as u64 {
                    warn!(key_alias = %key_alias, limit = "rpm_5m", usage = counter.usage, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }
             if let Some(counter) = state.rpm_60m.as_mut() {
                counter.reset_if_needed();
                if counter.usage + 1 > counter.limit as u64 {
                    warn!(key_alias = %key_alias, limit = "rpm_60m", usage = counter.usage, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }

            // --- Check TPM Limits ---
             if let Some(counter) = state.tpm_1m.as_mut() {
                counter.reset_if_needed();
                if counter.usage + tokens_needed > counter.limit as u64 { // Check TPM (token count)
                    warn!(key_alias = %key_alias, limit = "tpm_1m", usage = counter.usage, needed = tokens_needed, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }
             if let Some(counter) = state.tpm_5m.as_mut() {
                counter.reset_if_needed();
                 if counter.usage + tokens_needed > counter.limit as u64 {
                    warn!(key_alias = %key_alias, limit = "tpm_5m", usage = counter.usage, needed = tokens_needed, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }
             if let Some(counter) = state.tpm_60m.as_mut() {
                counter.reset_if_needed();
                 if counter.usage + tokens_needed > counter.limit as u64 {
                    warn!(key_alias = %key_alias, limit = "tpm_60m", usage = counter.usage, needed = tokens_needed, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }

            // --- Check RPD Limits (Added) ---
             if let Some(counter) = state.rpd_1d.as_mut() {
                counter.reset_if_needed();
                if counter.usage + 1 > counter.limit as u64 { // Check RPD (request count)
                    warn!(key_alias = %key_alias, limit = "rpd_1d", usage = counter.usage, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }

            // --- Check TPD Limits (Added) ---
            if let Some(counter) = state.tpd_1d.as_mut() {
                counter.reset_if_needed();
                 if counter.usage + tokens_needed > counter.limit as u64 { // Check TPD (token count)
                    warn!(key_alias = %key_alias, limit = "tpd_1d", usage = counter.usage, needed = tokens_needed, limit_val = counter.limit, "Rate limit exceeded");
                    return false;
                }
            }

            // If all checks pass
            debug!(key_alias = %key_alias, "Rate limit check passed");
            true
        } else {
            warn!(key_alias = %key_alias, "Attempted to check limit for unknown key alias");
            false // Or maybe true depending on desired behavior for unknown keys? False seems safer.
        }
    }

    /// Placeholder function to update usage counters. Needs implementation.
    pub fn update_usage(&self, key_alias: &str, tokens_used: u64) {
        info!(key_alias = %key_alias, tokens_used = tokens_used, "RateLimiter::update_usage called");

        if let Some(mut state_entry) = self.key_states.get_mut(key_alias) {
             let state = state_entry.value_mut();

             // --- Update RPM Counters ---
             if let Some(counter) = state.rpm_1m.as_mut() {
                 debug!(key_alias = %key_alias, limit = "rpm_1m", usage_before_reset = counter.usage, window_start = ?counter.window_start, elapsed = ?counter.window_start.elapsed(), "Updating counter state before reset");
                 let was_reset = counter.reset_if_needed(); // Reset before incrementing if window passed
                 let old_usage = counter.usage;
                 counter.usage += 1;
                 let new_usage = counter.usage;
                 debug!(key_alias = %key_alias, limit = "rpm_1m", was_reset = was_reset, old_usage = old_usage, new_usage = new_usage, "Updated counter state");
             }
              if let Some(counter) = state.rpm_5m.as_mut() {
                 counter.reset_if_needed();
                 counter.usage += 1;
                  debug!(key_alias = %key_alias, limit = "rpm_5m", new_usage = counter.usage);
             }
               if let Some(counter) = state.rpm_60m.as_mut() {
                 counter.reset_if_needed();
                 counter.usage += 1;
                  debug!(key_alias = %key_alias, limit = "rpm_60m", new_usage = counter.usage);
             }

             // --- Update TPM Counters ---
              if let Some(counter) = state.tpm_1m.as_mut() {
                 counter.reset_if_needed();
                 counter.usage += tokens_used;
                  debug!(key_alias = %key_alias, limit = "tpm_1m", new_usage = counter.usage);
             }
               if let Some(counter) = state.tpm_5m.as_mut() {
                 counter.reset_if_needed();
                 counter.usage += tokens_used;
                  debug!(key_alias = %key_alias, limit = "tpm_5m", new_usage = counter.usage);
             }
                if let Some(counter) = state.tpm_60m.as_mut() {
                 counter.reset_if_needed();
                 counter.usage += tokens_used;
                  debug!(key_alias = %key_alias, limit = "tpm_60m", new_usage = counter.usage);
             }

             // --- Update RPD Counters (Added) ---
             if let Some(counter) = state.rpd_1d.as_mut() {
                counter.reset_if_needed();
                counter.usage += 1;
                 debug!(key_alias = %key_alias, limit = "rpd_1d", new_usage = counter.usage);
            }

            // --- Update TPD Counters (Added) ---
             if let Some(counter) = state.tpd_1d.as_mut() {
                counter.reset_if_needed();
                counter.usage += tokens_used;
                 debug!(key_alias = %key_alias, limit = "tpd_1d", new_usage = counter.usage);
            }

        } else {
             warn!(key_alias = %key_alias, "Attempted to update usage for unknown key alias");
             // Cannot update state for an unknown key
        }
    }
}

// Helper function to create an Arc'd RateLimiter, now requires key configs
pub fn initialize_rate_limiter(key_configs: &[ApiKeyInfo]) -> Arc<RateLimiter> {
    Arc::new(RateLimiter::new(key_configs))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::ApiKeyInfo; // Corrected import path
    use std::{thread, time::Duration};

    // Removed conflicting Default impl for ApiKeyInfo (now derived in keys.rs)

    fn create_key_info(id: &str, rpm_1m: Option<u32>, tpm_1m: Option<u32>) -> ApiKeyInfo {
        ApiKeyInfo {
            id: id.to_string(),
            key: "dummy_key".to_string(),
            provider: "dummy_provider".to_string(),
            limit_rpm_1m: rpm_1m, // Correct assignment
            limit_tpm_1m: tpm_1m, // Correct assignment
            ..Default::default() // Use default for other fields
        }
    }

    // Helper for tests requiring daily limits
    fn create_key_info_with_daily(id: &str, rpm_1m: Option<u32>, tpm_1m: Option<u32>, rpd_1d: Option<u32>, tpd_1d: Option<u32>) -> ApiKeyInfo {
        ApiKeyInfo {
            id: id.to_string(),
            key: "dummy_key_daily".to_string(),
            provider: "dummy_provider_daily".to_string(),
            limit_rpm_1m: rpm_1m,
            limit_tpm_1m: tpm_1m,
            limit_rpd_1d: rpd_1d,
            limit_tpd_1d: tpd_1d,
            ..Default::default() // Use default for other fields
        }
    }

    #[test]
    fn test_limiter_initialization() {
        let keys = vec![
            create_key_info("key1", Some(10), Some(1000)),
            create_key_info("key2", None, Some(500)),
            create_key_info("key3", Some(5), None),
            create_key_info_with_daily("key_daily", None, None, Some(1000), Some(100000)), // Added key with daily limits
        ];
        let limiter = RateLimiter::new(&keys);

        assert!(limiter.key_states.contains_key("key1"));
        assert!(limiter.key_states.contains_key("key2"));
        assert!(limiter.key_states.contains_key("key3"));
        assert!(limiter.key_states.contains_key("key_daily")); // Check new key

        let key1_state = limiter.key_states.get("key1").unwrap();
        assert!(key1_state.rpm_1m.is_some());
        assert_eq!(key1_state.rpm_1m.as_ref().unwrap().limit, 10);
        assert!(key1_state.tpm_1m.is_some());
        assert_eq!(key1_state.tpm_1m.as_ref().unwrap().limit, 1000);
        assert!(key1_state.rpm_5m.is_none()); // Check unconfigured limits

        let key2_state = limiter.key_states.get("key2").unwrap();
        assert!(key2_state.rpm_1m.is_none());
        assert!(key2_state.tpm_1m.is_some());
        assert_eq!(key2_state.tpm_1m.as_ref().unwrap().limit, 500);

         let key3_state = limiter.key_states.get("key3").unwrap();
        assert!(key3_state.rpm_1m.is_some());
        assert_eq!(key3_state.rpm_1m.as_ref().unwrap().limit, 5);
        assert!(key3_state.tpm_1m.is_none());
        assert!(key3_state.rpd_1d.is_none()); // Check daily limits are None
        assert!(key3_state.tpd_1d.is_none());
        
        // Check daily key initialization
        let daily_key_state = limiter.key_states.get("key_daily").unwrap();
        assert!(daily_key_state.rpm_1m.is_none());
        assert!(daily_key_state.tpm_1m.is_none());
        assert!(daily_key_state.rpd_1d.is_some());
        assert_eq!(daily_key_state.rpd_1d.as_ref().unwrap().limit, 1000);
        assert_eq!(daily_key_state.rpd_1d.as_ref().unwrap().window_duration.as_secs(), 24 * 60 * 60);
        assert!(daily_key_state.tpd_1d.is_some());
        assert_eq!(daily_key_state.tpd_1d.as_ref().unwrap().limit, 100000);
        assert_eq!(daily_key_state.tpd_1d.as_ref().unwrap().window_duration.as_secs(), 24 * 60 * 60);
    }

    #[test]
    fn test_check_limit_under_limit() {
        let keys = vec![create_key_info("key1", Some(10), Some(1000))];
        let limiter = RateLimiter::new(&keys);

        // Check multiple times, should all pass
        for i in 0..5 {
            assert!(limiter.check_limit("key1", 100), "Check {} should pass when under limit", i+1);
            limiter.update_usage("key1", 100); // Simulate usage
        }
        // Check one more time before hitting RPM limit
        assert!(limiter.check_limit("key1", 100), "Check 6 should pass just before RPM limit");
         limiter.update_usage("key1", 100); // Usage: 6 requests, 600 tokens

        // Check before hitting TPM limit
        assert!(limiter.check_limit("key1", 300), "Check 7 should pass just before TPM limit");
        limiter.update_usage("key1", 300); // Usage: 7 requests, 900 tokens

        // Check final request that stays within both limits
         assert!(limiter.check_limit("key1", 99), "Check 8 should pass exactly at TPM limit boundary");
         limiter.update_usage("key1", 99); // Usage: 8 requests, 999 tokens

         // Check one more request within RPM but exceeding TPM slightly
         assert!(!limiter.check_limit("key1", 2), "Check 9 should fail exceeding TPM limit");

         // Check one more request within TPM but exceeding RPM
         limiter.update_usage("key1", 0); // Usage: 9 requests, 999 tokens
         assert!(limiter.check_limit("key1", 0), "Check 10 should pass within TPM but at RPM limit");
         limiter.update_usage("key1", 0); // Usage: 10 requests, 999 tokens
         assert!(!limiter.check_limit("key1", 0), "Check 11 should fail exceeding RPM limit");


    }

     #[test]
    fn test_check_limit_rpm_exceeded() {
        let keys = vec![create_key_info("key1", Some(3), Some(10000))]; // RPM limit of 3
        let limiter = RateLimiter::new(&keys);

        assert!(limiter.check_limit("key1", 100)); limiter.update_usage("key1", 100); // req 1
        assert!(limiter.check_limit("key1", 100)); limiter.update_usage("key1", 100); // req 2
        assert!(limiter.check_limit("key1", 100)); limiter.update_usage("key1", 100); // req 3 - Limit reached

        // Next check should fail due to RPM
        assert!(!limiter.check_limit("key1", 100), "Check should fail when RPM limit is hit");
    }

     #[test]
    fn test_check_limit_tpm_exceeded() {
        let keys = vec![create_key_info("key1", Some(100), Some(500))]; // TPM limit of 500
        let limiter = RateLimiter::new(&keys);

        assert!(limiter.check_limit("key1", 200)); limiter.update_usage("key1", 200); // usage 200
        assert!(limiter.check_limit("key1", 200)); limiter.update_usage("key1", 200); // usage 400

        // This check requires 150 tokens, exceeding the 500 limit (400 + 150 > 500)
        assert!(!limiter.check_limit("key1", 150), "Check should fail when TPM limit would be exceeded");

        // This check requires 100 tokens, which is exactly the limit (400 + 100 = 500)
        assert!(limiter.check_limit("key1", 100), "Check should pass exactly at TPM limit");
        limiter.update_usage("key1", 100); // usage 500

        // Now any request needing > 0 tokens should fail
        assert!(!limiter.check_limit("key1", 1), "Check should fail when TPM limit is already reached");
         // Request needing 0 tokens should still pass RPM check
        assert!(limiter.check_limit("key1", 0), "Check should pass RPM even if TPM is full");
    }

    #[test]
    fn test_check_limit_rpd_exceeded() {
        let keys = vec![create_key_info_with_daily("key_rpd", Some(100), Some(100000), Some(2), Some(100000))]; // RPD limit of 2
        let limiter = RateLimiter::new(&keys);

        assert!(limiter.check_limit("key_rpd", 100)); limiter.update_usage("key_rpd", 100); // req 1
        assert!(limiter.check_limit("key_rpd", 100)); limiter.update_usage("key_rpd", 100); // req 2 - Limit reached

        // Next check should fail due to RPD
        assert!(!limiter.check_limit("key_rpd", 100), "Check should fail when RPD limit is hit");
    }

     #[test]
    fn test_check_limit_tpd_exceeded() {
        let keys = vec![create_key_info_with_daily("key_tpd", Some(100), Some(100000), Some(100), Some(50000))]; // TPD limit of 50000
        let limiter = RateLimiter::new(&keys);

        assert!(limiter.check_limit("key_tpd", 20000)); limiter.update_usage("key_tpd", 20000); // usage 20000
        assert!(limiter.check_limit("key_tpd", 20000)); limiter.update_usage("key_tpd", 20000); // usage 40000

        // This check requires 15000 tokens, exceeding the 50000 limit (40000 + 15000 > 50000)
        assert!(!limiter.check_limit("key_tpd", 15000), "Check should fail when TPD limit would be exceeded");

        // This check requires 10000 tokens, which is exactly the limit (40000 + 10000 = 50000)
        assert!(limiter.check_limit("key_tpd", 10000), "Check should pass exactly at TPD limit");
        limiter.update_usage("key_tpd", 10000); // usage 50000

        // Now any request needing > 0 tokens should fail due to TPD
        assert!(!limiter.check_limit("key_tpd", 1), "Check should fail when TPD limit is already reached");
         // Request needing 0 tokens should still pass RPD/RPM check (assuming RPD/RPM allows it)
        assert!(limiter.check_limit("key_tpd", 0), "Check should pass RPD/RPM even if TPD is full");
    }

    #[test]
    fn test_check_limit_unknown_key() {
        let keys = vec![create_key_info("key1", Some(10), Some(1000))];
        let limiter = RateLimiter::new(&keys);

        // Check limit for a key not present during initialization
        assert!(!limiter.check_limit("unknown_key", 100), "Check should fail for unknown key");
    }

     #[test]
    fn test_update_usage_unknown_key() {
        let keys = vec![create_key_info("key1", Some(10), Some(1000))];
        let limiter = RateLimiter::new(&keys);

        // Update usage for an unknown key (should not panic, just log internally)
        limiter.update_usage("unknown_key", 100);

        // Verify state for known key is unchanged
        let key1_state = limiter.key_states.get("key1").unwrap();
        assert_eq!(key1_state.rpm_1m.as_ref().unwrap().usage, 0);
        assert_eq!(key1_state.tpm_1m.as_ref().unwrap().usage, 0);
    }

    #[test]
    fn test_limit_reset_after_window() {
        // Use a short window for testing
        let window_secs = 1; // Use 1 second for faster test
        let keys = vec![ApiKeyInfo {
            id: "key_timed".to_string(),
            key: "dummy".to_string(), provider: "dummy".to_string(),
            limit_rpm_1m: Some(2), // Limit of 2 requests per window_secs
            limit_tpm_1m: Some(1000), // High TPM to isolate RPM
            ..Default::default()
        }];

        // Create limiter and manually adjust the window duration for the specific counter
        let limiter = Arc::new(RateLimiter::new(&keys));
        { // Scope for mutable borrow
            let mut state_entry = limiter.key_states.get_mut("key_timed").expect("Key state not found");
            let state = state_entry.value_mut();
            if let Some(counter) = state.rpm_1m.as_mut() {
                counter.window_duration = Duration::from_secs(window_secs);
            }
             if let Some(counter) = state.tpm_1m.as_mut() {
                counter.window_duration = Duration::from_secs(window_secs);
            }
        } // End borrow scope


        // Use up the limit
        assert!(limiter.check_limit("key_timed", 10));
        limiter.update_usage("key_timed", 10); // req 1
        assert!(limiter.check_limit("key_timed", 10));
        limiter.update_usage("key_timed", 10); // req 2 - limit reached

        // Check should fail now
        assert!(!limiter.check_limit("key_timed", 10));

        // Wait for the window to pass
        info!("Waiting for rate limit window ({} seconds)...", window_secs + 1);
        thread::sleep(Duration::from_secs(window_secs + 1));
        info!("Wait complete.");

        // Check again, should pass now as the window reset
        assert!(limiter.check_limit("key_timed", 10), "Check should pass after window reset");
        limiter.update_usage("key_timed", 10); // Use one slot in the new window

        // Check state reflects reset
         let key_state = limiter.key_states.get("key_timed").unwrap();
         assert_eq!(key_state.rpm_1m.as_ref().unwrap().usage, 1, "Usage should be 1 after reset and one new request");

    }

     #[test]
    fn test_no_limits_defined() {
         let keys = vec![create_key_info("key_no_limits", None, None)]; // No limits defined
         let limiter = RateLimiter::new(&keys);

         // Check limit should always pass if no limits are set for the relevant windows
         assert!(limiter.check_limit("key_no_limits", 1000000), "Check should pass if no limits are defined");
         limiter.update_usage("key_no_limits", 1000000); // Usage update should still work (though counters are None)

         // Check again
          assert!(limiter.check_limit("key_no_limits", 1), "Check should still pass");
    }

}
