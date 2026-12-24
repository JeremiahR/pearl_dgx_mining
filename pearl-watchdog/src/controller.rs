//! Closed-loop PD thermal controller and non-invasive Stratum/inference gateway self-healer.
//! Direct, 100%-parity Rust port of `WatchdogController` from `scripts/pearl-watchdog.py`.

use std::collections::BTreeMap;

use crate::json_mini::JsonValue;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileSpec {
    pub name: &'static str,
    pub target_temp_c: f64,
    pub crit_temp_c: f64,
    pub seed_pct: i32,
    pub max_pct: i32,
    pub impact: &'static str,
    pub recommended: bool,
}

pub const PROFILES: &[ProfileSpec] = &[
    ProfileSpec {
        name: "off",
        target_temp_c: 0.0,
        crit_temp_c: 82.0,
        seed_pct: 0,
        max_pct: 0,
        impact: "Inference PoUW only (idle mining off, zero idle fan noise)",
        recommended: false,
    },
    ProfileSpec {
        name: "low",
        target_temp_c: 62.0,
        crit_temp_c: 74.0,
        seed_pct: 20,
        max_pct: 50,
        impact: "Cool & whisper-quiet — holds hottest Spark <= 62°C (auto-tunes power %)",
        recommended: false,
    },
    ProfileSpec {
        name: "med",
        target_temp_c: 70.0,
        crit_temp_c: 80.0,
        seed_pct: 45,
        max_pct: 85,
        impact: "Recommended sweet spot — holds hottest Spark <= 70°C (auto-tunes power %)",
        recommended: true,
    },
    ProfileSpec {
        name: "high",
        target_temp_c: 78.0,
        crit_temp_c: 84.0,
        seed_pct: 75,
        max_pct: 100,
        impact: "Max safe hashrate — holds hottest Spark <= 78°C (up to 100% power)",
        recommended: false,
    },
];

pub fn get_profile(name: &str) -> Option<&'static ProfileSpec> {
    PROFILES.iter().find(|p| p.name == name)
}

#[derive(Debug, Clone)]
pub struct ControllerConfig {
    pub deadband_low_c: f64,
    pub deadband_high_c: f64,
    pub adjust_cooldown_s: f64,
    pub post_infer_grace_s: f64,
    pub stale_job_s: f64,
    pub gw_disconnect_s: f64,
    pub gw_restart_cooldown_s: f64,
    pub vision_unhealthy_s: f64,
    pub vision_restart_cooldown_s: f64,
    pub min_mem_gib: f64,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            deadband_low_c: 2.5,
            deadband_high_c: 1.5,
            adjust_cooldown_s: 20.0,
            post_infer_grace_s: 25.0,
            stale_job_s: 480.0,
            gw_disconnect_s: 60.0,
            gw_restart_cooldown_s: 300.0,
            vision_unhealthy_s: 30.0,
            vision_restart_cooldown_s: 180.0,
            min_mem_gib: 2.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WatchdogController {
    pub cfg: ControllerConfig,
    pub mode: String,         // "thermal" or "manual"
    pub profile_name: String, // "off", "low", "med", "high", or "custom"
    pub target_temp_c: f64,
    pub crit_temp_c: f64,
    pub max_pct: i32,
    pub target_pct: i32,
    pub effective_pct: i32,
    pub thermal_state: String,
    pub last_action: String,
    pub last_action_ts: f64,
    pub last_adjust_ts: f64,
    pub last_infer_ts: f64,
    pub prev_max_t: Option<f64>,
    pub gw_unhealthy_since: f64,
    pub last_gw_restart_ts: f64,
    pub gw_restarts: u64,
    pub infer_gw_unhealthy_since: f64,
    pub last_infer_gw_restart_ts: f64,
    pub infer_gw_restarts: u64,
    pub vision_unhealthy_since: f64,
    pub last_vision_restart_ts: f64,
    pub vision_restarts: u64,
    pub thermal_adjustments: u64,
}

impl WatchdogController {
    pub fn new(profile: &str) -> Self {
        Self::with_config(profile, ControllerConfig::default())
    }

    pub fn with_config(profile: &str, cfg: ControllerConfig) -> Self {
        let spec = get_profile(profile).unwrap_or_else(|| get_profile("med").unwrap());
        let thermal_state = if spec.name == "off" {
            "idle_off"
        } else {
            "tracking"
        };
        Self {
            cfg,
            mode: "thermal".to_string(),
            profile_name: spec.name.to_string(),
            target_temp_c: spec.target_temp_c,
            crit_temp_c: spec.crit_temp_c,
            max_pct: spec.max_pct,
            target_pct: spec.seed_pct,
            effective_pct: spec.seed_pct,
            thermal_state: thermal_state.to_string(),
            last_action: format!("initialized ({})", spec.name),
            last_action_ts: 0.0,
            last_adjust_ts: 0.0,
            last_infer_ts: 0.0,
            prev_max_t: None,
            gw_unhealthy_since: 0.0,
            last_gw_restart_ts: 0.0,
            gw_restarts: 0,
            infer_gw_unhealthy_since: 0.0,
            last_infer_gw_restart_ts: 0.0,
            infer_gw_restarts: 0,
            vision_unhealthy_since: 0.0,
            last_vision_restart_ts: 0.0,
            vision_restarts: 0,
            thermal_adjustments: 0,
        }
    }

    pub fn apply_profile(&mut self, name: &str, now_ts: f64, keep_current_pct: bool) -> i32 {
        let Some(p) = get_profile(name) else {
            return self.effective_pct;
        };
        self.mode = "thermal".to_string();
        self.profile_name = p.name.to_string();
        self.target_temp_c = p.target_temp_c;
        self.crit_temp_c = p.crit_temp_c;
        self.max_pct = p.max_pct;
        self.target_pct = p.seed_pct;
        if p.name == "off" {
            self.effective_pct = 0;
            self.thermal_state = "idle_off".to_string();
        } else {
            if keep_current_pct && self.effective_pct > 0 {
                self.effective_pct = self.max_pct.min(self.effective_pct);
            } else {
                self.effective_pct = p.seed_pct;
            }
            self.thermal_state = "tracking".to_string();
        }
        self.last_action = if p.name == "off" {
            format!("profile->{} (off)", p.name)
        } else {
            format!(
                "profile->{} (target <={:.0}C, start {}%)",
                p.name, self.target_temp_c, self.effective_pct
            )
        };
        self.last_action_ts = now_ts;
        self.last_adjust_ts = now_ts;
        self.prev_max_t = None;
        self.effective_pct
    }

    pub fn apply_manual_pct(&mut self, pct: i32, now_ts: f64) {
        let pct = pct.clamp(0, 100);
        self.mode = "manual".to_string();
        self.profile_name = if pct == 0 {
            "off".to_string()
        } else {
            "custom".to_string()
        };
        self.target_pct = pct;
        self.effective_pct = pct;
        self.target_temp_c = 0.0;
        self.crit_temp_c = 84.0;
        self.max_pct = pct;
        self.thermal_state = if pct == 0 {
            "idle_off".to_string()
        } else {
            "manual".to_string()
        };
        self.last_action = format!("manual_pct->{pct}% (crit guard 84C)");
        self.last_action_ts = now_ts;
    }

    /// Derivative-damped, inference-aware & memory-guarded closed-loop thermal control.
    /// Steers `effective_pct` smoothly to hold the hottest Spark at <= `target_temp_c`
    /// without sawtooth oscillation or ratcheting idle to 0% during LLM inference bursts.
    /// Returns `(new_effective_pct, changed)`.
    pub fn step_thermal(
        &mut self,
        spark_temps_c: &BTreeMap<String, f64>,
        now_ts: f64,
        infer_active: bool,
        min_mem_avail_gib: Option<f64>,
        mem_tight_host: &str,
    ) -> (i32, bool) {
        if spark_temps_c.is_empty() {
            return (self.effective_pct, false);
        }

        let mut hottest_host = "";
        let mut max_t = f64::NEG_INFINITY;
        for (host, &temp) in spark_temps_c {
            if temp > max_t {
                max_t = temp;
                hottest_host = host.as_str();
            }
        }
        let prev = self.effective_pct;
        let slope = self.prev_max_t.map(|p| max_t - p).unwrap_or(0.0);
        self.prev_max_t = Some(max_t);

        // Off profile
        if self.profile_name == "off" || (self.mode == "manual" && self.target_pct <= 0) {
            self.thermal_state = "idle_off".to_string();
            self.effective_pct = 0;
            return (0, self.effective_pct != prev);
        }

        // Universal critical safety cutoff (always active, even during inference)
        if max_t >= self.crit_temp_c {
            self.thermal_state = "critical_cutoff".to_string();
            self.effective_pct = 0;
            if self.effective_pct != prev {
                self.thermal_adjustments += 1;
                self.last_adjust_ts = now_ts;
                self.last_action = format!(
                    "crit_cutoff: {hottest_host}={max_t:.1}C >= {:.0}C -> 0%",
                    self.crit_temp_c
                );
                self.last_action_ts = now_ts;
            }
            return (self.effective_pct, self.effective_pct != prev);
        }

        // Unified-memory OOM safety guard: pause idle mining if any Spark drops below min_mem_gib
        if let Some(mem_gib) = min_mem_avail_gib {
            if mem_gib < self.cfg.min_mem_gib {
                self.thermal_state = "mem_guard".to_string();
                self.effective_pct = 0;
                if self.effective_pct != prev {
                    self.thermal_adjustments += 1;
                    self.last_adjust_ts = now_ts;
                    let who = if mem_tight_host.is_empty() {
                        "cluster"
                    } else {
                        mem_tight_host
                    };
                    self.last_action = format!(
                        "mem_guard: {who} MemAvailable={mem_gib:.2}GiB < {:.1}GiB -> 0%",
                        self.cfg.min_mem_gib
                    );
                    self.last_action_ts = now_ts;
                }
                return (self.effective_pct, self.effective_pct != prev);
            }
            if self.thermal_state == "mem_guard" && mem_gib < (self.cfg.min_mem_gib + 1.0) {
                return (self.effective_pct, false);
            }
        }

        // Manual fixed-% mode: hold user's exact % unless crit_temp_c tripped
        if self.mode == "manual" {
            if self.effective_pct < self.target_pct && max_t <= (self.crit_temp_c - 6.0) {
                self.effective_pct = (self.effective_pct + 10).min(self.target_pct);
                self.thermal_state = "recovering".to_string();
                self.last_adjust_ts = now_ts;
                self.last_action = format!(
                    "manual_recover: {hottest_host}={max_t:.1}C -> {}%",
                    self.effective_pct
                );
                self.last_action_ts = now_ts;
                return (self.effective_pct, true);
            }
            self.thermal_state = "manual".to_string();
            return (self.effective_pct, false);
        }

        // During active LLM inference, the engine already pauses idle mining.
        // Freeze effective_pct instead of letting prefill heat ratchet idle down to 0%.
        if infer_active {
            self.last_infer_ts = now_ts;
            self.thermal_state = "infer_yield".to_string();
            return (self.effective_pct, false);
        }

        // Closed-loop PD thermal profile control around target_temp_c
        let err = max_t - self.target_temp_c;
        if err > self.cfg.deadband_high_c {
            // Brief cooldown grace right after inference so residual prefill heat settles first
            if self.last_infer_ts > 0.0 && (now_ts - self.last_infer_ts) < self.cfg.post_infer_grace_s
            {
                self.thermal_state = "post_infer_cool".to_string();
                return (self.effective_pct, false);
            }
            // Derivative damping: if already cooling by >=0.4C since last tick, hold steady
            if slope <= -0.4 {
                self.thermal_state = "cooling_hold".to_string();
                return (self.effective_pct, false);
            }
            if self.last_adjust_ts > 0.0
                && (now_ts - self.last_adjust_ts) < self.cfg.adjust_cooldown_s
            {
                self.thermal_state = "cooling".to_string();
                return (self.effective_pct, false);
            }
            let step = round_half_even(err * 1.5).clamp(2, 7);
            self.effective_pct = (self.effective_pct - step).max(0);
            self.thermal_state = "cooling".to_string();
            if self.effective_pct != prev {
                self.thermal_adjustments += 1;
                self.last_adjust_ts = now_ts;
                self.last_action = format!(
                    "thermal_down: {hottest_host}={max_t:.1}C > {:.0}C -> {prev}%->{}%",
                    self.target_temp_c, self.effective_pct
                );
                self.last_action_ts = now_ts;
            }
        } else if err < -self.cfg.deadband_low_c {
            // Derivative damping: if already warming by >=0.4C since last tick, hold steady
            if slope >= 0.4 {
                self.thermal_state = "ramping_hold".to_string();
                return (self.effective_pct, false);
            }
            if self.effective_pct < self.max_pct {
                if self.last_adjust_ts > 0.0
                    && (now_ts - self.last_adjust_ts) < self.cfg.adjust_cooldown_s
                {
                    self.thermal_state = "ramping".to_string();
                    return (self.effective_pct, false);
                }
                let step = round_half_even((-err) * 0.9).clamp(1, 5);
                self.effective_pct = (self.effective_pct + step).min(self.max_pct);
                self.thermal_state = "ramping".to_string();
                if self.effective_pct != prev {
                    self.thermal_adjustments += 1;
                    self.last_adjust_ts = now_ts;
                    self.last_action = format!(
                        "thermal_up: {hottest_host}={max_t:.1}C < {:.0}C -> {prev}%->{}%",
                        self.target_temp_c, self.effective_pct
                    );
                    self.last_action_ts = now_ts;
                }
            } else {
                self.thermal_state = "at_cap".to_string();
            }
        } else {
            // Locked inside [target - 2.5C, target + 1.5C]: zero oscillation!
            self.thermal_state = "locked".to_string();
        }

        (self.effective_pct, self.effective_pct != prev)
    }

    /// Return `(should_restart_gateway, reason)` without touching the LLM engine.
    pub fn check_gateway_heal(
        &mut self,
        gw_stats: Option<&JsonValue>,
        now_ts: f64,
    ) -> (bool, String) {
        let Some(stats) = gw_stats else {
            return (false, String::new());
        };
        if !matches!(stats, JsonValue::Object(entries) if !entries.is_empty()) {
            return (false, String::new());
        }

        let connected = stats
            .get("connected")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let job_age = stats.get("job_age_s").and_then(JsonValue::as_f64);
        let file_ts = stats
            .get("ts")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        let file_stale = file_ts > 0.0 && (now_ts - file_ts) > self.cfg.stale_job_s;

        let mut reason = String::new();
        if !connected {
            if self.gw_unhealthy_since == 0.0 {
                self.gw_unhealthy_since = now_ts;
            } else if (now_ts - self.gw_unhealthy_since) >= self.cfg.gw_disconnect_s {
                reason = format!(
                    "gateway disconnected for {}s",
                    (now_ts - self.gw_unhealthy_since) as i64
                );
            }
        } else if let Some(age) = job_age {
            if age > self.cfg.stale_job_s {
                reason = format!(
                    "gateway job stale ({age:.0}s > {:.0}s)",
                    self.cfg.stale_job_s
                );
            } else if file_stale {
                reason = format!("gateway stats frozen ({}s)", (now_ts - file_ts) as i64);
            } else {
                self.gw_unhealthy_since = 0.0;
                return (false, String::new());
            }
        } else if file_stale {
            reason = format!("gateway stats frozen ({}s)", (now_ts - file_ts) as i64);
        } else {
            self.gw_unhealthy_since = 0.0;
            return (false, String::new());
        }

        if !reason.is_empty() && (now_ts - self.last_gw_restart_ts) >= self.cfg.gw_restart_cooldown_s
        {
            self.last_gw_restart_ts = now_ts;
            self.gw_unhealthy_since = 0.0;
            self.gw_restarts += 1;
            self.last_action = format!("self_heal_gateway: {reason}");
            self.last_action_ts = now_ts;
            return (true, reason);
        }

        (false, String::new())
    }

    /// Return `(should_restart_infer_gateway, reason)` if the V4 FP8 inference gateway wedges
    /// or its TCP bridge endpoint becomes unreachable.
    pub fn check_infer_gateway_heal(
        &mut self,
        pearl_stats: Option<&JsonValue>,
        bridge_tcp_ok: bool,
        now_ts: f64,
    ) -> (bool, String) {
        let Some(stats) = pearl_stats else {
            return (false, String::new());
        };
        let infer_network = stats
            .get("infer_network")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if infer_network.is_empty() {
            return (false, String::new());
        }

        let connected = stats
            .get("infer_gateway_connected")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        if !connected || !bridge_tcp_ok {
            if self.infer_gw_unhealthy_since == 0.0 {
                self.infer_gw_unhealthy_since = now_ts;
            } else if (now_ts - self.infer_gw_unhealthy_since) >= self.cfg.gw_disconnect_s
                && (now_ts - self.last_infer_gw_restart_ts) >= self.cfg.gw_restart_cooldown_s
            {
                let dur = (now_ts - self.infer_gw_unhealthy_since) as i64;
                self.last_infer_gw_restart_ts = now_ts;
                self.infer_gw_unhealthy_since = 0.0;
                self.infer_gw_restarts += 1;
                let reason = match (connected, bridge_tcp_ok) {
                    (false, false) => format!(
                        "infer gateway ({infer_network}) disconnected & bridge TCP unreachable for {dur}s"
                    ),
                    (true, false) => format!(
                        "infer gateway bridge TCP unreachable ({infer_network}) for {dur}s"
                    ),
                    (false, true) => {
                        format!("infer gateway ({infer_network}) disconnected for {dur}s")
                    }
                    (true, true) => unreachable!(),
                };
                self.last_action = format!("self_heal_infer_gateway: {reason}");
                self.last_action_ts = now_ts;
                return (true, reason);
            }
        } else {
            self.infer_gw_unhealthy_since = 0.0;
        }
        (false, String::new())
    }

    /// Return `(should_restart_vision, reason)` if the vision encoder fails real CUDA/image
    /// probes (e.g. `CUDA_ERROR_OUT_OF_MEMORY` from fragmented `zone Normal` or dead/wedged server).
    pub fn check_vision_heal(
        &mut self,
        vision_healthy: bool,
        vision_err: &str,
        now_ts: f64,
    ) -> (bool, String) {
        if vision_healthy {
            self.vision_unhealthy_since = 0.0;
            return (false, String::new());
        }

        if self.vision_unhealthy_since == 0.0 {
            self.vision_unhealthy_since = now_ts;
            return (false, String::new());
        }

        let dur = now_ts - self.vision_unhealthy_since;
        let cooldown_ok = self.last_vision_restart_ts == 0.0
            || (now_ts - self.last_vision_restart_ts) >= self.cfg.vision_restart_cooldown_s;
        if dur >= self.cfg.vision_unhealthy_s && cooldown_ok {
            self.last_vision_restart_ts = now_ts;
            self.vision_unhealthy_since = 0.0;
            self.vision_restarts += 1;
            let detail = vision_err.trim();
            let reason = if detail.is_empty() {
                format!("vision encoder unhealthy for {}s", dur as i64)
            } else {
                format!("vision encoder unhealthy for {}s ({detail})", dur as i64)
            };
            self.last_action = format!("self_heal_vision: {reason}");
            self.last_action_ts = now_ts;
            return (true, reason);
        }

        (false, String::new())
    }

    pub fn profile_impact(&self) -> String {
        if let Some(p) = get_profile(&self.profile_name) {
            p.impact.to_string()
        } else {
            format!("Manual fixed {}%", self.target_pct)
        }
    }
}

/// Round-half-to-even (matches Python's `round()`).
fn round_half_even(x: f64) -> i32 {
    let floor = x.floor();
    let frac = x - floor;
    let base = floor as i32;
    if (frac - 0.5).abs() < 1e-12 {
        if base % 2 == 0 {
            base
        } else {
            base + 1
        }
    } else {
        x.round() as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_mini::parse;

    fn temps(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
    }

    // Ported Test 1 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_thermal_profiles_and_med_recommended() {
        assert_eq!(get_profile("off").unwrap().target_temp_c, 0.0);
        assert_eq!(get_profile("low").unwrap().target_temp_c, 62.0);
        assert_eq!(get_profile("low").unwrap().crit_temp_c, 74.0);
        assert_eq!(get_profile("low").unwrap().seed_pct, 20);
        assert_eq!(get_profile("low").unwrap().max_pct, 50);

        assert_eq!(get_profile("med").unwrap().target_temp_c, 70.0);
        assert_eq!(get_profile("med").unwrap().crit_temp_c, 80.0);
        assert_eq!(get_profile("med").unwrap().seed_pct, 45);
        assert_eq!(get_profile("med").unwrap().max_pct, 85);
        assert!(get_profile("med").unwrap().recommended);

        assert_eq!(get_profile("high").unwrap().target_temp_c, 78.0);
        assert_eq!(get_profile("high").unwrap().crit_temp_c, 84.0);
        assert_eq!(get_profile("high").unwrap().seed_pct, 75);
        assert_eq!(get_profile("high").unwrap().max_pct, 100);
    }

    // Ported Test 2 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_closed_loop_ramps_up_locks_and_cools_down() {
        let mut cfg = ControllerConfig::default();
        cfg.adjust_cooldown_s = 15.0;
        let mut c = WatchdogController::with_config("med", cfg);

        // Cool cluster (64C < 67.5C) -> ramps UP power % smoothly
        let (pct, chg) = c.step_thermal(&temps(&[("spark-1", 60.0), ("spark-3", 64.0)]), 100.0, false, None, "");
        assert!(chg);
        assert!(pct > 45);
        assert_eq!(c.thermal_state, "ramping");

        // Inside deadband [67.5C, 71.5C] -> locks steady with zero oscillation!
        let locked_pct = pct;
        let (pct2, chg2) = c.step_thermal(&temps(&[("spark-1", 65.0), ("spark-3", 69.5)]), 120.0, false, None, "");
        assert_eq!(pct2, locked_pct);
        assert!(!chg2);
        assert_eq!(c.thermal_state, "locked");

        // Warms above 71.5C (74C) after cooldown -> steps DOWN gently!
        let (pct3, chg3) = c.step_thermal(&temps(&[("spark-1", 67.0), ("spark-3", 74.0)]), 140.0, false, None, "");
        assert!(chg3);
        assert!(pct3 < locked_pct);
        assert_eq!(c.thermal_state, "cooling");

        // Derivative damping: if already cooling (74C -> 73.0C, slope -1.0C), hold steady!
        let (pct4, chg4) = c.step_thermal(&temps(&[("spark-1", 66.0), ("spark-3", 73.0)]), 165.0, false, None, "");
        assert_eq!(pct4, pct3);
        assert!(!chg4);
        assert_eq!(c.thermal_state, "cooling_hold");
    }

    // Ported Test 3 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_inference_active_freezes_idle_pct_and_grace_period() {
        let mut cfg = ControllerConfig::default();
        cfg.post_infer_grace_s = 25.0;
        let mut c = WatchdogController::with_config("med", cfg);

        // During active LLM prefill (76C > 70C), freeze effective_pct instead of ratcheting to 0%
        let (pct, chg) = c.step_thermal(&temps(&[("spark-1", 72.0), ("spark-3", 76.0)]), 200.0, true, None, "");
        assert_eq!(pct, 45);
        assert!(!chg);
        assert_eq!(c.thermal_state, "infer_yield");

        // Immediately after inference (10s < 25s grace), hold while residual prefill heat settles
        let (pct2, chg2) = c.step_thermal(&temps(&[("spark-1", 71.0), ("spark-3", 75.5)]), 210.0, false, None, "");
        assert_eq!(pct2, 45);
        assert!(!chg2);
        assert_eq!(c.thermal_state, "post_infer_cool");
    }

    // Ported Test 4 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_critical_cutoff() {
        let mut c = WatchdogController::new("high"); // target <= 78C, crit 84C
        let (pct, chg) = c.step_thermal(&temps(&[("spark-1", 70.0), ("spark-3", 84.5)]), 200.0, true, None, "");
        assert_eq!(pct, 0);
        assert!(chg);
        assert_eq!(c.thermal_state, "critical_cutoff");
    }

    // Ported Test 5 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_manual_pct_override_holds_until_crit_and_recovers() {
        let mut c = WatchdogController::new("med");
        c.apply_manual_pct(30, 300.0);
        assert_eq!(c.mode, "manual");
        assert_eq!(c.crit_temp_c, 84.0);

        let (pct, chg) = c.step_thermal(&temps(&[("spark-1", 55.0), ("spark-3", 62.0)]), 310.0, false, None, "");
        assert_eq!(pct, 30);
        assert!(!chg);
        assert_eq!(c.thermal_state, "manual");

        // Critical cutoff at 84C still protects manual override
        let (pct2, chg2) = c.step_thermal(&temps(&[("spark-1", 70.0), ("spark-3", 84.2)]), 320.0, false, None, "");
        assert_eq!(pct2, 0);
        assert!(chg2);
        assert_eq!(c.thermal_state, "critical_cutoff");

        // Auto-recovers by +10% once cooled <= crit - 6C (78C)
        let (pct3, chg3) = c.step_thermal(&temps(&[("spark-1", 65.0), ("spark-3", 77.0)]), 340.0, false, None, "");
        assert_eq!(pct3, 10);
        assert!(chg3);
        assert_eq!(c.thermal_state, "recovering");
    }

    // Ported Test 6 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_gateway_self_heal_stale_and_cooldown() {
        let mut cfg = ControllerConfig::default();
        cfg.stale_job_s = 480.0;
        cfg.gw_disconnect_s = 60.0;
        cfg.gw_restart_cooldown_s = 300.0;
        let mut c = WatchdogController::with_config("med", cfg);

        // Normal Pearl block time (~194s, up to 350s) must NOT trigger a false gateway restart!
        let normal = parse(r#"{"connected": true, "job_age_s": 240.0, "ts": 1000}"#).unwrap();
        let (heal, _) = c.check_gateway_heal(Some(&normal), 1005.0);
        assert!(!heal);

        let stale = parse(r#"{"connected": true, "job_age_s": 510.0, "ts": 1000}"#).unwrap();
        let (heal, reason) = c.check_gateway_heal(Some(&stale), 1005.0);
        assert!(heal);
        assert!(reason.contains("stale"));
        assert_eq!(c.gw_restarts, 1);

        // Cooldown prevents thrashing
        let still_stale = parse(r#"{"connected": true, "job_age_s": 520.0, "ts": 1000}"#).unwrap();
        let (heal, _) = c.check_gateway_heal(Some(&still_stale), 1020.0);
        assert!(!heal);
    }

    // Ported Test 7 from scripts/test_pearl_watchdog.py
    #[test]
    fn test_memory_guard_and_infer_gateway_heal() {
        let mut cfg = ControllerConfig::default();
        cfg.min_mem_gib = 2.0;
        cfg.gw_disconnect_s = 60.0;
        let mut c = WatchdogController::with_config("med", cfg);

        // Drop below 2.0 GiB MemAvailable -> immediately pause idle mining to protect LLM engine
        let (pct, chg) = c.step_thermal(
            &temps(&[("spark-1", 65.0), ("spark-2", 64.0)]),
            500.0,
            false,
            Some(1.6),
            "spark-2",
        );
        assert_eq!(pct, 0);
        assert!(chg);
        assert_eq!(c.thermal_state, "mem_guard");

        // Stay paused inside hysteresis band [2.0, 3.0) GiB
        let (pct2, chg2) = c.step_thermal(
            &temps(&[("spark-1", 60.0), ("spark-2", 60.0)]),
            530.0,
            false,
            Some(2.4),
            "spark-2",
        );
        assert_eq!(pct2, 0);
        assert!(!chg2);

        // Once >= 3.0 GiB, resumes ramping smoothly
        let (pct3, chg3) = c.step_thermal(
            &temps(&[("spark-1", 60.0), ("spark-2", 60.0)]),
            560.0,
            false,
            Some(4.5),
            "spark-2",
        );
        assert!(pct3 > 0);
        assert!(chg3);

        // Testnet2 infer gateway self-heal after >= 60s disconnect
        let disc = parse(r#"{"infer_network": "testnet2", "infer_gateway_connected": false}"#).unwrap();
        let (heal, _) = c.check_infer_gateway_heal(Some(&disc), true, 1000.0);
        assert!(!heal);
        let (heal2, reason2) = c.check_infer_gateway_heal(Some(&disc), true, 1065.0);
        assert!(heal2);
        assert!(reason2.contains("testnet2"));
        assert_eq!(c.infer_gw_restarts, 1);

        // Bridge TCP unreachable triggers self-heal even if pearl_stats still shows connected=true
        let conn = parse(r#"{"infer_network": "testnet2", "infer_gateway_connected": true}"#).unwrap();
        let (heal3, _) = c.check_infer_gateway_heal(Some(&conn), false, 1400.0);
        assert!(!heal3);
        let (heal4, reason4) = c.check_infer_gateway_heal(Some(&conn), false, 1465.0);
        assert!(heal4);
        assert!(reason4.contains("bridge TCP unreachable"));
        assert_eq!(c.infer_gw_restarts, 2);
    }

    #[test]
    fn test_ramping_hold_and_gateway_disconnect_and_frozen_stats() {
        let mut c = WatchdogController::new("med");
        // Seed prev_max_t = 62.0, then warming by +0.6C -> ramping_hold
        let _ = c.step_thermal(&temps(&[("spark-1", 62.0)]), 100.0, false, None, "");
        let prev_pct = c.effective_pct;
        let (pct, chg) = c.step_thermal(&temps(&[("spark-1", 62.6)]), 130.0, false, None, "");
        assert_eq!(pct, prev_pct);
        assert!(!chg);
        assert_eq!(c.thermal_state, "ramping_hold");

        // Mainnet gateway disconnected >= 60s triggers self-heal
        let disc = parse(r#"{"connected": false, "ts": 1000}"#).unwrap();
        assert!(!c.check_gateway_heal(Some(&disc), 1000.0).0);
        let (heal, reason) = c.check_gateway_heal(Some(&disc), 1065.0);
        assert!(heal);
        assert!(reason.contains("disconnected"));

        // Frozen stats file (>480s old) triggers self-heal after cooldown
        let frozen = parse(r#"{"connected": true, "job_age_s": 50.0, "ts": 1000}"#).unwrap();
        let (heal2, reason2) = c.check_gateway_heal(Some(&frozen), 1500.0);
        assert!(heal2);
        assert!(reason2.contains("frozen"));
    }

    #[test]
    fn test_apply_profile_switching() {
        let mut c = WatchdogController::new("med");
        assert_eq!(c.apply_profile("off", 10.0, false), 0);
        assert_eq!(c.thermal_state, "idle_off");
        assert_eq!(c.apply_profile("high", 20.0, false), 75);
        assert_eq!(c.target_temp_c, 78.0);
        assert_eq!(c.max_pct, 100);
        assert_eq!(c.apply_profile("low", 30.0, true), 50); // clamped to low's max_pct=50
    }

    #[test]
    fn test_vision_self_heal_cuda_oom_and_cooldown() {
        let mut cfg = ControllerConfig::default();
        cfg.vision_unhealthy_s = 30.0;
        cfg.vision_restart_cooldown_s = 180.0;
        let mut c = WatchdogController::with_config("med", cfg);

        // First unhealthy tick starts the timer without restarting immediately
        let (heal0, _) = c.check_vision_heal(false, "CUDA error: out of memory", 1000.0);
        assert!(!heal0);
        assert_eq!(c.vision_restarts, 0);

        // Still under 30s -> wait
        let (heal1, _) = c.check_vision_heal(false, "CUDA error: out of memory", 1020.0);
        assert!(!heal1);

        // >= 30s -> triggers self-heal
        let (heal2, reason) = c.check_vision_heal(false, "CUDA error: out of memory", 1035.0);
        assert!(heal2);
        assert!(reason.contains("CUDA error: out of memory"));
        assert_eq!(c.vision_restarts, 1);
        assert!(c.last_action.starts_with("self_heal_vision:"));

        // Cooldown prevents thrashing during warm-up / persistent failure
        let _ = c.check_vision_heal(false, "CUDA error: out of memory", 1050.0);
        let (heal3, _) = c.check_vision_heal(false, "CUDA error: out of memory", 1100.0);
        assert!(!heal3);

        // Recovery clears unhealthy timer; later failure after cooldown can heal again
        let (heal4, _) = c.check_vision_heal(true, "", 1150.0);
        assert!(!heal4);
        assert_eq!(c.vision_unhealthy_since, 0.0);

        let _ = c.check_vision_heal(false, "probe timeout", 1300.0);
        let (heal5, reason5) = c.check_vision_heal(false, "probe timeout", 1335.0);
        assert!(heal5);
        assert!(reason5.contains("probe timeout"));
        assert_eq!(c.vision_restarts, 2);
    }
}
