//! Pure-Rust **Superintelligence-1** Verifiable Reasoning, Effort-Budgeted SFT,
//! `SAPO + Dr. GRPO + DAPO` RLVR, and KL-Anchored Multi-Turn Polish Core.
//!
//! Zero Python dependencies: exact Rust port of the strongest post-training components
//! from `CyberTofue/Superintelligence-1` (`sft.py`, `grpo.py`, `polish.py`, `grpo_r2.py`).

use serde::{Deserialize, Serialize};

/// Inference & training reasoning depth controlled via system prompt (`Reasoning effort: ...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    #[must_use]
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "0" => Self::None,
            "low" | "1" => Self::Low,
            "high" | "3" => Self::High,
            _ => Self::Medium,
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Exact `Superintelligence-1` effort control system prompt header.
    #[must_use]
    pub fn system_prompt(self) -> &'static str {
        match self {
            Self::None => "Reasoning effort: none",
            Self::Low => "Reasoning effort: low",
            Self::Medium => "Reasoning effort: medium",
            Self::High => "Reasoning effort: high",
        }
    }

    /// Default completion token budget for RLVR overflow penalty (`grpo.py` defaults).
    #[must_use]
    pub fn token_budget(self) -> usize {
        match self {
            Self::None => 64,
            Self::Low => 192,
            Self::Medium => 384,
            Self::High => 512,
        }
    }
}

/// Extracts the content of the LAST balanced `\boxed{...}` span in `text`.
#[must_use]
pub fn extract_boxed(text: &str) -> Option<String> {
    let needle = "\\boxed{";
    let mut search_end = text.len();
    while let Some(idx) = text[..search_end].rfind(needle) {
        let start = idx + needle.len();
        let mut depth = 0_usize;
        for (off, ch) in text[start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    if depth == 0 {
                        return Some(text[start..start + off].to_string());
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        search_end = idx;
    }
    None
}

/// Formats floats canonically (stripping trailing zeros & `-0.0`, matching Python `f"{val:.10g}"`).
fn format_canonical_float(mut val: f64) -> String {
    if val == 0.0 {
        val = 0.0;
    }
    if val.fract() == 0.0 && val.abs() < 1e12 {
        return format!("{}", val as i64);
    }
    let s = format!("{val:.10}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

/// Normalizes a raw math/science answer (`\text{}`, `\frac{a}{b}`, `a/b`, commas, floats).
#[must_use]
pub fn normalize_answer(raw: Option<&str>) -> Option<String> {
    let mut s = raw?.trim().to_string();
    if s.is_empty() {
        return None;
    }
    for wrapper in ["\\text{", "\\mathrm{", "\\textbf{", "\\mathbf{"] {
        while s.starts_with(wrapper) && s.ends_with('}') {
            s = s[wrapper.len()..s.len() - 1].trim().to_string();
        }
    }
    for tok in ["\\left", "\\right", "\\,", "\\!", "\\;", "$"] {
        s = s.replace(tok, "");
    }
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac");
    if s.starts_with("\\(") && s.ends_with("\\)") && s.len() >= 4 {
        s = s[2..s.len() - 2].trim().to_string();
    }
    if s.starts_with("\\[") && s.ends_with("\\]") && s.len() >= 4 {
        s = s[2..s.len() - 2].trim().to_string();
    }
    s = s.trim_end_matches('.').trim().to_string();
    if s.is_empty() {
        return None;
    }

    // Comma-separated numbers (e.g. "1,234.5" -> "1234.5")
    let no_commas = s.replace(',', "");
    if let Ok(val) = no_commas.parse::<f64>()
        && val.is_finite()
    {
        return Some(format_canonical_float(val));
    }

    let compact: String = s
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();

    // Parse `\frac{num}{den}` or `-\frac{num}{den}`
    if let Some(val) = parse_latex_frac(&compact) {
        return Some(format_canonical_float(val));
    }
    // Parse simple `a/b`
    if let Some((a, b)) = compact.split_once('/')
        && !b.contains('/')
        && let (Ok(num), Ok(den)) = (a.parse::<f64>(), b.parse::<f64>())
        && den != 0.0
    {
        return Some(format_canonical_float(num / den));
    }
    Some(compact)
}

fn parse_latex_frac(s: &str) -> Option<f64> {
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (-1.0_f64, r)
    } else {
        (1.0_f64, s)
    };
    let rest = rest.strip_prefix("\\frac{")?;
    let mid = rest.find("}{")?;
    let num_s = &rest[..mid];
    let after = &rest[mid + 2..];
    let den_s = after.strip_suffix('}')?;
    let num: f64 = num_s.parse().ok()?;
    let den: f64 = den_s.parse().ok()?;
    if den == 0.0 {
        return None;
    }
    Some(sign * num / den)
}

/// Extracts and normalizes the final answer from `\boxed{...}` or GSM8K `#### ...`.
#[must_use]
pub fn extract_answer(text: &str) -> Option<String> {
    if let Some(boxed) = extract_boxed(text) {
        return normalize_answer(Some(&boxed));
    }
    let mut last_hash: Option<&str> = None;
    for line in text.lines() {
        if let Some(pos) = line.find("####") {
            let candidate = line[pos + 4..].trim();
            if !candidate.is_empty() {
                last_hash = Some(candidate);
            }
        }
    }
    normalize_answer(last_hash)
}

/// Checks valid `<think>...</think>` reasoning followed by `\boxed{...}`.
#[must_use]
pub fn has_think_format(text: &str) -> bool {
    let Some(open) = text.find("<think>") else {
        return false;
    };
    let Some(close) = text.find("</think>") else {
        return false;
    };
    let Some(boxed) = text.rfind("\\boxed{") else {
        return false;
    };
    close > open && boxed > close
}

/// Exact `Superintelligence-1` effort-budget verifiable completion scorer (`(reward, is_correct)`).
#[must_use]
pub fn score_completion(
    text: &str,
    gold_answer: &str,
    comp_len: usize,
    target_budget: usize,
    format_reward: f32,
    budget_penalty: f32,
) -> (f32, bool) {
    let pred = extract_answer(text);
    let has_fmt = has_think_format(text);
    let gold_norm = normalize_answer(Some(gold_answer)).unwrap_or_else(|| gold_answer.to_string());
    let is_correct = pred.as_deref() == Some(gold_norm.as_str());
    if is_correct {
        let mut base = if has_fmt { 1.0_f32 } else { 0.85_f32 };
        if budget_penalty > 0.0 && target_budget > 0 && comp_len > target_budget {
            let overflow =
                ((comp_len - target_budget) as f32 / (target_budget.max(1) as f32)).min(1.0);
            base = (base - budget_penalty * overflow).max(0.70);
        }
        return (base, true);
    }
    if format_reward > 0.0 && has_fmt {
        return (format_reward, false);
    }
    (0.0, false)
}

/// **Strict Accuracy-Only Dynamic Sampling + Dr. GRPO Unbiased Group Advantages (`grpo.py`):**
///
/// Rejects (`None`) any prompt group where ALL completions are wrong (`n_correct == 0`),
/// ALL completions are right (`n_correct == G`), or reward variance is zero (`std == 0`),
/// preventing zero-signal gradient noise. Returns unbiased `A_i = R_i - mean(R)` (no std division).
#[must_use]
pub fn dr_grpo_dynamic_advantages(rewards: &[f32], correct_flags: &[bool]) -> Option<Vec<f32>> {
    let g = rewards.len();
    if g < 2 || g != correct_flags.len() {
        return None;
    }
    let n_correct = correct_flags.iter().filter(|&&c| c).count();
    if n_correct == 0 || n_correct == g {
        return None;
    }
    let mean = rewards.iter().sum::<f32>() / (g as f32);
    let var = rewards.iter().map(|&r| (r - mean) * (r - mean)).sum::<f32>() / (g as f32);
    if var <= 1e-12 {
        return None;
    }
    Some(rewards.iter().map(|&r| r - mean).collect())
}

/// Formats an effort-bucketed assistant reply (`<think>...</think>\nanswer`).
#[must_use]
pub fn build_effort_reply(think: &str, answer: &str, effort: ReasoningEffort) -> String {
    let ans = answer.trim();
    match effort {
        ReasoningEffort::None => format!("<think></think>\n{ans}"),
        _ => {
            let t = think.trim();
            if t.is_empty() {
                format!("<think></think>\n{ans}")
            } else {
                format!("<think>\n{t}\n</think>\n{ans}")
            }
        }
    }
}

/// Strips `<think>...</think>` blocks from prior assistant turns during multi-turn chat (`polish.py`).
#[must_use]
pub fn strip_think_block(text: &str) -> String {
    if let Some(pos) = text.rfind("</think>") {
        text[pos + "</think>".len()..].trim().to_string()
    } else {
        text.replace("<think>", "").trim().to_string()
    }
}

const GREETING_LEAK_PHRASES: [&str; 5] = [
    "okay, the user just said",
    "acknowledge their greeting",
    "how can i assist you today",
    "keep it friendly and open-ended",
    "keep the tone positive and welcoming",
];

/// Filters chain-of-thought greeting-leak artifacts from multi-turn polish datasets (`polish.py`).
#[must_use]
pub fn has_greeting_leak(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    GREETING_LEAK_PHRASES.iter().any(|p| low.contains(p))
}

/// A single tokenized SFT / Polish training example with strict assistant-only loss masking.
#[derive(Debug, Clone)]
pub struct MaskedExample {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    /// `1.0` on assistant target positions, `0.0` on system/user prompt positions and padding.
    pub loss_mask: Vec<f32>,
    pub effort: ReasoningEffort,
}

/// Sorts SFT examples by sequence length (length-sorted microbatching from `sft.py` to cut pad waste).
pub fn sort_by_length(examples: &mut [MaskedExample]) {
    examples.sort_by_key(|ex| ex.input_ids.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxed_and_fraction_verifier_matches_si1() {
        assert_eq!(extract_answer("Step 1... \\boxed{42}.").as_deref(), Some("42"));
        assert_eq!(extract_answer("So \\boxed{\\frac{3}{4}}").as_deref(), Some("0.75"));
        assert_eq!(extract_answer("Nested \\boxed{\\text{1,250}}").as_deref(), Some("1250"));
        assert_eq!(extract_answer("Calc done.\n#### 18").as_deref(), Some("18"));
        assert!(has_think_format("<think>3+4=7</think>\n\\boxed{7}"));
        assert!(!has_think_format("\\boxed{7} <think>oops</think>"));
    }

    #[test]
    fn budget_penalty_and_dr_grpo_dynamic_sampling_work() {
        let (r_ok, c_ok) = score_completion("<think>ok</think>\n\\boxed{15}", "15", 100, 192, 0.0, 0.15);
        assert!(c_ok && (r_ok - 1.0).abs() < 1e-6);

        let (r_over, c_over) = score_completion("<think>long</think>\n\\boxed{15}", "15", 384, 192, 0.0, 0.15);
        assert!(c_over && (r_over - 0.85).abs() < 1e-6);

        // All wrong -> rejected by strict dynamic sampling
        assert!(dr_grpo_dynamic_advantages(&[0.0, 0.0, 0.0, 0.0], &[false; 4]).is_none());
        // All right -> rejected
        assert!(dr_grpo_dynamic_advantages(&[1.0, 1.0, 1.0, 1.0], &[true; 4]).is_none());
        // Mixed -> unbiased R - mean(R)
        let adv = dr_grpo_dynamic_advantages(&[1.0, 0.0, 0.0, 1.0], &[true, false, false, true]).unwrap();
        assert!((adv[0] - 0.5).abs() < 1e-6 && (adv[1] + 0.5).abs() < 1e-6);
    }
}
