//! Agglutinative (head-final, e.g. Turkish) and analytic (English) streaming clause-completion
//! and conversational backchannel (`chuimsae`) estimator for 80 ms full-duplex turn-taking.

/// Estimated turn-taking signals for the Stage 5 `DuplexGate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntaxEstimate {
    /// Probability that the user's current clause is syntactically complete (`psi_end in [0, 1]`).
    pub clause_completion: f32,
    /// Opportunity for a short non-intrusive backchannel acknowledgement (`psi_cue in [0, 1]`).
    pub backchannel_cue: f32,
}

/// Deterministic streaming syntactic estimator preventing premature cut-offs on head-final
/// clauses (e.g., Turkish converbs/gerunds and open conjunctions).
#[derive(Debug, Clone, Copy)]
pub struct SyntacticEstimator {
    /// Minimum mid-clause pause (ms) opening a natural backchannel window.
    pub backchannel_min_pause_ms: u64,
    /// Maximum mid-clause pause (ms) before the pause begins signaling turn completion.
    pub backchannel_max_pause_ms: u64,
}

impl Default for SyntacticEstimator {
    fn default() -> Self {
        Self {
            backchannel_min_pause_ms: 220,
            backchannel_max_pause_ms: 750,
        }
    }
}

impl SyntacticEstimator {
    #[must_use]
    pub fn estimate(&self, transcript: &str, pause_ms: u64) -> SyntaxEstimate {
        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return SyntaxEstimate {
                clause_completion: 1.0,
                backchannel_cue: 0.0,
            };
        }

        if trimmed.ends_with('.') || trimmed.ends_with('?') || trimmed.ends_with('!') {
            return SyntaxEstimate {
                clause_completion: 0.96,
                backchannel_cue: 0.10,
            };
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let last_raw = tokens.last().copied().unwrap_or("");
        let last_clean = last_raw
            .trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '"' | '\'' | '(' | ')'))
            .to_lowercase();

        let base_score: f32 = if is_open_connector(&last_clean) {
            0.08
        } else if has_turkish_unfinished_gerund(&last_clean) {
            0.14
        } else if has_turkish_finite_verb_suffix(&last_clean) {
            0.86
        } else {
            0.45
        };

        let pause_boost: f32 = if pause_ms >= 900 {
            0.28
        } else if pause_ms >= 500 {
            0.12
        } else {
            0.0
        };
        let clause_completion = (base_score + pause_boost).clamp(0.0, 1.0);

        let backchannel_cue: f32 = if clause_completion < 0.65
            && pause_ms >= self.backchannel_min_pause_ms
            && pause_ms <= self.backchannel_max_pause_ms
            && tokens.len() >= 3
        {
            0.82
        } else if clause_completion < 0.50 && trimmed.ends_with(',') {
            0.75
        } else {
            0.15
        };

        SyntaxEstimate {
            clause_completion,
            backchannel_cue,
        }
    }
}

fn is_open_connector(w: &str) -> bool {
    matches!(
        w,
        "ve" | "ama"
            | "fakat"
            | "çünkü"
            | "eğer"
            | "ki"
            | "ancak"
            | "ya"
            | "veya"
            | "ile"
            | "and"
            | "but"
            | "because"
            | "if"
            | "that"
            | "or"
            | "while"
            | "when"
            | "so"
    )
}

fn has_turkish_unfinished_gerund(w: &str) -> bool {
    if w.chars().count() < 4 {
        return false;
    }
    const SUFFIXES: &[&str] = &[
        "ip", "ıp", "up", "üp", "erek", "arak", "ken", "ince", "ınca", "unca", "ünce", "meden",
        "madan",
    ];
    SUFFIXES.iter().any(|s| w.ends_with(s))
}

fn has_turkish_finite_verb_suffix(w: &str) -> bool {
    if w.chars().count() < 4 {
        return false;
    }
    const SUFFIXES: &[&str] = &[
        "iyor", "ıyor", "uyor", "üyor", "iyorum", "ıyorum", "tim", "tım", "dim", "dım", "dum",
        "düm", "di", "dı", "ti", "tı", "du", "dü", "tu", "tü", "ecek", "acak", "miş", "mış",
        "muş", "müş", "dir", "dır", "tir", "tır",
    ];
    SUFFIXES.iter().any(|s| w.ends_with(s))
}
