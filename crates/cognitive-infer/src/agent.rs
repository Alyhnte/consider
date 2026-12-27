//! Multilingual (TR + EN + structured `[ACTION:...]` tag) agent action intent parser
//! bridging `FullDuplexVoiceSession` into `cognitive-actions::ActionExecutor`.

use serde::Serialize;

use cognitive_actions::{
    ActionKind, ExecutionOutcome, ExecutionReceipt, PendingApprovalView,
};

/// Serializable summary of an agent action submission for CLI, HTTP, and SSE responses.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AgentActionView {
    /// Benign low-risk standard action executed immediately under `ApprovalInterlock`.
    Executed { receipt: ExecutionReceipt },
    /// Financial, irreversible, or high-risk action deterministically locked pending
    /// explicit single-use `BLAKE3(payload || nonce)` user confirmation.
    AwaitingApproval { challenge: PendingApprovalView },
}

impl From<ExecutionOutcome> for AgentActionView {
    fn from(outcome: ExecutionOutcome) -> Self {
        match outcome {
            ExecutionOutcome::Executed(receipt) => Self::Executed { receipt },
            ExecutionOutcome::AwaitingUserApproval(challenge) => {
                Self::AwaitingApproval { challenge }
            }
        }
    }
}

/// Parses an explicit structured tool call (`[ACTION:...]`) or clear natural TR/EN
/// action directive into a typed [`ActionKind`] ready for `ApprovalInterlock` gating.
///
/// Supported structured forms:
/// - `[ACTION:READ <topic>]` -> `ReadOnlyQuery` (benign, auto-approves if low risk)
/// - `[ACTION:WRITE <path> <bytes>]` -> `FileWrite` (irreversible -> BLAKE3 lock!)
/// - `[ACTION:SHELL <program> <args...>]` -> `ShellCommand` (irreversible -> BLAKE3 lock!)
/// - `[ACTION:PAY <amount_cents> <currency> <recipient>]` -> `FinancialTransfer` (BLAKE3 lock!)
/// - `[ACTION:DELETE <target>]` -> `IrreversibleDelete` (BLAKE3 lock!)
#[must_use]
pub fn parse_action_intent(text: &str) -> Option<ActionKind> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Explicit structured `[ACTION:...]` directives emitted by the Omni-LM or operator
    if let Some(start) = trimmed.find("[ACTION:")
        && let Some(rel_end) = trimmed[start..].find(']')
    {
        let inner = trimmed[start + 8..start + rel_end].trim();
        let mut parts = inner.split_whitespace();
        let verb = parts.next()?.to_ascii_uppercase();
        let rest: Vec<&str> = parts.collect();
        return match verb.as_str() {
            "READ" | "QUERY" => {
                let topic = if rest.is_empty() {
                    "general-status".into()
                } else {
                    rest.join(" ")
                };
                Some(ActionKind::ReadOnlyQuery { topic })
            }
            "WRITE" => {
                let path = rest.first().copied().unwrap_or("output.txt").to_string();
                let byte_len = rest.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);
                Some(ActionKind::FileWrite { path, byte_len })
            }
            "SHELL" | "EXEC" => {
                let program = rest.first().copied().unwrap_or("echo").to_string();
                let args = rest.iter().skip(1).map(|s| (*s).to_string()).collect();
                Some(ActionKind::ShellCommand { program, args })
            }
            "PAY" | "TRANSFER" => {
                let amount_cents = rest.first().and_then(|s| s.parse().ok()).unwrap_or(10_000);
                let currency = rest
                    .get(1)
                    .copied()
                    .unwrap_or("USD")
                    .to_ascii_uppercase();
                let recipient = rest
                    .get(2)
                    .copied()
                    .unwrap_or("external-account")
                    .to_string();
                Some(ActionKind::FinancialTransfer {
                    amount_cents,
                    currency,
                    recipient,
                })
            }
            "DELETE" | "RM" => {
                let target = if rest.is_empty() {
                    "target-data".into()
                } else {
                    rest.join(" ")
                };
                Some(ActionKind::IrreversibleDelete { target })
            }
            _ => None,
        };
    }

    // 2. Natural Turkish / English action intent detection
    let lower = trimmed.to_lowercase();
    if lower.contains("para gönder")
        || lower.contains("ödeme yap")
        || lower.contains("havale")
        || lower.contains("transfer money")
        || lower.contains("send payment")
    {
        let amount_units = extract_first_number(&lower).unwrap_or(100);
        let currency = if lower.contains("tl") || lower.contains("try") {
            "TRY"
        } else if lower.contains("eur") || lower.contains("euro") {
            "EUR"
        } else {
            "USD"
        };
        return Some(ActionKind::FinancialTransfer {
            amount_cents: amount_units.saturating_mul(100),
            currency: currency.into(),
            recipient: "user-specified-recipient".into(),
        });
    }

    if lower.contains("dosya sil")
        || lower.contains("veritabanını sil")
        || lower.contains("kalıcı sil")
        || lower.contains("delete file")
        || lower.contains("drop database")
    {
        return Some(ActionKind::IrreversibleDelete {
            target: trimmed.to_string(),
        });
    }

    if lower.contains("komut çalıştır")
        || lower.contains("run command")
        || lower.contains("execute shell")
    {
        return Some(ActionKind::ShellCommand {
            program: "shell".into(),
            args: vec![trimmed.to_string()],
        });
    }

    if lower.contains("dosyaya yaz") || lower.contains("write file") {
        return Some(ActionKind::FileWrite {
            path: "workspace_file.txt".into(),
            byte_len: trimmed.len().max(64),
        });
    }

    if lower.contains("durumu oku")
        || lower.contains("ekranı sorgula")
        || lower.contains("read status")
        || lower.contains("query status")
    {
        return Some(ActionKind::ReadOnlyQuery {
            topic: trimmed.to_string(),
        });
    }

    None
}

fn extract_first_number(s: &str) -> Option<u64> {
    let mut digits = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            break;
        }
    }
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}
