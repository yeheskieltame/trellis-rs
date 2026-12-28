//! Stable error codes for agents: every failure maps to a code, an exit status
//! and, when the fix is known, a hint.

use serde_json::{json, Value};
use trellis_core::hub::ModelMissing;

use crate::setup::AuthRequired;

/// The input file is missing, unreadable or unusable.
#[derive(Debug)]
pub struct InvalidInput(pub String);

impl std::fmt::Display for InvalidInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidInput {}

pub struct Failure {
    pub code: &'static str,
    pub exit: i32,
    pub message: String,
    pub hint: Option<String>,
}

impl Failure {
    pub fn to_json(&self) -> Value {
        json!({ "type": "error", "ok": false, "error": { "code": self.code, "message": self.message, "hint": self.hint } })
    }
}

pub const EXIT_USAGE: i32 = 2;

pub fn classify(e: &anyhow::Error) -> Failure {
    let message = format!("{e:#}");
    if let Some(m) = e.downcast_ref::<ModelMissing>() {
        return Failure {
            code: "models_missing",
            exit: 3,
            message,
            hint: Some(format!(
                "run `trellis setup{}` to download the models ({}/{} is missing)",
                if m.repo == trellis_core::models::TURBO_REPO { " --turbo" } else { "" },
                m.repo,
                m.file
            )),
        };
    }
    if let Some(a) = e.downcast_ref::<AuthRequired>() {
        return Failure {
            code: "auth_required",
            exit: 3,
            message,
            hint: Some(format!(
                "a human must open https://huggingface.co/{} and accept the license, then run `hf auth login` (or set HF_TOKEN) and `trellis setup` again",
                a.repo
            )),
        };
    }
    if e.downcast_ref::<InvalidInput>().is_some() {
        return Failure { code: "invalid_input", exit: 4, message, hint: None };
    }
    let lower = message.to_lowercase();
    if lower.contains("out of memory") || lower.contains("insufficient memory") || lower.contains("failed to allocate") {
        return Failure {
            code: "out_of_memory",
            exit: 5,
            message,
            hint: Some("close other GPU-heavy apps or use `--pipeline 512`".into()),
        };
    }
    Failure { code: "internal", exit: 1, message, hint: None }
}

pub fn from_panic(payload: Box<dyn std::any::Any + Send>) -> Failure {
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown panic".into());
    classify(&anyhow::anyhow!("internal panic: {message}"))
}
