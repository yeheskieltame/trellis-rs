//! Locates model files inside the local Hugging Face cache.

use std::path::PathBuf;

use crate::Result;

/// A model file that is not in the local cache. Callers can downcast an
/// `anyhow::Error` to this to tell "run setup" apart from other failures.
#[derive(Debug, Clone)]
pub struct ModelMissing {
    pub repo: String,
    pub file: String,
}

impl std::fmt::Display for ModelMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model file {}/{} is not downloaded (run `trellis setup`)", self.repo, self.file)
    }
}

impl std::error::Error for ModelMissing {}

/// The Hugging Face hub cache directory, honouring `HF_HUB_CACHE` and `HF_HOME`.
pub fn cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".cache/huggingface/hub")
}

/// Path of `file` from repo `repo` (for example `microsoft/TRELLIS.2-4B`) in the cache.
pub fn resolve(repo: &str, file: &str) -> Result<PathBuf> {
    let missing = || ModelMissing { repo: repo.to_string(), file: file.to_string() };
    let repo_dir = cache_dir().join(format!("models--{}", repo.replace('/', "--")));
    let rev = std::fs::read_to_string(repo_dir.join("refs/main")).map_err(|_| missing())?;
    let path = repo_dir.join("snapshots").join(rev.trim()).join(file);
    if !path.exists() {
        return Err(missing().into());
    }
    Ok(path)
}

/// Resolves the `ckpts/...` style references used in TRELLIS `pipeline.json`.
///
/// A reference is either `ckpts/<name>` inside `default_repo`, or
/// `<org>/<repo>/ckpts/<name>` in another repo.
pub fn resolve_ckpt(default_repo: &str, reference: &str, ext: &str) -> Result<PathBuf> {
    let parts: Vec<&str> = reference.split('/').collect();
    if parts.len() > 2 {
        let repo = format!("{}/{}", parts[0], parts[1]);
        resolve(&repo, &format!("{}.{ext}", parts[2..].join("/")))
    } else {
        resolve(default_repo, &format!("{reference}.{ext}"))
    }
}
