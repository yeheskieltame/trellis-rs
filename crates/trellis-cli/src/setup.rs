//! Model downloads into the standard Hugging Face cache, and health checks.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use trellis_core::hub;
use trellis_core::models::{self, ModelFile};
use trellis_core::pipeline::PipelineType;

/// The Hub refused a download because the repo is gated or private.
#[derive(Debug)]
pub struct AuthRequired {
    pub repo: String,
    pub logged_in: bool,
}

impl std::fmt::Display for AuthRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.logged_in {
            write!(f, "no access to {}: accept its license at https://huggingface.co/{} with the logged-in account", self.repo, self.repo)
        } else {
            write!(
                f,
                "{} is gated: accept its license at https://huggingface.co/{}, then log in with `hf auth login` or set HF_TOKEN",
                self.repo, self.repo
            )
        }
    }
}

impl std::error::Error for AuthRequired {}

pub fn hf_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN") {
        if !t.trim().is_empty() {
            return Some(t.trim().to_string());
        }
    }
    let home =
        std::env::var("HF_HOME").map(PathBuf::from).unwrap_or_else(|_| dirs::home_dir().unwrap_or_default().join(".cache/huggingface"));
    std::fs::read_to_string(home.join("token")).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn file_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// Status of every file `pipeline` needs (both TRELLIS.2 pipelines when `None`), with the fast shape
/// models instead of the original ones when `turbo`.
pub fn status(pipeline: Option<PipelineType>, turbo: bool) -> Vec<(ModelFile, Option<PathBuf>)> {
    let files = match pipeline {
        Some(p) => models::required(p, turbo),
        None if turbo => {
            let mut all = models::required(PipelineType::Cascade1024, true);
            let more = models::required(PipelineType::P512, true).into_iter().filter(|m| !all.contains(m)).collect::<Vec<_>>();
            all.extend(more);
            all
        }
        None => models::all(),
    };
    files.into_iter().map(|m| (m, hub::resolve(m.repo, m.file).ok())).collect()
}

pub fn missing(pipeline: PipelineType, turbo: bool) -> Vec<ModelFile> {
    status(Some(pipeline), turbo).into_iter().filter(|(_, p)| p.is_none()).map(|(m, _)| m).collect()
}

fn sysctl(key: &str) -> Option<String> {
    let out = std::process::Command::new("sysctl").arg("-n").arg(key).output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

/// Machine, model and readiness report.
pub fn doctor() -> Value {
    let memory_gb = sysctl("hw.memsize").and_then(|s| s.parse::<u64>().ok()).map(|b| b as f64 / (1u64 << 30) as f64);
    let files: Vec<Value> = status(None, false)
        .iter()
        .map(|(m, p)| {
            json!({
                "repo": m.repo, "file": m.file, "role": m.role, "gated": m.gated,
                "present": p.is_some(), "bytes": p.as_deref().and_then(file_size),
            })
        })
        .collect();
    let ready = |p| missing(p, false).is_empty();
    let fast = |p| missing(p, true).is_empty();
    let arch_ok = std::env::consts::ARCH == "aarch64" && std::env::consts::OS == "macos";
    json!({
        "type": "doctor",
        "ok": arch_ok && ready(PipelineType::Cascade1024) && ready(PipelineType::P512),
        "system": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "chip": sysctl("machdep.cpu.brand_string"),
            "memory_gb": memory_gb.map(|g| (g * 10.0).round() / 10.0),
            "macos": sysctl("kern.osproductversion"),
            "supported": arch_ok,
        },
        "huggingface": { "cache": hub::cache_dir(), "token": hf_token().is_some() },
        "ready": {
            "1024_cascade": ready(PipelineType::Cascade1024), "512": ready(PipelineType::P512), "pixal3d": ready(PipelineType::Pixal3d),
            "1024_cascade_turbo": fast(PipelineType::Cascade1024), "512_turbo": fast(PipelineType::P512),
        },
        "typical_seconds_m5_16gb": { "1024_cascade": 380, "512": 75 },
        "files": files,
        "companions": companions(),
    })
}

/// Where a companion tool is installed: in `.tools` of the repo (`cargo xtask tools`), on the PATH (which apps started from the Dock hardly have) or in
/// the usual places.
pub fn find_tool(name: &str) -> Option<PathBuf> {
    let own = std::env::current_exe().and_then(|e| e.canonicalize()).unwrap_or_default();
    let own: Vec<PathBuf> = own.ancestors().skip(1).take(4).map(|d| d.join(".tools/bin")).collect();
    let path = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    own.into_iter()
        .chain(path)
        .chain(dirs::home_dir().map(|h| h.join(".local/bin")))
        .chain(dirs::home_dir().map(|h| h.join(".cargo/bin")))
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

/// The Rust tools that take over after generation (github.com/wrong-nebula). `null` when not installed.
fn companions() -> Value {
    let mut out = serde_json::Map::new();
    for (name, role) in [
        ("hullyeah", "repair, LODs, UV atlas, collision hulls"),
        ("jolteon", "PBR renders and lighting checks"),
        ("bonedry", "skeletons, skinning, animation"),
        ("sculta", "CAD modelling (B-rep)"),
    ] {
        let found = find_tool(name).map(|path| json!({ "path": path, "version": tool_version(&path), "role": role }));
        out.insert(name.into(), found.unwrap_or(Value::Null));
    }
    Value::Object(out)
}

/// First `v1.2.3`-like word printed by `--version` (or by `--help`, Jolteon has no `--version`).
fn tool_version(path: &Path) -> Option<String> {
    ["--version", "--help"].iter().find_map(|arg| {
        let out = std::process::Command::new(path).arg(arg).stdin(std::process::Stdio::null()).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let first = text.lines().next()?;
        first
            .split_whitespace()
            .map(|w| w.trim_start_matches('v'))
            .find(|w| w.split('.').count() >= 2 && w.split('.').all(|n| n.parse::<u32>().is_ok()))
            .map(String::from)
    })
}

fn normalize_etag(s: &str) -> String {
    s.trim().trim_start_matches("W/").trim_matches('"').to_string()
}

fn header(resp: &ureq::Response, name: &str) -> Option<String> {
    resp.header(name).map(|s| s.to_string())
}

/// Downloads one file into the HF cache layout (`blobs/<etag>`, a relative
/// symlink in `snapshots/<commit>/`, `refs/main`). Reuses existing blobs.
pub fn download(m: &ModelFile, on_bytes: &mut dyn FnMut(u64, Option<u64>)) -> Result<PathBuf> {
    let token = hf_token();
    let agent = ureq::AgentBuilder::new().redirects(0).build();
    let auth = |req: ureq::Request| match &token {
        Some(t) => req.set("Authorization", &format!("Bearer {t}")),
        None => req,
    };
    let url = format!("https://huggingface.co/{}/resolve/main/{}", m.repo, m.file);
    let meta = match auth(agent.head(&url)).call() {
        Ok(r) => r,
        Err(ureq::Error::Status(401 | 403, _)) => return Err(AuthRequired { repo: m.repo.to_string(), logged_in: token.is_some() }.into()),
        Err(ureq::Error::Status(404, _)) => bail!("{}/{} does not exist on the Hub", m.repo, m.file),
        Err(e) => return Err(e).with_context(|| format!("contacting huggingface.co for {}/{}", m.repo, m.file)),
    };
    let commit = header(&meta, "x-repo-commit").context("the Hub response has no commit hash")?;
    let etag = header(&meta, "x-linked-etag").or_else(|| header(&meta, "etag")).map(|e| normalize_etag(&e)).context("no etag")?;
    let size = header(&meta, "x-linked-size").or_else(|| header(&meta, "content-length")).and_then(|s| s.parse().ok());
    let location = match meta.status() {
        300..=399 => {
            let loc = header(&meta, "location").context("redirect without location")?;
            if loc.starts_with('/') {
                format!("https://huggingface.co{loc}")
            } else {
                loc
            }
        }
        _ => url.clone(),
    };

    let repo_dir = hub::cache_dir().join(format!("models--{}", m.repo.replace('/', "--")));
    let blob = repo_dir.join("blobs").join(&etag);
    if !blob.exists() {
        std::fs::create_dir_all(blob.parent().unwrap())?;
        let tmp = blob.with_extension("incomplete");
        let follow = ureq::AgentBuilder::new().build();
        // Only send the token to huggingface.co itself, not to the CDN.
        let req = follow.get(&location);
        let req = if location.starts_with("https://huggingface.co/") { auth(req) } else { req };
        let resp = req.call().with_context(|| format!("downloading {}/{}", m.repo, m.file))?;
        let mut reader = resp.into_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        let mut buf = vec![0u8; 1 << 20];
        let mut done = 0u64;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            done += n as u64;
            on_bytes(done, size);
        }
        out.flush()?;
        drop(out);
        if let Some(s) = size {
            if done != s {
                bail!("download of {}/{} was cut short ({done} of {s} bytes)", m.repo, m.file);
            }
        }
        std::fs::rename(&tmp, &blob)?;
    }

    let snap = repo_dir.join("snapshots").join(&commit).join(m.file);
    std::fs::create_dir_all(snap.parent().unwrap())?;
    if snap.symlink_metadata().is_ok() {
        std::fs::remove_file(&snap)?;
    }
    let depth = m.file.matches('/').count() + 2;
    let target = PathBuf::from("../".repeat(depth)).join("blobs").join(&etag);
    std::os::unix::fs::symlink(&target, &snap)?;
    std::fs::create_dir_all(repo_dir.join("refs"))?;
    std::fs::write(repo_dir.join("refs/main"), &commit)?;
    Ok(snap)
}
