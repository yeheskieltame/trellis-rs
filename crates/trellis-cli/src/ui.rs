//! Trellis Studio: a local web page for generating, inspecting and editing models, served by a
//! small HTTP server without dependencies. All work happens in Rust; the page only draws.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use trellis_mesh::edit::EditOptions;
use trellis_mesh::model::Model;
use trellis_mesh::transfer;

use crate::run;

const MAX_IMAGE: usize = 20 << 20;
const MAX_BODY: usize = 512 << 20;

struct Studio {
    /// One folder per result, named by its id.
    runs: PathBuf,
    jobs: Mutex<HashMap<String, Value>>,
    /// One job at a time: generating fills the memory, and edits use every core.
    busy: AtomicBool,
}

pub fn serve(host: &str, port: u16) -> Result<()> {
    let listener = TcpListener::bind((host, port)).with_context(|| format!("cannot listen on {host}:{port}"))?;
    let runs = dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("trellis-ui/runs");
    fs::create_dir_all(&runs)?;
    let studio = Arc::new(Studio { runs, jobs: Default::default(), busy: AtomicBool::new(false) });
    println!("Trellis Studio runs at http://{host}:{port}");
    println!("Press Ctrl+C to stop");
    for stream in listener.incoming().flatten() {
        let studio = studio.clone();
        thread::spawn(move || {
            let _ = handle(stream, &studio);
        });
    }
    Ok(())
}

struct Request {
    method: String,
    path: String,
    headers: String,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim())
    }

    /// Other websites open in the same browser must not reach this server: neither through a domain
    /// name pointing here, nor by posting to it.
    fn is_local(&self) -> bool {
        let Some(host) = self.header("host") else { return false };
        let name = host.rsplit_once(':').filter(|(_, p)| p.bytes().all(|b| b.is_ascii_digit())).map_or(host, |(h, _)| h);
        let name = name.trim_start_matches('[').trim_end_matches(']');
        let known = name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok();
        known && self.header("origin").is_none_or(|o| o.strip_prefix("http://") == Some(host))
    }
}

fn read_request(stream: &mut TcpStream) -> Result<Option<Request>> {
    let mut data = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let end = loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(None);
        }
        data.extend_from_slice(&buf[..n]);
        if let Some(i) = find(&data, b"\r\n\r\n") {
            break i + 4;
        }
        if data.len() > 64 << 10 {
            bail!("headers too large");
        }
    };
    let headers = String::from_utf8_lossy(&data[..end]).into_owned();
    let mut words = headers.lines().next().unwrap_or("").split_whitespace().map(str::to_string);
    let mut req =
        Request { method: words.next().unwrap_or_default(), path: words.next().unwrap_or_default(), headers, body: data.split_off(end) };
    let length: usize = req.header("content-length").and_then(|s| s.parse().ok()).unwrap_or(0);
    if length > MAX_BODY || !req.is_local() {
        req.body.clear();
        return Ok(Some(req));
    }
    req.body.reserve(length.saturating_sub(req.body.len()));
    while req.body.len() < length {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            bail!("upload ended early");
        }
        req.body.extend_from_slice(&buf[..n]);
    }
    req.body.truncate(length);
    Ok(Some(req))
}

fn handle(mut stream: TcpStream, studio: &Arc<Studio>) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let Some(req) = read_request(&mut stream)? else { return Ok(()) };
    if !req.is_local() {
        return fail(&mut stream, 403, "This request did not come from Trellis Studio");
    }
    if req.header("content-length").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0) > MAX_BODY {
        return fail(&mut stream, 413, "File too large, 512 MB at most");
    }
    let parts: Vec<&str> = req.path.trim_start_matches('/').split('/').collect();
    match (req.method.as_str(), parts.as_slice()) {
        ("GET", [""]) => respond(&mut stream, 200, "text/html; charset=utf-8", include_bytes!("../../../ui/index.html")),
        ("GET", ["viewer.js"]) => respond(&mut stream, 200, "text/javascript; charset=utf-8", include_bytes!("../../../ui/viewer.js")),
        ("POST", ["api", kind @ ("generate" | "open" | "edit")]) => {
            if studio.busy.swap(true, Ordering::SeqCst) {
                return fail(&mut stream, 409, "Another job is running, wait until it is done");
            }
            let id = new_id();
            let dir = studio.runs.join(&id);
            let work = fs::create_dir_all(&dir).map_err(Into::into).and_then(|_| match *kind {
                "generate" => generate(&req, dir),
                "open" => open(&req, dir),
                _ => edit(&req, dir, studio),
            });
            match work {
                Ok(work) => {
                    studio.start(&id, work);
                    respond_json(&mut stream, 202, &json!({ "id": id }))
                }
                Err(e) => {
                    studio.busy.store(false, Ordering::SeqCst);
                    let _ = fs::remove_dir(studio.runs.join(&id));
                    fail(&mut stream, 400, &format!("{e:#}"))
                }
            }
        }
        ("GET", ["api", "jobs", id]) => {
            let job = studio.jobs.lock().unwrap().get(*id).cloned();
            let Some(mut job) = job else { return fail(&mut stream, 404, "Job not found") };
            if job["status"] == "running" {
                job["progress"] = read_json(&studio.runs.join(id).join("progress.json")).unwrap_or(Value::Null);
            }
            respond_json(&mut stream, 200, &job)
        }
        ("GET", ["view", id]) => {
            let main = studio.result(id).map(|(dir, main)| dir.join(main));
            match main.map(|p| Model::load(&p).and_then(|m| view_data(&m))) {
                Some(Ok(data)) => respond(&mut stream, 200, "application/octet-stream", &data),
                Some(Err(e)) => fail(&mut stream, 500, &format!("{e:#}")),
                None => fail(&mut stream, 404, "Model not found"),
            }
        }
        ("GET", ["files", id, name]) => {
            let file = studio
                .result(id)
                .zip(percent_decode(name).filter(|n| is_plain_name(n)))
                .and_then(|((dir, _), name)| fs::read(dir.join(name)).ok());
            match file {
                Some(data) => respond(&mut stream, 200, "application/octet-stream", &data),
                None => fail(&mut stream, 404, "File not found"),
            }
        }
        _ => fail(&mut stream, 404, "Page not found"),
    }
}

type Work = Box<dyn FnOnce() -> Result<Value> + Send>;

impl Studio {
    fn start(self: &Arc<Self>, id: &str, work: Work) {
        self.jobs.lock().unwrap().insert(id.into(), json!({ "status": "running" }));
        let (studio, id) = (self.clone(), id.to_string());
        thread::spawn(move || {
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err(anyhow!("the job stopped on an internal error")));
            let job = match done {
                Ok(mut v) => {
                    v["status"] = json!("done");
                    v["id"] = json!(id);
                    v
                }
                Err(e) => json!({ "status": "error", "error": format!("{e:#}") }),
            };
            studio.jobs.lock().unwrap().insert(id, job);
            studio.busy.store(false, Ordering::SeqCst);
        });
    }

    /// Folder and main model file of a finished job.
    fn result(&self, id: &str) -> Option<(PathBuf, String)> {
        let main = self.jobs.lock().unwrap().get(id)?["main"].as_str()?.to_string();
        Some((self.runs.join(id), main))
    }
}

/// What the page needs to know about a finished model; `faces` holds the known counts per file.
fn describe(dir: &Path, main: &str, faces: &HashMap<String, u64>) -> Result<Value> {
    let mut files: Vec<(String, u64)> = fs::read_dir(dir)?
        .flatten()
        .filter_map(|e| Some((e.file_name().into_string().ok()?, e.metadata().ok()?.len())))
        .filter(|(n, _)| !matches!(n.as_str(), "progress.json" | "log.txt") && !n.starts_with("input."))
        .collect();
    files.sort_by_key(|(n, _)| (n != main, n.clone()));
    let files: Vec<Value> = files.iter().map(|(n, b)| json!({ "name": n, "bytes": b, "faces": faces.get(n) })).collect();
    Ok(json!({ "main": main, "files": files, "inspection": run::inspect(&dir.join(main))? }))
}

fn generate(req: &Request, dir: PathBuf) -> Result<Work> {
    let parts = multipart(req)?;
    let image = parts.iter().find(|p| p.name == "image" && !p.data.is_empty()).context("Choose an image first")?;
    if image.data.len() > MAX_IMAGE {
        bail!("Images can be 20 MB at most");
    }
    let large = parts.iter().any(|p| p.name == "pipeline" && p.data == b"1024_cascade");
    // Kept rich on purpose: the edit tools make the light version from it.
    let (pipeline, faces, texture) = if large { ("1024_cascade", "500000", "4096") } else { ("512", "200000", "2048") };
    let ext = Path::new(&image.file).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    let input = dir.join(format!(
        "input.{}",
        ext.filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp")).context("The image must be PNG, JPG or WebP")?
    ));
    fs::write(&input, image.data)?;
    Ok(Box::new(move || {
        // A process of its own, so the GPU memory is free again afterwards.
        let progress = dir.join("progress.json");
        Command::new(std::env::current_exe()?)
            .arg("generate")
            .arg(&input)
            .arg("-o")
            .arg(dir.join("model.glb"))
            .args(["--pipeline", pipeline, "--faces", faces, "--texture-size", texture, "--no-preview", "--json", "--progress-file"])
            .arg(&progress)
            .stdout(Stdio::null())
            .stderr(fs::File::create(dir.join("log.txt"))?)
            .status()?;
        let last = read_json(&progress).unwrap_or(Value::Null);
        if last["ok"] != true {
            bail!("{}", last["error"]["message"].as_str().unwrap_or("Generation stopped before it finished"));
        }
        describe(&dir, "model.glb", &HashMap::new())
    }))
}

fn open(req: &Request, dir: PathBuf) -> Result<Work> {
    let parts = multipart(req)?;
    let mut main = None;
    for p in parts.iter().filter(|p| !p.file.is_empty()) {
        if !is_plain_name(&p.file) || matches!(p.file.as_str(), "progress.json" | "log.txt") {
            bail!("File name not supported: {}", p.file);
        }
        fs::write(dir.join(&p.file), p.data)?;
        let ext = Path::new(&p.file).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "glb" | "obj" | "stl") {
            main.get_or_insert(p.file.clone());
        }
    }
    let main = main.context("Choose a GLB, OBJ or STL file")?;
    Ok(Box::new(move || describe(&dir, &main, &HashMap::new())))
}

fn edit(req: &Request, dir: PathBuf, studio: &Studio) -> Result<Work> {
    let body: Value = serde_json::from_slice(&req.body).context("invalid request")?;
    let (from, main) = studio.result(body["id"].as_str().unwrap_or("")).context("Open a model first")?;
    let options: EditOptions = serde_json::from_value(body["options"].clone())?;
    options.validate()?;
    let format = body["format"].as_str().filter(|f| matches!(*f, "glb" | "obj" | "stl")).context("format must be glb, obj or stl")?;
    let name = format!("model.{format}");
    Ok(Box::new(move || {
        let out = run::edit(&run::EditJob { input: from.join(main), output: Some(dir.join(&name)), preview: false, options })?;
        let faces = out["files"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| Some((Path::new(f["path"].as_str()?).file_name()?.to_str()?.to_string(), f["faces"].as_u64()?)));
        let mut v = describe(&dir, &name, &faces.collect())?;
        v["seconds"] = out["timings_s"]["total"].clone();
        Ok(v)
    }))
}

/// The model as the page's viewer reads it: header length, JSON header, then the raw arrays in
/// the order positions, normals, UVs, tangents, indices, images (RGBA8).
fn view_data(m: &Model) -> Result<Vec<u8>> {
    let v = &m.mesh.vertices;
    let normals = if m.normals.len() == v.len() { m.normals.clone() } else { transfer::smooth_normals(&m.mesh) };
    let bumpy = !m.uvs.is_empty() && m.materials.iter().any(|m| m.normal_tex.is_some());
    let tangents = if bumpy { transfer::tangents(v, &normals, &m.uvs, &m.mesh.faces) } else { Vec::new() };
    let mut order: Vec<u32> = (0..m.mesh.faces.len() as u32).collect();
    order.sort_by_key(|&f| m.face_material[f as usize]);
    let mut groups: Vec<[usize; 3]> = Vec::new();
    for (i, &f) in order.iter().enumerate() {
        let mat = m.face_material[f as usize] as usize;
        match groups.last_mut() {
            Some(g) if g[0] == mat => g[2] += 1,
            _ => groups.push([mat, i, 1]),
        }
    }
    let mut images: Vec<(&Arc<image::RgbaImage>, bool)> = Vec::new();
    let materials: Vec<Value> = m
        .materials
        .iter()
        .map(|mat| {
            let maps = [(&mat.base_color_tex, true), (&mat.metallic_roughness_tex, false), (&mat.normal_tex, false)].map(|(t, srgb)| {
                let t = t.as_ref().filter(|_| !m.uvs.is_empty())?;
                Some(images.iter().position(|(i, s)| Arc::ptr_eq(i, t) && *s == srgb).unwrap_or_else(|| {
                    images.push((t, srgb));
                    images.len() - 1
                }))
            });
            json!({ "color": mat.base_color, "metallic": mat.metallic, "roughness": mat.roughness, "maps": maps })
        })
        .collect();
    let (min, max) = m.bounds();
    let mut head = json!({
        "vertices": v.len(), "faces": order.len(), "uv": !m.uvs.is_empty(), "tangents": bumpy, "min": min, "max": max,
        "groups": groups, "materials": materials,
        "images": images.iter().map(|(i, s)| json!([i.width(), i.height(), s])).collect::<Vec<_>>(),
    })
    .to_string();
    while !head.len().is_multiple_of(4) {
        head.push(' ');
    }
    let mut out =
        Vec::with_capacity(head.len() + v.len() * 48 + order.len() * 12 + images.iter().map(|(i, _)| i.as_raw().len()).sum::<usize>() + 4);
    out.extend((head.len() as u32).to_le_bytes());
    out.extend(head.as_bytes());
    let floats = |out: &mut Vec<u8>, data: &[f32]| out.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    floats(&mut out, v.as_flattened());
    floats(&mut out, normals.as_flattened());
    floats(&mut out, m.uvs.as_flattened());
    floats(&mut out, tangents.as_flattened());
    out.extend(order.iter().flat_map(|&f| m.mesh.faces[f as usize]).flat_map(u32::to_le_bytes));
    for (i, _) in images {
        out.extend(i.as_raw());
    }
    Ok(out)
}

struct Part<'a> {
    name: String,
    file: String,
    data: &'a [u8],
}

fn multipart(req: &Request) -> Result<Vec<Part<'_>>> {
    let boundary =
        req.header("content-type").and_then(|t| t.split_once("boundary=")).map(|(_, b)| b.trim_matches('"')).filter(|b| !b.is_empty());
    let marker = format!("\r\n--{}", boundary.context("Invalid upload form")?);
    let mut parts = Vec::new();
    // The first marker has no line break in front of it.
    let mut rest = req.body.strip_prefix(&marker.as_bytes()[2..]).context("Invalid upload form")?;
    while let Some(part) = rest.strip_prefix(b"\r\n") {
        let head = find(part, b"\r\n\r\n").context("Invalid upload form")?;
        let text = String::from_utf8_lossy(&part[..head]);
        let field = |key: &str| {
            text.split_once(&format!("; {key}=\"")).and_then(|(_, r)| r.split_once('"')).map(|(v, _)| v.to_string()).unwrap_or_default()
        };
        let data = &part[head + 4..];
        let end = find(data, marker.as_bytes()).context("Invalid upload form")?;
        parts.push(Part { name: field("name"), file: field("filename"), data: &data[..end] });
        rest = &data[end + marker.len()..];
    }
    Ok(parts)
}

/// A file name that stays inside its folder.
fn is_plain_name(n: &str) -> bool {
    !n.is_empty() && n.len() < 200 && !n.starts_with('.') && !n.contains(['/', '\\', '\0', ':'])
}

fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn new_id() -> String {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{t:x}{:x}", COUNT.fetch_add(1, Ordering::Relaxed))
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn fail(stream: &mut TcpStream, status: u16, message: &str) -> Result<()> {
    respond_json(stream, status, &json!({ "error": message }))
}

fn respond_json(stream: &mut TcpStream, status: u16, value: &Value) -> Result<()> {
    respond(stream, status, "application/json; charset=utf-8", value.to_string().as_bytes())
}

fn respond(stream: &mut TcpStream, status: u16, kind: &str, body: &[u8]) -> Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} \r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(headers: &str, body: &[u8]) -> Request {
        Request { method: "POST".into(), path: "/".into(), headers: headers.into(), body: body.into() }
    }

    #[test]
    fn only_local_pages_get_in() {
        for (headers, ok) in [
            ("Host: 127.0.0.1:7860", true),
            ("Host: localhost:7860\r\nOrigin: http://localhost:7860", true),
            ("Host: [::1]:7860", true),
            ("Host: evil.example:7860", false),
            ("Host: 127.0.0.1:7860\r\nOrigin: https://evil.example", false),
            ("Host: 127.0.0.1:7860\r\nOrigin: null", false),
            ("", false),
        ] {
            assert_eq!(request(headers, b"").is_local(), ok, "{headers}");
        }
    }

    #[test]
    fn multipart_keeps_bytes_and_names() {
        let body = b"--XX\r\nContent-Disposition: form-data; name=\"files\"; filename=\"My Cup.obj\"\r\nContent-Type: a/b\r\n\r\n\r\nv 1\r\n\r\n--XX\r\nContent-Disposition: form-data; name=\"pipeline\"\r\n\r\n512\r\n--XX--\r\n";
        let req = request("Content-Type: multipart/form-data; boundary=XX", body);
        let p = multipart(&req).unwrap();
        assert_eq!((p[0].name.as_str(), p[0].file.as_str(), p[0].data), ("files", "My Cup.obj", &b"\r\nv 1\r\n"[..]));
        assert_eq!((p[1].name.as_str(), p[1].file.as_str(), p[1].data), ("pipeline", "", &b"512"[..]));
        assert!(multipart(&request("Content-Type: multipart/form-data; boundary=XX", b"--XX\r\nbroken")).is_err());
    }

    #[test]
    fn names_cannot_leave_the_folder() {
        assert!(is_plain_name("model_lod1.glb") && percent_decode("a%20b.obj").as_deref() == Some("a b.obj"));
        for bad in ["", "..", ".hidden", "a/b", "a\\b", "c:x"] {
            assert!(!is_plain_name(bad), "{bad}");
        }
        assert!(!is_plain_name(&percent_decode("..%2Fx").unwrap()) && percent_decode("%zz").is_none() && percent_decode("%4").is_none());
    }
}
