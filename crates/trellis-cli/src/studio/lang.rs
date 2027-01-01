//! English is the source text; Indonesian is looked up by it.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

static INDONESIAN: AtomicBool = AtomicBool::new(false);

pub fn indonesian() -> bool {
    INDONESIAN.load(Ordering::Relaxed)
}

fn remembered() -> PathBuf {
    dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("trellis-ui/language")
}

/// The last choice, else the language of the Mac.
pub fn load() {
    let id = match std::fs::read_to_string(remembered()) {
        Ok(s) => s.trim() == "id",
        Err(_) => std::process::Command::new("defaults")
            .args(["read", "-g", "AppleLocale"])
            .output()
            .is_ok_and(|o| o.stdout.starts_with(b"id") || o.stdout.starts_with(b"in_")),
    };
    set(id);
}

pub fn set(id: bool) {
    INDONESIAN.store(id, Ordering::Relaxed);
}

pub fn toggle() {
    let id = !indonesian();
    set(id);
    let _ = std::fs::write(remembered(), if id { "id" } else { "en" });
}

/// The text in the chosen language.
pub fn t(s: &str) -> &str {
    if !indonesian() {
        return s;
    }
    TEXT.iter().find(|x| x.0 == s).map_or(s, |x| x.1)
}

/// A text with `{0}`, `{1}` filled in.
pub fn fill(s: &str, values: &[&str]) -> String {
    let mut out = t(s).to_string();
    for (k, v) in values.iter().enumerate() {
        out = out.replace(&format!("{{{k}}}"), v);
    }
    out
}

pub fn num(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (k, c) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k).is_multiple_of(3) {
            out.push(if indonesian() { '.' } else { ',' });
        }
        out.push(c);
    }
    out
}

/// Two decimals at most.
pub fn decimal(x: f32) -> String {
    let s = format!("{x:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if indonesian() {
        s.replace('.', ",")
    } else {
        s.into()
    }
}

pub fn mb(bytes: u64) -> String {
    format!("{} MB", decimal((bytes as f32 / 1e5).round() / 10.0))
}

#[rustfmt::skip]
const TEXT: &[(&str, &str)] = &[
    ("3D model. Drag to turn, scroll to zoom, Shift and drag to pan, double click to go back to the start.",
     "Model 3D. Seret untuk memutar, gulir untuk memperbesar, Shift dan seret untuk menggeser, klik dua kali untuk kembali ke awal."),
    ("Texture", "Tekstur"), ("Shape", "Bentuk"), ("Normals", "Normal"), ("Polygons", "Poligon"),
    ("Drop a photo or a 3D model here.", "Taruh foto atau model 3D di sini."),
    ("A photo becomes a 3D model, gets a skeleton, walks and is filmed, all in one go. A front and a side picture work even without an AI model. Everything runs on this Mac.",
     "Foto dibuat jadi model 3D, diberi kerangka, berjalan, lalu difilmkan, sekali jalan. Gambar depan dan samping bisa jadi model tanpa AI. Semuanya dikerjakan di Mac ini."),
    ("Choose a photo", "Pilih foto"), ("Open a 3D model", "Buka model 3D"), ("Try it with Rowan", "Coba pakai Rowan"), ("Photo or 3D model", "Foto atau model 3D"),
    ("Rowan was made with this tool, from drawings and text.", "Rowan dibuat dengan alat ini, dari gambar dan teks."),
    ("New 3D model", "Model 3D baru"), ("One photo", "Satu foto"), ("Front and side", "Depan dan samping"), ("Photo", "Foto"),
    ("Front", "Depan"), ("Right side", "Sisi kanan"), ("Back", "Belakang"), ("Left side", "Sisi kiri"), ("Remove {0}", "Buang {0}"),
    ("Takes about a second and no AI model. Straight-on pictures with a plain light or transparent background. In the right side picture a figure looks to the right; one side is enough.",
     "Sekitar satu detik, tanpa model AI. Pakai gambar tegak lurus dengan latar terang polos atau transparan. Di gambar sisi kanan, modelnya menghadap ke kanan. Satu sisi sudah cukup."),
    ("Height in metres", "Tinggi dalam meter"), ("Edges", "Tepi"), ("Round, for people, animals and pots", "Bulat, untuk orang, hewan, dan guci"),
    ("Square, for boxes and signs", "Kotak, untuk peti dan papan"), ("Depth", "Ketebalan"),
    ("As deep as the outline is round", "Setebal bulatnya garis luar"), ("{0}% of the width", "{0}% dari lebarnya"),
    ("Cutting the shape from the outlines", "Memahat bentuk dari garis luar"),
    ("The height must be a number", "Tingginya harus berupa angka"),
    ("More settings", "Setelan lain"), ("Variation", "Variasi"), ("Another number gives another model", "Angka lain memberi model lain"),
    ("The variation must be a whole number", "Variasi harus bilangan bulat"), ("At least 1,000 triangles", "Paling sedikit 1.000 segitiga"),
    ("Automatic", "Otomatis"), ("Keep the raw data", "Simpan data mentah"),
    ("Open it later to make the mesh again with other settings", "Buka lagi nanti untuk membuat ulang mesh dengan setelan lain"),
    ("Follow the photo's camera", "Ikuti kamera fotonya"), ("Pixal3D, experimental", "Pixal3D, masih percobaan"),
    ("Field of view in degrees", "Sudut pandang dalam derajat"), ("The field of view must be a number", "Sudut pandang harus berupa angka"),
    ("About 65 for a phone, 35 for a product photo", "Sekitar 65 untuk HP, 35 untuk foto produk"),
    ("Turbo", "Turbo"), ("About half the time, the finest detail gets softer", "Sekitar separuh waktunya, detail terhalus jadi lebih lembut"),
    ("Pixal3D follows the camera of the photo. Experimental, and as slow as High", "Pixal3D mengikuti kamera fotonya. Masih percobaan, dan selambat Tinggi"),
    ("Models and tools", "Model dan alat"), ("Models for photos", "Model untuk foto"), ("Sharpest detail", "Detail paling tajam"),
    ("Half the time", "Separuh waktunya"), ("About a minute", "Sekitar satu menit"), ("Experimental", "Masih percobaan"),
    ("Ready", "Siap"), ("Get {0}", "Ambil {0}"), ("Open", "Buka"), ("Tools", "Alat"),
    ("The models need a free Hugging Face account. Accept the DINOv3 license there, then run hf auth login in the Terminal.",
     "Modelnya butuh akun Hugging Face gratis. Setujui lisensi DINOv3 di sana, lalu jalankan hf auth login di Terminal."),
    ("Collision shapes for games", "Bentuk tabrakan untuk game"), ("Films and pictures", "Film dan gambar"),
    ("Moves animals, lets people stand", "Menggerakkan hewan, gerakan diam untuk orang"), ("Opens Sculta scripts", "Membuka skrip Sculta"),
    ("Joins the frames of a film", "Menyatukan gambar jadi film"), ("Quads", "Segi empat"),
    ("Rebuilds a surface from four sided faces", "Membangun ulang permukaan dari muka bersisi empat"), ("Build it", "Pasang"),
    ("Building the quad tool", "Memasang alat segi empat"), ("Quads can be made now", "Segi empat sekarang bisa dibuat"),
    ("This needs the trellis-rs folder. Run cargo xtask tools there.", "Ini butuh folder trellis-rs. Jalankan cargo xtask tools di sana."),
    ("Rust is not installed. Get it from rustup.rs", "Rust belum terpasang. Ambil dari rustup.rs"),
    ("Copied", "Disalin"), ("Paste it into the Terminal and press Enter", "Tempel di Terminal lalu tekan Enter"),
    ("Work with an agent", "Bekerja dengan agen"), ("Line for Claude", "Baris untuk Claude"), ("Line for Codex", "Baris untuk Codex"),
    ("Claude or Codex can use everything in this window by themselves. Copy the line, paste it into the Terminal.",
     "Claude atau Codex bisa memakai semua isi jendela ini sendiri. Salin barisnya, tempel di Terminal."),
    ("quads, {0}, {1}", "segi empat, {0}, {1}"), ("{0} quads", "{0} segi empat"), ("About this many", "Kira-kira sebanyak ini"),
    ("Four sided faces that follow the shape: easy to edit, subdivide and animate. Choose OBJ to keep them as quads in other programs.",
     "Muka bersisi empat yang mengikuti bentuk: mudah diedit, dihaluskan, dan digerakkan. Pilih OBJ supaya tetap segi empat di program lain."),
    ("Quads need a tool that is not here yet", "Segi empat butuh alat yang belum ada di sini"),
    ("Keep only the largest parts", "Sisakan bagian terbesar saja"), ("Empty keeps all", "Kosong berarti semua"),
    ("The number of parts must be a whole number", "Jumlah bagian harus bilangan bulat"),
    ("Hard edges", "Tepi tajam"), ("Edges sharper than this look sharp", "Tepi yang lebih tajam dari ini terlihat tajam"), ("None", "Tidak ada"),
    ("Legs", "Kaki"), ("Say it if the wrong number was found", "Pilih kalau jumlahnya salah terbaca"), ("Two", "Dua"), ("Four", "Empat"),
    ("Add movements", "Beri gerakan"), ("Off gives only the skeleton", "Kalau mati, hanya kerangkanya"),
    ("Collision shapes", "Bentuk tabrakan"), ("At most this many", "Paling banyak sebanyak ini"), ("Picture", "Gambar"),
    ("Length", "Lama"), ("Turns", "Berputar"), ("Half", "Setengah"), ("Once", "Sekali"), ("Twice", "Dua kali"),
    ("Picture shape", "Bentuk gambar"), ("Upright", "Tegak"), ("Square", "Kotak"), ("Wide", "Lebar"), ("Phone", "HP"),
    ("Building {0}", "Membangun {0}"), ("The JSON file cannot be read", "File JSON-nya tidak bisa dibaca"),
    ("This JSON describes neither a sculpture nor a painting", "JSON ini bukan rancangan pahatan atau pewarnaan"),
    ("Quality", "Kualitas"), ("High", "Tinggi"), ("Fast", "Cepat"),
    ("Sharpest detail, about 2 to 6 minutes", "Detail paling tajam, sekitar 2 sampai 6 menit"),
    ("About a minute, less detail", "Sekitar satu menit, detail lebih sedikit"),
    ("Download the models, {0} GB", "Unduh modelnya, {0} GB"), ("Downloading the models", "Mengunduh model"),
    ("Now the photo can become a 3D model", "Sekarang fotonya bisa dibuat jadi model 3D"), ("{0}: {1} of {2}", "{0}: {1} dari {2}"),
    ("And then", "Setelah itu"), ("Skeleton and walk", "Kerangka dan gerakan"),
    ("For a figure that stands on two or four legs", "Untuk model yang berdiri dengan dua atau empat kaki"),
    ("Six seconds, plays here when it is done", "Enam detik, diputar di sini kalau sudah jadi"),
    ("Step {0} of {1}", "Langkah {0} dari {1}"),
    ("Make 3D model", "Buat model 3D"), ("Back to the model", "Kembali ke model"), ("Cancel", "Batal"), ("Stop", "Hentikan"),
    ("Making the 3D model", "Membuat model 3D"), ("The photo cannot be opened", "Fotonya tidak bisa dibuka"),
    ("Reading the photo", "Membaca foto"), ("Laying out the structure", "Menyusun struktur"), ("Shaping", "Membentuk"),
    ("Sharpening the shape", "Menajamkan bentuk"), ("Colouring", "Mewarnai"), ("Decoding", "Membuka hasil"),
    ("Making the mesh and textures", "Membuat mesh dan tekstur"),
    ("The program stopped before it finished", "Programnya berhenti sebelum selesai"),
    ("Repair", "Rapikan"), ("Animate", "Gerakkan"), ("Export", "Ekspor"),
    ("one part", "1 bagian"), ("{0} parts", "{0} bagian"), ("texture {0} px", "tekstur {0} px"), ("no texture", "tanpa tekstur"),
    ("triangles, {0}, {1}", "segitiga, {0}, {1}"),
    ("{0} triangles are never seen", "{0} segitiga tidak pernah terlihat"), ("Remove", "Buang"),
    ("{0} holes", "{0} lubang"), ("Close", "Tutup"), ("Broken or flipped faces", "Ada muka rusak atau terbalik"), ("Clean", "Bersihkan"),
    ("Heavy for games and the web", "Berat untuk game dan web"), ("Lighten", "Ringankan"),
    ("Closed and watertight, ready to 3D print", "Tertutup rapat, bisa dicetak 3D"),
    ("A repaired copy has no skeleton. Repair first, then animate.", "Hasil rapikan tidak punya kerangka. Rapikan dulu, baru gerakkan."),
    ("Polygon count", "Jumlah poligon"), ("Triangles", "Segitiga"), ("Empty keeps it as it is", "Kosong berarti tetap"),
    ("Levels of detail", "Versi jarak jauh"), ("Each has half the polygons of the one before", "Tiap versi separuh dari sebelumnya"),
    ("No", "Tidak"), ("Clean up", "Bersihkan"), ("Clean the mesh", "Bersihkan mesh"),
    ("Weld points, drop broken faces and dust", "Sambung titik, buang muka rusak dan serpihan"),
    ("Remove parts that are never seen", "Buang bagian yang tidak terlihat"), ("Close small holes", "Tutup lubang kecil"),
    ("Rebuild as one closed skin", "Bangun ulang jadi kulit tertutup"),
    ("For 3D printing, the old topology is lost", "Untuk cetak 3D, topologi lama hilang"),
    ("Coarse", "Kasar"), ("Medium", "Sedang"), ("Fine", "Halus"), ("Smooth", "Haluskan"), ("{0} passes", "{0} kali"),
    ("Mirror", "Cerminkan"), ("{0} side", "Sisi {0}"), ("Longest side in metres", "Sisi terpanjang dalam meter"),
    ("Put on the floor", "Taruh di lantai"), ("Texture and output", "Tekstur dan hasil"), ("Normal map", "Normal map"),
    ("Close small pits", "Tutup lubang kecil"),
    ("For hair, fur and feathers; fine creases get shallower", "Untuk rambut dan bulu; lipatan halus jadi lebih dangkal"),
    ("Fine detail stays visible on a light mesh", "Detail halus tetap terlihat di mesh ringan"),
    ("Ambient occlusion", "Bayangan celah"), ("Soft shade in folds and corners", "Bayangan lembut di lipatan dan sudut"),
    ("Texture size", "Ukuran tekstur"), ("As the source", "Ikut asli"), ("Format", "Format"),
    ("Apply", "Terapkan"), ("Repairing", "Merapikan"), ("Check the form", "Periksa isiannya"),
    ("Triangles must be a whole number", "Jumlah segitiga harus bilangan bulat"),
    ("The number of polygons must be a whole number", "Jumlah poligon harus bilangan bulat"),
    ("The longest side must be a number", "Sisi terpanjang harus berupa angka"),
    ("Option set", "Pilihan diatur"), ("Press Apply to run it", "Tekan Terapkan untuk menjalankannya"),
    ("Make it walk", "Buat bisa berjalan"),
    ("The skeleton is found from the shape: two legs get a walk and an idle, four legs a trot. The texture stays as it is.",
     "Kerangka dicari dari bentuknya: kaki dua dapat gerakan jalan dan diam, kaki empat dapat derap. Teksturnya tetap."),
    ("The figure has to stand upright, with space between the legs and between arms and body.",
     "Modelnya harus berdiri tegak, dengan jarak di antara kaki serta antara lengan dan badan."),
    ("Find the skeleton", "Cari kerangkanya"), ("Finding the skeleton", "Mencari kerangka"),
    ("A skeleton needs a GLB. Press Apply under Repair with the format GLB first.",
     "Kerangka butuh GLB. Tekan Terapkan di Rapikan dengan format GLB dulu."),
    ("{0} movements", "{0} gerakan"), ("Show the skeleton", "Tampilkan kerangka"), ("Walk", "Jalan"), ("Idle", "Diam"),
    ("{0} s", "{0} dtk"), ("Play", "Putar"), ("Pause", "Jeda"), ("Time", "Waktu"),
    ("Files of this version", "File versi ini"), ("Save", "Simpan"), ("Show in Finder", "Tampilkan di Finder"),
    ("For a game", "Untuk game"),
    ("One folder: the model with a normal map, lighter versions for far away, collision shapes and a picture.",
     "Satu folder: model dengan normal map, versi ringan untuk jarak jauh, bentuk tabrakan, dan gambar."),
    ("Make the folder", "Buat foldernya"), ("Packing for a game", "Menyiapkan untuk game"),
    ("The folder is open in Finder", "Foldernya terbuka di Finder"),
    ("Left out: {0}. The tool for it is not installed.", "Tidak ikut: {0}. Alatnya belum terpasang."),
    ("Film", "Film"), ("Film and picture", "Film dan gambar"),
    ("Drawn in a studio: a film of the moving model, or one picture as you see it now. Both show up here.",
     "Dirender di studio: film model yang bergerak, atau satu gambar seperti yang terlihat sekarang. Dua-duanya muncul di sini."),
    ("Make a picture", "Buat gambar"), ("Making the picture", "Membuat gambar"), ("Show the last one", "Lihat yang terakhir"),
    ("Drawing the first frame", "Merender gambar pertama"), ("Frame {0} of {1}", "Gambar {0} dari {1}"),
    ("Make the film", "Buat filmnya"), ("Making the film", "Membuat film"), ("{0} is not installed", "{0} belum terpasang"),
    ("Saved as {0}", "Disimpan sebagai {0}"), ("The file was not saved", "Filenya gagal disimpan"),
    ("New photo or model", "Foto atau model baru"), ("Wait for the running job", "Tunggu proses yang sedang berjalan"),
    ("Cannot open the file yet", "Belum bisa membuka file"), ("File type not supported", "File tidak didukung"),
    ("Use a picture, a GLB, OBJ or STL, or a JSON, Sculta or trlvox file", "Pakai gambar, GLB, OBJ, atau STL, atau file JSON, Sculta, atau trlvox"),
    ("Opening {0}", "Membuka {0}"), ("Showing the model", "Menampilkan model"), ("{0} is ready", "{0} siap"),
    ("{0}: done", "{0}: selesai"), ("Not read: {0}", "Tidak ikut terbaca: {0}"),
    ("Done in {0} seconds", "Selesai dalam {0} detik"), ("{0} failed", "{0} gagal"),
    ("the job stopped on an internal error", "proses berhenti karena kesalahan di dalam program"),
    ("The model is too large to show", "Modelnya terlalu besar untuk ditampilkan"),
    ("Original", "Asli"), ("Edit {0}", "Edit {0}"), ("With skeleton", "Berkerangka"),
];

/// The language is one for the whole program, so tests that look at text take turns.
#[cfg(test)]
pub fn in_language(id: bool) -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    set(id);
    turn
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every text the window asks for has an Indonesian version, and none is left over.
    #[test]
    fn nothing_is_missing_or_left_over() {
        let code = concat!(include_str!("mod.rs"), include_str!("photo.rs"), include_str!("system.rs"));
        let literal = |s: &str| format!("\"{}\"", s.replace('"', "\\\""));
        for (en, id) in TEXT {
            let viewer = include_str!("viewer.rs").contains(&literal(en));
            assert!(viewer || code.contains(&literal(en)), "left over: {en}");
            assert!(en.matches('{').count() == id.matches('{').count(), "{en}");
        }
        for call in ["t(\"", "fill(\""] {
            for (at, _) in code.match_indices(call) {
                if code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_' || c == '.') {
                    continue;
                }
                let s = &code[at + call.len()..];
                let s = &s[..s.find("\"").unwrap()];
                assert!(TEXT.iter().any(|x| x.0 == s), "no Indonesian for: {s}");
            }
        }
    }

    #[test]
    fn numbers_read_well() {
        let _english = in_language(false);
        assert_eq!((num(7), num(1234), num(1_234_567)), ("7".into(), "1,234".into(), "1,234,567".into()));
        assert_eq!((decimal(1.5), decimal(2.0), mb(3_463_932)), ("1.5".into(), "2".into(), "3.5 MB".into()));
    }
}
