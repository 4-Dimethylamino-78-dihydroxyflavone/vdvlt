//! The model weights: where they live, how they are fetched, and how the
//! engine's weight file is made from the published checkpoint.
//!
//! The checkpoint is NVIDIA's `model.safetensors` (all f32). The engine reads
//! `weights.dvlt`: the same tensors in the order its loader walks them, the
//! transformer path shortened to bf16 and the precision-sensitive parts kept
//! as f32. Making one from the other is a plain file transformation.

use crate::json::{self, Json};
use crate::fetch::{self, Item};
use crate::{fsx, sha256};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const FILE: &str = "weights.dvlt";
/// The checkpoint this version knows how to convert.
const CHECKPOINT: Item = Item {
    what: "the DVLT model weights",
    name: "dvlt-model.safetensors",
    url: "https://huggingface.co/nvidia/dvlt/resolve/c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846/model.safetensors",
    bytes: 468_367_852,
    sha256: "87aac651e77e381eea02c40c14985d196edfb0d4a1c2d4197acb50ef18776eb5",
    licence: TERMS,
};
const LICENSE: Item = Item {
    what: "the licence they come under",
    name: "DVLT-LICENSE.txt",
    url: "https://huggingface.co/nvidia/dvlt/resolve/c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846/LICENSE.txt",
    bytes: 4030,
    sha256: "8fde71081c70cc069956bc84b374fe2fa6a852379572d2d9a82d6493403ebd5b",
    licence: TERMS,
};
/// What every conversion of it comes to, to know a copy by. Not published.
const MADE: Item = Item {
    what: "the DVLT model weights",
    name: FILE,
    url: "",
    bytes: 252_925_929,
    sha256: "ace3f89708689e3bb2d4677d1ef444153bda939957d1f872230d365f29c61ebb",
    licence: TERMS,
};
const TERMS: &str = "NVIDIA's licence: non-commercial, research and evaluation only";
pub const ABOUT: &str = "468 MB from huggingface.co/nvidia/dvlt, NVIDIA licence: non-commercial, research and evaluation only";

/// Round an f32 to bf16 (its top 16 bits), to nearest, ties to even.
fn bf16(bits: u32) -> u16 {
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// Tensors the engine keeps in full precision.
fn keeps_f32(n: &str) -> bool {
    n.ends_with("pos_embed")
        || n.contains("depth_scale.")
        || n.starts_with("ray_decoder.head.")
        || n.starts_with("camera_head.fc_pose.")
        || n.starts_with("depth_decoder.upsample_blocks.")
        || n.starts_with("depth_decoder.output_block.")
}

/// Every tensor, in the order the engine's loader reads them.
fn order() -> Vec<String> {
    const ATTN: [&str; 10] = [
        "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.q_norm.weight", "attn.q_norm.bias", "attn.k_norm.weight",
        "attn.k_norm.bias", "attn.proj.weight", "attn.proj.bias",
    ];
    const MLP: [&str; 6] = ["norm2.weight", "norm2.bias", "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias"];
    let mut o: Vec<String> = Vec::new();
    let mut add = |prefix: &str, names: &[&str]| o.extend(names.iter().map(|n| format!("{prefix}{n}")));

    let e = "patch_embed_encoder.";
    add(e, &["patch_embed.proj.weight", "patch_embed.proj.bias", "cls_token", "pos_embed", "register_tokens"]);
    for i in 0..12 {
        let p = format!("{e}blocks.{i}.");
        add(&p, &["norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias", "ls1.gamma"]);
        add(&p, &MLP);
        add(&p, &["ls2.gamma"]);
    }
    add("", &["camera_token", "register_token"]);

    for p in ["recurrent_blocks.0.frame_attn.", "recurrent_blocks.0.global_attn."] {
        add(p, &ATTN);
        add(p, &["ls1.gamma"]);
        add(p, &MLP);
        add(p, &["ls2.gamma", "depth_scale.proj.0.weight", "depth_scale.proj.0.bias", "depth_scale.proj.2.weight", "depth_scale.proj.2.bias"]);
    }

    for dec in ["ray_decoder.", "depth_decoder."] {
        add(dec, &["proj_in.weight", "proj_in.bias"]);
        for i in 0..2 {
            let p = format!("{dec}blocks.{i}.");
            add(&p, &ATTN);
            add(&p, &MLP);
        }
        add(dec, &["norm.weight", "norm.bias"]);
        if dec == "ray_decoder." {
            add(dec, &["head.weight", "head.bias"]);
        }
    }
    for s in 0..3 {
        let up = format!("depth_decoder.upsample_blocks.{s}.");
        add(&up, &["0.0.weight", "0.0.bias", "0.1.weight", "0.1.bias"]);
        for r in [1, 2] {
            add(&format!("{up}{r}.layers."), &["0.weight", "0.bias", "2.weight", "2.bias", "3.weight", "3.bias", "5.weight", "5.bias"]);
        }
    }
    add("depth_decoder.output_block.", &["0.weight", "0.bias", "2.weight", "2.bias"]);
    add("camera_head.", &["mlp.0.weight", "mlp.0.bias", "mlp.1.weight", "mlp.1.bias", "mlp.3.weight", "mlp.3.bias", "fc_pose.weight", "fc_pose.bias"]);
    o
}

/// Make the engine's weight file from a checkpoint. Returns the tensor count.
pub fn convert(src: &Path, dst: &Path) -> Result<usize, String> {
    let bad = |what: &str| format!("{}: {what}", src.display());
    let mut f = std::fs::File::open(src).map_err(|e| bad(&format!("cannot open: {e}")))?;
    let size = f.metadata().map_err(|e| bad(&e.to_string()))?.len();
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|_| bad("too short to be a safetensors file"))?;
    let hlen = u64::from_le_bytes(len);
    // The header of this checkpoint is tens of kilobytes; a length in the
    // gigabytes is a different kind of file.
    if hlen > 64 << 20 || 8 + hlen > size {
        return Err(bad("not a safetensors file (bad header length)"));
    }
    let mut head = vec![0u8; hlen as usize];
    f.read_exact(&mut head).map_err(|e| bad(&format!("read failed: {e}")))?;
    let doc = json::parse(std::str::from_utf8(&head).map_err(|_| bad("header is not text"))?).map_err(|e| bad(&e))?;
    let data = 8 + hlen;

    // Find every tensor before writing a byte.
    let (mut spans, mut missing) = (Vec::new(), Vec::new());
    for name in order() {
        let Some(t) = doc.get(&name) else {
            missing.push(name);
            continue;
        };
        let off = t.get("data_offsets").and_then(|o| o.nums(2)).ok_or_else(|| bad(&format!("{name}: no data_offsets")))?;
        let (b, e) = (off[0] as u64, off[1] as u64);
        if t.get("dtype") != Some(&Json::Str("F32".into())) || off[0] < 0.0 || e < b || (e - b) % 4 != 0 || data + e > size {
            return Err(bad(&format!("{name}: not an f32 tensor inside the file (truncated download?)")));
        }
        spans.push((keeps_f32(&name), data + b, (e - b) / 4));
    }
    if !missing.is_empty() {
        return Err(bad(&format!("not the DVLT checkpoint this version converts: {} tensors missing, the first is {}", missing.len(), missing[0])));
    }

    fsx::write_atomic(dst, |w| {
        w.write_all(b"DVL1")?;
        w.write_all(&(spans.len() as u32).to_le_bytes())?;
        let mut buf = vec![0u8; 1 << 20];
        for (keep, at, n) in &spans {
            w.write_all(&[u8::from(!*keep)])?;
            w.write_all(&n.to_le_bytes())?;
            f.seek(SeekFrom::Start(*at))?;
            let mut left = n * 4;
            while left > 0 {
                let take = left.min(buf.len() as u64) as usize;
                f.read_exact(&mut buf[..take])?;
                if *keep {
                    w.write_all(&buf[..take])?;
                } else {
                    // Four bytes in, two out, in place.
                    for i in 0..take / 4 {
                        let v = bf16(u32::from_le_bytes([buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]])).to_le_bytes();
                        buf[2 * i] = v[0];
                        buf[2 * i + 1] = v[1];
                    }
                    w.write_all(&buf[..take / 2])?;
                }
                left -= take as u64;
            }
        }
        Ok(())
    })?;
    Ok(spans.len())
}

/// `item` from where VDVLT_FETCH_URL says, if it does: the address of a
/// mirror, or of a folder (file://), that has the files as NVIDIA names them.
fn from_mirror(item: Item) -> Item {
    match std::env::var("VDVLT_FETCH_URL").ok().filter(|v| !v.is_empty()) {
        // Leaked: an Item is made of constants, and this happens twice a run at most.
        Some(m) => Item { url: Box::leak(format!("{}/{}", m.trim_end_matches('/'), item.url.rsplit('/').next().unwrap_or_default()).into_boxed_str()), ..item },
        None => item,
    }
}

/// What to do about weights that are not here while nothing may be downloaded.
pub fn by_hand() -> String {
    format!(
        "the model weights are not here (looked for {FILE} in {}) and downloading is turned off (--no-fetch or V_NO_FETCH). By hand: download {} and run vdvlt --convert <that file>",
        fetch::list(&fetch::model_homes()),
        CHECKPOINT.url
    )
}

/// The same tensors take the same room whatever is in them: a file of another
/// length was cut short on its way here.
fn whole(p: &Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == MADE.bytes)
}

/// What --fetch does with the weights: they end up beside the executable when
/// that folder can be written to, copied from where this machine has them
/// (`found`, or the user's cache), else made from the checkpoint.
pub fn gather(found: Option<&Path>) -> Result<PathBuf, String> {
    let homes = fetch::model_homes();
    let to = fetch::writable(&homes)?;
    if whole(&to.join(FILE)) {
        return Ok(to.join(FILE));
    }
    for from in found.and_then(Path::parent).map(Path::to_path_buf).into_iter().chain(homes).filter(|d| *d != to) {
        if fetch::good(&MADE, &from.join(FILE)) {
            let homes = [to, from];
            // The licence goes wherever they go; without it they still work.
            if let Err(e) = fetch::gather(&from_mirror(LICENSE), &homes) {
                say!("{} is not beside the weights: {}", LICENSE.name, e.lines().next().unwrap_or_default());
            }
            return fetch::gather(&MADE, &homes);
        }
    }
    fetch(true)
}

/// Download the checkpoint and make the weights from it. Returns their path.
/// `asked_for`: by name or with --yes, so nobody is asked again.
pub fn fetch(asked_for: bool) -> Result<PathBuf, String> {
    let homes = fetch::model_homes();
    if !fetch::allowed() {
        return Err(by_hand());
    }
    let home = fetch::writable(&homes)?;
    let dst = home.join(FILE);
    let (checkpoint, licence) = (from_mirror(CHECKPOINT), from_mirror(LICENSE));
    let kept = home.join(CHECKPOINT.name);
    let here = kept.is_file();
    if !here {
        fetch::consent(&[checkpoint, licence], &home, asked_for)?;
    }
    // Two runs at once: one makes the file, the other waits and finds it.
    // The system lets go of the lock however a run ends.
    let path = home.join(format!(".{FILE}.lock"));
    let lock = std::fs::File::options().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if lock.try_lock().is_err() {
        say!("another run is fetching the weights: waiting for it");
        lock.lock().map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let make = || -> Result<(), String> {
        if whole(&dst) {
            return Ok(());
        }
        fetch::get(&licence, &home)?;
        // One that was there already was checked by the run that fetched it, or by nobody.
        if here && sha256::of_file(&kept)? != CHECKPOINT.sha256 {
            return Err(format!("{} is not the checkpoint this version converts: remove it and run again", kept.display()));
        }
        fetch::get(&checkpoint, &home)?;
        say!("converting");
        let n = convert(&kept, &dst)?;
        let _ = std::fs::remove_file(&kept); // 468 MB the engine never reads
        say!("wrote {} ({n} tensors); the licence is beside it in {}", dst.display(), LICENSE.name);
        Ok(())
    };
    let made = make();
    drop(lock);
    let _ = std::fs::remove_file(&path);
    made.map(|_| dst)
}

/// Make the weights from a checkpoint already on disk.
pub fn convert_local(src: &Path) -> Result<PathBuf, String> {
    let dst = fetch::writable(&fetch::model_homes())?.join(FILE);
    if sha256::of_file(src)? != CHECKPOINT.sha256 {
        say!("note: {} is not the checkpoint this version was written for; converting anyway", src.display());
    }
    let n = convert(src, &dst)?;
    say!("wrote {} ({n} tensors)", dst.display());
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0f32.to_bits()), 0x3F80);
        assert_eq!(bf16(0x3F80_7FFF), 0x3F80); // below half: down
        assert_eq!(bf16(0x3F80_8000), 0x3F80); // exactly half, even: stays
        assert_eq!(bf16(0x3F81_8000), 0x3F82); // exactly half, odd: up to even
        assert_eq!(bf16(0x3F80_8001), 0x3F81); // above half: up
        assert_eq!(bf16((-2.5f32).to_bits()), 0xC020);
    }

    #[test]
    fn the_tensor_list_is_the_loaders() {
        let o = order();
        assert_eq!(o.len(), 365);
        assert_eq!(o[0], "patch_embed_encoder.patch_embed.proj.weight");
        assert_eq!(o[o.len() - 1], "camera_head.fc_pose.bias");
        assert_eq!(o.iter().filter(|n| keeps_f32(n)).count(), 77);
        let mut sorted = o.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), o.len(), "no tensor is listed twice");
    }

    /// A small made-up checkpoint through the whole conversion.
    #[test]
    fn converts_a_checkpoint_and_refuses_what_is_not_one() {
        let d = fsx::test_dir("weights");
        let names = order();
        // Two f32 values per tensor, stored in reverse order to prove that
        // the output follows the loader's order and not the file's.
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        for (i, n) in names.iter().enumerate() {
            let at = (names.len() - 1 - i) * 8;
            header.push_str(&format!(",{}:{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[{at},{}]}}", json::quote(n), at + 8));
        }
        header.push('}');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        for i in (0..names.len()).rev() {
            file.extend_from_slice(&(i as f32).to_le_bytes());
            file.extend_from_slice(&(-0.5f32).to_le_bytes());
        }
        let (src, dst) = (d.join("model.safetensors"), d.join("weights.dvlt"));
        std::fs::write(&src, &file).unwrap();
        assert_eq!(convert(&src, &dst).unwrap(), names.len());

        let out = std::fs::read(&dst).unwrap();
        assert_eq!(&out[..8], [b"DVL1".as_slice(), &(names.len() as u32).to_le_bytes()].concat());
        let mut at = 8;
        for (i, n) in names.iter().enumerate() {
            let keep = keeps_f32(n);
            assert_eq!((out[at], &out[at + 1..at + 9]), (u8::from(!keep), 2u64.to_le_bytes().as_slice()), "{n}");
            at += 9;
            if keep {
                assert_eq!(out[at..at + 4], (i as f32).to_le_bytes());
                at += 8;
            } else {
                assert_eq!(out[at..at + 2], bf16((i as f32).to_bits()).to_le_bytes());
                at += 4;
            }
        }
        assert_eq!(at, out.len());

        // Cut short, not a checkpoint at all, and a checkpoint of something else.
        std::fs::write(&src, &file[..file.len() - 9]).unwrap();
        assert!(convert(&src, &dst).unwrap_err().contains("truncated"));
        std::fs::write(&src, b"GIF89a, definitely").unwrap();
        assert!(convert(&src, &dst).is_err());
        let other = "{\"some.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        let mut f2 = (other.len() as u64).to_le_bytes().to_vec();
        f2.extend_from_slice(other.as_bytes());
        f2.extend_from_slice(&[0; 4]);
        std::fs::write(&src, f2).unwrap();
        assert!(convert(&src, &dst).unwrap_err().contains("tensors missing"));
        // A failed conversion leaves the good file from before in place.
        assert_eq!(std::fs::read(&dst).unwrap(), out);
        let _ = std::fs::remove_dir_all(d);
    }
}
