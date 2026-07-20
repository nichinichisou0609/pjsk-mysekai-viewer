use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    mem::size_of,
    ops::Range,
    path::{Path, PathBuf},
    thread,
    time::UNIX_EPOCH,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use lz4_flex::block::{compress_prepend_size, decompress_size_prepended};
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};

use crate::raster::Renderer;

const CACHE_VERSION: u32 = 2;
const LEGACY_CACHE_VERSION: u32 = 1;
const PACK_MAGIC: &[u8; 8] = b"PJSKOF02";
const PACK_NAME: &str = "frames.rgba-depth.lz4pack";
const PACK_HEADER_LEN: usize = PACK_MAGIC.len() + size_of::<u32>();

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct CacheMetadata {
    version: u32,
    scene_identity: String,
    size: usize,
    frame_count: usize,
    tilt_deg: f32,
}

pub struct OuterFrame {
    pub color: Vec<u8>,
    pub depth: Vec<f32>,
}

pub struct OuterFrameCache {
    metadata: CacheMetadata,
    pack: Mmap,
    frame_ranges: Vec<Range<usize>>,
}

struct CacheLock(PathBuf);

struct TemporaryPack(PathBuf);

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

impl Drop for TemporaryPack {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn scene_identity(path: &Path) -> Result<String> {
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let metadata = fs::metadata(&path)
        .with_context(|| format!("read outer scene metadata {}", path.display()))?;
    let modified = metadata
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Ok(format!("{}:{}:{modified}", path.display(), metadata.len()))
}

fn legacy_frame_path(root: &Path, frame: usize) -> PathBuf {
    root.join(format!("frame-{frame:03}.rgba-depth.zst"))
}

fn pack_path(root: &Path) -> PathBuf {
    root.join(PACK_NAME)
}

fn metadata_path(root: &Path) -> PathBuf {
    root.join("metadata.json")
}

fn read_metadata(root: &Path) -> Option<CacheMetadata> {
    File::open(metadata_path(root))
        .ok()
        .and_then(|file| serde_json::from_reader(file).ok())
}

fn same_cache_identity(left: &CacheMetadata, right: &CacheMetadata) -> bool {
    left.scene_identity == right.scene_identity
        && left.size == right.size
        && left.frame_count == right.frame_count
        && left.tilt_deg == right.tilt_deg
}

fn legacy_cache_valid(root: &Path, expected: &CacheMetadata) -> bool {
    read_metadata(root).is_some_and(|metadata| {
        metadata.version == LEGACY_CACHE_VERSION
            && same_cache_identity(&metadata, expected)
            && (0..metadata.frame_count).all(|frame| {
                legacy_frame_path(root, frame)
                    .metadata()
                    .is_ok_and(|value| value.len() > 16)
            })
    })
}

fn scan_pack(pack: &[u8], expected_frames: usize) -> Result<Vec<Range<usize>>> {
    if pack.len() < PACK_HEADER_LEN || &pack[..PACK_MAGIC.len()] != PACK_MAGIC {
        bail!("outer frame pack has an invalid header");
    }
    let stored_frames = u32::from_le_bytes(
        pack[PACK_MAGIC.len()..PACK_HEADER_LEN]
            .try_into()
            .expect("four-byte frame count"),
    ) as usize;
    if stored_frames != expected_frames {
        bail!("outer frame pack has an invalid frame count");
    }
    let mut ranges = Vec::with_capacity(expected_frames);
    let mut offset = PACK_HEADER_LEN;
    for _ in 0..expected_frames {
        let length_end = offset
            .checked_add(size_of::<u32>())
            .context("outer pack offset overflow")?;
        let length_bytes = pack
            .get(offset..length_end)
            .context("outer frame pack has a truncated block header")?;
        let block_len =
            u32::from_le_bytes(length_bytes.try_into().expect("four-byte block length")) as usize;
        let block_end = length_end
            .checked_add(block_len)
            .context("outer pack block length overflow")?;
        if block_len < size_of::<u32>() || block_end > pack.len() {
            bail!("outer frame pack has an invalid block length");
        }
        ranges.push(length_end..block_end);
        offset = block_end;
    }
    if offset != pack.len() {
        bail!("outer frame pack has trailing data");
    }
    Ok(ranges)
}

fn write_pack<F>(root: &Path, metadata: &CacheMetadata, mut load_raw: F) -> Result<()>
where
    F: FnMut(usize) -> Result<Vec<u8>>,
{
    let expected_raw_len = metadata.size * metadata.size * 8;
    let temporary_pack = root.join(format!(".{PACK_NAME}-{}.tmp", std::process::id()));
    let _temporary_guard = TemporaryPack(temporary_pack.clone());
    let mut output = BufWriter::new(File::create(&temporary_pack)?);
    output.write_all(PACK_MAGIC)?;
    output.write_all(
        &u32::try_from(metadata.frame_count)
            .context("outer frame count exceeds pack format")?
            .to_le_bytes(),
    )?;
    for frame in 0..metadata.frame_count {
        let raw = load_raw(frame)?;
        if raw.len() != expected_raw_len {
            bail!("outer renderer returned an invalid frame buffer");
        }
        let compressed = compress_prepend_size(&raw);
        output.write_all(
            &u32::try_from(compressed.len())
                .context("compressed outer frame exceeds pack format")?
                .to_le_bytes(),
        )?;
        output.write_all(&compressed)?;
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);

    let final_pack = pack_path(root);
    let _ = fs::remove_file(&final_pack);
    fs::rename(&temporary_pack, &final_pack)?;
    let temporary_metadata = root.join(format!(".metadata-{}.tmp", std::process::id()));
    let metadata_file = File::create(&temporary_metadata)?;
    serde_json::to_writer(&metadata_file, metadata)?;
    metadata_file.sync_all()?;
    fs::rename(temporary_metadata, metadata_path(root))?;
    Ok(())
}

fn cleanup_legacy_frames(root: &Path, frame_count: usize) {
    for frame in 0..frame_count {
        let _ = fs::remove_file(legacy_frame_path(root, frame));
    }
}

impl OuterFrameCache {
    pub fn open(
        root: &Path,
        scene_path: &Path,
        size: usize,
        frame_count: usize,
        tilt_deg: f32,
    ) -> Result<Option<Self>> {
        let expected = CacheMetadata {
            version: CACHE_VERSION,
            scene_identity: scene_identity(scene_path)?,
            size,
            frame_count,
            tilt_deg,
        };
        Self::open_valid(root, &expected)
    }

    pub fn ensure(
        root: &Path,
        scene_path: &Path,
        renderer: &mut Renderer,
        size: usize,
        frame_count: usize,
        tilt_deg: f32,
        _compression_level: i32,
    ) -> Result<Self> {
        let expected = CacheMetadata {
            version: CACHE_VERSION,
            scene_identity: scene_identity(scene_path)?,
            size,
            frame_count,
            tilt_deg,
        };
        if let Some(cache) = Self::open_valid(root, &expected)? {
            return Ok(cache);
        }
        fs::create_dir_all(root)
            .with_context(|| format!("create outer cache {}", root.display()))?;
        let lock_path = root.join(".build-lock");
        let started = Instant::now();
        let _lock = loop {
            match fs::create_dir(&lock_path) {
                Ok(()) => break CacheLock(lock_path.clone()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Some(cache) = Self::open_valid(root, &expected)? {
                        return Ok(cache);
                    }
                    if started.elapsed() > Duration::from_secs(300) {
                        bail!("timed out waiting for outer frame cache lock");
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                Err(error) => return Err(error.into()),
            }
        };
        if let Some(cache) = Self::open_valid(root, &expected)? {
            return Ok(cache);
        }

        if legacy_cache_valid(root, &expected) {
            write_pack(root, &expected, |frame| {
                zstd::stream::decode_all(File::open(legacy_frame_path(root, frame))?)
                    .map_err(Into::into)
            })?;
            cleanup_legacy_frames(root, frame_count);
        } else {
            let expected_pixels = size * size;
            write_pack(root, &expected, |frame| {
                let color = renderer.render(frame, frame_count, size, tilt_deg).to_vec();
                let depth = renderer.depth();
                if color.len() != expected_pixels * 4 || depth.len() != expected_pixels {
                    bail!("outer renderer returned an invalid frame buffer");
                }
                let mut raw = Vec::with_capacity(expected_pixels * 8);
                raw.extend_from_slice(&color);
                for value in depth {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                Ok(raw)
            })?;
            cleanup_legacy_frames(root, frame_count);
        }
        Self::open_valid(root, &expected)?.context("outer frame cache validation failed")
    }

    fn open_valid(root: &Path, expected: &CacheMetadata) -> Result<Option<Self>> {
        let metadata = match read_metadata(root) {
            Some(value) if &value == expected => value,
            _ => return Ok(None),
        };
        let file = match File::open(pack_path(root)) {
            Ok(value) => value,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        // The pack is immutable after the matching metadata is published.
        let pack = unsafe { MmapOptions::new().map(&file)? };
        let frame_ranges = match scan_pack(&pack, metadata.frame_count) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        Ok(Some(Self {
            metadata,
            pack,
            frame_ranges,
        }))
    }

    pub fn load(&self, frame: usize) -> Result<OuterFrame> {
        let range = self
            .frame_ranges
            .get(frame)
            .context("outer cache frame index is out of range")?;
        let mut raw = decompress_size_prepended(&self.pack[range.clone()])?;
        let pixels = self.metadata.size * self.metadata.size;
        if raw.len() != pixels * 8 {
            bail!("outer cache frame has invalid decoded size");
        }
        let color_len = pixels * 4;
        let mut depth = Vec::with_capacity(pixels);
        for value in raw[color_len..].chunks_exact(4) {
            depth.push(f32::from_le_bytes(
                value.try_into().expect("four-byte depth"),
            ));
        }
        raw.truncate(color_len);
        Ok(OuterFrame { color: raw, depth })
    }

    pub fn format(&self) -> &'static str {
        "lz4-pack-v2"
    }

    pub fn compressed_bytes(&self) -> u64 {
        self.pack.len() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_frame_index_round_trips_lz4_blocks() {
        let frames = [vec![1u8; 64], (0..64).collect::<Vec<_>>()];
        let mut pack = Vec::new();
        pack.extend_from_slice(PACK_MAGIC);
        pack.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        for frame in &frames {
            let compressed = compress_prepend_size(frame);
            pack.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            pack.extend_from_slice(&compressed);
        }
        let ranges = scan_pack(&pack, frames.len()).unwrap();
        for (expected, range) in frames.iter().zip(ranges) {
            assert_eq!(decompress_size_prepended(&pack[range]).unwrap(), *expected);
        }
    }

    #[test]
    fn packed_frame_index_rejects_trailing_data() {
        let mut pack = Vec::from(PACK_MAGIC.as_slice());
        pack.extend_from_slice(&0u32.to_le_bytes());
        pack.push(0);
        assert!(scan_pack(&pack, 0).is_err());
    }
}
