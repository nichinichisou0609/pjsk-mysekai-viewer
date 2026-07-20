use std::{
    fs::{self, File},
    io::{Cursor, Write},
    path::{Path, PathBuf},
    thread,
    time::UNIX_EPOCH,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::raster::Renderer;

const CACHE_VERSION: u32 = 1;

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
    root: PathBuf,
    metadata: CacheMetadata,
}

struct CacheLock(PathBuf);

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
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

fn frame_path(root: &Path, frame: usize) -> PathBuf {
    root.join(format!("frame-{frame:03}.rgba-depth.zst"))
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
        compression_level: i32,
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
        for entry in fs::read_dir(root)? {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.starts_with("frame-") || value.starts_with(".frame-"))
            {
                let _ = fs::remove_file(path);
            }
        }
        let expected_pixels = size * size;
        let mut raw = Vec::with_capacity(expected_pixels * 8);
        for frame in 0..frame_count {
            let color = renderer.render(frame, frame_count, size, tilt_deg).to_vec();
            let depth = renderer.depth();
            if color.len() != expected_pixels * 4 || depth.len() != expected_pixels {
                bail!("outer renderer returned an invalid frame buffer");
            }
            raw.clear();
            raw.extend_from_slice(&color);
            for value in depth {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            let encoded = zstd::stream::encode_all(Cursor::new(&raw), compression_level)?;
            let final_path = frame_path(root, frame);
            let temporary = root.join(format!(".frame-{frame:03}-{}.tmp", std::process::id()));
            File::create(&temporary)?.write_all(&encoded)?;
            fs::rename(&temporary, &final_path)?;
        }
        let metadata_path = root.join("metadata.json");
        let temporary = root.join(format!(".metadata-{}.tmp", std::process::id()));
        serde_json::to_writer(File::create(&temporary)?, &expected)?;
        fs::rename(temporary, metadata_path)?;
        Self::open_valid(root, &expected)?.context("outer frame cache validation failed")
    }

    fn open_valid(root: &Path, expected: &CacheMetadata) -> Result<Option<Self>> {
        let metadata_path = root.join("metadata.json");
        let metadata: CacheMetadata = match File::open(&metadata_path)
            .ok()
            .and_then(|file| serde_json::from_reader(file).ok())
        {
            Some(value) => value,
            None => return Ok(None),
        };
        if &metadata != expected {
            return Ok(None);
        }
        if !(0..metadata.frame_count).all(|frame| {
            frame_path(root, frame)
                .metadata()
                .is_ok_and(|value| value.len() > 16)
        }) {
            return Ok(None);
        }
        Ok(Some(Self {
            root: root.to_path_buf(),
            metadata,
        }))
    }

    pub fn load(&self, frame: usize) -> Result<OuterFrame> {
        if frame >= self.metadata.frame_count {
            bail!("outer cache frame index is out of range");
        }
        let raw = zstd::stream::decode_all(File::open(frame_path(&self.root, frame))?)?;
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
        Ok(OuterFrame {
            color: raw[..color_len].to_vec(),
            depth,
        })
    }
}
