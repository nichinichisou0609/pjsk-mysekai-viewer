mod gif_encoder;
mod image_encoder;
mod math;
mod outer_cache;
mod raster;
mod scene;

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use clap::{ArgAction, Parser};
use serde::{Deserialize, Serialize};

use crate::{outer_cache::OuterFrameCache, scene::Scene};

fn default_render_size() -> usize {
    720
}
fn default_output_size() -> usize {
    720
}
fn default_fps() -> usize {
    25
}
fn default_duration_ms() -> usize {
    6000
}
fn default_tilt_deg() -> f32 {
    50.0
}
fn default_two_frame_pipeline() -> bool {
    true
}
fn default_outer_compression_level() -> i32 {
    3
}
fn default_mode() -> String {
    "gif".to_string()
}
fn default_jpeg_quality() -> u8 {
    90
}

#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long)]
    worker: bool,
    #[arg(long, required_unless_present = "worker")]
    scene: Option<PathBuf>,
    #[arg(long, required_unless_present = "worker")]
    output: Option<PathBuf>,
    #[arg(long, default_value_t = default_render_size())]
    render_size: usize,
    #[arg(long, default_value_t = default_output_size())]
    output_size: usize,
    #[arg(long, default_value_t = default_fps())]
    fps: usize,
    #[arg(long, default_value_t = default_duration_ms())]
    duration_ms: usize,
    #[arg(long, default_value_t = default_tilt_deg())]
    tilt_deg: f32,
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    two_frame_pipeline: bool,
    #[arg(long)]
    outer_scene: Option<PathBuf>,
    #[arg(long)]
    outer_cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = default_outer_compression_level())]
    outer_compression_level: i32,
    #[arg(long, default_value = "gif")]
    mode: String,
    #[arg(long, default_value_t = default_jpeg_quality())]
    jpeg_quality: u8,
    #[arg(long)]
    prewarm_outer: bool,
    #[arg(long)]
    telemetry_json: Option<PathBuf>,
}

#[derive(Deserialize)]
struct RenderRequest {
    #[serde(default)]
    id: u64,
    scene: PathBuf,
    output: PathBuf,
    #[serde(default = "default_render_size")]
    render_size: usize,
    #[serde(default = "default_output_size")]
    output_size: usize,
    #[serde(default = "default_fps")]
    fps: usize,
    #[serde(default = "default_duration_ms")]
    duration_ms: usize,
    #[serde(default = "default_tilt_deg")]
    tilt_deg: f32,
    #[serde(default = "default_two_frame_pipeline")]
    two_frame_pipeline: bool,
    #[serde(default = "default_mode")]
    mode: String,
    #[serde(default = "default_jpeg_quality")]
    jpeg_quality: u8,
    #[serde(default)]
    outer_scene: Option<PathBuf>,
    #[serde(default)]
    outer_cache_dir: Option<PathBuf>,
    #[serde(default = "default_outer_compression_level")]
    outer_compression_level: i32,
    #[serde(default)]
    prewarm_outer: bool,
    #[serde(default)]
    telemetry_json: Option<PathBuf>,
}

#[derive(Serialize)]
struct WorkerResponse {
    id: u64,
    ok: bool,
    load_ms: u128,
    total_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    telemetry: Option<RunTelemetry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct RunTelemetry {
    frames: usize,
    scene_load_ns: u64,
    request_total_ns: u64,
    encode: gif_encoder::EncodeTelemetry,
}

struct CachedRenderer {
    scene_path: PathBuf,
    renderer: raster::Renderer,
}

#[derive(Default)]
struct RendererCache {
    user: Option<CachedRenderer>,
    outer: Option<CachedRenderer>,
}

fn validate(request: &RenderRequest) -> Result<()> {
    if !(256..=1920).contains(&request.render_size) {
        bail!("render-size is out of range");
    }
    if !(256..=3840).contains(&request.output_size) {
        bail!("output-size is out of range");
    }
    if !(10.0..=60.0).contains(&request.tilt_deg) {
        bail!("tilt-deg is out of range");
    }
    match request.mode.as_str() {
        "gif" => {
            if !(15..=60).contains(&request.fps) {
                bail!("fps is out of range");
            }
            if !(2000..=15000).contains(&request.duration_ms) {
                bail!("duration-ms is out of range");
            }
        }
        "jpeg" => {
            if request.render_size * 2 != request.output_size {
                bail!("jpeg output-size must be twice render-size");
            }
            if !(1..=100).contains(&request.jpeg_quality) {
                bail!("jpeg-quality is out of range");
            }
        }
        _ => bail!("unsupported render mode"),
    }
    if request.outer_scene.is_some() != request.outer_cache_dir.is_some() {
        bail!("outer-scene and outer-cache-dir must be provided together");
    }
    if !(-7..=22).contains(&request.outer_compression_level) {
        bail!("outer-compression-level is out of range");
    }
    Ok(())
}

fn temporary_path(output: &Path, extension: &str) -> Result<PathBuf> {
    let parent = output.parent().context("output has no parent")?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    Ok(parent.join(format!(
        ".{}.native-{}-{nonce}.{extension}",
        output
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("home.gif"),
        std::process::id(),
    )))
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn render_request(request: &RenderRequest, cache: &mut RendererCache) -> Result<RunTelemetry> {
    validate(request)?;
    let started = Instant::now();
    let scene_path = request
        .scene
        .canonicalize()
        .unwrap_or_else(|_| request.scene.clone());
    let mut scene_load_ns = 0;
    let frame_count = if request.mode == "jpeg" {
        4
    } else {
        (request.duration_ms * request.fps + 500) / 1000
    };
    let outer_cache = if let (Some(outer_scene), Some(outer_cache_dir)) =
        (&request.outer_scene, &request.outer_cache_dir)
    {
        let outer_scene = outer_scene
            .canonicalize()
            .unwrap_or_else(|_| outer_scene.clone());
        if let Some(value) = OuterFrameCache::open(
            outer_cache_dir,
            &outer_scene,
            request.render_size,
            frame_count,
            request.tilt_deg,
        )? {
            Some(value)
        } else {
            if cache
                .outer
                .as_ref()
                .is_none_or(|cached| cached.scene_path != outer_scene)
            {
                let load_started = Instant::now();
                let scene = Scene::load(&outer_scene)?;
                cache.outer = Some(CachedRenderer {
                    scene_path: outer_scene.clone(),
                    renderer: raster::Renderer::new(scene),
                });
                scene_load_ns += elapsed_ns(load_started);
            }
            Some(OuterFrameCache::ensure(
                outer_cache_dir,
                &outer_scene,
                &mut cache
                    .outer
                    .as_mut()
                    .context("outer renderer unavailable")?
                    .renderer,
                request.render_size,
                frame_count,
                request.tilt_deg,
                request.outer_compression_level,
            )?)
        }
    } else {
        None
    };
    if request.prewarm_outer {
        if outer_cache.is_none() {
            bail!("prewarm-outer requires an outer scene and cache directory");
        }
        return Ok(RunTelemetry {
            frames: frame_count,
            scene_load_ns,
            request_total_ns: elapsed_ns(started),
            encode: gif_encoder::EncodeTelemetry::default(),
        });
    }
    if cache
        .user
        .as_ref()
        .is_none_or(|cached| cached.scene_path != scene_path)
    {
        let load_started = Instant::now();
        let scene = Scene::load(&scene_path)?;
        cache.user = Some(CachedRenderer {
            scene_path: scene_path.clone(),
            renderer: raster::Renderer::new(scene),
        });
        scene_load_ns += elapsed_ns(load_started);
    }
    let renderer = &mut cache
        .user
        .as_mut()
        .context("renderer cache unavailable")?
        .renderer;
    let parent = request.output.parent().context("output has no parent")?;
    fs::create_dir_all(parent)?;
    let extension = if request.mode == "jpeg" { "jpg" } else { "gif" };
    let temporary = temporary_path(&request.output, extension)?;
    let encode = if request.mode == "jpeg" {
        let encode_started = Instant::now();
        let result = image_encoder::encode(
            renderer,
            &temporary,
            request.render_size,
            request.output_size,
            request.tilt_deg,
            request.jpeg_quality,
            outer_cache.as_ref(),
        );
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
        let mut telemetry = gif_encoder::EncodeTelemetry {
            mode: "jpeg".to_string(),
            frames: frame_count as u64,
            total_ns: elapsed_ns(encode_started),
            ..gif_encoder::EncodeTelemetry::default()
        };
        if let Some(cache) = outer_cache.as_ref() {
            telemetry.outer_cache_format = cache.format().to_string();
            telemetry.outer_cache_bytes = cache.compressed_bytes();
        }
        telemetry
    } else {
        match gif_encoder::encode(
            renderer,
            &temporary,
            request.render_size,
            request.output_size,
            request.fps,
            frame_count,
            request.tilt_deg,
            request.two_frame_pipeline,
            outer_cache.as_ref(),
        ) {
            Ok(value) => value,
            Err(error) => {
                let _ = fs::remove_file(&temporary);
                return Err(error);
            }
        }
    };
    fs::rename(&temporary, &request.output)?;
    Ok(RunTelemetry {
        frames: frame_count,
        scene_load_ns,
        request_total_ns: elapsed_ns(started),
        encode,
    })
}

fn run_worker() -> Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut cache = RendererCache::default();
    for line in BufReader::new(stdin.lock()).lines() {
        let line = line?;
        let parsed = serde_json::from_str::<RenderRequest>(&line);
        let response = match parsed {
            Ok(request) => match render_request(&request, &mut cache) {
                Ok(telemetry) => {
                    if let Some(path) = &request.telemetry_json {
                        if let Some(parent) = path.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        serde_json::to_writer_pretty(fs::File::create(path)?, &telemetry)?;
                    }
                    WorkerResponse {
                        id: request.id,
                        ok: true,
                        load_ms: (telemetry.scene_load_ns / 1_000_000) as u128,
                        total_ms: (telemetry.request_total_ns / 1_000_000) as u128,
                        telemetry: Some(telemetry),
                        error: None,
                    }
                }
                Err(error) => WorkerResponse {
                    id: request.id,
                    ok: false,
                    load_ms: 0,
                    total_ms: 0,
                    telemetry: None,
                    error: Some(format!("{error:#}")),
                },
            },
            Err(error) => WorkerResponse {
                id: 0,
                ok: false,
                load_ms: 0,
                total_ms: 0,
                telemetry: None,
                error: Some(error.to_string()),
            },
        };
        serde_json::to_writer(&mut stdout, &response)?;
        writeln!(stdout)?;
        stdout.flush()?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("native-renderer: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    if args.worker {
        return run_worker();
    }
    let request = RenderRequest {
        id: 0,
        scene: args.scene.context("scene is required")?,
        output: args.output.context("output is required")?,
        render_size: args.render_size,
        output_size: args.output_size,
        fps: args.fps,
        duration_ms: args.duration_ms,
        tilt_deg: args.tilt_deg,
        two_frame_pipeline: args.two_frame_pipeline,
        outer_scene: args.outer_scene,
        outer_cache_dir: args.outer_cache_dir,
        outer_compression_level: args.outer_compression_level,
        mode: args.mode,
        jpeg_quality: args.jpeg_quality,
        prewarm_outer: args.prewarm_outer,
        telemetry_json: args.telemetry_json,
    };
    let mut cache = RendererCache::default();
    let frame_count = if request.mode == "jpeg" {
        4
    } else {
        (request.duration_ms * request.fps + 500) / 1000
    };
    let telemetry = render_request(&request, &mut cache)?;
    if let Some(path) = &request.telemetry_json {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        serde_json::to_writer_pretty(fs::File::create(path)?, &telemetry)?;
    }
    let load_ms = telemetry.scene_load_ns / 1_000_000;
    let total_ms = telemetry.request_total_ns / 1_000_000;
    eprintln!("native-renderer: frames={frame_count} load_ms={load_ms} total_ms={total_ms}");
    Ok(())
}
