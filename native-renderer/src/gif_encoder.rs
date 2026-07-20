use std::{
    borrow::Cow,
    env,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    process::{Command, Stdio},
    sync::mpsc::sync_channel,
    thread,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use fast_image_resize::{PixelType, Resizer, images::Image};
use gif::{DisposalMethod, Encoder, Frame, Repeat};
use quantette::{ImageBuf, PaletteSize, Pipeline, QuantizeMethod, deps::palette::Srgb};
use serde::Serialize;

use crate::{
    outer_cache::OuterFrameCache,
    raster::{RasterTelemetry, Renderer},
};

const PALETTE_COLORS: usize = 196;

#[derive(Clone, Debug, Default, Serialize)]
pub struct EncodeTelemetry {
    pub mode: String,
    pub quantizer: String,
    pub quantizer_parallel: bool,
    pub palette_colors: u16,
    pub frames: u64,
    pub total_ns: u64,
    pub gif_setup_ns: u64,
    pub outer_load_ns: u64,
    pub frame_handoff_copy_ns: u64,
    pub resize_source_copy_ns: u64,
    pub resize_ns: u64,
    pub pixel_pack_ns: u64,
    pub quantize_ns: u64,
    pub indexed_palette_copy_ns: u64,
    pub gif_write_ns: u64,
    pub global_palette_ns: u64,
    pub global_lut_ns: u64,
    pub global_index_ns: u64,
    pub delta_ns: u64,
    pub buffered_rgba_bytes: u64,
    pub unchanged_pixels: u64,
    pub gif_indexed_pixels: u64,
    pub cropped_pixels_saved: u64,
    pub codec_pipe_write_ns: u64,
    pub codec_wait_ns: u64,
    pub outer_cache_format: String,
    pub outer_cache_bytes: u64,
    pub codec_threads: u16,
    pub raster: RasterTelemetry,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameEncodeTelemetry {
    resize_source_copy_ns: u64,
    resize_ns: u64,
    pixel_pack_ns: u64,
    quantize_ns: u64,
    indexed_palette_copy_ns: u64,
    gif_write_ns: u64,
}

#[derive(Clone, Copy, Debug)]
enum QuantizerKind {
    Kmeans,
    Wu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GifMode {
    GlobalLut,
    Legacy,
}

impl QuantizerKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Kmeans => "kmeans",
            Self::Wu => "wu",
        }
    }

    fn method(self) -> QuantizeMethod {
        match self {
            Self::Kmeans => QuantizeMethod::kmeans(),
            Self::Wu => QuantizeMethod::Wu,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct QuantizerConfig {
    mode: GifMode,
    kind: QuantizerKind,
    parallel: bool,
    palette_colors: u16,
    sample_stride: usize,
}

impl QuantizerConfig {
    fn from_env() -> Result<Self> {
        let mode = match env::var("PJSK_GIF_MODE")
            .unwrap_or_else(|_| "global-lut".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "global-lut" | "global" => GifMode::GlobalLut,
            "legacy" => GifMode::Legacy,
            value => bail!("unsupported PJSK_GIF_MODE: {value}"),
        };
        let kind = match env::var("PJSK_GIF_QUANTIZER")
            .unwrap_or_else(|_| "kmeans".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "kmeans" => QuantizerKind::Kmeans,
            "wu" => QuantizerKind::Wu,
            value => bail!("unsupported PJSK_GIF_QUANTIZER: {value}"),
        };
        let parallel = matches!(
            env::var("PJSK_GIF_QUANTIZER_PARALLEL")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        let palette_colors = env::var("PJSK_GIF_PALETTE_COLORS")
            .ok()
            .map(|value| value.parse::<u16>())
            .transpose()
            .context("PJSK_GIF_PALETTE_COLORS must be an integer")?
            .unwrap_or(if mode == GifMode::GlobalLut {
                64
            } else {
                PALETTE_COLORS as u16
            });
        if !(2..=256).contains(&palette_colors) {
            bail!("PJSK_GIF_PALETTE_COLORS must be between 2 and 256");
        }
        let sample_stride = env::var("PJSK_GIF_GLOBAL_SAMPLE_STRIDE")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()
            .context("PJSK_GIF_GLOBAL_SAMPLE_STRIDE must be an integer")?
            .unwrap_or(16);
        if !(1..=64).contains(&sample_stride) {
            bail!("PJSK_GIF_GLOBAL_SAMPLE_STRIDE must be between 1 and 64");
        }
        Ok(Self {
            mode,
            kind,
            parallel,
            palette_colors,
            sample_stride,
        })
    }

    fn telemetry(self) -> EncodeTelemetry {
        EncodeTelemetry {
            mode: match self.mode {
                GifMode::GlobalLut => "global-lut".to_string(),
                GifMode::Legacy => "legacy".to_string(),
            },
            quantizer: if self.mode == GifMode::GlobalLut {
                "wu".to_string()
            } else {
                self.kind.as_str().to_string()
            },
            quantizer_parallel: self.parallel,
            palette_colors: self.palette_colors,
            ..EncodeTelemetry::default()
        }
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

impl EncodeTelemetry {
    fn add_raster(&mut self, value: RasterTelemetry) {
        self.raster.stencil_ns += value.stencil_ns;
        self.raster.triangle_prepare_ns += value.triangle_prepare_ns;
        self.raster.binning_ns += value.binning_ns;
        self.raster.raster_ns += value.raster_ns;
        self.raster.triangles += value.triangles;
        self.raster.bin_references += value.bin_references;
        self.raster.total_tiles += value.total_tiles;
        self.raster.non_empty_tiles += value.non_empty_tiles;
        self.raster.base_only_pixels += value.base_only_pixels;
        self.raster.bbox_candidate_pixels += value.bbox_candidate_pixels;
        self.raster.scanline_candidate_pixels += value.scanline_candidate_pixels;
        self.raster.covered_pixels += value.covered_pixels;
        self.raster.stencil_pass_pixels += value.stencil_pass_pixels;
        self.raster.depth_pass_pixels += value.depth_pass_pixels;
        self.raster.texture_samples += value.texture_samples;
        self.raster.alpha_pass_pixels += value.alpha_pass_pixels;
        self.raster.depth_write_pixels += value.depth_write_pixels;
    }

    fn add_frame_encode(&mut self, value: FrameEncodeTelemetry) {
        self.frames += 1;
        self.resize_source_copy_ns += value.resize_source_copy_ns;
        self.resize_ns += value.resize_ns;
        self.pixel_pack_ns += value.pixel_pack_ns;
        self.quantize_ns += value.quantize_ns;
        self.indexed_palette_copy_ns += value.indexed_palette_copy_ns;
        self.gif_write_ns += value.gif_write_ns;
    }

    fn merge_encode(&mut self, value: Self) {
        self.frames += value.frames;
        self.gif_setup_ns += value.gif_setup_ns;
        self.resize_source_copy_ns += value.resize_source_copy_ns;
        self.resize_ns += value.resize_ns;
        self.pixel_pack_ns += value.pixel_pack_ns;
        self.quantize_ns += value.quantize_ns;
        self.indexed_palette_copy_ns += value.indexed_palette_copy_ns;
        self.gif_write_ns += value.gif_write_ns;
    }
}

fn resize_rgba(
    rgba: &[u8],
    render_size: usize,
    output_size: usize,
    source: &mut Image<'static>,
    destination: &mut Image<'static>,
    resizer: &mut Resizer,
    telemetry: &mut EncodeTelemetry,
) -> Result<Vec<u8>> {
    if render_size == output_size {
        return Ok(rgba.to_vec());
    }
    let copy_started = Instant::now();
    source.buffer_mut().copy_from_slice(rgba);
    telemetry.resize_source_copy_ns += elapsed_ns(copy_started);
    let resize_started = Instant::now();
    resizer.resize(source, destination, None)?;
    telemetry.resize_ns += elapsed_ns(resize_started);
    Ok(destination.buffer().to_vec())
}

fn build_global_palette(
    frames: &[Vec<u8>],
    palette_colors: u16,
    sample_stride: usize,
) -> Vec<Srgb<u8>> {
    let sample_count = frames
        .iter()
        .map(|frame| frame.len() / 4)
        .sum::<usize>()
        .div_ceil(sample_stride);
    let mut samples = Vec::with_capacity(sample_count);
    let mut offset = 0usize;
    for frame in frames {
        for pixel in frame.chunks_exact(4) {
            if offset.is_multiple_of(sample_stride) {
                samples.push(Srgb::new(pixel[0], pixel[1], pixel[2]));
            }
            offset += 1;
        }
    }
    let image = ImageBuf::new(samples.len() as u32, 1, samples)
        .expect("sampled animation dimensions are valid");
    Pipeline::new()
        .palette_size(PaletteSize::try_from(palette_colors).expect("validated palette size"))
        .quantize_method(QuantizeMethod::Wu)
        .ditherer(None)
        .parallel(false)
        .input_image(image.as_ref())
        .output_srgb8_indexed_image()
        .palette()
        .to_vec()
}

fn build_rgb565_lut(palette: &[Srgb<u8>]) -> Vec<u8> {
    (0..=u16::MAX)
        .map(|packed| {
            let r = (((packed >> 11) & 0x1f) as i32 * 255 + 15) / 31;
            let g = (((packed >> 5) & 0x3f) as i32 * 255 + 31) / 63;
            let b = ((packed & 0x1f) as i32 * 255 + 15) / 31;
            let mut best_index = 0usize;
            let mut best_distance = i32::MAX;
            for (index, color) in palette.iter().enumerate() {
                let dr = r - color.red as i32;
                let dg = g - color.green as i32;
                let db = b - color.blue as i32;
                // Green carries most luminance detail; integer weights keep LUT generation cheap.
                let distance = 3 * dr * dr + 6 * dg * dg + 2 * db * db;
                if distance < best_distance {
                    best_distance = distance;
                    best_index = index;
                }
            }
            (best_index + 1) as u8
        })
        .collect()
}

#[inline]
fn rgb565(pixel: &[u8]) -> usize {
    (((pixel[0] as usize) >> 3) << 11)
        | (((pixel[1] as usize) >> 2) << 5)
        | ((pixel[2] as usize) >> 3)
}

fn frame_delay(frame: usize, fps: usize) -> u16 {
    let start = (frame * 100 + fps / 2) / fps;
    let end = ((frame + 1) * 100 + fps / 2) / fps;
    (end - start).max(1) as u16
}

#[allow(clippy::too_many_arguments)]
fn write_frame(
    encoder: &mut Encoder<BufWriter<File>>,
    rgba: &[u8],
    frame_index: usize,
    output_size: usize,
    fps: usize,
    source: &mut Image<'static>,
    destination: &mut Image<'static>,
    resizer: &mut Resizer,
    indexed: &mut [u8],
    quantizer: QuantizerConfig,
) -> Result<FrameEncodeTelemetry> {
    let mut telemetry = FrameEncodeTelemetry::default();
    let copy_started = Instant::now();
    source.buffer_mut().copy_from_slice(rgba);
    telemetry.resize_source_copy_ns = elapsed_ns(copy_started);
    let resize_started = Instant::now();
    resizer.resize(source, destination, None)?;
    telemetry.resize_ns = elapsed_ns(resize_started);
    let pixel_pack_started = Instant::now();
    let pixels = destination
        .buffer()
        .chunks_exact(4)
        .map(|pixel| Srgb::new(pixel[0], pixel[1], pixel[2]))
        .collect();
    telemetry.pixel_pack_ns = elapsed_ns(pixel_pack_started);
    let image = ImageBuf::new(output_size as u32, output_size as u32, pixels)
        .expect("output frame dimensions are valid");
    let quantize_started = Instant::now();
    let quantized = Pipeline::new()
        .palette_size(
            PaletteSize::try_from(quantizer.palette_colors).expect("validated palette size"),
        )
        .quantize_method(quantizer.kind.method())
        .ditherer(None)
        .parallel(quantizer.parallel)
        .input_image(image.as_ref())
        .output_srgb8_indexed_image();
    telemetry.quantize_ns = elapsed_ns(quantize_started);
    let indexed_copy_started = Instant::now();
    indexed.copy_from_slice(quantized.indices());
    let palette: Vec<u8> = quantized
        .palette()
        .iter()
        .flat_map(|color| [color.red, color.green, color.blue])
        .collect();
    telemetry.indexed_palette_copy_ns = elapsed_ns(indexed_copy_started);
    let frame = Frame {
        delay: frame_delay(frame_index, fps),
        width: output_size as u16,
        height: output_size as u16,
        palette: Some(palette),
        buffer: Cow::Borrowed(indexed),
        ..Frame::default()
    };
    let gif_write_started = Instant::now();
    encoder.write_frame(&frame)?;
    telemetry.gif_write_ns = elapsed_ns(gif_write_started);
    Ok(telemetry)
}

fn render_frame(
    renderer: &mut Renderer,
    frame: usize,
    frame_count: usize,
    render_size: usize,
    tilt_deg: f32,
    outer_cache: Option<&OuterFrameCache>,
) -> Result<(Vec<u8>, u64, u64, RasterTelemetry)> {
    let mut outer_load_ns = 0;
    if let Some(cache) = outer_cache {
        let outer_started = Instant::now();
        let base = cache.load(frame)?;
        outer_load_ns = elapsed_ns(outer_started);
        let output = renderer.render_with_base(
            frame,
            frame_count,
            render_size,
            tilt_deg,
            Some((&base.color, &base.depth)),
        );
        let copy_started = Instant::now();
        let rgba = output.to_vec();
        let copy_ns = elapsed_ns(copy_started);
        return Ok((rgba, outer_load_ns, copy_ns, renderer.last_telemetry()));
    }
    let output = renderer.render(frame, frame_count, render_size, tilt_deg);
    let copy_started = Instant::now();
    let rgba = output.to_vec();
    let copy_ns = elapsed_ns(copy_started);
    Ok((rgba, outer_load_ns, copy_ns, renderer.last_telemetry()))
}

#[allow(clippy::too_many_arguments)]
fn encode_x264(
    renderer: &mut Renderer,
    output: &Path,
    render_size: usize,
    output_size: usize,
    fps: usize,
    frame_count: usize,
    tilt_deg: f32,
    outer_cache: Option<&OuterFrameCache>,
) -> Result<EncodeTelemetry> {
    let total_started = Instant::now();
    let setup_started = Instant::now();
    let ffmpeg = env::var("PJSK_FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());
    let codec_threads = env::var("PJSK_X264_THREADS")
        .ok()
        .map(|value| value.parse::<u16>())
        .transpose()
        .context("PJSK_X264_THREADS must be an integer")?
        .unwrap_or(1);
    if !(1..=64).contains(&codec_threads) {
        bail!("PJSK_X264_THREADS must be between 1 and 64");
    }
    let codec_threads_arg = codec_threads.to_string();
    let mut child = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-video_size",
            &format!("{output_size}x{output_size}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "animation",
            "-threads",
            &codec_threads_arg,
            "-filter_threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
        ])
        .arg(output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("start x264 encoder via {ffmpeg}"))?;
    let mut input = child
        .stdin
        .take()
        .context("x264 encoder stdin unavailable")?;
    let mut telemetry = EncodeTelemetry {
        mode: "x264".to_string(),
        codec_threads,
        gif_setup_ns: elapsed_ns(setup_started),
        ..EncodeTelemetry::default()
    };
    let mut source = Image::new(render_size as u32, render_size as u32, PixelType::U8x4);
    let mut destination = Image::new(output_size as u32, output_size as u32, PixelType::U8x4);
    let mut resizer = Resizer::new();

    for frame_index in 0..frame_count {
        let (rgba, outer_load_ns, copy_ns, raster) = render_frame(
            renderer,
            frame_index,
            frame_count,
            render_size,
            tilt_deg,
            outer_cache,
        )?;
        telemetry.outer_load_ns += outer_load_ns;
        telemetry.frame_handoff_copy_ns += copy_ns;
        telemetry.add_raster(raster);
        let rgba = resize_rgba(
            &rgba,
            render_size,
            output_size,
            &mut source,
            &mut destination,
            &mut resizer,
            &mut telemetry,
        )?;
        let write_started = Instant::now();
        input
            .write_all(&rgba)
            .context("write RGBA frame to x264 encoder")?;
        telemetry.codec_pipe_write_ns += elapsed_ns(write_started);
        telemetry.frames += 1;
    }
    drop(input);
    let wait_started = Instant::now();
    let result = child.wait_with_output().context("wait for x264 encoder")?;
    telemetry.codec_wait_ns = elapsed_ns(wait_started);
    if !result.status.success() {
        bail!(
            "x264 encoder exited with {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr).trim()
        );
    }
    telemetry.total_ns = elapsed_ns(total_started);
    Ok(telemetry)
}

#[allow(clippy::too_many_arguments)]
fn write_global_frame(
    encoder: &mut Encoder<BufWriter<File>>,
    rgba: &[u8],
    frame_index: usize,
    output_size: usize,
    fps: usize,
    lut: &[u8],
    indexed: &mut [u8],
    previous: &mut [u8],
    delta: &mut Vec<u8>,
    telemetry: &mut EncodeTelemetry,
) -> Result<()> {
    let index_started = Instant::now();
    for (output, pixel) in indexed.iter_mut().zip(rgba.chunks_exact(4)) {
        *output = lut[rgb565(pixel)];
    }
    telemetry.global_index_ns += elapsed_ns(index_started);

    let pixel_count = output_size * output_size;
    let delta_started = Instant::now();
    if frame_index == 0 {
        delta.clear();
        delta.extend_from_slice(indexed);
    } else {
        delta.clear();
        delta.reserve(pixel_count);
        for (&current, &prior) in indexed.iter().zip(previous.iter()) {
            if current == prior {
                telemetry.unchanged_pixels += 1;
                delta.push(0);
            } else {
                delta.push(current);
            }
        }
    }
    telemetry.gif_indexed_pixels += delta.len() as u64;
    telemetry.delta_ns += elapsed_ns(delta_started);

    let frame = Frame {
        delay: frame_delay(frame_index, fps),
        width: output_size as u16,
        height: output_size as u16,
        transparent: Some(0),
        dispose: DisposalMethod::Keep,
        buffer: Cow::Borrowed(delta),
        ..Frame::default()
    };
    let write_started = Instant::now();
    encoder.write_frame(&frame)?;
    telemetry.gif_write_ns += elapsed_ns(write_started);
    telemetry.frames += 1;
    previous.copy_from_slice(indexed);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_global_lut(
    renderer: &mut Renderer,
    output: &Path,
    render_size: usize,
    output_size: usize,
    fps: usize,
    frame_count: usize,
    tilt_deg: f32,
    outer_cache: Option<&OuterFrameCache>,
    quantizer: QuantizerConfig,
) -> Result<EncodeTelemetry> {
    let total_started = Instant::now();
    let mut telemetry = quantizer.telemetry();
    let mut source = Image::new(render_size as u32, render_size as u32, PixelType::U8x4);
    let mut destination = Image::new(output_size as u32, output_size as u32, PixelType::U8x4);
    let mut resizer = Resizer::new();
    let (rgba, outer_load_ns, copy_ns, raster) =
        render_frame(renderer, 0, frame_count, render_size, tilt_deg, outer_cache)?;
    telemetry.outer_load_ns += outer_load_ns;
    telemetry.frame_handoff_copy_ns += copy_ns;
    telemetry.add_raster(raster);
    let first_frame = resize_rgba(
        &rgba,
        render_size,
        output_size,
        &mut source,
        &mut destination,
        &mut resizer,
        &mut telemetry,
    )?;
    telemetry.buffered_rgba_bytes = first_frame.len() as u64;

    let palette_started = Instant::now();
    let palette = build_global_palette(
        std::slice::from_ref(&first_frame),
        quantizer.palette_colors.min(255),
        quantizer.sample_stride,
    );
    telemetry.global_palette_ns = elapsed_ns(palette_started);

    let lut_started = Instant::now();
    let lut = build_rgb565_lut(&palette);
    telemetry.global_lut_ns = elapsed_ns(lut_started);
    let mut global_palette = Vec::with_capacity((palette.len() + 1) * 3);
    global_palette.extend_from_slice(&[0, 0, 0]);
    for color in &palette {
        global_palette.extend_from_slice(&[color.red, color.green, color.blue]);
    }

    let setup_started = Instant::now();
    let file = File::create(output).with_context(|| format!("create {}", output.display()))?;
    let mut encoder = Encoder::new(
        BufWriter::new(file),
        output_size as u16,
        output_size as u16,
        &global_palette,
    )?;
    encoder.set_repeat(Repeat::Infinite)?;
    telemetry.gif_setup_ns = elapsed_ns(setup_started);

    let pixel_count = output_size * output_size;
    let mut previous = vec![0u8; pixel_count];
    let mut indexed = vec![0u8; pixel_count];
    let mut delta = Vec::with_capacity(pixel_count);
    write_global_frame(
        &mut encoder,
        &first_frame,
        0,
        output_size,
        fps,
        &lut,
        &mut indexed,
        &mut previous,
        &mut delta,
        &mut telemetry,
    )?;
    for frame_index in 1..frame_count {
        let (rgba, outer_load_ns, copy_ns, raster) = render_frame(
            renderer,
            frame_index,
            frame_count,
            render_size,
            tilt_deg,
            outer_cache,
        )?;
        telemetry.outer_load_ns += outer_load_ns;
        telemetry.frame_handoff_copy_ns += copy_ns;
        telemetry.add_raster(raster);
        let rgba = resize_rgba(
            &rgba,
            render_size,
            output_size,
            &mut source,
            &mut destination,
            &mut resizer,
            &mut telemetry,
        )?;
        write_global_frame(
            &mut encoder,
            &rgba,
            frame_index,
            output_size,
            fps,
            &lut,
            &mut indexed,
            &mut previous,
            &mut delta,
            &mut telemetry,
        )?;
    }
    telemetry.total_ns = elapsed_ns(total_started);
    Ok(telemetry)
}

#[allow(clippy::too_many_arguments)]
fn encode_legacy(
    renderer: &mut Renderer,
    output: &Path,
    render_size: usize,
    output_size: usize,
    fps: usize,
    frame_count: usize,
    tilt_deg: f32,
    two_frame_pipeline: bool,
    outer_cache: Option<&OuterFrameCache>,
    quantizer: QuantizerConfig,
) -> Result<EncodeTelemetry> {
    let total_started = Instant::now();
    if two_frame_pipeline {
        let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(2);
        let output = output.to_path_buf();
        let encoding = thread::spawn(move || -> Result<EncodeTelemetry> {
            let setup_started = Instant::now();
            let file =
                File::create(&output).with_context(|| format!("create {}", output.display()))?;
            let mut encoder = Encoder::new(
                BufWriter::new(file),
                output_size as u16,
                output_size as u16,
                &[],
            )?;
            encoder.set_repeat(Repeat::Infinite)?;
            let mut source = Image::new(render_size as u32, render_size as u32, PixelType::U8x4);
            let mut destination =
                Image::new(output_size as u32, output_size as u32, PixelType::U8x4);
            let mut resizer = Resizer::new();
            let mut indexed = vec![0u8; output_size * output_size];
            let mut telemetry = EncodeTelemetry {
                gif_setup_ns: elapsed_ns(setup_started),
                ..quantizer.telemetry()
            };
            while let Ok((frame_index, rgba)) = receiver.recv() {
                let frame_telemetry = write_frame(
                    &mut encoder,
                    &rgba,
                    frame_index,
                    output_size,
                    fps,
                    &mut source,
                    &mut destination,
                    &mut resizer,
                    &mut indexed,
                    quantizer,
                )?;
                telemetry.add_frame_encode(frame_telemetry);
            }
            Ok(telemetry)
        });
        let mut telemetry = quantizer.telemetry();
        for frame_index in 0..frame_count {
            let (rgba, outer_load_ns, copy_ns, raster) = render_frame(
                renderer,
                frame_index,
                frame_count,
                render_size,
                tilt_deg,
                outer_cache,
            )?;
            telemetry.outer_load_ns += outer_load_ns;
            telemetry.frame_handoff_copy_ns += copy_ns;
            telemetry.add_raster(raster);
            sender
                .send((frame_index, rgba))
                .map_err(|_| anyhow::anyhow!("GIF encoder pipeline stopped"))?;
        }
        drop(sender);
        let encode_telemetry = encoding
            .join()
            .map_err(|_| anyhow::anyhow!("GIF encoder thread panicked"))??;
        telemetry.merge_encode(encode_telemetry);
        telemetry.total_ns = elapsed_ns(total_started);
        Ok(telemetry)
    } else {
        let setup_started = Instant::now();
        let file = File::create(output).with_context(|| format!("create {}", output.display()))?;
        let mut encoder = Encoder::new(
            BufWriter::new(file),
            output_size as u16,
            output_size as u16,
            &[],
        )?;
        encoder.set_repeat(Repeat::Infinite)?;
        let mut source = Image::new(render_size as u32, render_size as u32, PixelType::U8x4);
        let mut destination = Image::new(output_size as u32, output_size as u32, PixelType::U8x4);
        let mut resizer = Resizer::new();
        let mut indexed = vec![0u8; output_size * output_size];
        let mut telemetry = EncodeTelemetry {
            gif_setup_ns: elapsed_ns(setup_started),
            ..quantizer.telemetry()
        };
        for frame_index in 0..frame_count {
            let (rgba, outer_load_ns, copy_ns, raster) = render_frame(
                renderer,
                frame_index,
                frame_count,
                render_size,
                tilt_deg,
                outer_cache,
            )?;
            telemetry.outer_load_ns += outer_load_ns;
            telemetry.frame_handoff_copy_ns += copy_ns;
            telemetry.add_raster(raster);
            let frame_telemetry = write_frame(
                &mut encoder,
                &rgba,
                frame_index,
                output_size,
                fps,
                &mut source,
                &mut destination,
                &mut resizer,
                &mut indexed,
                quantizer,
            )?;
            telemetry.add_frame_encode(frame_telemetry);
        }
        telemetry.total_ns = elapsed_ns(total_started);
        Ok(telemetry)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode(
    renderer: &mut Renderer,
    output: &Path,
    render_size: usize,
    output_size: usize,
    fps: usize,
    frame_count: usize,
    tilt_deg: f32,
    two_frame_pipeline: bool,
    outer_cache: Option<&OuterFrameCache>,
) -> Result<EncodeTelemetry> {
    if output_size > u16::MAX as usize {
        bail!("animation dimensions exceed format limits");
    }
    let codec = env::var("PJSK_OUTPUT_CODEC")
        .unwrap_or_else(|_| "gif".to_string())
        .to_ascii_lowercase();
    let mut telemetry = if codec == "x264" || codec == "h264" || codec == "mp4" {
        encode_x264(
            renderer,
            output,
            render_size,
            output_size,
            fps,
            frame_count,
            tilt_deg,
            outer_cache,
        )?
    } else if codec != "gif" {
        bail!("unsupported PJSK_OUTPUT_CODEC: {codec}");
    } else {
        let quantizer = QuantizerConfig::from_env()?;
        match quantizer.mode {
            GifMode::GlobalLut => encode_global_lut(
                renderer,
                output,
                render_size,
                output_size,
                fps,
                frame_count,
                tilt_deg,
                outer_cache,
                quantizer,
            )?,
            GifMode::Legacy => encode_legacy(
                renderer,
                output,
                render_size,
                output_size,
                fps,
                frame_count,
                tilt_deg,
                two_frame_pipeline,
                outer_cache,
                quantizer,
            )?,
        }
    };
    if let Some(cache) = outer_cache {
        telemetry.outer_cache_format = cache.format().to_string();
        telemetry.outer_cache_bytes = cache.compressed_bytes();
    }
    Ok(telemetry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_delays_average_to_requested_rate() {
        assert_eq!(
            (0..150)
                .map(|frame| frame_delay(frame, 25) as usize)
                .sum::<usize>(),
            600
        );
    }
}
