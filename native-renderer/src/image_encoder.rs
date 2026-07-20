use std::{fs::File, io::BufWriter, path::Path};

use anyhow::{Context, Result, bail};
use image::{ExtendedColorType, RgbaImage, codecs::jpeg::JpegEncoder};

use crate::{outer_cache::OuterFrameCache, raster::Renderer};

/// Render four fixed azimuths and write a single 2x2 JPEG contact sheet.
pub fn encode(
    renderer: &mut Renderer,
    output: &Path,
    render_size: usize,
    output_size: usize,
    tilt_deg: f32,
    quality: u8,
    outer_cache: Option<&OuterFrameCache>,
) -> Result<()> {
    if output_size != render_size * 2 {
        bail!("JPEG output must be twice the direction image size");
    }
    let mut sheet = RgbaImage::new(output_size as u32, output_size as u32);
    for direction in 0..4usize {
        let rgba = if let Some(cache) = outer_cache {
            let base = cache.load(direction)?;
            renderer
                .render_with_base(
                    direction,
                    4,
                    render_size,
                    tilt_deg,
                    Some((&base.color, &base.depth)),
                )
                .to_vec()
        } else {
            renderer
                .render(direction, 4, render_size, tilt_deg)
                .to_vec()
        };
        let direction_image = RgbaImage::from_raw(
            render_size as u32,
            render_size as u32,
            rgba,
        )
        .context("renderer returned an invalid direction image")?;
        let offset_x = (direction % 2 * render_size) as u32;
        let offset_y = (direction / 2 * render_size) as u32;
        for y in 0..render_size {
            let src_start = y * render_size * 4;
            let src_end = src_start + render_size * 4;
            let dst_start = ((offset_y as usize + y) * output_size + offset_x as usize) * 4;
            let dst_end = dst_start + render_size * 4;
            sheet.as_mut()[dst_start..dst_end]
                .copy_from_slice(&direction_image.as_raw()[src_start..src_end]);
        }
    }

    let mut rgb = Vec::with_capacity(output_size * output_size * 3);
    for pixel in sheet.as_raw().chunks_exact(4) {
        rgb.extend_from_slice(&pixel[..3]);
    }
    let file = File::create(output).with_context(|| format!("create {}", output.display()))?;
    let mut encoder = JpegEncoder::new_with_quality(BufWriter::new(file), quality);
    encoder.encode(
        &rgb,
        output_size as u32,
        output_size as u32,
        ExtendedColorType::Rgb8,
    )?;
    Ok(())
}
