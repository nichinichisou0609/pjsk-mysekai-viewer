use std::{borrow::Cow, fs::File, io::BufWriter, path::Path, sync::mpsc::sync_channel, thread};

use anyhow::{Context, Result, bail};
use fast_image_resize::{PixelType, Resizer, images::Image};
use gif::{Encoder, Frame, Repeat};
use quantette::{ImageBuf, PaletteSize, Pipeline, QuantizeMethod, deps::palette::Srgb};

use crate::{outer_cache::OuterFrameCache, raster::Renderer};

const PALETTE_COLORS: usize = 196;

fn frame_delay(frame: usize, fps: usize) -> u16 {
    let start = (frame * 100 + fps / 2) / fps;
    let end = ((frame + 1) * 100 + fps / 2) / fps;
    (end - start).max(1) as u16
}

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
) -> Result<()> {
    source.buffer_mut().copy_from_slice(rgba);
    resizer.resize(source, destination, None)?;
    let pixels = destination
        .buffer()
        .chunks_exact(4)
        .map(|pixel| Srgb::new(pixel[0], pixel[1], pixel[2]))
        .collect();
    let image = ImageBuf::new(output_size as u32, output_size as u32, pixels)
        .expect("output frame dimensions are valid");
    let quantized = Pipeline::new()
        .palette_size(PaletteSize::from_u8_clamped(PALETTE_COLORS as u8))
        .quantize_method(QuantizeMethod::kmeans())
        .ditherer(None)
        .parallel(false)
        .input_image(image.as_ref())
        .output_srgb8_indexed_image();
    indexed.copy_from_slice(quantized.indices());
    let palette: Vec<u8> = quantized
        .palette()
        .iter()
        .flat_map(|color| [color.red, color.green, color.blue])
        .collect();
    let frame = Frame {
        delay: frame_delay(frame_index, fps),
        width: output_size as u16,
        height: output_size as u16,
        palette: Some(palette),
        buffer: Cow::Borrowed(indexed),
        ..Frame::default()
    };
    encoder.write_frame(&frame)?;
    Ok(())
}

fn render_frame(
    renderer: &mut Renderer,
    frame: usize,
    frame_count: usize,
    render_size: usize,
    tilt_deg: f32,
    outer_cache: Option<&OuterFrameCache>,
) -> Result<Vec<u8>> {
    if let Some(cache) = outer_cache {
        let base = cache.load(frame)?;
        return Ok(renderer
            .render_with_base(
                frame,
                frame_count,
                render_size,
                tilt_deg,
                Some((&base.color, &base.depth)),
            )
            .to_vec());
    }
    Ok(renderer
        .render(frame, frame_count, render_size, tilt_deg)
        .to_vec())
}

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
) -> Result<()> {
    if output_size > u16::MAX as usize {
        bail!("GIF dimensions exceed format limits");
    }
    if two_frame_pipeline {
        let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(2);
        let output = output.to_path_buf();
        let encoding = thread::spawn(move || -> Result<()> {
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
            while let Ok((frame_index, rgba)) = receiver.recv() {
                write_frame(
                    &mut encoder,
                    &rgba,
                    frame_index,
                    output_size,
                    fps,
                    &mut source,
                    &mut destination,
                    &mut resizer,
                    &mut indexed,
                )?;
            }
            Ok(())
        });
        for frame_index in 0..frame_count {
            let rgba = render_frame(
                renderer,
                frame_index,
                frame_count,
                render_size,
                tilt_deg,
                outer_cache,
            )?;
            sender
                .send((frame_index, rgba))
                .map_err(|_| anyhow::anyhow!("GIF encoder pipeline stopped"))?;
        }
        drop(sender);
        encoding
            .join()
            .map_err(|_| anyhow::anyhow!("GIF encoder thread panicked"))??;
        Ok(())
    } else {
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
        for frame_index in 0..frame_count {
            let rgba = render_frame(
                renderer,
                frame_index,
                frame_count,
                render_size,
                tilt_deg,
                outer_cache,
            )?;
            write_frame(
                &mut encoder,
                &rgba,
                frame_index,
                output_size,
                fps,
                &mut source,
                &mut destination,
                &mut resizer,
                &mut indexed,
            )?;
        }
        Ok(())
    }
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
