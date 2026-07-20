use rayon::prelude::*;
use serde::Serialize;
use std::{
    env,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use crate::{
    math::{Mat3, Vec2, Vec3},
    scene::{BlendMode, Material, MipLevel, Object, Scene, Texture, Vertex},
};

const TILE: usize = 32;

#[derive(Clone, Copy)]
enum TextureFilter {
    Trilinear,
    Bilinear,
    Nearest,
}

impl TextureFilter {
    fn from_env() -> Self {
        match env::var("PJSK_TEXTURE_FILTER")
            .unwrap_or_else(|_| "trilinear".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "trilinear" => Self::Trilinear,
            "bilinear" => Self::Bilinear,
            "nearest" => Self::Nearest,
            value => panic!("unsupported PJSK_TEXTURE_FILTER: {value}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct RasterTelemetry {
    pub stencil_ns: u64,
    pub triangle_prepare_ns: u64,
    pub binning_ns: u64,
    pub raster_ns: u64,
    pub triangles: u64,
    pub bin_references: u64,
    pub total_tiles: u64,
    pub non_empty_tiles: u64,
    pub base_only_pixels: u64,
    pub bbox_candidate_pixels: u64,
    pub scanline_candidate_pixels: u64,
    pub covered_pixels: u64,
    pub stencil_pass_pixels: u64,
    pub depth_pass_pixels: u64,
    pub texture_samples: u64,
    pub alpha_pass_pixels: u64,
    pub depth_write_pixels: u64,
}

#[derive(Clone, Copy, Default)]
struct FragmentCounters {
    bbox_candidate_pixels: u64,
    scanline_candidate_pixels: u64,
    covered_pixels: u64,
    stencil_pass_pixels: u64,
    depth_pass_pixels: u64,
    texture_samples: u64,
    alpha_pass_pixels: u64,
    depth_write_pixels: u64,
}

impl FragmentCounters {
    fn add_to(self, totals: &[AtomicU64; 8]) {
        let values = [
            self.bbox_candidate_pixels,
            self.scanline_candidate_pixels,
            self.covered_pixels,
            self.stencil_pass_pixels,
            self.depth_pass_pixels,
            self.texture_samples,
            self.alpha_pass_pixels,
            self.depth_write_pixels,
        ];
        for (total, value) in totals.iter().zip(values) {
            total.fetch_add(value, Ordering::Relaxed);
        }
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    back: Vec3,
    extent: f32,
    size: usize,
}

#[derive(Clone, Copy)]
struct ScreenVertex {
    x: f32,
    y: f32,
    depth: f32,
    uv: Vec2,
    light_factor: f32,
    color: Vec3,
    view_facing: f32,
}

#[derive(Clone)]
struct Triangle {
    v: [ScreenVertex; 3],
    material: usize,
    lod: f32,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    wall_cutout_bit: u8,
}

#[cfg(test)]
struct TileResult {
    width: usize,
    color: Vec<[f32; 4]>,
}

fn edge(a: ScreenVertex, b: ScreenVertex, x: f32, y: f32) -> f32 {
    (x - a.x) * (b.y - a.y) - (y - a.y) * (b.x - a.x)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn coverage_depth_mask4(
    w0: f32,
    w1: f32,
    depth: f32,
    dw0: f32,
    dw1: f32,
    depth_dx: f32,
    current_depth: &[f32],
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let lanes = _mm_set_ps(3.0, 2.0, 1.0, 0.0);
        let w0 = _mm_add_ps(_mm_set1_ps(w0), _mm_mul_ps(_mm_set1_ps(dw0), lanes));
        let w1 = _mm_add_ps(_mm_set1_ps(w1), _mm_mul_ps(_mm_set1_ps(dw1), lanes));
        let w2 = _mm_sub_ps(_mm_set1_ps(1.0), _mm_add_ps(w0, w1));
        let epsilon = _mm_set1_ps(-1e-5);
        let covered = _mm_and_ps(
            _mm_and_ps(_mm_cmpge_ps(w0, epsilon), _mm_cmpge_ps(w1, epsilon)),
            _mm_cmpge_ps(w2, epsilon),
        );
        let candidate_depth =
            _mm_add_ps(_mm_set1_ps(depth), _mm_mul_ps(_mm_set1_ps(depth_dx), lanes));
        let existing_depth = _mm_loadu_ps(current_depth.as_ptr());
        _mm_movemask_ps(_mm_and_ps(
            covered,
            _mm_cmplt_ps(candidate_depth, existing_depth),
        ))
    }
}

#[inline(always)]
fn coverage_span(start: f32, step: f32, lower: &mut f32, upper: &mut f32) -> bool {
    if step > 0.0 {
        *lower = lower.max((-1e-5 - start) / step);
    } else if step < 0.0 {
        *upper = upper.min((-1e-5 - start) / step);
    } else if start < -1e-5 {
        return false;
    }
    *lower <= *upper
}

impl Camera {
    fn new(azimuth: f32, tilt_deg: f32, extent: f32, size: usize) -> Self {
        let tilt = tilt_deg.to_radians();
        let eye = Vec3::new(
            tilt.sin() * azimuth.sin() * 100.0,
            tilt.cos() * 100.0,
            tilt.sin() * azimuth.cos() * 100.0,
        );
        let back = eye.normalized();
        let right = Vec3::new(0.0, 1.0, 0.0).cross(back).normalized();
        let up = back.cross(right).normalized();
        Self {
            eye,
            right,
            up,
            back,
            extent,
            size,
        }
    }
    fn project(&self, value: Vertex) -> ScreenVertex {
        let relative = value.position - self.eye;
        ScreenVertex {
            x: (relative.dot(self.right) / (2.0 * self.extent) + 0.5) * self.size as f32,
            y: (0.5 - relative.dot(self.up) / (2.0 * self.extent)) * self.size as f32,
            depth: relative.dot(self.back).abs(),
            uv: value.uv,
            light_factor: value
                .normal
                .dot(Vec3::new(-20.0, 40.0, 15.0).normalized())
                .max(0.0),
            color: value.color,
            view_facing: value.normal.dot(self.back).abs().clamp(0.0, 1.0),
        }
    }
    fn billboard_matrix(&self) -> Mat3 {
        Mat3 {
            columns: [self.right, self.up, self.back],
        }
    }
}

fn object_rotation(object: &Object, camera: Option<&Camera>) -> Mat3 {
    let mut rotation = object.rotation;
    if object.billboard.as_deref() == Some("camera") {
        rotation = camera
            .expect("camera billboard requires camera")
            .billboard_matrix();
    } else if object.billboard.as_deref() == Some("horizontal") {
        rotation = rotation.mul(Mat3::rotation_x(-std::f32::consts::FRAC_PI_2));
    }
    if object
        .billboard
        .as_deref()
        .is_some_and(|value| value == "camera" || value == "horizontal" || value == "vertical")
        || object.effect
    {
        rotation = rotation.mul(Mat3::rotation_z(object.particle_rotation));
    }
    rotation
}

fn world_vertices(object: &Object, camera: Option<&Camera>) -> Vec<Vertex> {
    let rotation = object_rotation(object, camera);
    object
        .vertices
        .iter()
        .map(|vertex| {
            let position =
                object.position + rotation.mul_vec3(vertex.position.component_mul(object.scale));
            let normal = rotation
                .mul_vec3(vertex.normal.component_div(object.scale))
                .normalized();
            Vertex {
                position,
                normal,
                uv: vertex.uv,
                color: vertex.color.component_mul(object.material.color),
            }
        })
        .collect()
}

#[cfg(test)]
fn transformed_vertices(object: &Object, camera: &Camera) -> Vec<ScreenVertex> {
    world_vertices(object, Some(camera))
        .into_iter()
        .map(|vertex| camera.project(vertex))
        .collect()
}

fn triangle_lod(vertices: &[ScreenVertex; 3], texture: &Texture) -> f32 {
    let dx1 = vertices[1].x - vertices[0].x;
    let dy1 = vertices[1].y - vertices[0].y;
    let dx2 = vertices[2].x - vertices[0].x;
    let dy2 = vertices[2].y - vertices[0].y;
    let determinant = dx1 * dy2 - dx2 * dy1;
    if determinant.abs() < 1e-8 {
        return 0.0;
    }
    let du1 = vertices[1].uv.x - vertices[0].uv.x;
    let dv1 = vertices[1].uv.y - vertices[0].uv.y;
    let du2 = vertices[2].uv.x - vertices[0].uv.x;
    let dv2 = vertices[2].uv.y - vertices[0].uv.y;
    let inv = 1.0 / determinant;
    let dudx = (du1 * dy2 - du2 * dy1) * inv;
    let dudy = (du2 * dx1 - du1 * dx2) * inv;
    let dvdx = (dv1 * dy2 - dv2 * dy1) * inv;
    let dvdy = (dv2 * dx1 - dv1 * dx2) * inv;
    let base = &texture.levels[0];
    let rho_x = ((dudx * base.width as f32).powi(2) + (dvdx * base.height as f32).powi(2)).sqrt();
    let rho_y = ((dudy * base.width as f32).powi(2) + (dvdy * base.height as f32).powi(2)).sqrt();
    (rho_x.max(rho_y).max(1.0).log2() - 3.0).clamp(0.0, (texture.levels.len() - 1) as f32)
}

pub struct Renderer {
    scene: Scene,
    static_vertices: Vec<Option<Vec<Vertex>>>,
    triangles: Vec<Triangle>,
    screen_vertices: Vec<ScreenVertex>,
    object_order: Vec<usize>,
    bins: Vec<Vec<usize>>,
    stencil_mask: Vec<u8>,
    output: Vec<u8>,
    output_depth: Vec<f32>,
    texture_filter: TextureFilter,
    fast_shading: bool,
    simd_coverage: bool,
    scanline_spans: bool,
    raster_counters: bool,
    last_telemetry: RasterTelemetry,
}

impl Renderer {
    pub fn new(scene: Scene) -> Self {
        let triangle_capacity = scene
            .objects
            .iter()
            .map(|object| object.indices.len() / 3)
            .sum();
        let vertex_capacity = scene
            .objects
            .iter()
            .map(|object| object.vertices.len())
            .max()
            .unwrap_or(0);
        let static_vertices = scene
            .objects
            .iter()
            .map(|object| {
                if object.billboard.as_deref() == Some("camera") {
                    None
                } else {
                    Some(world_vertices(object, None))
                }
            })
            .collect();
        Self {
            scene,
            static_vertices,
            triangles: Vec::with_capacity(triangle_capacity),
            screen_vertices: Vec::with_capacity(vertex_capacity),
            object_order: Vec::new(),
            bins: Vec::new(),
            stencil_mask: Vec::new(),
            output: Vec::new(),
            output_depth: Vec::new(),
            texture_filter: TextureFilter::from_env(),
            fast_shading: env::var("PJSK_FAST_SHADING").is_ok_and(|value| value == "1"),
            simd_coverage: env::var("PJSK_RASTER_SIMD").is_ok_and(|value| value == "1"),
            scanline_spans: env::var("PJSK_SCANLINE_SPANS").is_ok_and(|value| value == "1"),
            raster_counters: env::var("PJSK_RASTER_COUNTERS").is_ok_and(|value| value == "1"),
            last_telemetry: RasterTelemetry::default(),
        }
    }

    fn prepare_stencil_mask(&mut self, camera: &Camera) {
        self.stencil_mask.resize(camera.size * camera.size, 0);
        self.stencil_mask.fill(0);

        for (object_index, object) in self.scene.objects.iter().enumerate() {
            if !object.stencil_mask || !visibility_group_visible(&object.visibility_group, camera) {
                continue;
            }
            let bit = visibility_group_bit(&object.visibility_group);
            if bit == 0 {
                continue;
            }

            self.screen_vertices.clear();
            if let Some(vertices) = &self.static_vertices[object_index] {
                self.screen_vertices.extend(
                    vertices
                        .iter()
                        .copied()
                        .map(|vertex| camera.project(vertex)),
                );
            } else {
                self.screen_vertices.extend(
                    world_vertices(object, Some(camera))
                        .into_iter()
                        .map(|vertex| camera.project(vertex)),
                );
            }

            for indices in object.indices.chunks_exact(3) {
                let v = [
                    self.screen_vertices[indices[0] as usize],
                    self.screen_vertices[indices[1] as usize],
                    self.screen_vertices[indices[2] as usize],
                ];
                let area = edge(v[0], v[1], v[2].x, v[2].y);
                if area.abs() < 1e-6 {
                    continue;
                }
                let min_x = v
                    .iter()
                    .map(|p| p.x.floor() as isize)
                    .min()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let max_x = v
                    .iter()
                    .map(|p| p.x.ceil() as isize)
                    .max()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let min_y = v
                    .iter()
                    .map(|p| p.y.floor() as isize)
                    .min()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let max_y = v
                    .iter()
                    .map(|p| p.y.ceil() as isize)
                    .max()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                for y in min_y..=max_y {
                    for x in min_x..=max_x {
                        let px = x as f32 + 0.5;
                        let py = y as f32 + 0.5;
                        let w0 = edge(v[1], v[2], px, py) / area;
                        let w1 = edge(v[2], v[0], px, py) / area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                            self.stencil_mask[y * camera.size + x] |= bit;
                        }
                    }
                }
            }
        }
    }

    fn prepare_triangles(&mut self, camera: &Camera) {
        self.triangles.clear();
        self.object_order.clear();
        self.object_order.extend(
            self.scene
                .objects
                .iter()
                .enumerate()
                .filter(|(_, object)| {
                    !object.stencil_mask && object.material.blend == BlendMode::Opaque
                })
                .map(|(index, _)| index),
        );
        let opaque_count = self.object_order.len();
        self.object_order.extend(
            self.scene
                .objects
                .iter()
                .enumerate()
                .filter(|(_, object)| {
                    !object.stencil_mask && object.material.blend != BlendMode::Opaque
                })
                .map(|(index, _)| index),
        );
        self.object_order[opaque_count..].sort_by(|a, b| {
            let da = (self.scene.objects[*a].position - camera.eye).length();
            let db = (self.scene.objects[*b].position - camera.eye).length();
            db.total_cmp(&da)
        });

        for &object_index in &self.object_order {
            let object = &self.scene.objects[object_index];
            if !visibility_group_visible(&object.visibility_group, camera) {
                continue;
            }
            self.screen_vertices.clear();
            if let Some(vertices) = &self.static_vertices[object_index] {
                self.screen_vertices.extend(
                    vertices
                        .iter()
                        .copied()
                        .map(|vertex| camera.project(vertex)),
                );
            } else {
                self.screen_vertices.extend(
                    world_vertices(object, Some(camera))
                        .into_iter()
                        .map(|vertex| camera.project(vertex)),
                );
            }
            for indices in object.indices.chunks_exact(3) {
                let v = [
                    self.screen_vertices[indices[0] as usize],
                    self.screen_vertices[indices[1] as usize],
                    self.screen_vertices[indices[2] as usize],
                ];
                let area = edge(v[0], v[1], v[2].x, v[2].y);
                if area.abs() < 1e-6 || (!object.material.double_sided && area <= 0.0) {
                    continue;
                }
                let min_x = v
                    .iter()
                    .map(|p| p.x.floor() as isize)
                    .min()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let max_x = v
                    .iter()
                    .map(|p| p.x.ceil() as isize)
                    .max()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let min_y = v
                    .iter()
                    .map(|p| p.y.floor() as isize)
                    .min()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                let max_y = v
                    .iter()
                    .map(|p| p.y.ceil() as isize)
                    .max()
                    .unwrap()
                    .clamp(0, camera.size as isize - 1) as usize;
                if min_x > max_x || min_y > max_y {
                    continue;
                }
                let lod = triangle_lod(&v, &self.scene.textures[object.material.texture]);
                self.triangles.push(Triangle {
                    v,
                    material: object_index,
                    lod,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    wall_cutout_bit: if object.wall_surface {
                        visibility_group_bit(&object.visibility_group)
                    } else {
                        0
                    },
                });
            }
        }
    }

    pub fn render(
        &mut self,
        frame: usize,
        total_frames: usize,
        size: usize,
        tilt_deg: f32,
    ) -> &[u8] {
        self.render_with_base(frame, total_frames, size, tilt_deg, None)
    }

    pub fn render_with_base(
        &mut self,
        frame: usize,
        total_frames: usize,
        size: usize,
        tilt_deg: f32,
        base: Option<(&[u8], &[f32])>,
    ) -> &[u8] {
        if let Some((color, depth)) = base {
            assert_eq!(color.len(), size * size * 4, "base color size mismatch");
            assert_eq!(depth.len(), size * size, "base depth size mismatch");
        }
        let camera = Camera::new(
            frame as f32 * std::f32::consts::TAU / total_frames as f32,
            tilt_deg,
            self.scene.extent,
            size,
        );
        let stencil_started = Instant::now();
        self.prepare_stencil_mask(&camera);
        let stencil_ns = elapsed_ns(stencil_started);
        let triangle_started = Instant::now();
        self.prepare_triangles(&camera);
        let triangle_prepare_ns = elapsed_ns(triangle_started);
        let tiles_x = size.div_ceil(TILE);
        let tiles_y = size.div_ceil(TILE);
        let bin_count = tiles_x * tiles_y;
        let binning_started = Instant::now();
        if self.bins.len() != bin_count {
            self.bins.resize_with(bin_count, Vec::new);
        }
        for bin in &mut self.bins {
            bin.clear();
        }
        for (index, triangle) in self.triangles.iter().enumerate() {
            for tile_y in triangle.min_y / TILE..=triangle.max_y / TILE {
                for tile_x in triangle.min_x / TILE..=triangle.max_x / TILE {
                    self.bins[tile_y * tiles_x + tile_x].push(index);
                }
            }
        }
        let binning_ns = elapsed_ns(binning_started);
        let non_empty_tiles = self.bins.iter().filter(|bin| !bin.is_empty()).count();
        let bin_references = self.bins.iter().map(Vec::len).sum::<usize>();
        let base_only_pixels = if base.is_some() {
            self.bins
                .iter()
                .enumerate()
                .filter(|(_, bin)| bin.is_empty())
                .map(|(index, _)| {
                    let tile_x = index % tiles_x;
                    let tile_y = index / tiles_x;
                    TILE.min(size - tile_x * TILE) * TILE.min(size - tile_y * TILE)
                })
                .sum::<usize>()
        } else {
            0
        };
        let materials: Vec<_> = self
            .scene
            .objects
            .iter()
            .map(|object| &object.material)
            .collect();
        self.output.resize(size * size * 4, 0);
        self.output_depth.resize(size * size, f32::INFINITY);
        let chunk_len = size * TILE * 4;
        let depth_chunk_len = size * TILE;
        let triangles = &self.triangles;
        let bins = &self.bins;
        let textures = &self.scene.textures;
        let texture_filter = self.texture_filter;
        let fast_shading = self.fast_shading;
        let simd_coverage = self.simd_coverage;
        let scanline_spans = self.scanline_spans;
        let raster_counters = self.raster_counters;
        let fragment_totals: [AtomicU64; 8] = std::array::from_fn(|_| AtomicU64::new(0));
        let stencil_mask = &self.stencil_mask;
        let background_top = self.scene.background_top;
        let background_bottom = self.scene.background_bottom;
        let base_color = base.map(|value| value.0);
        let base_depth = base.map(|value| value.1);
        let raster_started = Instant::now();
        self.output
            .par_chunks_mut(chunk_len)
            .zip(self.output_depth.par_chunks_mut(depth_chunk_len))
            .enumerate()
            .for_each_init(
                || (Vec::<[f32; 4]>::new(), Vec::<f32>::new()),
                |(color, depth), (tile_y, (output_chunk, output_depth_chunk))| {
                    let height = output_chunk.len() / (size * 4);
                    for tile_x in 0..tiles_x {
                        let index = tile_y * tiles_x + tile_x;
                        let (width, tile_height, counters) = raster_tile_into(
                            index,
                            tiles_x,
                            size,
                            triangles,
                            &bins[index],
                            &materials,
                            textures,
                            texture_filter,
                            fast_shading,
                            simd_coverage,
                            scanline_spans,
                            raster_counters,
                            background_top,
                            background_bottom,
                            stencil_mask,
                            base_color,
                            base_depth,
                            color,
                            depth,
                        );
                        if raster_counters {
                            counters.add_to(&fragment_totals);
                        }
                        for y in 0..tile_height.min(height) {
                            for x in 0..width {
                                let source = color[y * width + x];
                                let destination = (y * size + tile_x * TILE + x) * 4;
                                output_chunk[destination] =
                                    (source[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                output_chunk[destination + 1] =
                                    (source[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                output_chunk[destination + 2] =
                                    (source[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                output_chunk[destination + 3] = 255;
                                output_depth_chunk[y * size + tile_x * TILE + x] =
                                    depth[y * width + x];
                            }
                        }
                    }
                },
            );
        let fragment_counts = fragment_totals.map(|value| value.into_inner());
        self.last_telemetry = RasterTelemetry {
            stencil_ns,
            triangle_prepare_ns,
            binning_ns,
            raster_ns: elapsed_ns(raster_started),
            triangles: self.triangles.len() as u64,
            bin_references: bin_references as u64,
            total_tiles: bin_count as u64,
            non_empty_tiles: non_empty_tiles as u64,
            base_only_pixels: base_only_pixels as u64,
            bbox_candidate_pixels: fragment_counts[0],
            scanline_candidate_pixels: fragment_counts[1],
            covered_pixels: fragment_counts[2],
            stencil_pass_pixels: fragment_counts[3],
            depth_pass_pixels: fragment_counts[4],
            texture_samples: fragment_counts[5],
            alpha_pass_pixels: fragment_counts[6],
            depth_write_pixels: fragment_counts[7],
        };
        &self.output
    }

    pub fn depth(&self) -> &[f32] {
        &self.output_depth
    }

    pub fn last_telemetry(&self) -> RasterTelemetry {
        self.last_telemetry
    }
}

fn visibility_group_visible(group: &str, camera: &Camera) -> bool {
    let normal = match group {
        "wall_front" => Vec3::new(0.0, 0.0, 1.0),
        "wall_back" => Vec3::new(0.0, 0.0, -1.0),
        "wall_left" => Vec3::new(-1.0, 0.0, 0.0),
        "wall_right" => Vec3::new(1.0, 0.0, 0.0),
        _ => return true,
    };
    // Hide walls between the camera and room center. At a cardinal boundary
    // keep the wall visible to avoid a one-pixel-wide hole.
    normal.x * camera.eye.x + normal.z * camera.eye.z <= 0.01
}

fn visibility_group_bit(group: &str) -> u8 {
    match group {
        "wall_front" => 1,
        "wall_back" => 2,
        "wall_left" => 4,
        "wall_right" => 8,
        _ => 0,
    }
}

#[cfg(test)]
fn sample(texture: &Texture, uv: Vec2, lod: f32, repeat: Vec2, wrap: bool) -> [f32; 4] {
    sample_filtered(texture, uv, lod, repeat, wrap, TextureFilter::Trilinear)
}

fn sample_filtered(
    texture: &Texture,
    uv: Vec2,
    lod: f32,
    repeat: Vec2,
    wrap: bool,
    filter: TextureFilter,
) -> [f32; 4] {
    let mut u = uv.x * repeat.x;
    let mut v = uv.y * repeat.y;
    if wrap {
        u = u - u.floor();
        v = v - v.floor();
    } else {
        u = u.clamp(0.0, 1.0);
        v = v.clamp(0.0, 1.0);
    }
    let lod = lod.clamp(0.0, (texture.levels.len() - 1) as f32);
    if matches!(filter, TextureFilter::Bilinear | TextureFilter::Nearest) {
        let level = &texture.levels[lod.round() as usize];
        return if matches!(filter, TextureFilter::Nearest) {
            sample_nearest_level(level, u, v)
        } else {
            sample_level(level, u, v)
        };
    }
    let level0 = lod as usize;
    let level1 = (level0 + 1).min(texture.levels.len() - 1);
    let level_mix = lod - level0 as f32;
    let first = sample_level(&texture.levels[level0], u, v);
    if level0 == level1 || level_mix == 0.0 {
        return first;
    }
    let second = sample_level(&texture.levels[level1], u, v);
    let mut result = [0.0; 4];
    for index in 0..4 {
        result[index] = first[index] * (1.0 - level_mix) + second[index] * level_mix;
    }
    result
}

fn load_texel(level: &MipLevel, x: usize, y: usize) -> [f32; 4] {
    let index = y * level.width + x;
    let packed =
        unsafe { std::ptr::read_unaligned(level.data.as_ptr().add(index * 4).cast::<u32>()) };
    let packed = u32::from_le(packed);
    [
        (packed & 0xff) as f32 / 255.0,
        ((packed >> 8) & 0xff) as f32 / 255.0,
        ((packed >> 16) & 0xff) as f32 / 255.0,
        (packed >> 24) as f32 / 255.0,
    ]
}

fn sample_nearest_level(level: &MipLevel, u: f32, v: f32) -> [f32; 4] {
    let x = (u * level.width.saturating_sub(1) as f32 + 0.5) as usize;
    let y = ((1.0 - v) * level.height.saturating_sub(1) as f32 + 0.5) as usize;
    load_texel(level, x, y)
}

fn sample_level(level: &MipLevel, u: f32, v: f32) -> [f32; 4] {
    let x = u * (level.width.saturating_sub(1)) as f32;
    let y = (1.0 - v) * (level.height.saturating_sub(1)) as f32;
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(level.width - 1);
    let y1 = (y0 + 1).min(level.height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = load_texel(level, x0, y0);
    let b = load_texel(level, x1, y0);
    let c = load_texel(level, x0, y1);
    let d = load_texel(level, x1, y1);
    let mut result = [0.0; 4];
    for index in 0..4 {
        result[index] = (a[index] * (1.0 - fx) + b[index] * fx) * (1.0 - fy)
            + (c[index] * (1.0 - fx) + d[index] * fx) * fy;
    }
    result
}

fn view_opacity(material: &Material, facing: f32) -> f32 {
    let Some([minimum, maximum, power]) = material.fresnel_opacity else {
        return 1.0;
    };
    let fresnel = (1.0 - facing.clamp(0.0, 1.0)).powf(power);
    minimum + (maximum - minimum) * fresnel
}

#[allow(clippy::too_many_arguments)]
fn raster_tile_into(
    index: usize,
    tiles_x: usize,
    size: usize,
    triangles: &[Triangle],
    bin: &[usize],
    materials: &[&Material],
    textures: &[Texture],
    texture_filter: TextureFilter,
    fast_shading: bool,
    simd_coverage: bool,
    scanline_spans: bool,
    raster_counters: bool,
    background_top: Vec3,
    background_bottom: Vec3,
    stencil_mask: &[u8],
    base_color: Option<&[u8]>,
    base_depth: Option<&[f32]>,
    color: &mut Vec<[f32; 4]>,
    depth: &mut Vec<f32>,
) -> (usize, usize, FragmentCounters) {
    let tile_x = index % tiles_x;
    let tile_y = index / tiles_x;
    let start_x = tile_x * TILE;
    let start_y = tile_y * TILE;
    let width = TILE.min(size - start_x);
    let height = TILE.min(size - start_y);
    let mut counters = FragmentCounters::default();
    color.resize(width * height, [0.0, 0.0, 0.0, 1.0]);
    if let (Some(base_color), Some(base_depth)) = (base_color, base_depth) {
        for y in 0..height {
            for x in 0..width {
                let source = ((start_y + y) * size + start_x + x) * 4;
                color[y * width + x] = [
                    base_color[source] as f32 / 255.0,
                    base_color[source + 1] as f32 / 255.0,
                    base_color[source + 2] as f32 / 255.0,
                    base_color[source + 3] as f32 / 255.0,
                ];
            }
        }
        depth.resize(width * height, f32::INFINITY);
        for y in 0..height {
            let source = (start_y + y) * size + start_x;
            let destination = y * width;
            depth[destination..destination + width]
                .copy_from_slice(&base_depth[source..source + width]);
        }
    } else {
        for y in 0..height {
            let ratio = (start_y + y) as f32 / size.saturating_sub(1).max(1) as f32;
            let value = background_top * (1.0 - ratio) + background_bottom * ratio;
            for x in 0..width {
                color[y * width + x] = [value.x, value.y, value.z, 1.0];
            }
        }
        depth.resize(width * height, f32::INFINITY);
        depth.fill(f32::INFINITY);
    }
    for &triangle_index in bin {
        let triangle = &triangles[triangle_index];
        let material = materials[triangle.material];
        let area = edge(
            triangle.v[0],
            triangle.v[1],
            triangle.v[2].x,
            triangle.v[2].y,
        );
        let min_x = triangle.min_x.max(start_x);
        let max_x = triangle.max_x.min(start_x + width - 1);
        let min_y = triangle.min_y.max(start_y);
        let max_y = triangle.max_y.min(start_y + height - 1);
        let inv_area = area.recip();
        let dw0_dx = (triangle.v[2].y - triangle.v[1].y) * inv_area;
        let dw0_dy = (triangle.v[1].x - triangle.v[2].x) * inv_area;
        let dw1_dx = (triangle.v[0].y - triangle.v[2].y) * inv_area;
        let dw1_dy = (triangle.v[2].x - triangle.v[0].x) * inv_area;
        let start_px = min_x as f32 + 0.5;
        let start_py = min_y as f32 + 0.5;
        let mut row_w0 = edge(triangle.v[1], triangle.v[2], start_px, start_py) * inv_area;
        let mut row_w1 = edge(triangle.v[2], triangle.v[0], start_px, start_py) * inv_area;

        let interpolate =
            |a0: f32, a1: f32, a2: f32, w0: f32, w1: f32| a2 + (a0 - a2) * w0 + (a1 - a2) * w1;
        let delta =
            |a0: f32, a1: f32, a2: f32, dw0: f32, dw1: f32| (a0 - a2) * dw0 + (a1 - a2) * dw1;
        let mut row_depth = interpolate(
            triangle.v[0].depth,
            triangle.v[1].depth,
            triangle.v[2].depth,
            row_w0,
            row_w1,
        );
        let depth_dx = delta(
            triangle.v[0].depth,
            triangle.v[1].depth,
            triangle.v[2].depth,
            dw0_dx,
            dw1_dx,
        );
        let depth_dy = delta(
            triangle.v[0].depth,
            triangle.v[1].depth,
            triangle.v[2].depth,
            dw0_dy,
            dw1_dy,
        );
        let mut row_uv = Vec2::new(
            interpolate(
                triangle.v[0].uv.x,
                triangle.v[1].uv.x,
                triangle.v[2].uv.x,
                row_w0,
                row_w1,
            ),
            interpolate(
                triangle.v[0].uv.y,
                triangle.v[1].uv.y,
                triangle.v[2].uv.y,
                row_w0,
                row_w1,
            ),
        );
        let uv_dx = Vec2::new(
            delta(
                triangle.v[0].uv.x,
                triangle.v[1].uv.x,
                triangle.v[2].uv.x,
                dw0_dx,
                dw1_dx,
            ),
            delta(
                triangle.v[0].uv.y,
                triangle.v[1].uv.y,
                triangle.v[2].uv.y,
                dw0_dx,
                dw1_dx,
            ),
        );
        let uv_dy = Vec2::new(
            delta(
                triangle.v[0].uv.x,
                triangle.v[1].uv.x,
                triangle.v[2].uv.x,
                dw0_dy,
                dw1_dy,
            ),
            delta(
                triangle.v[0].uv.y,
                triangle.v[1].uv.y,
                triangle.v[2].uv.y,
                dw0_dy,
                dw1_dy,
            ),
        );
        let v0_color = triangle.v[0].color;
        let v1_color = triangle.v[1].color;
        let v2_color = triangle.v[2].color;
        let mut row_color = if fast_shading {
            v0_color
        } else {
            v2_color + (v0_color - v2_color) * row_w0 + (v1_color - v2_color) * row_w1
        };
        let color_dx = if fast_shading {
            Vec3::default()
        } else {
            (v0_color - v2_color) * dw0_dx + (v1_color - v2_color) * dw1_dx
        };
        let color_dy = if fast_shading {
            Vec3::default()
        } else {
            (v0_color - v2_color) * dw0_dy + (v1_color - v2_color) * dw1_dy
        };
        let mut row_light = if fast_shading {
            1.0
        } else {
            interpolate(
                triangle.v[0].light_factor,
                triangle.v[1].light_factor,
                triangle.v[2].light_factor,
                row_w0,
                row_w1,
            )
        };
        let light_dx = if fast_shading {
            0.0
        } else {
            delta(
                triangle.v[0].light_factor,
                triangle.v[1].light_factor,
                triangle.v[2].light_factor,
                dw0_dx,
                dw1_dx,
            )
        };
        let light_dy = if fast_shading {
            0.0
        } else {
            delta(
                triangle.v[0].light_factor,
                triangle.v[1].light_factor,
                triangle.v[2].light_factor,
                dw0_dy,
                dw1_dy,
            )
        };
        let mut row_facing = if fast_shading {
            1.0
        } else {
            interpolate(
                triangle.v[0].view_facing,
                triangle.v[1].view_facing,
                triangle.v[2].view_facing,
                row_w0,
                row_w1,
            )
        };
        let facing_dx = if fast_shading {
            0.0
        } else {
            delta(
                triangle.v[0].view_facing,
                triangle.v[1].view_facing,
                triangle.v[2].view_facing,
                dw0_dx,
                dw1_dx,
            )
        };
        let facing_dy = if fast_shading {
            0.0
        } else {
            delta(
                triangle.v[0].view_facing,
                triangle.v[1].view_facing,
                triangle.v[2].view_facing,
                dw0_dy,
                dw1_dy,
            )
        };
        for y in min_y..=max_y {
            if raster_counters {
                counters.bbox_candidate_pixels += (max_x - min_x + 1) as u64;
            }
            let mut w0 = row_w0;
            let mut w1 = row_w1;
            let mut pixel_depth = row_depth;
            let mut uv = row_uv;
            let mut vertex_color = row_color;
            let mut light_factor = row_light;
            let mut facing = row_facing;
            let mut x = min_x;
            let mut row_max_x = max_x;
            if scanline_spans && max_x - min_x >= 7 {
                let mut lower = 0.0;
                let mut upper = (max_x - min_x) as f32;
                let w2 = 1.0 - w0 - w1;
                let dw2_dx = -dw0_dx - dw1_dx;
                if coverage_span(w0, dw0_dx, &mut lower, &mut upper)
                    && coverage_span(w1, dw1_dx, &mut lower, &mut upper)
                    && coverage_span(w2, dw2_dx, &mut lower, &mut upper)
                {
                    let lower = lower.max(0.0);
                    let lower_floor = lower as usize;
                    let skip = lower_floor + usize::from(lower > lower_floor as f32);
                    row_max_x = min_x + upper.max(0.0) as usize;
                    x += skip;
                    w0 += dw0_dx * skip as f32;
                    w1 += dw1_dx * skip as f32;
                    pixel_depth += depth_dx * skip as f32;
                    uv = uv + Vec2::new(uv_dx.x * skip as f32, uv_dx.y * skip as f32);
                    if !fast_shading {
                        vertex_color += color_dx * skip as f32;
                        light_factor += light_dx * skip as f32;
                        facing += facing_dx * skip as f32;
                    }
                } else {
                    x = max_x + 1;
                }
            }
            if raster_counters && x <= row_max_x {
                counters.scanline_candidate_pixels += (row_max_x - x + 1) as u64;
            }
            while x <= row_max_x {
                #[cfg(target_arch = "x86_64")]
                if simd_coverage && !raster_counters && x + 3 <= row_max_x {
                    let local = (y - start_y) * width + x - start_x;
                    if coverage_depth_mask4(
                        w0,
                        w1,
                        pixel_depth,
                        dw0_dx,
                        dw1_dx,
                        depth_dx,
                        &depth[local..local + 4],
                    ) == 0
                    {
                        w0 += dw0_dx * 4.0;
                        w1 += dw1_dx * 4.0;
                        pixel_depth += depth_dx * 4.0;
                        uv = uv + Vec2::new(uv_dx.x * 4.0, uv_dx.y * 4.0);
                        if !fast_shading {
                            vertex_color += color_dx * 4.0;
                            light_factor += light_dx * 4.0;
                            facing += facing_dx * 4.0;
                        }
                        x += 4;
                        continue;
                    }
                }
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                    if raster_counters {
                        counters.covered_pixels += 1;
                    }
                    let stencil_hidden = triangle.wall_cutout_bit != 0
                        && stencil_mask[y * size + x] & triangle.wall_cutout_bit != 0;
                    let local = (y - start_y) * width + x - start_x;
                    if !stencil_hidden && raster_counters {
                        counters.stencil_pass_pixels += 1;
                    }
                    if !stencil_hidden && pixel_depth < depth[local] {
                        if raster_counters {
                            counters.depth_pass_pixels += 1;
                            counters.texture_samples += 1;
                        }
                        let mut texel = sample_filtered(
                            &textures[material.texture],
                            uv,
                            triangle.lod,
                            material.repeat,
                            material.wrap,
                            texture_filter,
                        );
                        texel[3] *= material.opacity;
                        if !fast_shading && material.fresnel_opacity.is_some() {
                            texel[3] *= view_opacity(material, facing);
                        }
                        if texel[3] >= material.alpha_cutoff {
                            if raster_counters {
                                counters.alpha_pass_pixels += 1;
                            }
                            let intensity = if fast_shading || material.unlit {
                                1.0
                            } else {
                                (0.92 + 0.12 * light_factor.max(0.0)).min(1.0)
                            };
                            let source = [
                                texel[0] * vertex_color.x * intensity,
                                texel[1] * vertex_color.y * intensity,
                                texel[2] * vertex_color.z * intensity,
                                texel[3],
                            ];
                            match material.blend {
                                BlendMode::Opaque => color[local] = source,
                                BlendMode::Normal => {
                                    for channel in 0..3 {
                                        color[local][channel] = source[channel] * source[3]
                                            + color[local][channel] * (1.0 - source[3]);
                                    }
                                }
                                BlendMode::Additive => {
                                    for channel in 0..3 {
                                        color[local][channel] = (color[local][channel]
                                            + source[channel] * source[3])
                                            .min(1.0);
                                    }
                                }
                            }
                            if material.depth_write {
                                depth[local] = pixel_depth;
                                if raster_counters {
                                    counters.depth_write_pixels += 1;
                                }
                            }
                        }
                    }
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
                pixel_depth += depth_dx;
                uv = uv + uv_dx;
                if !fast_shading {
                    vertex_color += color_dx;
                    light_factor += light_dx;
                    facing += facing_dx;
                }
                x += 1;
            }
            row_w0 += dw0_dy;
            row_w1 += dw1_dy;
            row_depth += depth_dy;
            row_uv = row_uv + uv_dy;
            if !fast_shading {
                row_color += color_dy;
                row_light += light_dy;
                row_facing += facing_dy;
            }
        }
    }
    let _ = index;
    (width, height, counters)
}

#[cfg(test)]
fn render_tile(
    index: usize,
    tiles_x: usize,
    size: usize,
    triangles: &[Triangle],
    bin: &[usize],
    materials: &[&Material],
    textures: &[Texture],
) -> TileResult {
    let mut color = Vec::new();
    let mut depth = Vec::new();
    let (width, _, _) = raster_tile_into(
        index,
        tiles_x,
        size,
        triangles,
        bin,
        materials,
        textures,
        TextureFilter::Trilinear,
        false,
        false,
        false,
        false,
        Vec3::default(),
        Vec3::default(),
        &vec![0; size * size],
        None,
        None,
        &mut color,
        &mut depth,
    );
    TileResult { width, color }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(x: f32, y: f32, depth: f32) -> ScreenVertex {
        ScreenVertex {
            x,
            y,
            depth,
            uv: Vec2::new(0.0, 0.0),
            light_factor: 1.0,
            color: Vec3::new(1.0, 1.0, 1.0),
            view_facing: 1.0,
        }
    }

    fn solid_texture(r: u8, g: u8, b: u8, a: u8) -> Texture {
        Texture {
            levels: vec![crate::scene::MipLevel {
                width: 1,
                height: 1,
                data: vec![r, g, b, a],
            }],
        }
    }

    fn material(texture: usize, blend: BlendMode) -> Material {
        Material {
            texture,
            color: Vec3::new(1.0, 1.0, 1.0),
            opacity: 1.0,
            repeat: Vec2::new(1.0, 1.0),
            wrap: false,
            alpha_cutoff: 0.0,
            double_sided: true,
            blend,
            depth_write: true,
            unlit: true,
            fresnel_opacity: None,
        }
    }

    #[test]
    fn transparent_block_opacity_is_clear_on_face_and_stronger_at_edge() {
        let mut value = material(0, BlendMode::Normal);
        value.fresnel_opacity = Some([0.09, 0.5, 5.0]);
        assert!((view_opacity(&value, 1.0) - 0.09).abs() < 1e-6);
        assert!((view_opacity(&value, 0.0) - 0.5).abs() < 1e-6);
        assert!(view_opacity(&value, 0.5) > 0.09);
        assert!(view_opacity(&value, 0.5) < 0.5);
    }

    fn screen_triangle(depth: f32, material: usize) -> Triangle {
        Triangle {
            v: [
                vertex(0.0, 0.0, depth),
                vertex(0.0, 8.0, depth),
                vertex(8.0, 0.0, depth),
            ],
            material,
            lod: 0.0,
            min_x: 0,
            max_x: 8,
            min_y: 0,
            max_y: 8,
            wall_cutout_bit: 0,
        }
    }

    fn identity_object(vertices: Vec<Vertex>, indices: Vec<u32>, material: Material) -> Object {
        Object {
            vertices,
            indices,
            material,
            position: Vec3::default(),
            rotation: Mat3::identity(),
            scale: Vec3::new(1.0, 1.0, 1.0),
            billboard: None,
            effect: false,
            particle_rotation: 0.0,
            visibility_group: String::new(),
            stencil_mask: false,
            wall_surface: false,
        }
    }

    #[test]
    fn camera_orbit_is_periodic() {
        let first = Camera::new(0.0, 50.0, 10.0, 720);
        let last = Camera::new(std::f32::consts::TAU, 50.0, 10.0, 720);
        assert!((first.eye.x - last.eye.x).abs() < 1e-4);
        assert!((first.eye.z - last.eye.z).abs() < 1e-4);
    }

    #[test]
    fn near_wall_visibility_tracks_camera_side() {
        let camera = Camera::new(0.0, 50.0, 10.0, 720);
        assert!(!visibility_group_visible("wall_front", &camera));
        assert!(visibility_group_visible("wall_back", &camera));
        assert!(visibility_group_visible("", &camera));
    }

    #[test]
    fn edge_function_has_stable_sign() {
        assert!(edge(vertex(0.0, 0.0, 0.0), vertex(1.0, 0.0, 0.0), 0.0, 1.0) < 0.0);
    }

    #[test]
    fn bilinear_sampler_interpolates_texels() {
        let texture = Texture {
            levels: vec![crate::scene::MipLevel {
                width: 2,
                height: 2,
                data: vec![
                    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
                ],
            }],
        };
        let value = sample(
            &texture,
            Vec2::new(0.5, 0.5),
            0.0,
            Vec2::new(1.0, 1.0),
            false,
        );
        assert!((value[0] - 0.5).abs() < 0.01);
        assert!((value[1] - 0.5).abs() < 0.01);
        assert!((value[2] - 0.5).abs() < 0.01);
    }

    #[test]
    fn integer_lod_uses_the_selected_mip_exactly() {
        let texture = Texture {
            levels: vec![
                crate::scene::MipLevel {
                    width: 1,
                    height: 1,
                    data: vec![255, 0, 0, 255],
                },
                crate::scene::MipLevel {
                    width: 1,
                    height: 1,
                    data: vec![0, 255, 0, 255],
                },
            ],
        };

        assert_eq!(
            sample(
                &texture,
                Vec2::new(0.5, 0.5),
                0.0,
                Vec2::new(1.0, 1.0),
                false,
            ),
            [1.0, 0.0, 0.0, 1.0],
        );
    }

    #[test]
    fn repeated_texture_sampling_wraps_uvs() {
        let texture = Texture {
            levels: vec![crate::scene::MipLevel {
                width: 2,
                height: 1,
                data: vec![255, 0, 0, 255, 0, 255, 0, 255],
            }],
        };
        let wrapped = sample(
            &texture,
            Vec2::new(1.25, 0.0),
            0.0,
            Vec2::new(1.0, 1.0),
            true,
        );
        let base = sample(
            &texture,
            Vec2::new(0.25, 0.0),
            0.0,
            Vec2::new(1.0, 1.0),
            false,
        );
        for channel in 0..4 {
            assert!((wrapped[channel] - base[channel]).abs() < 1e-6);
        }
    }

    #[test]
    fn depth_buffer_keeps_nearest_fragment() {
        let textures = vec![solid_texture(255, 0, 0, 255), solid_texture(0, 255, 0, 255)];
        let materials = [
            material(0, BlendMode::Opaque),
            material(1, BlendMode::Opaque),
        ];
        let material_refs: Vec<_> = materials.iter().collect();
        let near = screen_triangle(2.0, 1);
        let far = screen_triangle(8.0, 0);
        let result = render_tile(0, 1, 16, &[near, far], &[0, 1], &material_refs, &textures);
        assert_eq!(result.color[1 * result.width + 1], [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn base_depth_preserves_outer_occlusion() {
        let size = 16;
        let textures = vec![solid_texture(255, 0, 0, 255)];
        let material = material(0, BlendMode::Opaque);
        let materials = [&material];
        let base_color = [0, 0, 255, 255].repeat(size * size);
        let base_depth = vec![5.0; size * size];
        let mut color = Vec::new();
        let mut depth = Vec::new();
        raster_tile_into(
            0,
            1,
            size,
            &[screen_triangle(8.0, 0)],
            &[0],
            &materials,
            &textures,
            TextureFilter::Trilinear,
            false,
            false,
            false,
            false,
            Vec3::default(),
            Vec3::default(),
            &vec![0; size * size],
            Some(&base_color),
            Some(&base_depth),
            &mut color,
            &mut depth,
        );
        assert_eq!(color[1 * size + 1], [0.0, 0.0, 1.0, 1.0]);

        raster_tile_into(
            0,
            1,
            size,
            &[screen_triangle(2.0, 0)],
            &[0],
            &materials,
            &textures,
            TextureFilter::Trilinear,
            false,
            false,
            false,
            false,
            Vec3::default(),
            Vec3::default(),
            &vec![0; size * size],
            Some(&base_color),
            Some(&base_depth),
            &mut color,
            &mut depth,
        );
        assert_eq!(color[1 * size + 1], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn wall_surface_is_discarded_inside_matching_window_stencil() {
        let textures = vec![solid_texture(255, 0, 0, 255)];
        let wall_material = material(0, BlendMode::Opaque);
        let materials = [&wall_material];
        let mut wall = screen_triangle(2.0, 0);
        wall.wall_cutout_bit = visibility_group_bit("wall_back");
        let mut stencil = vec![0; 16 * 16];
        stencil[1 * 16 + 1] = visibility_group_bit("wall_back");
        let mut color = Vec::new();
        let mut depth = Vec::new();
        raster_tile_into(
            0,
            1,
            16,
            &[wall],
            &[0],
            &materials,
            &textures,
            TextureFilter::Trilinear,
            false,
            false,
            false,
            false,
            Vec3::default(),
            Vec3::default(),
            &stencil,
            None,
            None,
            &mut color,
            &mut depth,
        );
        assert_eq!(color[1 * 16 + 1], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(color[2 * 16 + 1], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn alpha_test_discards_fragment() {
        let textures = vec![solid_texture(255, 0, 0, 64)];
        let mut alpha_test = material(0, BlendMode::Opaque);
        alpha_test.alpha_cutoff = 0.5;
        let materials = [&alpha_test];
        let result = render_tile(
            0,
            1,
            16,
            &[screen_triangle(2.0, 0)],
            &[0],
            &materials,
            &textures,
        );
        assert_eq!(result.color[1 * result.width + 1], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn normal_and_additive_blending_match_expected_values() {
        let textures = vec![
            solid_texture(0, 0, 255, 255),
            solid_texture(255, 0, 0, 128),
            solid_texture(0, 255, 0, 128),
        ];
        let opaque_material = material(0, BlendMode::Opaque);
        let mut normal_material = material(1, BlendMode::Normal);
        normal_material.depth_write = false;
        let mut additive_material = material(2, BlendMode::Additive);
        additive_material.depth_write = false;
        let materials = [&opaque_material, &normal_material, &additive_material];
        let opaque = screen_triangle(8.0, 0);
        let normal = screen_triangle(4.0, 1);
        let additive = screen_triangle(3.0, 2);
        let result = render_tile(
            0,
            1,
            16,
            &[opaque, normal, additive],
            &[0, 1, 2],
            &materials,
            &textures,
        );
        let pixel = result.color[1 * result.width + 1];
        assert!((pixel[0] - 128.0 / 255.0).abs() < 0.01);
        assert!((pixel[1] - 128.0 / 255.0).abs() < 0.01);
        assert!((pixel[2] - 127.0 / 255.0).abs() < 0.01);
    }

    #[test]
    fn triangle_crossing_tile_boundary_renders_both_tiles() {
        let texture = vec![solid_texture(255, 255, 255, 255)];
        let triangle = Triangle {
            v: [
                vertex(28.0, 2.0, 1.0),
                vertex(28.0, 20.0, 1.0),
                vertex(38.0, 2.0, 1.0),
            ],
            material: 0,
            lod: 0.0,
            min_x: 28,
            max_x: 38,
            min_y: 2,
            max_y: 20,
            wall_cutout_bit: 0,
        };
        let tile_material = material(0, BlendMode::Opaque);
        let materials = [&tile_material];
        let left = render_tile(
            0,
            2,
            64,
            std::slice::from_ref(&triangle),
            &[0],
            &materials,
            &texture,
        );
        let right = render_tile(1, 2, 64, &[triangle], &[0], &materials, &texture);
        assert!(left.color.iter().any(|pixel| pixel[0] > 0.9));
        assert!(right.color.iter().any(|pixel| pixel[0] > 0.9));
    }

    #[test]
    fn camera_billboard_keeps_local_axes_screen_aligned() {
        let material = material(0, BlendMode::Opaque);
        let mut object = identity_object(
            vec![Vertex {
                position: Vec3::new(1.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                uv: Vec2::new(0.0, 0.0),
                color: Vec3::new(1.0, 1.0, 1.0),
            }],
            vec![],
            material,
        );
        object.billboard = Some("camera".to_string());
        let first_camera = Camera::new(0.0, 50.0, 10.0, 100);
        let second_camera = Camera::new(std::f32::consts::FRAC_PI_2, 50.0, 10.0, 100);
        let first = transformed_vertices(&object, &first_camera)[0];
        let second = transformed_vertices(&object, &second_camera)[0];
        assert!((first.x - second.x).abs() < 1e-4);
        assert!((first.y - second.y).abs() < 1e-4);
    }

    #[test]
    fn backface_culling_rejects_reversed_winding() {
        let camera = Camera::new(0.0, 50.0, 10.0, 100);
        let world = |screen_x: f32, screen_y: f32| Vertex {
            position: camera.eye + camera.right * screen_x
                - camera.up * screen_y
                - camera.back * 10.0,
            normal: camera.back,
            uv: Vec2::new(0.0, 0.0),
            color: Vec3::new(1.0, 1.0, 1.0),
        };
        let mut face_material = material(0, BlendMode::Opaque);
        face_material.double_sided = false;
        let front = identity_object(
            vec![world(-1.0, -1.0), world(-1.0, 1.0), world(1.0, -1.0)],
            vec![0, 1, 2],
            face_material.clone(),
        );
        let back = identity_object(front.vertices.clone(), vec![0, 2, 1], face_material);
        let textures = vec![solid_texture(255, 255, 255, 255)];
        let front_scene = Scene {
            extent: 10.0,
            objects: vec![front],
            textures,
            background_top: Vec3::default(),
            background_bottom: Vec3::default(),
        };
        let mut front_renderer = Renderer::new(front_scene);
        front_renderer.prepare_triangles(&camera);
        assert_eq!(front_renderer.triangles.len(), 1);
        let back_scene = Scene {
            extent: 10.0,
            objects: vec![back],
            textures: vec![solid_texture(255, 255, 255, 255)],
            background_top: Vec3::default(),
            background_bottom: Vec3::default(),
        };
        let mut back_renderer = Renderer::new(back_scene);
        back_renderer.prepare_triangles(&camera);
        assert!(back_renderer.triangles.is_empty());
    }

    #[test]
    fn parallel_renderer_is_deterministic() {
        let scene = Scene {
            extent: 2.0,
            objects: vec![identity_object(
                vec![
                    Vertex {
                        position: Vec3::new(-1.0, 0.0, -1.0),
                        normal: Vec3::new(0.0, 1.0, 0.0),
                        uv: Vec2::new(0.0, 0.0),
                        color: Vec3::new(1.0, 1.0, 1.0),
                    },
                    Vertex {
                        position: Vec3::new(-1.0, 0.0, 1.0),
                        normal: Vec3::new(0.0, 1.0, 0.0),
                        uv: Vec2::new(0.0, 1.0),
                        color: Vec3::new(1.0, 1.0, 1.0),
                    },
                    Vertex {
                        position: Vec3::new(1.0, 0.0, -1.0),
                        normal: Vec3::new(0.0, 1.0, 0.0),
                        uv: Vec2::new(1.0, 0.0),
                        color: Vec3::new(1.0, 1.0, 1.0),
                    },
                ],
                vec![0, 1, 2],
                material(0, BlendMode::Opaque),
            )],
            textures: vec![solid_texture(200, 100, 50, 255)],
            background_top: Vec3::default(),
            background_bottom: Vec3::default(),
        };
        let mut renderer = Renderer::new(scene);
        let first = renderer.render(7, 180, 64, 50.0).to_vec();
        let second = renderer.render(7, 180, 64, 50.0).to_vec();
        assert_eq!(first, second);
    }
}
