use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use serde::Deserialize;

use crate::math::{Mat3, Vec2, Vec3, array3, quaternion_matrix};

#[derive(Deserialize)]
struct RefUri {
    uri: String,
}

#[derive(Deserialize)]
struct CameraDef {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

#[derive(Deserialize)]
struct BackgroundDef {
    top: Vec<f32>,
    bottom: Vec<f32>,
}

#[derive(Deserialize)]
struct VideoBatchDef {
    atlas_uri: String,
    positions_uri: String,
    normals_uri: String,
    uv_uri: String,
    colors_uri: String,
    indices_uri: String,
    #[serde(default)]
    double_sided: bool,
    #[serde(default)]
    alpha_cutoff: f32,
    #[serde(default)]
    visibility_group: String,
    #[serde(default)]
    wall_surface: bool,
}

#[derive(Deserialize)]
struct SubmeshDef {
    material_id: String,
    indices_uri: String,
}

#[derive(Deserialize)]
struct MeshDef {
    mesh_id: String,
    positions: RefUri,
    normals: RefUri,
    #[serde(default)]
    uv0: Option<RefUri>,
    #[serde(default, rename = "uv1")]
    _uv1: Option<RefUri>,
    #[serde(default, rename = "colors")]
    _colors: Option<RefUri>,
    submeshes: Vec<SubmeshDef>,
}

#[derive(Deserialize, Clone)]
struct MaterialDef {
    material_id: String,
    #[serde(default = "white")]
    color: Vec<f32>,
    #[serde(default)]
    texture_uri: Option<String>,
    #[serde(default)]
    texture_repeat: Option<Vec<f32>>,
    #[serde(default)]
    transparent: bool,
    #[serde(default)]
    alpha_cutoff: f32,
    #[serde(default)]
    double_sided: bool,
    #[serde(default)]
    effect_material: bool,
    #[serde(default)]
    emission_intensity: f32,
    #[serde(default)]
    blend_mode: Option<String>,
    #[serde(default)]
    fresnel_min_opacity: Option<f32>,
    #[serde(default)]
    fresnel_max_opacity: Option<f32>,
    #[serde(default)]
    fresnel_power: Option<f32>,
}

fn white() -> Vec<f32> {
    vec![1.0, 1.0, 1.0, 1.0]
}

#[derive(Deserialize)]
struct NodeDef {
    mesh_id: String,
    #[serde(default)]
    position: Vec<f32>,
    #[serde(default)]
    rotation: Vec<f32>,
    #[serde(default)]
    scale: Vec<f32>,
    #[serde(default)]
    billboard_mode: Option<String>,
    #[serde(default)]
    effect_category: Option<String>,
    #[serde(default)]
    particle_rotation: f32,
    #[serde(default)]
    visibility_group: String,
    #[serde(default)]
    stencil_mask: bool,
    #[serde(default)]
    wall_surface: bool,
}

#[derive(Deserialize)]
struct NativeSceneDef {
    schema_version: u32,
    camera: CameraDef,
    #[serde(default)]
    background: Option<BackgroundDef>,
    #[serde(default)]
    video_batches: Vec<VideoBatchDef>,
    #[serde(default)]
    meshes: Vec<MeshDef>,
    #[serde(default)]
    materials: Vec<MaterialDef>,
    #[serde(default)]
    nodes: Vec<NodeDef>,
}

#[derive(Clone, Copy)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    pub color: Vec3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    Opaque,
    Normal,
    Additive,
}

#[derive(Clone)]
pub struct Material {
    pub texture: usize,
    pub color: Vec3,
    pub opacity: f32,
    pub repeat: Vec2,
    pub wrap: bool,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub blend: BlendMode,
    pub depth_write: bool,
    pub unlit: bool,
    pub fresnel_opacity: Option<[f32; 3]>,
}

pub struct Object {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: Material,
    pub position: Vec3,
    pub rotation: Mat3,
    pub scale: Vec3,
    pub billboard: Option<String>,
    pub effect: bool,
    pub particle_rotation: f32,
    pub visibility_group: String,
    pub stencil_mask: bool,
    pub wall_surface: bool,
}

pub struct MipLevel {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}
pub struct Texture {
    pub levels: Vec<MipLevel>,
}

impl Texture {
    fn load(path: &Path) -> Result<Self> {
        let image = image::open(path)
            .with_context(|| format!("decode texture {}", path.display()))?
            .to_rgba8();
        let mut levels = Vec::new();
        let mut current = image;
        loop {
            let next = if levels.len() < 4 && (current.width() > 1 || current.height() > 1) {
                Some(image::imageops::resize(
                    &current,
                    (current.width() / 2).max(1),
                    (current.height() / 2).max(1),
                    FilterType::Triangle,
                ))
            } else {
                None
            };
            levels.push(MipLevel {
                width: current.width() as usize,
                height: current.height() as usize,
                data: current.into_raw(),
            });
            let Some(next) = next else { break };
            current = next;
        }
        Ok(Self { levels })
    }
}

pub struct Scene {
    pub extent: f32,
    pub objects: Vec<Object>,
    pub textures: Vec<Texture>,
    pub background_top: Vec3,
    pub background_bottom: Vec3,
}

fn read_f32(path: &Path, width: usize) -> Result<Vec<Vec<f32>>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() % (4 * width) != 0 {
        bail!("invalid f32 array {}", path.display());
    }
    Ok(bytes
        .chunks_exact(4 * width)
        .map(|row| {
            row.chunks_exact(4)
                .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
                .collect()
        })
        .collect())
}

fn read_u32(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() % 4 != 0 {
        bail!("invalid u32 array {}", path.display());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|value| u32::from_le_bytes(value.try_into().unwrap()))
        .collect())
}

fn texture_id(
    root: &Path,
    uri: Option<&str>,
    cache: &mut HashMap<PathBuf, usize>,
    textures: &mut Vec<Texture>,
) -> Result<usize> {
    let path = uri.map(|value| root.join(value));
    if let Some(path) = path {
        if let Some(value) = cache.get(&path) {
            return Ok(*value);
        }
        let value = textures.len();
        textures.push(Texture::load(&path)?);
        cache.insert(path, value);
        Ok(value)
    } else {
        let key = PathBuf::from("__white__");
        if let Some(value) = cache.get(&key) {
            return Ok(*value);
        }
        let value = textures.len();
        textures.push(Texture {
            levels: vec![MipLevel {
                width: 1,
                height: 1,
                data: vec![255, 255, 255, 255],
            }],
        });
        cache.insert(key, value);
        Ok(value)
    }
}

fn material_from(
    root: &Path,
    value: &MaterialDef,
    cache: &mut HashMap<PathBuf, usize>,
    textures: &mut Vec<Texture>,
) -> Result<Material> {
    let source = &value.color;
    let mut color = Vec3::new(
        *source.first().unwrap_or(&1.0),
        *source.get(1).unwrap_or(&1.0),
        *source.get(2).unwrap_or(&1.0),
    );
    let opacity = *source.get(3).unwrap_or(&1.0);
    let blend = if value.blend_mode.as_deref() == Some("additive") {
        BlendMode::Additive
    } else if value.transparent || value.effect_material || opacity < 0.999 {
        BlendMode::Normal
    } else {
        BlendMode::Opaque
    };
    if value.effect_material {
        let intensity = value.emission_intensity.max(1.0);
        color = color * intensity;
        let peak = color.x.max(color.y).max(color.z).max(1.0);
        color = color / peak;
    }
    let repeat = value
        .texture_repeat
        .as_ref()
        .map(|item| Vec2::new(*item.first().unwrap_or(&1.0), *item.get(1).unwrap_or(&1.0)))
        .unwrap_or(Vec2::new(1.0, 1.0));
    Ok(Material {
        texture: texture_id(root, value.texture_uri.as_deref(), cache, textures)?,
        color,
        opacity,
        repeat,
        wrap: value.texture_repeat.is_some(),
        alpha_cutoff: value.alpha_cutoff,
        double_sided: value.double_sided,
        blend,
        depth_write: !value.transparent && !value.effect_material,
        unlit: value.effect_material,
        fresnel_opacity: value
            .fresnel_min_opacity
            .zip(value.fresnel_max_opacity)
            .map(|(minimum, maximum)| {
                [
                    minimum.clamp(0.0, 1.0),
                    maximum.clamp(0.0, 1.0),
                    value.fresnel_power.unwrap_or(5.0).max(0.01),
                ]
            }),
    })
}

fn vec3_or(value: &[f32], fallback: Vec3) -> Vec3 {
    if value.len() >= 3 {
        array3(value)
    } else {
        fallback
    }
}

fn quat_or(value: &[f32]) -> Mat3 {
    if value.len() >= 4 {
        quaternion_matrix([value[0], value[1], value[2], value[3]])
    } else {
        Mat3::identity()
    }
}

impl Scene {
    pub fn load(path: &Path) -> Result<Self> {
        let root = path.parent().context("scene path has no parent")?;
        let value: NativeSceneDef = serde_json::from_slice(&fs::read(path)?)?;
        if value.schema_version != 2 {
            bail!("unsupported native scene schema {}", value.schema_version);
        }
        let extent = value
            .camera
            .left
            .abs()
            .max(value.camera.right.abs())
            .max(value.camera.top.abs())
            .max(value.camera.bottom.abs())
            * 1.05;
        let mut textures = Vec::new();
        let mut texture_cache = HashMap::new();
        let mut objects = Vec::new();

        for batch in value.video_batches {
            let positions = read_f32(&root.join(batch.positions_uri), 3)?;
            let normals = read_f32(&root.join(batch.normals_uri), 3)?;
            let uv = read_f32(&root.join(batch.uv_uri), 2)?;
            let colors = read_f32(&root.join(batch.colors_uri), 3)?;
            let vertices = positions
                .iter()
                .zip(normals.iter())
                .zip(uv.iter())
                .zip(colors.iter())
                .map(|(((p, n), uv), color)| Vertex {
                    position: array3(p),
                    normal: array3(n),
                    uv: Vec2::new(uv[0], uv[1]),
                    color: array3(color),
                })
                .collect();
            let texture = texture_id(
                root,
                Some(&batch.atlas_uri),
                &mut texture_cache,
                &mut textures,
            )?;
            objects.push(Object {
                vertices,
                indices: read_u32(&root.join(batch.indices_uri))?,
                material: Material {
                    texture,
                    color: Vec3::new(1.0, 1.0, 1.0),
                    opacity: 1.0,
                    repeat: Vec2::new(1.0, 1.0),
                    wrap: false,
                    alpha_cutoff: batch.alpha_cutoff,
                    double_sided: batch.double_sided,
                    blend: BlendMode::Opaque,
                    depth_write: true,
                    unlit: false,
                    fresnel_opacity: None,
                },
                position: Vec3::default(),
                rotation: Mat3::identity(),
                scale: Vec3::new(1.0, 1.0, 1.0),
                billboard: None,
                effect: false,
                particle_rotation: 0.0,
                visibility_group: batch.visibility_group,
                stencil_mask: false,
                wall_surface: batch.wall_surface,
            });
        }

        let materials: HashMap<_, _> = value
            .materials
            .iter()
            .map(|item| (item.material_id.clone(), item.clone()))
            .collect();
        let meshes: HashMap<_, _> = value
            .meshes
            .into_iter()
            .map(|item| (item.mesh_id.clone(), item))
            .collect();
        for node in value.nodes {
            let mesh = meshes
                .get(&node.mesh_id)
                .with_context(|| format!("missing mesh {}", node.mesh_id))?;
            let positions = read_f32(&root.join(&mesh.positions.uri), 3)?;
            let normals = read_f32(&root.join(&mesh.normals.uri), 3)?;
            let uv = if let Some(value) = &mesh.uv0 {
                read_f32(&root.join(&value.uri), 2)?
            } else {
                vec![vec![0.0, 0.0]; positions.len()]
            };
            let vertices: Vec<Vertex> = positions
                .iter()
                .zip(normals.iter())
                .zip(uv.iter())
                .map(|((p, n), uv)| Vertex {
                    position: array3(p),
                    normal: array3(n),
                    uv: Vec2::new(uv[0], uv[1]),
                    color: Vec3::new(1.0, 1.0, 1.0),
                })
                .collect();
            for part in &mesh.submeshes {
                let definition = materials
                    .get(&part.material_id)
                    .with_context(|| format!("missing material {}", part.material_id))?;
                objects.push(Object {
                    vertices: vertices.clone(),
                    indices: read_u32(&root.join(&part.indices_uri))?,
                    material: material_from(root, definition, &mut texture_cache, &mut textures)?,
                    position: vec3_or(&node.position, Vec3::default()),
                    rotation: quat_or(&node.rotation),
                    scale: vec3_or(&node.scale, Vec3::new(1.0, 1.0, 1.0)),
                    billboard: node.billboard_mode.clone(),
                    effect: node.effect_category.is_some(),
                    particle_rotation: node.particle_rotation,
                    visibility_group: node.visibility_group.clone(),
                    stencil_mask: node.stencil_mask,
                    wall_surface: node.wall_surface,
                });
            }
        }
        let (background_top, background_bottom) = value
            .background
            .map(|background| (array3(&background.top), array3(&background.bottom)))
            .unwrap_or((Vec3::default(), Vec3::default()));
        Ok(Self {
            extent,
            objects,
            textures,
            background_top,
            background_bottom,
        })
    }
}
