use std::ops::{Add, AddAssign, Div, Mul, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn normalized(self) -> Self {
        let length = self.length();
        if length > 1e-8 {
            self / length
        } else {
            Self::new(0.0, 1.0, 0.0)
        }
    }
    pub fn component_mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
    pub fn component_div(self, rhs: Self) -> Self {
        Self::new(
            self.x / rhs.x.abs().max(1e-8),
            self.y / rhs.y.abs().max(1e-8),
            self.z / rhs.z.abs().max(1e-8),
        )
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat3 {
    pub columns: [Vec3; 3],
}

impl Mat3 {
    pub fn identity() -> Self {
        Self {
            columns: [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
        }
    }
    pub fn mul_vec3(self, value: Vec3) -> Vec3 {
        self.columns[0] * value.x + self.columns[1] * value.y + self.columns[2] * value.z
    }
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            columns: [
                self.mul_vec3(rhs.columns[0]),
                self.mul_vec3(rhs.columns[1]),
                self.mul_vec3(rhs.columns[2]),
            ],
        }
    }
    pub fn rotation_x(angle: f32) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self {
            columns: [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, cos, sin),
                Vec3::new(0.0, -sin, cos),
            ],
        }
    }
    pub fn rotation_z(angle: f32) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self {
            columns: [
                Vec3::new(cos, sin, 0.0),
                Vec3::new(-sin, cos, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
        }
    }
}

pub fn quaternion_matrix(value: [f32; 4]) -> Mat3 {
    let [x, y, z, w] = value;
    Mat3 {
        columns: [
            Vec3::new(
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + z * w),
                2.0 * (x * z - y * w),
            ),
            Vec3::new(
                2.0 * (x * y - z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z + x * w),
            ),
            Vec3::new(
                2.0 * (x * z + y * w),
                2.0 * (y * z - x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ],
    }
}

pub fn array3(value: &[f32]) -> Vec3 {
    Vec3::new(
        *value.first().unwrap_or(&0.0),
        *value.get(1).unwrap_or(&0.0),
        *value.get(2).unwrap_or(&0.0),
    )
}
