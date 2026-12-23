//! What a hit looks like: `orss.render.geometry.Geometry.surface`, the flat ground and the
//! offset of a spawned ray (`orss.render.tracer._Tracer.hits` and `spawn`).

use crate::Error;
use crate::vec::{self, D3, F3};

/// Offset of a spawned ray from its surface, relative to 1 m plus the largest coordinate.
const RAY_OFFSET: f64 = 1.0 / (1u64 << 20) as f64;

/// The meshes of a scene and their instances, as flat tables.
#[derive(Default)]
pub struct Geometry {
    /// Per face of the unique meshes.
    pub v0: Vec<D3>,
    pub e1: Vec<D3>,
    pub e2: Vec<D3>,
    /// Unit normals of the three corners.
    pub normals: Vec<[D3; 3]>,
    pub smooth: Vec<u8>,
    pub uvs: Vec<[[f64; 2]; 3]>,
    pub slot: Vec<u32>,
    /// Per mesh: its first face.
    pub face_offset: Vec<u32>,
    /// Per instance.
    pub mesh_of: Vec<u32>,
    pub linear: Vec<[f64; 9]>,
    pub translation: Vec<D3>,
    pub normal_matrix: Vec<[f64; 9]>,
    pub slot_offset: Vec<u32>,
    pub instance_id: Vec<i64>,
    pub class_index: Vec<u32>,
    /// Per instance and slot: the material.
    pub material: Vec<u32>,
}

/// The surface at a hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Surface {
    pub point_m: D3,
    /// Unit normal of the triangle, as wound.
    pub geometric: F3,
    /// Unit normal for scattering, on the same side.
    pub shading: F3,
    pub uv: [f32; 2],
    pub material: u32,
    /// -1 for the ground.
    pub instance: i64,
    /// The triangle of the instance's mesh, -1 for the ground.
    pub face: i64,
}

impl Geometry {
    fn faces_of(&self, mesh: usize) -> usize {
        let start = self.face_offset[mesh] as usize;
        let end = self
            .face_offset
            .get(mesh + 1)
            .map_or(self.v0.len(), |&e| e as usize);
        end - start
    }

    /// Refuses tables of different lengths and indices outside their tables.
    pub fn check(&self, n_materials: usize, n_classes: usize) -> Result<(), Error> {
        let faces = self.v0.len();
        let per_face = [
            self.e1.len(),
            self.e2.len(),
            self.normals.len(),
            self.smooth.len(),
            self.uvs.len(),
            self.slot.len(),
        ];
        if per_face.iter().any(|&n| n != faces) {
            return Err(Error::Length("geometry faces"));
        }
        let meshes = self.face_offset.len();
        if self.face_offset.windows(2).any(|w| w[0] > w[1])
            || self.face_offset.iter().any(|&o| o as usize > faces)
        {
            return Err(Error::Index("face_offset"));
        }
        let instances = self.mesh_of.len();
        let per_instance = [
            self.linear.len(),
            self.translation.len(),
            self.normal_matrix.len(),
            self.slot_offset.len(),
            self.instance_id.len(),
            self.class_index.len(),
        ];
        if per_instance.iter().any(|&n| n != instances) {
            return Err(Error::Length("geometry instances"));
        }
        if self.mesh_of.iter().any(|&m| m as usize >= meshes) {
            return Err(Error::Index("mesh_of"));
        }
        if self.class_index.iter().any(|&c| c as usize >= n_classes) {
            return Err(Error::Index("class_index"));
        }
        if self.material.iter().any(|&m| m as usize >= n_materials) {
            return Err(Error::Index("material_table"));
        }
        for (instance, &mesh) in self.mesh_of.iter().enumerate() {
            let start = self.face_offset[mesh as usize] as usize;
            let slots = self.slot[start..start + self.faces_of(mesh as usize)]
                .iter()
                .max()
                .map_or(0, |&s| s as usize + 1);
            if self.slot_offset[instance] as usize + slots > self.material.len() {
                return Err(Error::Index("slot_offset"));
            }
        }
        Ok(())
    }

    /// Whether `instance` and `face` of its mesh exist.
    #[inline]
    pub fn contains(&self, instance: i64, face: i64) -> bool {
        let Ok(instance) = usize::try_from(instance) else {
            return false;
        };
        let Ok(face) = usize::try_from(face) else {
            return false;
        };
        self.mesh_of
            .get(instance)
            .is_some_and(|&mesh| face < self.faces_of(mesh as usize))
    }

    /// The surface at barycentric `(u, v)` of a face that exists ([`Geometry::contains`]).
    #[inline]
    pub fn surface(&self, instance: usize, face: usize, u: f32, v: f32) -> Surface {
        let own_face = face as i64;
        let face = self.face_offset[self.mesh_of[instance] as usize] as usize + face;
        let (u, v) = (f64::from(u), f64::from(v));
        let (e1, e2) = (self.e1[face], self.e2[face]);
        let local: D3 = std::array::from_fn(|k| self.v0[face][k] + u * e1[k] + v * e2[k]);
        let moved = vec::apply(&self.linear[instance], local);
        let point_m = std::array::from_fn(|k| moved[k] + self.translation[instance][k]);
        let nm = &self.normal_matrix[instance];
        let geometric = vec::unit(vec::apply(nm, vec::cross(e1, e2)));
        let mut shading = geometric;
        if self.smooth[face] != 0 {
            let n = &self.normals[face];
            let mixed: D3 =
                std::array::from_fn(|k| (1.0 - u - v) * n[0][k] + u * n[1][k] + v * n[2][k]);
            let mut mixed = vec::unit(vec::apply(nm, mixed));
            // keep the shading normal on the geometric normal's side
            let side = mixed[0] * geometric[0] + mixed[1] * geometric[1] + mixed[2] * geometric[2];
            if side < 0.0 {
                mixed = mixed.map(|c| -c);
            }
            shading = mixed;
        }
        let t = &self.uvs[face];
        let uv =
            std::array::from_fn(|k| ((1.0 - u - v) * t[0][k] + u * t[1][k] + v * t[2][k]) as f32);
        let material = self.material[(self.slot_offset[instance] + self.slot[face]) as usize];
        Surface {
            point_m,
            geometric: geometric.map(|c| c as f32),
            shading: shading.map(|c| c as f32),
            uv,
            material,
            instance: instance as i64,
            face: own_face,
        }
    }
}

/// The flat ground z = 0 of a scene.
#[derive(Debug, Clone, Copy)]
pub struct Ground {
    pub material: u32,
    pub class: u32,
    /// Added to x and y to give the ground's texture coordinates, metres.
    pub origin_m: [f64; 2],
}

/// Distance along a ray to the ground, infinity if it does not meet it.
#[inline]
pub fn to_ground(origin: F3, direction: F3) -> f64 {
    let t = -f64::from(origin[2]) / f64::from(direction[2]);
    if t > 0.0 { t } else { f64::INFINITY }
}

/// Whether an object hit at `distance` (infinity: none) is what the ray sees, given where it
/// meets the ground: an object lying on the ground wins.
#[inline]
pub fn object_first(distance: f64, to_ground: f64) -> bool {
    distance.is_finite() && distance <= to_ground * (1.0 + 1e-6) + 1e-6
}

impl Ground {
    #[inline]
    pub fn surface(&self, origin: F3, direction: F3, distance: f64) -> Surface {
        let mut point_m: D3 =
            std::array::from_fn(|k| f64::from(origin[k]) + distance * f64::from(direction[k]));
        point_m[2] = 0.0;
        let uv = std::array::from_fn(|k| (point_m[k] + self.origin_m[k]) as f32);
        Surface {
            point_m,
            geometric: [0.0, 0.0, 1.0],
            shading: [0.0, 0.0, 1.0],
            uv,
            material: self.material,
            instance: -1,
            face: -1,
        }
    }
}

/// A ray origin moved off the surface, to the side that `direction` leaves from.
#[inline]
pub fn spawn(point_m: D3, normal: F3, direction: F3) -> F3 {
    let largest = point_m[0].abs().max(point_m[1].abs()).max(point_m[2].abs());
    let offset = RAY_OFFSET * (1.0 + largest);
    let dot = vec::dot(normal, direction);
    let side = if dot > 0.0 {
        1.0f64
    } else if dot < 0.0 {
        -1.0
    } else {
        0.0
    };
    std::array::from_fn(|k| (point_m[k] + offset * side * f64::from(normal[k])) as f32)
}

/// What the intersector found for a batch of rays (`orss.render.intersect.Hits`).
#[derive(Default)]
pub struct Hits {
    /// The ray of each hit, increasing.
    pub index: Vec<i64>,
    pub t: Vec<f32>,
    pub instance: Vec<i64>,
    pub face: Vec<i64>,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
}

/// Which rays of a batch see something (an object or the ground), and the surface they see.
pub fn visible_surfaces(
    geometry: &Geometry,
    ground: &Ground,
    rays: &[(F3, F3)],
    found: &Hits,
) -> Result<Vec<(u32, Surface)>, Error> {
    let n = found.index.len();
    if [
        found.t.len(),
        found.instance.len(),
        found.face.len(),
        found.u.len(),
        found.v.len(),
    ]
    .iter()
    .any(|&m| m != n)
    {
        return Err(Error::Length("hits"));
    }
    if found.index.windows(2).any(|w| w[0] >= w[1])
        || found
            .index
            .iter()
            .any(|&i| usize::try_from(i).map_or(true, |i| i >= rays.len()))
    {
        return Err(Error::Index("hits"));
    }
    let mut seen = Vec::with_capacity(rays.len());
    let mut at = 0;
    for (ray, &(origin, direction)) in rays.iter().enumerate() {
        let mut distance = f64::INFINITY;
        let mut object = None;
        if at < n && found.index[at] as usize == ray {
            distance = f64::from(found.t[at]);
            object = Some(at);
            at += 1;
        }
        let ground_at = to_ground(origin, direction);
        if let Some(k) = object.filter(|_| object_first(distance, ground_at)) {
            let (instance, face) = (found.instance[k], found.face[k]);
            if !geometry.contains(instance, face) {
                return Err(Error::Index("hits"));
            }
            let surface =
                geometry.surface(instance as usize, face as usize, found.u[k], found.v[k]);
            seen.push((ray as u32, surface));
        } else if ground_at.is_finite() {
            seen.push((ray as u32, ground.surface(origin, direction, ground_at)));
        }
    }
    Ok(seen)
}
