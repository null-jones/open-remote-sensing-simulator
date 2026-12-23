//! The tables of a scene, copied once a run (`orss.render.rust_loop.compile_scene`).

use std::sync::Arc;

use orss_kernel::geometry::{self, Geometry, Ground, Hits};
use orss_kernel::layers::{Entry, Layers};
use orss_kernel::sky::Sky;
use orss_kernel::texture::{Texels, Texture};
use orss_kernel::trace;
use orss_kernel::truth::Names;
use orss_kernel::vec::{D3, F3};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::tracing::{BasisRow, ImportanceRow, MaterialRow, bases_of, importance_of, material_of};
use crate::{copy_in, core_error, detached, input_error, zeros};

/// The named array of `tables`, copied.
pub(crate) fn array<T: Element + Clone + Default>(
    tables: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<Vec<T>> {
    let value = tables
        .get_item(name)?
        .ok_or_else(|| input_error(name, "is missing"))?;
    let buffer = PyBuffer::<T>::get(&value)?;
    copy_in(tables.py(), &buffer)
}

/// The array split into rows of `N`.
pub(crate) fn rows<T: Copy, const N: usize>(values: Vec<T>, name: &str) -> PyResult<Vec<[T; N]>> {
    let (rows, rest) = values.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(input_error(name, "has the wrong length"));
    }
    Ok(rows.to_vec())
}

fn finite(values: &[f64], name: &str) -> PyResult<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(input_error(name, "must be finite"))
    }
}

/// The entry of each material table row, and per entry its rows, their classes and whether the
/// marker is the mixture itself.
pub(crate) type LayersRow = (Vec<i32>, Vec<(Vec<u32>, Vec<i64>, bool, bool)>);

/// The images, each float values or 8-bit levels, and the textures made of them: (image,
/// height, width, the 256 values of the levels or none).
pub(crate) type TextureRows<'py> = (Vec<Bound<'py, PyAny>>, Vec<(usize, usize, usize, Vec<f32>)>);

fn textures_of(py: Python<'_>, (images, textures): TextureRows<'_>) -> PyResult<Vec<Texture>> {
    let images = images
        .iter()
        .map(|image| {
            let texels = match PyBuffer::<u8>::get(image) {
                Ok(levels) => Texels::Levels(copy_in(py, &levels)?),
                Err(_) => Texels::Values(copy_in(py, &PyBuffer::<f32>::get(image)?)?),
            };
            Ok(Arc::new(texels))
        })
        .collect::<PyResult<Vec<_>>>()?;
    textures
        .into_iter()
        .map(|(image, height, width, table)| {
            let texels = images
                .get(image)
                .ok_or_else(|| input_error("textures", "has an image out of range"))?;
            Texture::new(height, width, Arc::clone(texels), table).map_err(core_error)
        })
        .collect()
}

fn layers_of((entry_of, entries): LayersRow) -> Layers {
    Layers {
        entry_of,
        entries: entries
            .into_iter()
            .map(|(rows, classes, mixed, under_map)| Entry {
                rows,
                classes,
                mixed,
                under_map,
            })
            .collect(),
    }
}

/// The tables of one scene, shared by its tiles.
#[pyclass(frozen)]
pub(crate) struct Scene {
    pub data: Arc<trace::Scene>,
}

pub(crate) fn hits_of(found: &Bound<'_, PyDict>) -> PyResult<Hits> {
    Ok(Hits {
        index: array(found, "index")?,
        t: array(found, "t")?,
        instance: array(found, "instance")?,
        face: array(found, "face")?,
        u: array(found, "u")?,
        v: array(found, "v")?,
    })
}

fn triples(tables: &Bound<'_, PyDict>, name: &str) -> PyResult<Vec<D3>> {
    let values = array::<f64>(tables, name)?;
    finite(&values, name)?;
    rows(values, name)
}

fn geometry_of(tables: &Bound<'_, PyDict>) -> PyResult<Geometry> {
    let normals = triples(tables, "normals")?;
    let uvs = rows::<f64, 2>(array(tables, "uvs")?, "uvs")?;
    Ok(Geometry {
        v0: triples(tables, "v0")?,
        e1: triples(tables, "e1")?,
        e2: triples(tables, "e2")?,
        normals: rows(normals, "normals")?,
        smooth: array(tables, "smooth")?,
        uvs: rows(uvs, "uvs")?,
        slot: array(tables, "slot")?,
        face_offset: array(tables, "face_offset")?,
        mesh_of: array(tables, "mesh_of")?,
        linear: rows(array(tables, "linear")?, "linear")?,
        translation: triples(tables, "translation")?,
        normal_matrix: rows(array(tables, "normal_matrix")?, "normal_matrix")?,
        slot_offset: array(tables, "slot_offset")?,
        instance_id: array(tables, "instance_id")?,
        class_index: array(tables, "class_index")?,
        material: array(tables, "material")?,
    })
}

#[pymethods]
impl Scene {
    /// `tables` holds the geometry and per material row the names of its components.
    #[new]
    #[pyo3(signature = (tables, *, ground_material, ground_class, ground_origin_m, materials,
                        n_names, n_classes, keys, sky, importance, layers=None, textures=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tables: &Bound<'_, PyDict>,
        ground_material: u32,
        ground_class: u32,
        ground_origin_m: [f64; 2],
        materials: Vec<MaterialRow>,
        n_names: usize,
        n_classes: usize,
        keys: Vec<u64>,
        sky: Vec<BasisRow>,
        importance: Option<ImportanceRow>,
        layers: Option<LayersRow>,
        textures: Option<TextureRows<'_>>,
    ) -> PyResult<Self> {
        let scene = trace::Scene {
            geometry: geometry_of(tables)?,
            ground: Ground {
                material: ground_material,
                class: ground_class,
                origin_m: ground_origin_m,
            },
            materials: materials
                .into_iter()
                .map(material_of)
                .collect::<PyResult<_>>()?,
            layers: layers.map(layers_of).unwrap_or_default(),
            textures: textures
                .map(|t| textures_of(tables.py(), t))
                .transpose()?
                .unwrap_or_default(),
            names: Names {
                first: array(tables, "material_name")?,
                second: array(tables, "second_name")?,
                n_materials: n_names,
                n_classes,
                n_symbols: keys.len().max(1),
            },
            keys,
            sky: Sky::new(bases_of(sky)?).map_err(core_error)?,
            importance: importance.map(importance_of).transpose()?,
        };
        scene.check().map_err(core_error)?;
        Ok(Self {
            data: Arc::new(scene),
        })
    }

    /// What the rays (n, 3) see, given what the intersector found: the rays that see something
    /// written into `seen`, and their surfaces; returns how many.
    #[allow(clippy::too_many_arguments)]
    fn surfaces(
        &self,
        py: Python<'_>,
        origin: PyBuffer<f32>,
        direction: PyBuffer<f32>,
        found: &Bound<'_, PyDict>,
        seen: PyBuffer<i64>,
        point: PyBuffer<f64>,
        normals: PyBuffer<f32>,
        uv: PyBuffer<f32>,
        ids: PyBuffer<i64>,
    ) -> PyResult<usize> {
        let origin: Vec<F3> = rows(copy_in(py, &origin)?, "origin")?;
        let direction: Vec<F3> = rows(copy_in(py, &direction)?, "direction")?;
        if origin.len() != direction.len() {
            return Err(input_error("direction", "has the wrong length"));
        }
        let hits = hits_of(found)?;
        let n = origin.len();
        if seen.item_count() != n
            || point.item_count() != 3 * n
            || normals.item_count() != 6 * n
            || uv.item_count() != 2 * n
            || ids.item_count() != 2 * n
        {
            return Err(input_error("seen", "has the wrong length"));
        }
        let data = &self.data;
        let rays: Vec<(F3, F3)> = origin.into_iter().zip(direction).collect();
        let surfaces = detached(py, || {
            geometry::visible_surfaces(&data.geometry, &data.ground, &rays, &hits)
        })?;
        let mut index = zeros::<i64>(n)?;
        let mut p = zeros::<f64>(3 * n)?;
        let mut normal = zeros::<f32>(6 * n)?;
        let mut texture = zeros::<f32>(2 * n)?;
        let mut who = zeros::<i64>(2 * n)?;
        for (i, (ray, s)) in surfaces.iter().enumerate() {
            index[i] = i64::from(*ray);
            p[3 * i..3 * i + 3].copy_from_slice(&s.point_m);
            normal[6 * i..6 * i + 3].copy_from_slice(&s.geometric);
            normal[6 * i + 3..6 * i + 6].copy_from_slice(&s.shading);
            texture[2 * i..2 * i + 2].copy_from_slice(&s.uv);
            who[2 * i] = i64::from(s.material);
            who[2 * i + 1] = s.instance;
        }
        seen.copy_from_slice(py, &index)?;
        point.copy_from_slice(py, &p)?;
        normals.copy_from_slice(py, &normal)?;
        uv.copy_from_slice(py, &texture)?;
        ids.copy_from_slice(py, &who)?;
        Ok(surfaces.len())
    }
}

/// Ray origins moved off the surfaces at `points` (n, 3) with `normals`, towards `direction`.
#[pyfunction]
fn spawn(
    py: Python<'_>,
    points: PyBuffer<f64>,
    normals: PyBuffer<f32>,
    direction: PyBuffer<f32>,
    origin: PyBuffer<f32>,
) -> PyResult<()> {
    let points: Vec<D3> = rows(copy_in(py, &points)?, "points")?;
    let normals: Vec<F3> = rows(copy_in(py, &normals)?, "normals")?;
    let direction: Vec<F3> = rows(copy_in(py, &direction)?, "direction")?;
    let n = points.len();
    if normals.len() != n || direction.len() != n || origin.item_count() != 3 * n {
        return Err(input_error("origin", "has the wrong length"));
    }
    let mut out = zeros::<f32>(3 * n)?;
    for i in 0..n {
        let at = geometry::spawn(points[i], normals[i], direction[i]);
        out[3 * i..3 * i + 3].copy_from_slice(&at);
    }
    origin.copy_from_slice(py, &out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scene>()?;
    crate::tile::register(m)?;
    m.add_function(wrap_pyfunction!(spawn, m)?)?;
    Ok(())
}
