//! The tables of a scene, copied once a run (`orss.render.rust_loop.compile_scene`).

use std::sync::Arc;

use orss_kernel::geometry::{self, Geometry, Ground, Hits};
use orss_kernel::vec::{D3, F3};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

pub(crate) struct SceneData {
    pub geometry: Geometry,
    pub ground: Ground,
}

/// The tables of one scene, shared by its tiles.
#[pyclass(frozen)]
pub(crate) struct Scene {
    pub data: Arc<SceneData>,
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
    #[new]
    #[pyo3(signature = (tables, *, ground_material, ground_class, ground_origin_m, n_materials,
                        n_classes))]
    fn new(
        tables: &Bound<'_, PyDict>,
        ground_material: u32,
        ground_class: u32,
        ground_origin_m: [f64; 2],
        n_materials: usize,
        n_classes: usize,
    ) -> PyResult<Self> {
        let geometry = geometry_of(tables)?;
        geometry
            .check(n_materials, n_classes)
            .map_err(core_error)?;
        if ground_material as usize >= n_materials || ground_class as usize >= n_classes {
            return Err(input_error("ground", "has an index outside its table"));
        }
        let ground = Ground {
            material: ground_material,
            class: ground_class,
            origin_m: ground_origin_m,
        };
        Ok(Self {
            data: Arc::new(SceneData { geometry, ground }),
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
        let hits = Hits {
            index: array(found, "index")?,
            t: array(found, "t")?,
            instance: array(found, "instance")?,
            face: array(found, "face")?,
            u: array(found, "u")?,
            v: array(found, "v")?,
        };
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
    m.add_function(wrap_pyfunction!(spawn, m)?)?;
    Ok(())
}
