//! One tile of the loop as Python drives it (`orss.render.rust_loop.trace_block`): Python
//! answers each batch of rays with its intersector.

use std::sync::Arc;

use orss_kernel::histories::Merged;
use orss_kernel::layers::Answer;
use orss_kernel::trace::{self, Block, Settings, Traced, Wanted};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::scene::{Scene, hits_of};
use crate::tracing::{CameraRow, camera_of};
use crate::{copy_in, detached, input_error, zeros};

/// samples per pixel, max depth, roulette from, roulette survival, stratify, samples per batch,
/// noise sub-nets, surface shares, shadow splits, sun, byte budget, history limit.
type SettingsRow = (
    usize,
    usize,
    usize,
    f64,
    bool,
    usize,
    bool,
    bool,
    usize,
    [f64; 3],
    usize,
    usize,
);

/// A block of pixels being traced.
#[pyclass]
struct Tile {
    /// `None` once finished, or after an error.
    tile: Option<trace::Tile>,
    traced: Option<Traced>,
}

impl Tile {
    fn running(&mut self) -> PyResult<&mut trace::Tile> {
        self.tile
            .as_mut()
            .ok_or_else(|| input_error("tile", "is finished or has failed"))
    }

    fn done(&self) -> PyResult<&Traced> {
        self.traced
            .as_ref()
            .ok_or_else(|| input_error("tile", "is not finished"))
    }

    /// Runs `work` on the tile without the interpreter lock. After a failure the tile is gone.
    fn run(
        &mut self,
        py: Python<'_>,
        work: impl FnOnce(&mut trace::Tile) -> Result<(), orss_kernel::Error> + Send,
    ) -> PyResult<()> {
        let mut tile = self
            .tile
            .take()
            .ok_or_else(|| input_error("tile", "is finished or has failed"))?;
        let tile = detached(py, move || {
            work(&mut tile)?;
            Ok(tile)
        })?;
        self.tile = Some(tile);
        Ok(())
    }
}

fn write<T: pyo3::buffer::Element + Copy>(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    name: &str,
    values: &[T],
) -> PyResult<()> {
    let array = out
        .get_item(name)?
        .ok_or_else(|| input_error(name, "is missing"))?;
    let buffer = PyBuffer::<T>::get(&array)?;
    if buffer.item_count() != values.len() {
        return Err(input_error(name, "has the wrong length"));
    }
    buffer.copy_from_slice(py, values)
}

#[pymethods]
impl Tile {
    #[new]
    #[pyo3(signature = (scene, camera, settings, *, key, block, image_cols, noise_spectra,
                        n_wavelengths))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        scene: &Bound<'_, Scene>,
        camera: CameraRow,
        settings: SettingsRow,
        key: u64,
        block: (usize, usize, usize, usize),
        image_cols: usize,
        noise_spectra: PyBuffer<f64>,
        n_wavelengths: usize,
    ) -> PyResult<Self> {
        let scene = Arc::clone(&scene.get().data);
        let camera = camera_of(camera)?;
        let (spp, max_depth, roulette_from, roulette_survival, stratify_pixels, batch, ..) =
            settings;
        let (
            ..,
            noise_sub_nets,
            surface_shares,
            shadow_splits,
            sun,
            budget_bytes,
            history_limit_bytes,
        ) = settings;
        let settings = Settings {
            samples_per_pixel: spp,
            max_depth,
            roulette_from,
            roulette_survival,
            stratify_pixels,
            samples_per_batch: batch,
            noise_sub_nets,
            surface_shares,
            shadow_splits,
            sun,
            budget_bytes,
            history_limit_bytes,
        };
        let (row, col, rows, cols) = block;
        let block = Block {
            key,
            row,
            col,
            rows,
            cols,
            image_cols,
        };
        let noise = copy_in(py, &noise_spectra)?;
        let tile = detached(py, move || {
            trace::Tile::new(scene, camera, settings, block, noise, n_wavelengths)
        })?;
        Ok(Self {
            tile: Some(tile),
            traced: None,
        })
    }

    /// (what is wanted, how many): 0 done, 1 nearest hits of that many rays, 2 their
    /// occlusion, 3 the layers at that many hits ([`Tile::layer_request`]).
    fn wanted(&mut self) -> PyResult<(u8, usize)> {
        let tile = self.running()?;
        Ok(match tile.wanted() {
            Wanted::Done => (0, 0),
            Wanted::Hits => (1, tile.rays().len()),
            Wanted::Occlusion => (2, tile.rays().len()),
            Wanted::Layers => (3, tile.request().points_m.len()),
        })
    }

    /// Size of the merged histories so far (`Histories::table_size`), bytes.
    fn table_bytes(&mut self) -> PyResult<usize> {
        Ok(self.running()?.table_size())
    }

    /// How many picks the layer request asks for.
    fn picks(&mut self) -> PyResult<usize> {
        Ok(self.running()?.request().pick.len())
    }

    /// The hits on layered surfaces, written into the arrays of `out`
    /// (`orss.render.rust_loop.LayerHits`).
    fn layer_request(&mut self, py: Python<'_>, out: &Bound<'_, PyDict>) -> PyResult<()> {
        let request = self.running()?.request();
        write(py, out, "points_m", request.points_m.as_flattened())?;
        write(py, out, "material", &request.material)?;
        write(py, out, "source", &request.source)?;
        write(py, out, "pick", &request.pick)
    }

    /// The fractions (hits, widest surface) and the rows picked.
    fn layers(
        &mut self,
        py: Python<'_>,
        fractions: PyBuffer<f64>,
        picked: PyBuffer<i64>,
    ) -> PyResult<()> {
        let answer = Answer {
            fractions: copy_in(py, &fractions)?,
            picked: copy_in(py, &picked)?,
        };
        self.run(py, move |tile| tile.layers(answer))
    }

    /// The rays asked about, written into `origin` and `direction` (n * 3,).
    fn rays(
        &mut self,
        py: Python<'_>,
        origin: PyBuffer<f32>,
        direction: PyBuffer<f32>,
    ) -> PyResult<()> {
        let rays = self.running()?.rays();
        let n = rays.len();
        if origin.item_count() != 3 * n || direction.item_count() != 3 * n {
            return Err(input_error("origin", "has the wrong length"));
        }
        let (mut o, mut d) = (zeros::<f32>(3 * n)?, zeros::<f32>(3 * n)?);
        for (i, (from, towards)) in rays.iter().enumerate() {
            o[3 * i..3 * i + 3].copy_from_slice(from);
            d[3 * i..3 * i + 3].copy_from_slice(towards);
        }
        origin.copy_from_slice(py, &o)?;
        direction.copy_from_slice(py, &d)
    }

    /// The nearest hits: the arrays of `orss.render.intersect.Hits`.
    fn hits(&mut self, py: Python<'_>, found: &Bound<'_, PyDict>) -> PyResult<()> {
        let found = hits_of(found)?;
        self.run(py, move |tile| tile.hits(&found))
    }

    /// Whether each ray met anything (0 or 1).
    fn occluded(&mut self, py: Python<'_>, blocked: PyBuffer<u8>) -> PyResult<()> {
        let blocked = copy_in(py, &blocked)?;
        self.run(py, move |tile| tile.occluded(&blocked))
    }

    /// Merges the records; returns the sizes of what [`Tile::results`] writes.
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tile = self
            .tile
            .take()
            .ok_or_else(|| input_error("tile", "is finished or has failed"))?;
        let counted = tile.counted_bytes();
        let traced = detached(py, move || tile.finish())?;
        let sizes = PyDict::new(py);
        let stores: Vec<(usize, usize, usize, u64)> = traced
            .stores
            .iter()
            .map(|s| (s.key.len(), s.width, s.pixel.len(), s.n_records))
            .collect();
        sizes.set_item("stores", stores)?;
        sizes.set_item("shares", traced.summary.share.len())?;
        sizes.set_item("noise", traced.noise_sums.len())?;
        sizes.set_item("groups", traced.groups)?;
        sizes.set_item("vertices", traced.vertices)?;
        sizes.set_item("truncated", traced.truncated)?;
        sizes.set_item("counted_bytes", counted)?;
        self.traced = Some(traced);
        Ok(sizes)
    }

    /// The histories of store `number`, written into the arrays of `out`.
    fn histories(&self, py: Python<'_>, number: usize, out: &Bound<'_, PyDict>) -> PyResult<()> {
        let store: &Merged = self
            .done()?
            .stores
            .get(number)
            .ok_or_else(|| input_error("number", "is not a store of this trace"))?;
        write(py, out, "key", &store.key)?;
        write(py, out, "symbols", &store.symbols)?;
        write(py, out, "length", &store.length)?;
        write(py, out, "pixel", &store.pixel)?;
        write(py, out, "pair_key", &store.pair_key)?;
        write(py, out, "weight", &store.weight)
    }

    /// The truth sums and the noise sums, written into the arrays of `out`.
    fn results(&self, py: Python<'_>, out: &Bound<'_, PyDict>) -> PyResult<()> {
        let traced = self.done()?;
        let (truth, summary) = (&traced.truth, &traced.summary);
        write(py, out, "material", &truth.material)?;
        write(py, out, "classes", &truth.classes)?;
        write(py, out, "count", &truth.count)?;
        write(py, out, "shadow", &truth.shadow)?;
        write(py, out, "height", &truth.height_m)?;
        write(py, out, "missed", &truth.missed)?;
        write(py, out, "instance_id", &summary.instance_id)?;
        write(py, out, "instance_class", &summary.instance_class)?;
        write(py, out, "share_pixel", &summary.share_pixel)?;
        write(py, out, "share_symbol", &summary.share_symbol)?;
        write(py, out, "share", &summary.share)?;
        write(py, out, "noise", &traced.noise_sums)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tile>()
}
