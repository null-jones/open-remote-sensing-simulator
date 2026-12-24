//! The loop of `orss.render.tracer.trace_block` for opaque Lambertian surfaces, leaves,
//! mixtures, texture maps and layered surfaces (whose fractions and picks the caller works out)
//! on the flat ground and instanced meshes. The same numbers are drawn for
//! the same (pixel, sample, bounce, purpose), in the same order of operations.
//!
//! It does not trace rays itself. A [`Tile`] is a machine that stops at each batch of rays:
//! [`Tile::step`] says which answer it waits for, the caller asks its intersector about
//! [`Tile::rays`] and hands the answer back.

use std::sync::Arc;

use crate::Error;
use crate::bsdf::{self, Material, NO_SYMBOL};
use crate::camera::Camera;
use crate::geometry::{self, Geometry, Ground, Hits, Surface};
use crate::histories::{Histories, Merged, vec_bytes};
use crate::layers::{self, Answer, Layers, Request};
use crate::net::{self, Net, Sobol};
use crate::sky::{Importance, Sky};
use crate::stream::{self, purpose};
use crate::texture::Texture;
use crate::truth::{Names, Summary, Truth};
use crate::vec::{self, F3};

/// Groups that each pixel's samples are split into for the noise estimate.
pub const NOISE_GROUPS: usize = 4;

/// What one scene holds, copied once a run.
pub struct Scene {
    pub geometry: Geometry,
    pub ground: Ground,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub layers: Layers,
    pub names: Names,
    /// One random number per spectrum: a history's key is their sum.
    pub keys: Vec<u64>,
    pub sky: Sky,
    pub importance: Option<Importance>,
}

impl Scene {
    /// Refuses indices outside their tables.
    pub fn check(&self) -> Result<(), Error> {
        let rows = self.materials.len();
        self.geometry.check(rows, self.names.n_classes)?;
        self.layers.check(rows, self.names.n_classes)?;
        let symbols = self.keys.len();
        if symbols > usize::from(u16::MAX) || self.names.n_symbols != symbols.max(1) {
            return Err(Error::Limit("spectra"));
        }
        let fits = |s: u32| s == NO_SYMBOL || (s as usize) < symbols;
        for m in &self.materials {
            if m.first as usize >= symbols || !fits(m.second) {
                return Err(Error::Index("materials"));
            }
            let maps = [m.scale, m.tint, m.weight];
            if maps
                .iter()
                .flatten()
                .any(|&t| t as usize >= self.textures.len())
            {
                return Err(Error::Index("materials"));
            }
            if !(0.0..=1.0).contains(&m.mix) || ((m.leaf || m.mix > 0.0) && m.second == NO_SYMBOL) {
                return Err(Error::Number("materials"));
            }
        }
        if self.ground.material as usize >= rows
            || self.ground.class as usize >= self.names.n_classes
        {
            return Err(Error::Index("ground"));
        }
        if self.names.first.len() != rows || self.names.second.len() != rows {
            return Err(Error::Length("material_name"));
        }
        let names = self.names.n_materials;
        if self
            .names
            .first
            .iter()
            .chain(&self.names.second)
            .any(|&n| n as usize >= names)
        {
            return Err(Error::Index("material_name"));
        }
        Ok(())
    }
}

/// Settings of one tile (`orss.render.tracer.TraceSettings` and what the call adds).
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub samples_per_pixel: usize,
    pub max_depth: usize,
    pub roulette_from: usize,
    pub roulette_survival: f64,
    pub stratify_pixels: bool,
    pub samples_per_batch: usize,
    pub noise_sub_nets: bool,
    pub surface_shares: bool,
    pub shadow_splits: usize,
    /// The unit vector towards the sun.
    pub sun: [f64; 3],
    /// Bytes the tile may hold.
    pub budget_bytes: usize,
    /// Most bytes of the histories' table by its counts ([`Histories::table_size`]).
    pub history_limit_bytes: usize,
}

/// Which pixels: (row, col, rows, cols) and the key of the run.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub key: u64,
    pub row: usize,
    pub col: usize,
    pub rows: usize,
    pub cols: usize,
    pub image_cols: usize,
}

/// What the tile waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    /// The nearest hit of each of the rays.
    Hits,
    /// Whether each of the rays meets anything.
    Occlusion,
    /// The fractions, and the materials picked, at the hits of [`Tile::request`].
    Layers,
    /// Nothing: the tile is traced.
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Hits,
    Probe,
    Layers,
    Sun,
    Sky,
    Done,
}

/// The state of a path between two vertices.
#[derive(Clone, Copy)]
struct Path {
    /// Virtual pixel: pixel * groups + group.
    pixel: u32,
    origin: F3,
    direction: F3,
    weight: f32,
    key: u64,
    /// Density of the direction, if it was sampled at a surface.
    pdf: f32,
    stream: u64,
    /// Which net of the pixel, which of its points, and which replicate of a split hit.
    net_pixel: u32,
    point: u32,
    replicate: u32,
    /// The split of this path's camera hit, or [`NONE`].
    split: u32,
}

/// No index.
const NONE: u32 = u32::MAX;

/// The surface vertex of a path. The hit point and whether the sun lights it are kept for
/// every vertex (ADR-0007).
struct Vertex {
    path: Path,
    surface: Surface,
    /// Both normals towards the side the ray came from.
    geometric: F3,
    shading: F3,
    lit: bool,
    /// The sun ray of this hit is known from the probe, and met something.
    cast: bool,
    blocked: bool,
    /// How many ways the camera hit is followed.
    times: f32,
    /// Towards the sky's sampled direction, and its density.
    towards: F3,
    density: f32,
    /// The second spectrum's weight and the factor on a mixture's first spectrum, here.
    mix: f32,
    tint: f32,
    /// The vertex this one is a way of (itself where the hit is not split).
    source: u32,
    /// On a layered surface: its entry and the hit's place in the request, else [`NONE`].
    entry: u32,
    hit: u32,
}

/// Path state plus its symbols: `symbols[i * stride..][..length]`.
struct Paths {
    state: Vec<Path>,
    symbols: Vec<u16>,
    stride: usize,
}

/// The split camera hits of a batch: per split the spectra that stand for the picked one.
#[derive(Default)]
struct Splits {
    /// (first, length) in `parts`.
    spans: Vec<(u32, u32)>,
    parts: Vec<(u16, f32)>,
}

impl Splits {
    #[inline]
    fn of(&self, number: u32) -> Option<&[(u16, f32)]> {
        self.spans
            .get(number as usize)
            .map(|&(first, length)| &self.parts[first as usize..(first + length) as usize])
    }
}

/// Records of one store: histories, and per history the product of the noise spectra.
struct Recorder {
    histories: Histories,
    groups: usize,
    /// (symbols, K), row by row; empty: no noise estimate.
    spectra: Vec<f64>,
    n_wavelengths: usize,
    /// (history, K)
    products: Vec<f64>,
    /// (virtual pixel, channels, K)
    sums: Vec<f64>,
    channels: usize,
    scratch: Vec<u16>,
}

impl Recorder {
    /// One record of the path's symbols and `symbol`, unless all of `weight` is 0. A record of
    /// one spectrum from a split camera hit (`split`) is written for each spectrum there, with
    /// its share as a factor (`orss.render.split`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        path: &Path,
        symbols: &[u16],
        symbol: Option<(u32, u64)>,
        channel: usize,
        weight: &[f32],
        split: &Splits,
        keys: &[u64],
    ) {
        if weight.iter().all(|&w| w == 0.0) {
            return;
        }
        let mut key = path.key;
        self.scratch.clear();
        self.scratch.extend_from_slice(symbols);
        if let Some((symbol, number)) = symbol {
            self.scratch.push(symbol as u16);
            key = key.wrapping_add(number);
        }
        if self.scratch.len() == 1
            && let Some(parts) = split.of(path.split)
        {
            let mut part = [0.0f32; 16];
            let part = &mut part[..weight.len()];
            for &(spectrum, share) in parts {
                if share == 0.0 {
                    continue;
                }
                for (p, w) in part.iter_mut().zip(weight) {
                    *p = w * share;
                }
                self.scratch[0] = spectrum;
                self.add(path, keys[usize::from(spectrum)], channel, part);
            }
        } else {
            self.add(path, key, channel, weight);
        }
    }

    /// The record of the spectra in `scratch`.
    #[inline]
    fn add(&mut self, path: &Path, key: u64, channel: usize, weight: &[f32]) {
        let k = self.n_wavelengths;
        let (row, new) = self.histories.row(key, &self.scratch);
        if new && k > 0 {
            let start = self.products.len();
            self.products.resize(start + k, 1.0);
            for &s in &self.scratch {
                let own = &self.spectra[usize::from(s) * k..][..k];
                for (product, value) in self.products[start..].iter_mut().zip(own) {
                    *product *= value;
                }
            }
        }
        let pixel = path.pixel / self.groups as u32;
        self.histories.add(pixel, row, channel, weight);
        if k > 0 {
            let product = &self.products[row as usize * k..][..k];
            let at = path.pixel as usize * self.channels;
            for (c, &value) in weight.iter().enumerate() {
                let sums = &mut self.sums[(at + channel + c) * k..][..k];
                for (sum, p) in sums.iter_mut().zip(product) {
                    *sum += f64::from(value) * p;
                }
            }
        }
    }
}

/// What a traced tile gives back.
pub struct Traced {
    /// One per record store of the trace.
    pub stores: Vec<Merged>,
    pub truth: Truth,
    pub summary: Summary,
    /// (virtual pixels, channels, K) sums of the noise estimate, or empty.
    pub noise_sums: Vec<f64>,
    pub groups: usize,
    pub vertices: u64,
    pub truncated: u64,
}

/// What a caller holds for each ray asked about: the ray, the hit and their copies, bytes.
const CALLER_BYTES_PER_RAY: usize = 150;

/// How far the area fractions of a hit may be from adding up to 1: far above the rounding of
/// the sum of any number of materials, far below a share that could be seen.
const FRACTION_SUM_TOLERANCE: f64 = 1e-6;

/// The picks the caller answers at a time (`orss.render.rust_loop.PICKS_AT_A_TIME`), and what it
/// holds meanwhile per pick and material of the widest surface: the fractions copied out for the
/// pick, their running sum and the comparison with it, bytes.
const PICKS_AT_A_TIME: usize = 1 << 16;
const CALLER_BYTES_PER_PICK_AND_MATERIAL: usize = 24;

/// One block of pixels being traced.
pub struct Tile {
    scene: Arc<Scene>,
    camera: Camera,
    settings: Settings,
    block: Block,
    sun32: F3,
    groups: usize,
    nets: usize,
    pixel_net: Net,
    direction_net: Net,
    sky_net: Net,
    /// Where a surface picks its material.
    pick_net: Option<Net>,
    sobol: Sobol,
    splits: Splits,
    request: Request,
    /// (request hits, `Layers::width`) of the current vertices.
    fractions: Vec<f64>,
    recorder: Recorder,
    truth: Truth,
    vertices: u64,
    truncated: u64,
    counted: usize,
    /// First sample of the next batch.
    next_sample: usize,
    bounce: usize,
    paths: Paths,
    at_vertex: Vec<Vertex>,
    /// Symbols of the paths at the vertices, with their stride and lengths.
    vertex_symbols: Paths,
    stage: Stage,
    /// The rays being asked about, and which vertex each belongs to.
    rays: Vec<(F3, F3)>,
    ray_of: Vec<u32>,
}

fn zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::Limit("memory"))?;
    values.resize(len, T::default());
    Ok(values)
}

impl Paths {
    fn empty(stride: usize) -> Self {
        Self {
            state: Vec::new(),
            symbols: Vec::new(),
            stride,
        }
    }

    /// The symbols of path `i`; every path of one bounce has the same length, `stride`.
    #[inline]
    fn symbols_of(&self, i: usize) -> &[u16] {
        &self.symbols[i * self.stride..(i + 1) * self.stride]
    }
}

impl Tile {
    /// The tile, stopped at its first camera rays. `noise_spectra` is `(symbols, K)`.
    pub fn new(
        scene: Arc<Scene>,
        camera: Camera,
        settings: Settings,
        block: Block,
        noise_spectra: Vec<f64>,
        n_wavelengths: usize,
    ) -> Result<Self, Error> {
        let spp = settings.samples_per_pixel;
        if spp == 0 || spp > net::MAX_POINTS {
            return Err(Error::Limit("samples_per_pixel"));
        }
        if settings.samples_per_batch == 0
            || settings.max_depth as u64 >= stream::MAX_BOUNCES
            || !(1..=16).contains(&settings.shadow_splits)
            || !(settings.roulette_survival > 0.0 && settings.roulette_survival <= 1.0)
            || !settings.sun.iter().all(|c| c.is_finite())
        {
            return Err(Error::Number("settings"));
        }
        let pixels = block
            .rows
            .checked_mul(block.cols)
            .filter(|&n| n > 0 && n < (1 << 26))
            .ok_or(Error::Limit("pixels"))?;
        if noise_spectra.len() != scene.keys.len() * n_wavelengths && n_wavelengths > 0 {
            return Err(Error::Length("noise_spectra"));
        }
        let groups = if n_wavelengths > 0 && spp >= NOISE_GROUPS {
            NOISE_GROUPS
        } else {
            1
        };
        let n_wavelengths = if groups > 1 { n_wavelengths } else { 0 };
        let nets = if settings.noise_sub_nets { groups } else { 1 };
        // what each net's pixels are numbered: with sub-nets, one for each group of a pixel
        let numbered: Vec<u64> = (0..pixels)
            .flat_map(|p| {
                let row = block.row + p / block.cols;
                let of_image = (row * block.image_cols + block.col + p % block.cols) as u64;
                (0..nets).map(move |n| of_image * nets as u64 + n as u64)
            })
            .collect();
        let per_net = spp.div_ceil(nets);
        let size = per_net.next_power_of_two();
        let channels = 1 + scene.sky.len();
        let sums = if n_wavelengths > 0 {
            pixels
                .checked_mul(groups * channels)
                .and_then(|n| n.checked_mul(n_wavelengths))
                .ok_or(Error::Limit("noise_wavelength_nm"))?
        } else {
            0
        };
        // the nets, the noise sums and the paths of one batch, before anything is allocated
        let paths = pixels * settings.samples_per_batch.min(spp) * settings.shadow_splits;
        let needed = (numbered.len() * size * 8)
            .saturating_add(sums.saturating_mul(8))
            .saturating_add(paths.saturating_mul(size_of::<Vertex>() + size_of::<Path>()));
        if needed > settings.budget_bytes {
            return Err(Error::Budget);
        }
        let pixel_net = Net::new(block.key, &numbered, per_net, 0)?;
        let mut direction_net = Net::new(block.key, &numbered, per_net, 1)?;
        let mut sky_net = Net::new(block.key, &numbered, per_net, 2)?;
        let mut pick_net = match scene.layers.picks() {
            true => Some(Net::new(block.key, &numbered, per_net, 3)?),
            false => None,
        };
        if nets == 1 && spp >= NOISE_GROUPS && spp.is_power_of_two() {
            let mut others = vec![(1, &mut direction_net), (2, &mut sky_net)];
            if let Some(net) = &mut pick_net {
                others.push((3, net));
            }
            net::link_blocks(block.key, &numbered, &pixel_net, &mut others, NOISE_GROUPS)?;
        }
        let recorder = Recorder {
            histories: Histories::new(pixels, channels),
            groups,
            spectra: noise_spectra,
            n_wavelengths,
            products: Vec::new(),
            sums: zeros(sums)?,
            channels,
            scratch: Vec::new(),
        };
        let truth = Truth::new(
            pixels,
            &scene.names,
            scene.geometry.mesh_of.len(),
            settings.surface_shares,
        );
        let mut tile = Self {
            sun32: settings.sun.map(|c| c as f32),
            sobol: Sobol::new(size * settings.shadow_splits),
            scene,
            camera,
            settings,
            block,
            groups,
            nets,
            pixel_net,
            direction_net,
            sky_net,
            pick_net,
            splits: Splits::default(),
            request: Request::default(),
            fractions: Vec::new(),
            recorder,
            truth,
            vertices: 0,
            truncated: 0,
            counted: 0,
            next_sample: 0,
            bounce: 0,
            paths: Paths::empty(0),
            at_vertex: Vec::new(),
            vertex_symbols: Paths::empty(0),
            stage: Stage::Done,
            rays: Vec::new(),
            ray_of: Vec::new(),
        };
        tile.next_batch();
        Ok(tile)
    }

    /// What the tile waits for, about [`Tile::rays`].
    pub fn wanted(&self) -> Wanted {
        match self.stage {
            Stage::Hits => Wanted::Hits,
            Stage::Layers => Wanted::Layers,
            Stage::Probe | Stage::Sun | Stage::Sky => Wanted::Occlusion,
            Stage::Done => Wanted::Done,
        }
    }

    /// Origin and unit direction of each ray asked about.
    pub fn rays(&self) -> &[(F3, F3)] {
        &self.rays
    }

    /// What is asked about the hits on layered surfaces ([`Wanted::Layers`]).
    pub fn request(&self) -> &Request {
        &self.request
    }

    fn next_batch(&mut self) {
        self.splits = Splits::default();
        let spp = self.settings.samples_per_pixel;
        self.rays.clear();
        if self.next_sample >= spp {
            self.stage = Stage::Done;
            return;
        }
        let start = self.next_sample;
        let count = self.settings.samples_per_batch.min(spp - start);
        self.next_sample += count;
        let block = self.block;
        let pixels = block.rows * block.cols;
        let mut state = Vec::with_capacity(pixels * count);
        let each = self.pixel_net.size() / self.groups.max(1);
        for pixel in 0..pixels {
            let row = block.row + pixel / block.cols;
            let col = block.col + pixel % block.cols;
            let of_image = (row * block.image_cols + col) as u64;
            for sample in start..start + count {
                let stream = stream::sample_stream(block.key, of_image, sample as u64);
                // sub-nets are dealt by sample number: the group decides which net is drawn from
                let group = if self.nets > 1 || self.groups == 1 || !spp.is_power_of_two() {
                    sample % self.groups
                } else {
                    self.pixel_net.index(pixel, sample) / each
                };
                let net_pixel = if self.nets > 1 {
                    pixel * self.groups + group
                } else {
                    pixel
                };
                let point = sample / self.nets;
                let jitter = if self.settings.stratify_pixels {
                    self.pixel_net.point(net_pixel, point, &self.sobol)
                } else {
                    [0, 1].map(|d| stream::uniform(stream, 0, purpose::JITTER + d))
                };
                let (origin, direction) = self.camera.ray(
                    col as f64 + f64::from(jitter[0]),
                    row as f64 + f64::from(jitter[1]),
                );
                state.push(Path {
                    pixel: (pixel * self.groups + group) as u32,
                    origin,
                    direction,
                    weight: 1.0,
                    key: 0,
                    pdf: 0.0,
                    stream,
                    net_pixel: net_pixel as u32,
                    point: point as u32,
                    replicate: 0,
                    split: NONE,
                });
            }
        }
        self.paths = Paths {
            state,
            symbols: Vec::new(),
            stride: 0,
        };
        self.bounce = 0;
        self.ask_hits();
    }

    fn ask_hits(&mut self) {
        self.rays.clear();
        self.rays
            .extend(self.paths.state.iter().map(|p| (p.origin, p.direction)));
        self.stage = Stage::Hits;
    }

    /// The answer to [`Wanted::Hits`].
    pub fn hits(&mut self, found: &Hits) -> Result<(), Error> {
        if self.stage != Stage::Hits {
            return Err(Error::Number("hits"));
        }
        let scene = Arc::clone(&self.scene);
        let seen = geometry::visible_surfaces(&scene.geometry, &scene.ground, &self.rays, found)?;
        let paths = std::mem::replace(&mut self.paths, Paths::empty(0));
        let spp = self.settings.samples_per_pixel as f32;
        let bounce = self.bounce;
        // paths that saw nothing
        let mut next = seen.iter().map(|s| s.0 as usize).peekable();
        let bases = scene.sky.len();
        let mut values = vec![0.0f32; bases];
        for (i, path) in paths.state.iter().enumerate() {
            if next.next_if_eq(&i).is_some() {
                continue;
            }
            if bounce == 0 {
                self.truth.missed[path.pixel as usize / self.groups] = 1;
            } else if bases > 0 {
                scene.sky.values(path.direction, &mut values);
                let weight = path.weight / spp;
                for v in &mut values {
                    *v *= weight;
                }
                if let Some(importance) = &scene.importance {
                    // the share of this direction that next-event estimation did not take
                    let other = importance.density(path.direction);
                    let share = path.pdf / (path.pdf + other).max(1e-30);
                    for v in &mut values {
                        *v *= share;
                    }
                }
                for (n, part) in values.chunks(16).enumerate() {
                    self.recorder.record(
                        path,
                        paths.symbols_of(i),
                        None,
                        1 + n * 16,
                        part,
                        &self.splits,
                        &scene.keys,
                    );
                }
            }
        }
        let originals = seen
            .iter()
            .filter(|s| paths.state[s.0 as usize].replicate == 0)
            .count() as u64;
        if bounce == self.settings.max_depth {
            self.truncated += originals;
            self.next_batch();
            return self.within_budget();
        }
        self.vertices += originals;
        let mut symbols = Paths::empty(paths.stride);
        symbols.symbols.reserve(seen.len() * paths.stride);
        self.at_vertex.clear();
        self.at_vertex.reserve(seen.len());
        for &(ray, surface) in &seen {
            let path = paths.state[ray as usize];
            symbols
                .symbols
                .extend_from_slice(paths.symbols_of(ray as usize));
            let back = vec::dot(surface.geometric, path.direction) > 0.0;
            let turn = |n: F3| if back { vec::neg(n) } else { n };
            self.at_vertex.push(Vertex {
                path,
                surface,
                geometric: turn(surface.geometric),
                shading: turn(surface.shading),
                lit: false,
                cast: false,
                blocked: false,
                times: 1.0,
                towards: [0.0; 3],
                density: 0.0,
                mix: 0.0,
                tint: 1.0,
                source: self.at_vertex.len() as u32,
                entry: scene
                    .layers
                    .entry(surface.material)
                    .map_or(NONE, |e| e as u32),
                hit: NONE,
            });
        }
        self.vertex_symbols = symbols;
        if bounce == 0 && self.settings.shadow_splits > 1 {
            self.ask_sun(Stage::Probe);
        } else {
            self.ask_layers();
        }
        self.within_budget()
    }

    /// Spawns a ray from each vertex that `towards` gives a direction for.
    fn ask(&mut self, stage: Stage, towards: impl Fn(&Vertex) -> Option<F3>) {
        self.rays.clear();
        self.ray_of.clear();
        for (i, vertex) in self.at_vertex.iter().enumerate() {
            if let Some(direction) = towards(vertex) {
                let origin = geometry::spawn(vertex.surface.point_m, vertex.geometric, direction);
                self.rays.push((origin, direction));
                self.ray_of.push(i as u32);
            }
        }
        self.stage = stage;
    }

    fn ask_sun(&mut self, stage: Stage) {
        let sun = self.sun32;
        let scene = Arc::clone(&self.scene);
        self.ask(stage, |v| {
            let leaf = scene.materials[v.surface.material as usize].leaf;
            (bsdf::faces(leaf, v.geometric, v.shading, sun) && !v.cast).then_some(sun)
        });
    }

    /// The answer to [`Wanted::Occlusion`]: whether each ray met anything.
    pub fn occluded(&mut self, blocked: &[u8]) -> Result<(), Error> {
        if blocked.len() != self.rays.len() {
            return Err(Error::Length("blocked"));
        }
        match self.stage {
            Stage::Probe => self.split(blocked),
            Stage::Sun => self.sun_records(blocked),
            Stage::Sky => {
                self.sky_records(blocked);
                self.scatter();
            }
            Stage::Hits | Stage::Layers | Stage::Done => return Err(Error::Number("blocked")),
        }
        self.within_budget()
    }

    /// The most the tile has held, and needs to be taken back, so far: bytes.
    pub fn table_size(&self) -> usize {
        self.recorder.histories.table_size()
    }

    pub fn counted_bytes(&self) -> usize {
        self.counted
    }

    /// What is reserved now, with what the caller holds for the rays it was asked about.
    fn held(&self) -> usize {
        let paths = |p: &Paths| vec_bytes(&p.state) + vec_bytes(&p.symbols);
        let recorder = &self.recorder;
        recorder.histories.bytes()
            + vec_bytes(&recorder.products)
            + vec_bytes(&recorder.sums)
            + self.truth.bytes()
            + self.pixel_net.bytes()
            + self.direction_net.bytes()
            + self.sky_net.bytes()
            + self.pick_net.as_ref().map_or(0, Net::bytes)
            + paths(&self.paths)
            + paths(&self.vertex_symbols)
            + vec_bytes(&self.at_vertex)
            + vec_bytes(&self.rays)
            + vec_bytes(&self.ray_of)
            + self.rays.len() * CALLER_BYTES_PER_RAY
            + self.fraction_bytes()
            + vec_bytes(&self.splits.spans)
            + vec_bytes(&self.splits.parts)
            + 2 * (vec_bytes(&self.request.points_m)
                + vec_bytes(&self.request.material)
                + vec_bytes(&self.request.source)
                + vec_bytes(&self.request.pick))
    }

    /// The area fractions and what goes with them: the core's copy and the caller's array it was
    /// copied from, and while a request waits for its answer what the caller makes of it (the
    /// weights of each surface and the one array they go into, the rows picked and the core's
    /// copy of those, and the fractions of one piece of the picks).
    fn fraction_bytes(&self) -> usize {
        let held = 2 * vec_bytes(&self.fractions);
        if self.stage != Stage::Layers {
            return held;
        }
        let width = self.scene.layers.width();
        let picks = self.request.pick.len();
        let answered = self.request.points_m.len() * width * size_of::<f64>();
        let picked = picks * size_of::<i64>();
        let piece = picks.min(PICKS_AT_A_TIME) * width * CALLER_BYTES_PER_PICK_AND_MATERIAL;
        held + 2 * (answered + picked) + piece
    }

    /// What [`Tile::finish`] and the copy of its result add: the merged table twice (the
    /// core's and the caller's) and a few arrays along the pairs.
    fn to_finish(&self) -> usize {
        let histories = &self.recorder.histories;
        2 * histories.merged_bytes() + 24 * histories.n_pairs()
    }

    fn within_budget(&mut self) -> Result<(), Error> {
        let needed = self.held().saturating_add(self.to_finish());
        self.counted = self.counted.max(needed);
        if needed > self.settings.budget_bytes
            || self.recorder.histories.table_size() > self.settings.history_limit_bytes
        {
            return Err(Error::Budget);
        }
        Ok(())
    }

    /// Follows the camera hits that get no direct sun `shadow_splits` ways.
    fn split(&mut self, blocked: &[u8]) {
        let below_ground = self.sun32[2] > 0.0;
        for (&i, (&hit, ray)) in self.ray_of.iter().zip(blocked.iter().zip(&self.rays)) {
            let vertex = &mut self.at_vertex[i as usize];
            vertex.cast = true;
            vertex.blocked = hit != 0 || (below_ground && ray.0[2] < 0.0);
        }
        let ways = self.settings.shadow_splits;
        let count = self.at_vertex.len();
        for i in 0..count {
            let vertex = &self.at_vertex[i];
            if vertex.cast && !vertex.blocked {
                continue;
            }
            let (path, surface) = (vertex.path, vertex.surface);
            let (geometric, shading) = (vertex.geometric, vertex.shading);
            let (cast, was_blocked) = (vertex.cast, vertex.blocked);
            let (source, entry) = (vertex.source, vertex.entry);
            for which in 1..ways {
                let mut again = path;
                again.weight /= ways as f32;
                again.stream = stream::replicate_stream(path.stream, which as u64);
                again.replicate = which as u32;
                self.at_vertex.push(Vertex {
                    path: again,
                    surface,
                    geometric,
                    shading,
                    lit: false,
                    cast,
                    blocked: was_blocked,
                    times: ways as f32,
                    towards: [0.0; 3],
                    density: 0.0,
                    mix: 0.0,
                    tint: 1.0,
                    source,
                    entry,
                    hit: NONE,
                });
                let start = i * self.vertex_symbols.stride;
                self.vertex_symbols
                    .symbols
                    .extend_from_within(start..start + self.vertex_symbols.stride);
            }
            let vertex = &mut self.at_vertex[i];
            vertex.times = ways as f32;
            vertex.path.weight /= ways as f32;
        }
        self.ask_layers();
    }

    /// Asks about the vertices on layered surfaces, if any, before the sun.
    fn ask_layers(&mut self) {
        let request = &mut self.request;
        request.points_m.clear();
        request.material.clear();
        request.source.clear();
        request.pick.clear();
        let bounce = self.bounce;
        for i in 0..self.at_vertex.len() {
            let vertex = &self.at_vertex[i];
            if vertex.entry == NONE {
                continue;
            }
            // the ways of a split hit lie where the hit does, which comes before them
            let hit = if vertex.source as usize == i {
                request.points_m.push(vertex.surface.point_m);
                request.material.push(i64::from(vertex.surface.material));
                request.points_m.len() as u32 - 1
            } else {
                self.at_vertex[vertex.source as usize].hit
            };
            if let Some(net) = &self.pick_net {
                let path = &vertex.path;
                let u = if bounce == 0 {
                    net.nested_point(
                        path.net_pixel as usize,
                        path.point as usize,
                        path.replicate as usize,
                        &self.sobol,
                    )[0]
                } else {
                    stream::uniform(path.stream, bounce as u64, purpose::PICK)
                };
                request.source.push(i64::from(hit));
                request.pick.push(f64::from(u));
            }
            self.at_vertex[i].hit = hit;
        }
        if self.request.points_m.is_empty() {
            self.ask_sun(Stage::Sun);
        } else {
            self.rays.clear();
            self.stage = Stage::Layers;
        }
    }

    /// The answer to [`Wanted::Layers`]: each pick takes its material, and at the camera hit
    /// the split over the diffuse ones is made.
    pub fn layers(&mut self, answer: Answer) -> Result<(), Error> {
        if self.stage != Stage::Layers {
            return Err(Error::Number("layers"));
        }
        let scene = Arc::clone(&self.scene);
        let width = scene.layers.width();
        if answer.fractions.len() != self.request.points_m.len() * width {
            return Err(Error::Length("fractions"));
        }
        if answer.picked.len() != self.request.pick.len() {
            return Err(Error::Length("picked"));
        }
        if !answer.fractions.iter().all(|f| f.is_finite() && *f >= 0.0) {
            return Err(Error::Number("fractions"));
        }
        if width > 0
            && !answer
                .fractions
                .chunks_exact(width)
                .all(|hit| (hit.iter().sum::<f64>() - 1.0).abs() <= FRACTION_SUM_TOLERANCE)
        {
            return Err(Error::Sum("fractions"));
        }
        let mut picked = answer.picked.iter();
        for vertex in &mut self.at_vertex {
            if vertex.entry == NONE {
                continue;
            }
            let entry = &scene.layers.entries[vertex.entry as usize];
            if self.pick_net.is_some() {
                let &row = picked.next().ok_or(Error::Length("picked"))?;
                let marker = i64::from(vertex.surface.material);
                let known = if entry.mixed {
                    row == marker
                } else {
                    entry.rows.iter().any(|&r| i64::from(r) == row)
                };
                if !known {
                    return Err(Error::Index("picked"));
                }
                vertex.surface.material = row as u32;
                if self.bounce == 0 {
                    let fractions = &answer.fractions[vertex.hit as usize * width..];
                    let first = self.splits.parts.len();
                    layers::split_shares(
                        &scene.materials,
                        entry,
                        &fractions[..entry.rows.len()],
                        vertex.surface.material,
                        &mut self.splits.parts,
                    );
                    let length = self.splits.parts.len() - first;
                    if length > 0 {
                        vertex.path.split = self.splits.spans.len() as u32;
                        self.splits.spans.push((first as u32, length as u32));
                    }
                }
            }
        }
        self.fractions = answer.fractions;
        self.ask_sun(Stage::Sun);
        self.within_budget()
    }

    /// The records of the sun at the vertices, the truth of camera hits, then the sky's rays.
    fn sun_records(&mut self, blocked: &[u8]) {
        let below_ground = self.sun32[2] > 0.0;
        let scene = Arc::clone(&self.scene);
        for vertex in &mut self.at_vertex {
            let leaf = scene.materials[vertex.surface.material as usize].leaf;
            vertex.lit = vertex.cast
                && !vertex.blocked
                && bsdf::faces(leaf, vertex.geometric, vertex.shading, self.sun32);
        }
        for (&i, (&hit, ray)) in self.ray_of.iter().zip(blocked.iter().zip(&self.rays)) {
            self.at_vertex[i as usize].lit = !(hit != 0 || (below_ground && ray.0[2] < 0.0));
        }
        // the maps of each vertex's material, now that it is known
        for vertex in &mut self.at_vertex {
            let material = &scene.materials[vertex.surface.material as usize];
            let look = |map: Option<u32>| {
                map.map(|t| scene.textures[t as usize].sample(vertex.surface.uv))
            };
            vertex.mix = look(material.weight).unwrap_or(material.mix);
            vertex.tint = look(material.tint).unwrap_or(1.0);
            if let Some(scale) = look(material.scale) {
                vertex.path.weight *= scale;
            }
        }
        if self.bounce == 0 {
            for vertex in self.at_vertex.iter().filter(|v| v.path.replicate == 0) {
                let layered = (vertex.entry != NONE).then(|| {
                    let entry = &scene.layers.entries[vertex.entry as usize];
                    let at = vertex.hit as usize * scene.layers.width();
                    (entry, &self.fractions[at..at + entry.rows.len()])
                });
                self.truth.first_hit(
                    vertex.path.pixel as usize / self.groups,
                    &vertex.surface,
                    vertex.lit,
                    &scene.materials[vertex.surface.material as usize],
                    layered,
                    &scene.materials,
                    (vertex.mix, vertex.tint),
                    vertex.path.weight * vertex.times,
                    &scene.names,
                    &scene.geometry,
                    &scene.ground,
                );
            }
        }
        let share = [(1.0 / self.settings.samples_per_pixel as f64) as f32];
        for i in 0..self.at_vertex.len() {
            if self.at_vertex[i].lit {
                self.light_records(i, self.sun32, 0, &share);
            }
        }
        let Some(importance) = &scene.importance else {
            self.scatter();
            return;
        };
        for vertex in &mut self.at_vertex {
            let path = &vertex.path;
            let numbers = if self.bounce == 0 {
                self.sky_net.nested_point(
                    path.net_pixel as usize,
                    path.point as usize,
                    path.replicate as usize,
                    &self.sobol,
                )
            } else {
                [0, 1].map(|d| stream::uniform(path.stream, self.bounce as u64, purpose::SKY + d))
            };
            (vertex.towards, vertex.density) = importance.sample(numbers);
            vertex.lit = false;
        }
        self.ask(Stage::Sky, |v| {
            let leaf = scene.materials[v.surface.material as usize].leaf;
            bsdf::faces(leaf, v.geometric, v.shading, v.towards).then_some(v.towards)
        });
    }

    fn sky_records(&mut self, blocked: &[u8]) {
        let scene = Arc::clone(&self.scene);
        let spp = self.settings.samples_per_pixel as f32;
        let mut share = vec![0.0f32; scene.sky.len()];
        for r in 0..self.rays.len() {
            // the ground hides what lies below it
            if blocked[r] != 0 || self.rays[r].0[2] < 0.0 {
                continue;
            }
            let i = self.ray_of[r] as usize;
            let vertex = &self.at_vertex[i];
            let leaf = scene.materials[vertex.surface.material as usize].leaf;
            let other = bsdf::density(leaf, vertex.shading, vertex.towards);
            let by = (vertex.density + other) * spp;
            scene.sky.values(vertex.towards, &mut share);
            for v in &mut share {
                *v /= by;
            }
            self.light_records(i, vertex.towards, 1, &share);
        }
    }

    /// One record per spectral term of the BSDF of vertex `i` for light from `wi`, whose weight
    /// per channel is `share`.
    fn light_records(&mut self, i: usize, wi: F3, channel: usize, share: &[f32]) {
        let vertex = &self.at_vertex[i];
        let material = &self.scene.materials[vertex.surface.material as usize];
        let cosine = vec::dot(vertex.shading, wi);
        let first = if material.leaf && cosine < 0.0 {
            material.second
        } else {
            material.first
        };
        let base = vertex.path.weight * cosine.abs() * (1.0 / std::f64::consts::PI) as f32;
        let terms = [
            (first, base * (1.0 - vertex.mix) * vertex.tint),
            (material.mixed_at(vertex.mix), base * vertex.mix),
        ];
        let symbols = self.vertex_symbols.symbols_of(i);
        // one channel for the sun, one per basis for the sky
        let mut weight = [0.0f32; 16];
        for (symbol, factor) in terms {
            for (start, part) in share.chunks(weight.len()).enumerate() {
                let weight = &mut weight[..part.len()];
                for (w, s) in weight.iter_mut().zip(part) {
                    *w = s * factor;
                }
                self.recorder.record(
                    &vertex.path,
                    symbols,
                    Some((symbol, self.scene.keys[symbol as usize])),
                    channel + start * 16,
                    weight,
                    &self.splits,
                    &self.scene.keys,
                );
            }
        }
    }

    /// The next direction of every vertex; the survivors become the paths of the next bounce.
    fn scatter(&mut self) {
        let scene = Arc::clone(&self.scene);
        let bounce = self.bounce as u64;
        let roulette = self.bounce >= self.settings.roulette_from;
        let survival = self.settings.roulette_survival as f32;
        let stride = self.vertex_symbols.stride;
        let mut paths = Paths::empty(stride + 1);
        paths.state.reserve(self.at_vertex.len());
        paths.symbols.reserve(self.at_vertex.len() * (stride + 1));
        for (i, vertex) in self.at_vertex.iter().enumerate() {
            let mut path = vertex.path;
            let material = &scene.materials[vertex.surface.material as usize];
            let mut symbol = material.first;
            let second = vertex.mix > 0.0
                && stream::uniform(path.stream, bounce, purpose::MIXTURE) < vertex.mix;
            if second {
                symbol = material.mixed_at(vertex.mix);
            } else {
                // a path that goes on from the first spectrum carries its factor
                path.weight *= vertex.tint;
            }
            let mut u = [0, 1, 2].map(|d| stream::uniform(path.stream, bounce, purpose::BSDF + d));
            if bounce == 0 {
                [u[0], u[1]] = self.direction_net.nested_point(
                    path.net_pixel as usize,
                    path.point as usize,
                    path.replicate as usize,
                    &self.sobol,
                );
            }
            let (direction, symbol, factor) = bsdf::sample(material, symbol, vertex.shading, u);
            path.weight *= factor;
            // a sample below the true surface (smooth normals) carries nothing
            let above = vec::dot(vertex.geometric, direction);
            let through = material.leaf && vec::dot(vertex.shading, direction) < 0.0;
            let mut keep = factor > 0.0 && if through { above < 0.0 } else { above > 0.0 };
            if roulette {
                keep = keep && stream::uniform(path.stream, bounce, purpose::ROULETTE) < survival;
                path.weight /= survival;
            }
            if !keep {
                continue;
            }
            path.key = path.key.wrapping_add(scene.keys[symbol as usize]);
            paths
                .symbols
                .extend_from_slice(self.vertex_symbols.symbols_of(i));
            paths.symbols.push(symbol as u16);
            path.origin = geometry::spawn(vertex.surface.point_m, vertex.geometric, direction);
            path.direction = direction;
            path.pdf = if scene.importance.is_some() {
                bsdf::density(material.leaf, vertex.shading, direction)
            } else {
                0.0
            };
            paths.state.push(path);
        }
        self.at_vertex.clear();
        self.paths = paths;
        self.bounce += 1;
        if self.paths.state.is_empty() {
            self.next_batch();
        } else {
            self.ask_hits();
        }
    }

    /// The tile's records and truth.
    ///
    /// # Errors
    /// The tile is not traced to the end.
    pub fn finish(mut self) -> Result<Traced, Error> {
        if self.stage != Stage::Done {
            return Err(Error::Number("tile"));
        }
        let scene = Arc::clone(&self.scene);
        let summary = self
            .truth
            .summary(&scene.names, &scene.geometry, &scene.ground);
        Ok(Traced {
            stores: vec![self.recorder.histories.merged()],
            truth: self.truth,
            summary,
            noise_sums: self.recorder.sums,
            groups: self.groups,
            vertices: self.vertices,
            truncated: self.truncated,
        })
    }
}
