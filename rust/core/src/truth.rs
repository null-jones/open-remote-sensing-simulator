//! The truth of the camera hits (`orss.render.tracer._TruthSums`), for scenes without layers,
//! maps or terrain: sums over each pixel's camera samples.

use crate::bsdf::Material;
use crate::geometry::{Geometry, Ground, Surface};
use crate::histories::{Table, table_bytes, vec_bytes};
use crate::layers::Entry;

/// Names of the materials and the classes, per material row.
pub struct Names {
    /// Index into the scene's material names of each row.
    pub first: Vec<u32>,
    /// ... and of a mixture's second component.
    pub second: Vec<u32>,
    pub n_materials: usize,
    pub n_classes: usize,
    pub n_symbols: usize,
}

pub struct Truth {
    /// (pixels, material names)
    pub material: Vec<f64>,
    /// (pixels, classes)
    pub classes: Vec<f64>,
    pub count: Vec<f64>,
    pub shadow: Vec<f64>,
    pub height_m: Vec<f64>,
    pub missed: Vec<u8>,
    /// (pixel * slots + instance slot), and how many samples saw it, in order of first sight
    seen: Vec<(u64, u32)>,
    seen_at: Table<u32>,
    /// (pixel * symbols + symbol, sum of shares), if asked for
    shares: Option<Shares>,
    slots: u64,
}

/// (key, sum) in order of first sight, and where each key is.
type Shares = (Vec<(u64, f64)>, Table<u32>);

/// The most frequent first-hit instance of each pixel and its class, -1 for none; and the
/// share of the pixel's visible surface of each spectrum, sorted by pixel and spectrum.
pub struct Summary {
    pub instance_id: Vec<i64>,
    pub instance_class: Vec<i64>,
    pub share_pixel: Vec<i64>,
    pub share_symbol: Vec<i64>,
    pub share: Vec<f64>,
}

fn add_to(values: &mut Vec<(u64, f64)>, at: &mut Table<u32>, key: u64, share: f64) {
    if share > 0.0 {
        let next = values.len() as u32;
        let found = *at.entry(key).or_insert(next);
        if found == next {
            values.push((key, 0.0));
        }
        values[found as usize].1 += share;
    }
}

impl Truth {
    /// Bytes reserved.
    pub fn bytes(&self) -> usize {
        let shares = self
            .shares
            .as_ref()
            .map_or(0, |(values, at)| vec_bytes(values) + table_bytes(at));
        vec_bytes(&self.material)
            + vec_bytes(&self.classes)
            + vec_bytes(&self.count)
            + vec_bytes(&self.shadow)
            + vec_bytes(&self.height_m)
            + vec_bytes(&self.missed)
            + vec_bytes(&self.seen)
            + table_bytes(&self.seen_at)
            + shares
    }

    pub fn new(pixels: usize, names: &Names, instances: usize, surface_shares: bool) -> Self {
        Self {
            material: vec![0.0; pixels * names.n_materials],
            classes: vec![0.0; pixels * names.n_classes],
            count: vec![0.0; pixels],
            shadow: vec![0.0; pixels],
            height_m: vec![0.0; pixels],
            missed: vec![0; pixels],
            seen: Vec::new(),
            seen_at: Table::default(),
            shares: surface_shares.then(Default::default),
            slots: instances as u64 + 1,
        }
    }

    /// The first hit of one camera sample of `pixel`, `lit` by the sun or not. On a layered
    /// surface, `layered` is its entry and the fractions at the hit, which then make up the
    /// hit's materials and classes instead of the material that was picked. `maps` is the
    /// (mix, tint) of the hit's own material there, and `weight` carries its brightness map.
    #[allow(clippy::too_many_arguments)]
    pub fn first_hit(
        &mut self,
        pixel: usize,
        surface: &Surface,
        lit: bool,
        material: &Material,
        layered: Option<(&Entry, &[f64])>,
        materials: &[Material],
        maps: (f32, f32),
        weight: f32,
        names: &Names,
        geometry: &Geometry,
        ground: &Ground,
    ) {
        let (slot, class) = match usize::try_from(surface.instance) {
            Ok(i) => (i as u64, geometry.class_index[i]),
            Err(_) => (self.slots - 1, ground.class),
        };
        let at = pixel * names.n_materials;
        let symbols = names.n_symbols as u64;
        let base = pixel as u64 * symbols;
        let row = surface.material as usize;
        let (mix, tint) = maps;
        let second_symbol = material.mixed_at(mix);
        // whether the hit's own spectra make up its reflectance, and by how much
        let mut plain = Some(1.0f32);
        if let Some((entry, fractions)) = layered {
            let of_classes = pixel * names.n_classes;
            for (&label, &fraction) in entry.classes.iter().zip(fractions) {
                // this much of the hit is the layer's class, not its own
                if let Ok(label) = usize::try_from(label) {
                    self.classes[of_classes + label] += fraction;
                    self.classes[of_classes + class as usize] -= fraction;
                }
            }
            // under a map the hit's own entry stands for the first of the materials, with the
            // others (dirt) already in its spectra
            plain = entry.under_map.then(|| fractions[0] as f32);
            let taken = usize::from(entry.under_map);
            for (&row, &fraction) in entry.rows.iter().zip(fractions).skip(taken) {
                let row = row as usize;
                self.material[at + names.first[row] as usize] += fraction;
                if entry.under_map {
                    continue;
                }
                if let Some((values, found)) = &mut self.shares {
                    let layer = &materials[row];
                    let first = base + u64::from(layer.first);
                    add_to(values, found, first, fraction * f64::from(1.0 - layer.mix));
                    if layer.mix > 0.0 {
                        let second = base + u64::from(layer.second);
                        add_to(values, found, second, fraction * f64::from(layer.mix));
                    }
                }
            }
        }
        if let Some(plain) = plain {
            self.material[at + names.first[row] as usize] += f64::from((1.0 - mix) * plain);
            self.material[at + names.second[row] as usize] += f64::from(mix * plain);
        }
        // the surface's own spectra; under a map, as far as the mapped material shows
        let own = layered.is_none_or(|(entry, _)| entry.under_map);
        if own && let Some((values, found)) = &mut self.shares {
            let first = base + u64::from(material.first);
            add_to(values, found, first, f64::from((1.0 - mix) * weight * tint));
            let second = base + u64::from(second_symbol);
            add_to(values, found, second, f64::from(mix * weight));
        }
        self.classes[pixel * names.n_classes + class as usize] += 1.0;
        self.count[pixel] += 1.0;
        self.shadow[pixel] += if lit { 0.0 } else { 1.0 };
        self.height_m[pixel] += surface.point_m[2];
        let key = pixel as u64 * self.slots + slot;
        let next = self.seen.len() as u32;
        let found = *self.seen_at.entry(key).or_insert(next);
        if found == next {
            self.seen.push((key, 0));
        }
        self.seen[found as usize].1 += 1;
    }

    pub fn summary(&mut self, names: &Names, geometry: &Geometry, ground: &Ground) -> Summary {
        let pixels = self.count.len();
        // per pixel: the slot seen most often, the lowest of several
        let mut best: Vec<(u32, u64)> = vec![(0, 0); pixels];
        for &(key, count) in &self.seen {
            let (pixel, slot) = ((key / self.slots) as usize, key % self.slots);
            let (most, lowest) = best[pixel];
            if count > most || (count == most && slot < lowest) {
                best[pixel] = (count, slot);
            }
        }
        let ground_slot = self.slots - 1;
        let id_and_class = |&(count, slot): &(u32, u64)| {
            if count == 0 {
                (-1, -1)
            } else if slot == ground_slot {
                (0, i64::from(ground.class))
            } else {
                let i = slot as usize;
                (geometry.instance_id[i], i64::from(geometry.class_index[i]))
            }
        };
        let (instance_id, instance_class) = best.iter().map(id_and_class).unzip();
        let mut shares = self.shares.take().map_or_else(Vec::new, |s| s.0);
        shares.sort_unstable_by_key(|s| s.0);
        let symbols = names.n_symbols as u64;
        Summary {
            instance_id,
            instance_class,
            share_pixel: shares.iter().map(|s| (s.0 / symbols) as i64).collect(),
            share_symbol: shares.iter().map(|s| (s.0 % symbols) as i64).collect(),
            share: shares
                .iter()
                .map(|s| s.1 / self.count[(s.0 / symbols) as usize])
                .collect(),
        }
    }
}
