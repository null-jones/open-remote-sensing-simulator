//! Path histories in the layout `orss.render.histories.Histories` reads: one row per distinct
//! multiset of spectra and the summed weight of every (pixel, multiset) pair. Weights may have
//! either sign and any number of channels; one trace may keep several of these stores.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::stream::mix;

/// The hash of a 64-bit key, the same in every process: the tables are never iterated, so it
/// only decides speed.
#[derive(Default)]
pub struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = mix(self.0 ^ u64::from(byte));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = mix(value);
    }
}

pub type Table<V> = HashMap<u64, V, BuildHasherDefault<Mixed>>;

/// Bytes a vector has reserved.
pub(crate) fn vec_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

/// Bytes of a hash table: one entry and one control byte a bucket, 7 buckets of 8 usable.
pub(crate) fn table_bytes<V>(table: &Table<V>) -> usize {
    match table.capacity() {
        0 => 0,
        capacity => (capacity * 8 / 7 + 1).next_power_of_two() * (size_of::<(u64, V)>() + 1),
    }
}

#[derive(Default)]
pub struct Histories {
    n_channels: usize,
    /// History key to row.
    rows: Table<u32>,
    keys: Vec<u64>,
    /// Where each history's symbols start in `symbols`, and how many there are.
    spans: Vec<(usize, u32)>,
    symbols: Vec<u16>,
    /// The pairs of each pixel. Records arrive pixel by pixel, so a pixel's pairs and their
    /// weights are kept together, which is also what the caches like.
    pixels: Vec<Pixel>,
    n_pairs: usize,
    n_records: u64,
    /// The most symbols of one history.
    width: usize,
}

#[derive(Default)]
struct Pixel {
    /// History row to the pair's place here.
    places: Table<u32>,
    rows: Vec<u32>,
    weights: Vec<f64>,
}

/// The merged table, histories sorted by key.
pub struct Merged {
    pub key: Vec<u64>,
    /// `key.len() * width` symbols, padded with 0.
    pub symbols: Vec<u16>,
    pub width: usize,
    pub length: Vec<i32>,
    pub pixel: Vec<i64>,
    pub pair_key: Vec<u64>,
    /// `pixel.len() * n_channels` weights.
    pub weight: Vec<f64>,
    pub n_records: u64,
}

impl Histories {
    pub fn new(n_pixels: usize, n_channels: usize) -> Self {
        let mut pixels = Vec::new();
        pixels.resize_with(n_pixels, Pixel::default);
        Self {
            n_channels,
            pixels,
            ..Self::default()
        }
    }

    /// The row of the multiset `symbols` whose key is `key`, and whether it is new.
    #[inline]
    pub fn row(&mut self, key: u64, symbols: &[u16]) -> (u32, bool) {
        let next = self.keys.len() as u32;
        let row = *self.rows.entry(key).or_insert(next);
        if row == next {
            self.keys.push(key);
            self.spans.push((self.symbols.len(), symbols.len() as u32));
            self.symbols.extend_from_slice(symbols);
            self.width = self.width.max(symbols.len());
        }
        (row, row == next)
    }

    /// The symbols of a row.
    pub fn symbols_of(&self, row: u32) -> &[u16] {
        let (start, length) = self.spans[row as usize];
        &self.symbols[start..start + length as usize]
    }

    /// Adds `weight` to the channels from `channel` on of the pair (`pixel`, `row`); `pixel`
    /// is below the store's number of pixels.
    #[inline]
    pub fn add(&mut self, pixel: u32, row: u32, channel: usize, weight: &[f32]) {
        let own = &mut self.pixels[pixel as usize];
        let next = own.rows.len() as u32;
        let place = *own.places.entry(u64::from(row)).or_insert(next);
        if place == next {
            own.rows.push(row);
            own.weights.resize(own.weights.len() + self.n_channels, 0.0);
            self.n_pairs += 1;
        }
        let start = place as usize * self.n_channels + channel;
        for (sum, &value) in own.weights[start..start + weight.len()]
            .iter_mut()
            .zip(weight)
        {
            *sum += f64::from(value);
        }
        self.n_records += 1;
    }

    /// Size of the merged table by its counts, as `Histories.table_bytes` in Python: the same
    /// on every machine.
    pub fn table_size(&self) -> usize {
        self.n_pairs * (24 + 8 * self.n_channels) + self.keys.len() * (12 + 2 * self.width)
    }

    /// Bytes held: what is reserved, not only what is used.
    pub fn bytes(&self) -> usize {
        let per_pixel =
            |p: &Pixel| table_bytes(&p.places) + vec_bytes(&p.rows) + vec_bytes(&p.weights);
        table_bytes(&self.rows)
            + vec_bytes(&self.keys)
            + vec_bytes(&self.spans)
            + vec_bytes(&self.symbols)
            + vec_bytes(&self.pixels)
            + self.pixels.iter().map(per_pixel).sum::<usize>()
    }

    /// Bytes of one copy of the merged table ([`Histories::merged`]).
    pub fn merged_bytes(&self) -> usize {
        let width = self.spans.iter().map(|s| s.1 as usize).max().unwrap_or(0);
        self.keys.len() * (8 + 4 + 2 * width) + self.n_pairs * (8 + 8 + 8 * self.n_channels)
    }

    /// The (pixel, history) pairs.
    pub fn n_pairs(&self) -> usize {
        self.n_pairs
    }

    pub fn merged(self) -> Merged {
        let mut order: Vec<u32> = (0..self.keys.len() as u32).collect();
        order.sort_unstable_by_key(|&row| self.keys[row as usize]);
        let width = self.spans.iter().map(|s| s.1 as usize).max().unwrap_or(0);
        let mut symbols = vec![0u16; order.len() * width];
        let mut length = Vec::with_capacity(order.len());
        for (i, &row) in order.iter().enumerate() {
            let own = self.symbols_of(row);
            symbols[i * width..i * width + own.len()].copy_from_slice(own);
            length.push(own.len() as i32);
        }
        let key = order.iter().map(|&row| self.keys[row as usize]).collect();
        let mut pixel = Vec::with_capacity(self.n_pairs);
        let mut pair_key = Vec::with_capacity(self.n_pairs);
        let mut weight = Vec::with_capacity(self.n_pairs * self.n_channels);
        for (number, own) in self.pixels.into_iter().enumerate() {
            pixel.extend(std::iter::repeat_n(number as i64, own.rows.len()));
            pair_key.extend(own.rows.iter().map(|&row| self.keys[row as usize]));
            weight.extend_from_slice(&own.weights);
        }
        Merged {
            key,
            symbols,
            width,
            length,
            pixel,
            pair_key,
            weight,
            n_records: self.n_records,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_weights_of_any_channels_add_up_by_pixel_and_multiset() {
        let mut store = Histories::new(5, 3);
        let (row, new) = store.row(10, &[1, 2]);
        assert!(new);
        store.add(4, row, 1, &[2.0, -1.0]);
        let (again, new) = store.row(10, &[2, 1]);
        assert!(!new && again == row);
        store.add(4, again, 0, &[0.5, -3.0, 1.0]);
        let (other, _) = store.row(3, &[]);
        store.add(0, other, 2, &[-4.0]);
        let merged = store.merged();
        assert_eq!(merged.key, [3, 10]);
        assert_eq!(merged.length, [0, 2]);
        assert_eq!(merged.symbols, [0, 0, 1, 2]);
        assert_eq!(merged.pixel, [0, 4]);
        assert_eq!(merged.weight, [0.0, 0.0, -4.0, 0.5, -1.0, 0.0]);
        assert_eq!(merged.n_records, 3);
    }
}
