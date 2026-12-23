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

#[derive(Default)]
pub struct Histories {
    n_channels: usize,
    /// History key to row.
    rows: Table<u32>,
    keys: Vec<u64>,
    /// Where each history's symbols start in `symbols`, and how many there are.
    spans: Vec<(usize, u32)>,
    symbols: Vec<u16>,
    /// (pixel << 32 | row) to pair.
    pairs: Table<u32>,
    pair_pixel: Vec<u32>,
    pair_row: Vec<u32>,
    weights: Vec<f64>,
    n_records: u64,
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
    pub fn new(n_channels: usize) -> Self {
        Self {
            n_channels,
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
        }
        (row, row == next)
    }

    /// The symbols of a row.
    pub fn symbols_of(&self, row: u32) -> &[u16] {
        let (start, length) = self.spans[row as usize];
        &self.symbols[start..start + length as usize]
    }

    /// Adds `weight` to the channels from `channel` on of the pair (`pixel`, `row`).
    #[inline]
    pub fn add(&mut self, pixel: u32, row: u32, channel: usize, weight: &[f32]) {
        let next = self.pair_pixel.len() as u32;
        let flat = (u64::from(pixel) << 32) | u64::from(row);
        let pair = *self.pairs.entry(flat).or_insert(next);
        if pair == next {
            self.pair_pixel.push(pixel);
            self.pair_row.push(row);
            self.weights
                .resize(self.weights.len() + self.n_channels, 0.0);
        }
        let start = pair as usize * self.n_channels + channel;
        for (sum, &value) in self.weights[start..start + weight.len()]
            .iter_mut()
            .zip(weight)
        {
            *sum += f64::from(value);
        }
        self.n_records += 1;
    }

    /// Bytes held, roughly: the arrays and their hash tables.
    pub fn bytes(&self) -> usize {
        let per_history = 8 + 16 + 20;
        let per_pair = 8 + 8 * self.n_channels + 20;
        self.keys.len() * per_history + self.symbols.len() * 2 + self.pair_pixel.len() * per_pair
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
        Merged {
            key: order.iter().map(|&row| self.keys[row as usize]).collect(),
            symbols,
            width,
            length,
            pixel: self.pair_pixel.iter().map(|&p| i64::from(p)).collect(),
            pair_key: self
                .pair_row
                .iter()
                .map(|&row| self.keys[row as usize])
                .collect(),
            weight: self.weights,
            n_records: self.n_records,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_weights_of_any_channels_add_up_by_pixel_and_multiset() {
        let mut store = Histories::new(3);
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
        assert_eq!(merged.pixel, [4, 0]);
        assert_eq!(merged.weight, [0.5, -1.0, 0.0, 0.0, 0.0, -4.0]);
        assert_eq!(merged.n_records, 3);
    }
}
