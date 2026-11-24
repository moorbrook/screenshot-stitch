//! Row signatures: everything the planner needs from a frame, without pixels.
use crate::Frame;
use crate::prefilter::Fingerprints;
use anyhow::Result;
use std::ops::Range;

pub(crate) const BASE: u64 = 0x100_0000_01b3;

/// Rows per tile when building sums: each column's writes for a tile are
/// contiguous, while the tile's source rows stay in cache.
const TILE: usize = 64;

/// Column-major polynomial prefix hashes of every row. The hash of row `y`
/// over columns `[x, x + w)` is two contiguous reads, and a pixel is
/// recoverable exactly as `S[x+1] - S[x] * BASE` because pixels fit in 32 bits.
#[derive(Debug)]
pub struct Signature {
    sums: Vec<u64>,
    height: usize,
    width: usize,
    fingerprints: Fingerprints,
}

impl Signature {
    /// # Errors
    /// Returns an error if memory for the row sums cannot be reserved.
    pub fn new(frame: &Frame) -> Result<Self> {
        let (width, height) = (frame.width(), frame.height());
        let size = (width + 1) * height;
        let mut sums = Vec::new();
        sums.try_reserve_exact(size)?;
        sums.resize(size, 0u64);
        let mut hashes = [0u64; TILE];
        for top in (0..height).step_by(TILE) {
            let rows = TILE.min(height - top);
            hashes[..rows].fill(0);
            for x in 0..width {
                let column = &mut sums[(x + 1) * height + top..][..rows];
                for (i, (slot, hash)) in column.iter_mut().zip(&mut hashes).enumerate() {
                    let pixel = u32::from_le_bytes(frame.row(top + i)[x]);
                    *hash = hash.wrapping_mul(BASE).wrapping_add(u64::from(pixel));
                    *slot = *hash;
                }
            }
        }
        Ok(Self {
            sums,
            height,
            width,
            fingerprints: Fingerprints::new(frame),
        })
    }
    /// Checks the decoded pixels before applying a plan made from this signature.
    #[must_use]
    pub fn matches_frame(&self, frame: &Frame) -> bool {
        self.width == frame.width()
            && self.height == frame.height()
            && (0..self.height).step_by(TILE).all(|top| {
                let end = self.height.min(top + TILE);
                (0..self.width).all(|x| {
                    (top..end).all(|y| self.pixel(x, y) == u32::from_le_bytes(frame.row(y)[x]))
                })
            })
    }
    pub(crate) fn fingerprints(&self) -> &Fingerprints {
        &self.fingerprints
    }
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }
    /// Whether row `y` and row `oy` of `other` hold the same pixels over
    /// their first `w` columns. Hashes reject fast; pixels decide, because
    /// structured pixel differences can collide under the polynomial hash.
    pub(crate) fn same_prefix(&self, y: usize, other: &Self, oy: usize, w: usize) -> bool {
        self.prefix(y, w) == other.prefix(oy, w)
            && (0..w).all(|x| self.pixel(x, y) == other.pixel(x, oy))
    }
    /// Hash of row `y` over columns `[x, x + w)`; `power` is `BASE^w`.
    pub(crate) fn segment(&self, y: usize, x: usize, w: usize, power: u64) -> u64 {
        let h = self.height;
        self.sums[(x + w) * h + y].wrapping_sub(self.sums[x * h + y].wrapping_mul(power))
    }
    /// Hash of row `y` over its first `w` columns.
    pub(crate) fn prefix(&self, y: usize, w: usize) -> u64 {
        self.sums[w * self.height + y]
    }
    pub(crate) fn pixel(&self, x: usize, y: usize) -> u32 {
        let i = x * self.height + y;
        let value = self.sums[i + self.height].wrapping_sub(self.sums[i].wrapping_mul(BASE));
        u32::try_from(value).unwrap_or_default()
    }
    /// Whether row `y` is one colour over its first `w` columns.
    pub(crate) fn uniform_prefix(&self, y: usize, w: usize) -> bool {
        (1..w).all(|x| self.pixel(x, y) == self.pixel(0, y))
    }
    pub(crate) fn body(&self, rows: Range<usize>) -> Body<'_> {
        Body {
            sig: self,
            start: rows.start,
            height: rows.len(),
            width: self.width,
        }
    }
    /// Content order for deterministic tie-breaking.
    pub(crate) fn content(&self) -> &[u64] {
        &self.sums
    }
}

/// The scrolling rows of a signature, between its fixed header and footer.
pub(crate) struct Body<'a> {
    pub sig: &'a Signature,
    start: usize,
    pub height: usize,
    pub width: usize,
}

impl Body<'_> {
    /// Rows of fixed header above the body and of fixed footer below it.
    pub(crate) fn bars(&self) -> (usize, usize) {
        (self.start, self.sig.height - self.start - self.height)
    }

    /// Hash of each body row over columns `[x, x + width)`, or `None` where
    /// that window is one colour. `power` is `B^width`, `ones` is `1 + B + ... + B^(width-1)`.
    pub(crate) fn window(
        &self,
        x: usize,
        width: usize,
        power: u64,
        ones: u64,
    ) -> impl Iterator<Item = Option<u64>> + '_ {
        let h = self.sig.height;
        let i = x * h + self.start;
        let j = (x + width) * h + self.start;
        let sums = &self.sig.sums;
        (0..self.height).map(move |y| {
            let left = sums[i + y];
            let hash = sums[j + y].wrapping_sub(left.wrapping_mul(power));
            let first = sums[i + h + y].wrapping_sub(left.wrapping_mul(BASE));
            (hash != ones.wrapping_mul(first)).then_some(hash)
        })
    }
}
