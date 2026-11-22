//! Row signatures: everything the planner needs from a frame, without pixels.
use crate::Frame;
use std::ops::Range;

pub(crate) const BASE: u64 = 0x100_0000_01b3;

/// Column-major polynomial prefix hashes of every row. The hash of row `y`
/// over columns `[x, x + w)` is two contiguous reads, and a pixel is
/// recoverable exactly as `S[x+1] - S[x] * BASE` because pixels fit in 32 bits.
#[derive(Debug)]
pub struct Signature {
    sums: Vec<u64>,
    height: usize,
    width: usize,
}

impl Signature {
    #[must_use]
    pub fn new(frame: &Frame) -> Self {
        let (width, height) = (frame.width(), frame.height());
        let mut sums = vec![0u64; (width + 1) * height];
        for y in 0..height {
            let mut hash = 0u64;
            for (x, pixel) in frame.row(y).iter().enumerate() {
                hash = hash
                    .wrapping_mul(BASE)
                    .wrapping_add(u64::from(u32::from_le_bytes(*pixel)));
                sums[(x + 1) * height + y] = hash;
            }
        }
        Self {
            sums,
            height,
            width,
        }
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
        self.sums[w * self.height + y] == other.sums[w * other.height + oy]
            && (0..w).all(|x| self.pixel(x, y) == other.pixel(x, oy))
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
    sig: &'a Signature,
    start: usize,
    pub height: usize,
    pub width: usize,
}

impl Body<'_> {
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
