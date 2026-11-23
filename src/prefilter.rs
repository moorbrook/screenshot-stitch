//! Candidate horizontal shifts from winnowed row fingerprints.
//!
//! For each row, every K-column strip that is not a single colour is hashed,
//! and each run of W consecutive strip starts selects its leftmost smallest
//! hash (winnowing). A strip that is one colour is never selected.
//!
//! Claim: if the matcher counts a matching informative row pair at shift dx,
//! the two rows hold identical pixels over the shared window, which is at
//! least ceil(common / 2) columns wide, and the window is not one colour. If
//! that width is at least W + K - 1, some W-start winnow window lies wholly
//! inside the shared span and contains a strip with a colour change; it
//! selects the same strip in both rows, whose positions differ by exactly dx.
//! So every shift at which the matcher can reach its three-row minimum gets
//! at least three fingerprint votes, and skipping the other shifts changes no
//! result. Hash collisions only add votes. A row identical to all its
//! neighbours is left out here too: every window of it equals a neighbour's
//! inside any body of three or more rows, so the matcher never counts it.
use crate::signature::BASE;
use crate::{Frame, Pixel};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Columns per strip.
pub const K: usize = 128;
/// Strip starts per winnow window.
pub const W: usize = 64;
/// Narrowest shared window the claim covers: `W + K - 1`.
pub const SPAN: usize = W + K - 1;
/// Rows per parallel task.
const BLOCK: usize = 64;

/// Selected strips of one frame: `(hash, column, rows)` for each strip some
/// row selects, sorted by hash then column, with how many rows select it,
/// and the width of the frame, which bounds every column.
#[derive(Debug, Default)]
pub struct Fingerprints {
    width: usize,
    picks: Vec<(u64, u32, u32)>,
}

impl Fingerprints {
    #[must_use]
    pub fn new(frame: &Frame) -> Self {
        Self::build::<K, W, Poly<K>>(frame)
    }

    fn build<const K: usize, const W: usize, H: StripHash>(frame: &Frame) -> Self {
        let (width, height) = (frame.width(), frame.height());
        if width < W + K - 1 {
            return Self::default();
        }
        let mut picks: Vec<(u64, u32)> = (0..height.div_ceil(BLOCK))
            .into_par_iter()
            .flat_map_iter(|block| {
                let rows = block * BLOCK..height.min((block + 1) * BLOCK);
                let mut out = Vec::new();
                let mut scratch = Scratch::<K, W, H>::new(width);
                for y in rows {
                    scratch.row(frame, y, &mut out);
                }
                out
            })
            .collect();
        picks.par_sort_unstable();
        Self::from_sorted(&picks, width)
    }

    /// Groups sorted `(hash, column)` picks, one per row that made them, of a
    /// frame `width` wide.
    fn from_sorted(picks: &[(u64, u32)], width: usize) -> Self {
        let picks = picks
            .chunk_by(|p, q| p == q)
            .map(|run| {
                let (hash, x) = run[0];
                (hash, x, u32::try_from(run.len()).unwrap_or(u32::MAX))
            })
            .collect();
        Self { width, picks }
    }
}

/// Hashes of the K-column strips of one row at a time. `strip` is called
/// only for a strip with a colour change and must not return `u64::MAX`,
/// which marks a strip without one. The polynomial hash returns it with
/// probability 2^-64; that strip is then never selected.
trait StripHash {
    fn new(width: usize) -> Self;
    fn row(&mut self, row: &[Pixel]);
    fn strip(&self, x: usize) -> u64;
}

/// Polynomial hash of each strip from the row's prefix hashes.
struct Poly<const K: usize> {
    power: u64,
    prefix: Vec<u64>,
}

impl<const K: usize> StripHash for Poly<K> {
    fn new(width: usize) -> Self {
        Self {
            power: (0..K).fold(1u64, |p, _| p.wrapping_mul(BASE)),
            prefix: vec![0; width + 1],
        }
    }

    fn row(&mut self, row: &[Pixel]) {
        for (x, pixel) in row.iter().enumerate() {
            self.prefix[x + 1] = self.prefix[x]
                .wrapping_mul(BASE)
                .wrapping_add(u64::from(u32::from_le_bytes(*pixel)));
        }
    }

    fn strip(&self, x: usize) -> u64 {
        self.prefix[x + K].wrapping_sub(self.prefix[x].wrapping_mul(self.power))
    }
}

/// Per-thread buffers for one row at a time.
struct Scratch<const K: usize, const W: usize, H> {
    hasher: H,
    hashes: Vec<u64>,
    window: VecDeque<usize>,
}

impl<const K: usize, const W: usize, H: StripHash> Scratch<K, W, H> {
    fn new(width: usize) -> Self {
        Self {
            hasher: H::new(width),
            hashes: vec![u64::MAX; width - K + 1],
            window: VecDeque::with_capacity(W),
        }
    }

    /// Appends row `y`'s winnowed picks, one per change of pick.
    fn row(&mut self, frame: &Frame, y: usize, out: &mut Vec<(u64, u32)>) {
        let row = frame.row(y);
        let height = frame.height();
        // Skipped only when every neighbour equals it: a body of three or
        // more rows then holds one of them, so the matcher drops the row too.
        // A row equal to one neighbour may sit at a body edge beside a bar.
        let above = y.checked_sub(1).map(|u| frame.row(u) == row);
        let below = (y + 1 < height).then(|| frame.row(y + 1) == row);
        if above.unwrap_or(true) && below.unwrap_or(true) && (above.is_some() || below.is_some()) {
            return;
        }
        self.hasher.row(row);
        // A strip [x, x + K) has a colour change iff the nearest change at or
        // after x + 1 lies before x + K. Walk right to left over every
        // column, so changes in the last K - 1 columns are seen too.
        let mut change = usize::MAX;
        for x in (0..row.len() - 1).rev() {
            if row[x + 1] != row[x] {
                change = x + 1;
            }
            let Some(slot) = self.hashes.get_mut(x) else {
                continue;
            };
            *slot = if change < x + K {
                self.hasher.strip(x)
            } else {
                u64::MAX
            };
        }
        self.window.clear();
        let mut last = usize::MAX;
        for x in 0..self.hashes.len() {
            let hash = self.hashes[x];
            while self.window.back().is_some_and(|&b| self.hashes[b] > hash) {
                self.window.pop_back();
            }
            self.window.push_back(x);
            if self.window.front().is_some_and(|&f| f + W <= x) {
                self.window.pop_front();
            }
            if x + 1 >= W
                && let Some(&pick) = self.window.front()
                && pick != last
                && self.hashes[pick] != u64::MAX
            {
                last = pick;
                out.push((self.hashes[pick], u32::try_from(pick).unwrap_or(u32::MAX)));
            }
        }
    }
}

/// Shifts `dx` (b column c lies on a column c + dx) with at least three
/// fingerprint votes, ascending. `None` means the claim does not cover this
/// pair (its narrowest matcher window is under [`SPAN`]) and every shift must
/// be tried.
#[must_use]
pub fn candidate_shifts(
    a: &Fingerprints,
    a_width: usize,
    b: &Fingerprints,
    b_width: usize,
) -> Option<Vec<i64>> {
    shifts::<SPAN>(a, a_width, b, b_width)
}

fn shifts<const SPAN: usize>(
    a: &Fingerprints,
    a_width: usize,
    b: &Fingerprints,
    b_width: usize,
) -> Option<Vec<i64>> {
    if a_width.min(b_width).div_ceil(2) < SPAN {
        return None;
    }
    // Merge-join the two hash-sorted pick lists and count each shift's
    // votes in a dense array: slot dx + b.width for -b.width < dx < a.width,
    // since every pick lies inside its own frame. No hash map and no sort.
    let mut votes = vec![0u64; a.width + b.width];
    let base = b.width;
    let (a, b) = (a.picks.as_slice(), b.picks.as_slice());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let hash = a[i].0.min(b[j].0);
        let here = run_of(a, i, hash);
        let there = run_of(b, j, hash);
        for &(_, xa, _) in &a[i..here] {
            for &(_, xb, rows_b) in &b[j..there] {
                // Each b row selecting this strip at xb adds at most one
                // distinct matched row at this shift.
                votes[xa as usize + base - xb as usize] += u64::from(rows_b);
            }
        }
        (i, j) = (here, there);
    }
    let base = i64::try_from(base).unwrap_or(i64::MAX);
    let shifts: Vec<i64> = (0i64..)
        .zip(&votes)
        .filter(|&(_, &v)| v >= 3)
        .map(|(slot, _)| slot - base)
        .collect();
    Some(shifts)
}

/// End of the run of picks from `start` whose hash is `hash` (`start` itself
/// when that pick's hash differs).
fn run_of(picks: &[(u64, u32, u32)], start: usize, hash: u64) -> usize {
    start
        + picks[start..]
            .iter()
            .take_while(|&&(h, _, _)| h == hash)
            .count()
}
