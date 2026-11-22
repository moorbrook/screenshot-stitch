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
use crate::Frame;
use crate::signature::BASE;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

/// Columns per strip.
pub const K: usize = 128;
/// Strip starts per winnow window.
pub const W: usize = 64;
/// Narrowest shared window the claim covers: `W + K - 1`.
pub const SPAN: usize = W + K - 1;
/// Rows per parallel task.
const BLOCK: usize = 64;

/// Selected strips of one frame: for each strip hash, the columns where some
/// row selects it and how many rows do.
#[derive(Debug, Default)]
pub struct Fingerprints {
    by_hash: FxHashMap<u64, Vec<(u32, u32)>>,
}

impl Fingerprints {
    #[must_use]
    pub fn new(frame: &Frame) -> Self {
        let (width, height) = (frame.width(), frame.height());
        if width < SPAN {
            return Self::default();
        }
        let mut picks: Vec<(u64, u32)> = (0..height.div_ceil(BLOCK))
            .into_par_iter()
            .flat_map_iter(|block| {
                let rows = block * BLOCK..height.min((block + 1) * BLOCK);
                let mut out = Vec::new();
                let mut scratch = Scratch::new(width);
                for y in rows {
                    scratch.row(frame, y, &mut out);
                }
                out
            })
            .collect();
        picks.par_sort_unstable();
        let mut by_hash: FxHashMap<u64, Vec<(u32, u32)>> = FxHashMap::default();
        for run in picks.chunk_by(|p, q| p == q) {
            let (hash, x) = run[0];
            let rows = u32::try_from(run.len()).unwrap_or(u32::MAX);
            by_hash.entry(hash).or_default().push((x, rows));
        }
        Self { by_hash }
    }
}

/// Per-thread buffers for one row at a time.
struct Scratch {
    power: u64,
    prefix: Vec<u64>,
    hashes: Vec<u64>,
    window: VecDeque<usize>,
}

impl Scratch {
    fn new(width: usize) -> Self {
        Self {
            power: (0..K).fold(1u64, |p, _| p.wrapping_mul(BASE)),
            prefix: vec![0; width + 1],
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
        for (x, pixel) in row.iter().enumerate() {
            self.prefix[x + 1] = self.prefix[x]
                .wrapping_mul(BASE)
                .wrapping_add(u64::from(u32::from_le_bytes(*pixel)));
        }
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
                self.prefix[x + K].wrapping_sub(self.prefix[x].wrapping_mul(self.power))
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
    if a_width.min(b_width).div_ceil(2) < SPAN {
        return None;
    }
    let (small, large, flip) = if a.by_hash.len() <= b.by_hash.len() {
        (a, b, false)
    } else {
        (b, a, true)
    };
    let mut votes: FxHashMap<i64, u64> = FxHashMap::default();
    for (hash, here) in &small.by_hash {
        let Some(there) = large.by_hash.get(hash) else {
            continue;
        };
        for &(xs, rows_s) in here {
            for &(xl, rows_l) in there {
                // Each b row selecting this strip at xb adds at most one
                // distinct matched row at this shift.
                let (xa, xb, rows_b) = if flip {
                    (xl, xs, rows_s)
                } else {
                    (xs, xl, rows_l)
                };
                *votes.entry(i64::from(xa) - i64::from(xb)).or_insert(0) += u64::from(rows_b);
            }
        }
    }
    let mut shifts: Vec<i64> = votes
        .into_iter()
        .filter(|&(_, v)| v >= 3)
        .map(|(dx, _)| dx)
        .collect();
    shifts.sort_unstable();
    Some(shifts)
}
