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
//!
//! The `bounded` tests check the selection and the vote count exhaustively
//! on this code at small K and W (see CLAUDE.md, Prefilter).
use crate::signature::BASE;
use crate::{Frame, Pixel};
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

/// Selected strips of one frame. Each distinct strip hash, ascending, is
/// stored once in `hashes`; its `(column, rows)` entries, ascending by
/// column with how many rows select that strip there, are
/// `columns[ends[k - 1]..ends[k]]`. A periodic row selects one hash at
/// many columns, so the hash is not repeated per column.
#[derive(Debug, Default)]
pub struct Fingerprints {
    hashes: Vec<u64>,
    ends: Vec<u32>,
    columns: Vec<(u32, u32)>,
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
        Self::from_sorted(&picks)
    }

    /// Groups sorted `(hash, column)` picks, one per row that made them.
    fn from_sorted(picks: &[(u64, u32)]) -> Self {
        let mut out = Self::default();
        for same_hash in picks.chunk_by(|p, q| p.0 == q.0) {
            out.hashes.push(same_hash[0].0);
            for run in same_hash.chunk_by(|p, q| p.1 == q.1) {
                let rows = u32::try_from(run.len()).unwrap_or(u32::MAX);
                out.columns.push((run[0].1, rows));
            }
            out.ends
                .push(u32::try_from(out.columns.len()).unwrap_or(u32::MAX));
        }
        out
    }

    /// The `(column, rows)` entries of the `k`th hash.
    fn columns_of(&self, k: usize) -> &[(u32, u32)] {
        let start = k.checked_sub(1).map_or(0, |p| self.ends[p] as usize);
        &self.columns[start..self.ends[k] as usize]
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
    if a.hashes.is_empty() || b.hashes.is_empty() {
        return Some(Vec::new());
    }
    // Merge-join the two hash-sorted pick lists, counting votes per shift.
    // The map holds one entry per voted shift: a periodic row can pair
    // every column with every other, so storing one vote per pair could
    // reach gigabytes, and a width-sized array costs width per pair.
    let mut votes: FxHashMap<i64, u64> = FxHashMap::default();
    let (mut i, mut j) = (0, 0);
    while i < a.hashes.len() && j < b.hashes.len() {
        // Gallop past unmatched hashes: one step when the lists interleave,
        // a logarithmic search when a short list meets a long one.
        let (ha, hb) = (a.hashes[i], b.hashes[j]);
        if ha < hb {
            i = gallop(&a.hashes, i, hb);
            continue;
        }
        if hb < ha {
            j = gallop(&b.hashes, j, ha);
            continue;
        }
        for &(xa, _) in a.columns_of(i) {
            for &(xb, rows_b) in b.columns_of(j) {
                // Each b row selecting this strip at xb adds at most one
                // distinct matched row at this shift.
                *votes.entry(i64::from(xa) - i64::from(xb)).or_insert(0) += u64::from(rows_b);
            }
        }
        (i, j) = (i + 1, j + 1);
    }
    let mut shifts: Vec<i64> = votes
        .into_iter()
        .filter(|&(_, v)| v >= 3)
        .map(|(dx, _)| dx)
        .collect();
    shifts.sort_unstable();
    Some(shifts)
}

/// First index at or after `start` whose hash is at least `hash`, found by
/// doubling steps and then a binary search inside the last step.
fn gallop(hashes: &[u64], start: usize, hash: u64) -> usize {
    let mut step = 1;
    let mut low = start;
    while low + step < hashes.len() && hashes[low + step] < hash {
        low += step;
        step *= 2;
    }
    let high = (low + step + 1).min(hashes.len());
    low + hashes[low..high].partition_point(|&h| h < hash)
}

/// Exhaustive checks of the claim at small K and W: every row of up to seven
/// pixels in three colours, every placement of a shared span. Kani handled
/// only 4-pixel rows before CBMC needed more than 8 GB, and at that size it
/// checks no more than enumeration does.
#[cfg(test)]
mod bounded {
    use super::{Fingerprints, Poly, Scratch, StripHash, shifts};
    use crate::{Frame, Pixel};
    use rustc_hash::FxHashMap;

    /// A hash that collides often, which exercises the leftmost-smallest tie
    /// rule. The claim holds for any hash of a strip's pixels.
    struct Sum<const K: usize> {
        row: Vec<Pixel>,
    }

    impl<const K: usize> StripHash for Sum<K> {
        fn new(_: usize) -> Self {
            Self { row: Vec::new() }
        }
        fn row(&mut self, row: &[Pixel]) {
            self.row = row.to_vec();
        }
        fn strip(&self, x: usize) -> u64 {
            self.row[x..x + K].iter().map(|p| u64::from(p[0])).sum()
        }
    }

    /// Every row of one width with its picks.
    type Picked = Vec<(Vec<Pixel>, Vec<(u64, u32)>)>;

    const COLOURS: u8 = 3;
    const MAX_WIDTH: usize = 7;

    /// Every row of `width` pixels in `COLOURS` colours.
    fn rows(width: usize) -> Vec<Vec<Pixel>> {
        let mut out = vec![Vec::new()];
        for _ in 0..width {
            out = out
                .into_iter()
                .flat_map(|row| {
                    (0..COLOURS).map(move |c| {
                        let mut next = row.clone();
                        next.push([c, 0, 0, 255]);
                        next
                    })
                })
                .collect();
        }
        out
    }

    /// The production selection code on a one-row frame.
    fn picks<const K: usize, const W: usize, H: StripHash>(row: &[Pixel]) -> Vec<(u64, u32)> {
        let frame = Frame {
            width: row.len(),
            pixels: row.to_vec(),
        };
        let mut out = Vec::new();
        Scratch::<K, W, H>::new(row.len()).row(&frame, 0, &mut out);
        out
    }

    /// Rows that hold identical pixels over a shared span of at least
    /// W + K - 1 columns with a colour change select the same strip, at
    /// positions exactly as far apart as the span's starts. Returns how many
    /// (row pair, placement) cases it checked.
    fn shared_spans_are_selected<const K: usize, const W: usize, H: StripHash>() -> usize {
        let span = W + K - 1;
        let widths: Vec<usize> = (span..=MAX_WIDTH).collect();
        let all: FxHashMap<usize, Picked> = widths
            .iter()
            .map(|&w| {
                let rows = rows(w).into_iter().map(|r| {
                    let p = picks::<K, W, H>(&r);
                    (r, p)
                });
                (w, rows.collect())
            })
            .collect();
        let mut checked = 0;
        for &wa in &widths {
            // Rows of width wa by (start, span pixels), so each b span meets
            // only the a rows that hold it.
            let mut holding: FxHashMap<(usize, &[Pixel]), Vec<usize>> = FxHashMap::default();
            for (i, (row, _)) in all[&wa].iter().enumerate() {
                for len in span..=wa {
                    for sa in 0..=wa - len {
                        holding.entry((sa, &row[sa..sa + len])).or_default().push(i);
                    }
                }
            }
            for &wb in &widths {
                for (rb, pb) in &all[&wb] {
                    for len in span..=wa.min(wb) {
                        for sb in 0..=wb - len {
                            let shared = &rb[sb..sb + len];
                            if shared.windows(2).all(|p| p[0] == p[1]) {
                                continue;
                            }
                            for sa in 0..=wa - len {
                                let dx =
                                    i64::try_from(sa).unwrap_or(0) - i64::try_from(sb).unwrap_or(0);
                                for &i in holding.get(&(sa, shared)).into_iter().flatten() {
                                    let pa = &all[&wa][i].1;
                                    checked += 1;
                                    assert!(
                                        // The common pick must be a strip inside the
                                        // span in both rows, so a colliding hash
                                        // elsewhere cannot stand in for it.
                                        pb.iter().any(|&(h, xb)| {
                                            let xb = xb as usize;
                                            (sb..=sb + len - K).contains(&xb)
                                                && pa.iter().any(|&(g, xa)| {
                                                    g == h
                                                        && i64::from(xa)
                                                            - i64::try_from(xb).unwrap_or(0)
                                                            == dx
                                                })
                                        }),
                                        "a shared span lost its common pick: K={K} W={W} \
                                         a={:?} b={rb:?} span a[{sa}..] b[{sb}..] len {len}",
                                        all[&wa][i].0
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        checked
    }

    #[test]
    fn shared_spans_are_selected_in_both_rows() {
        let counts = [
            shared_spans_are_selected::<3, 2, Poly<3>>(),
            shared_spans_are_selected::<3, 2, Sum<3>>(),
            shared_spans_are_selected::<2, 3, Poly<2>>(),
            shared_spans_are_selected::<2, 3, Sum<2>>(),
        ];
        // Guards against a vacuous run: every configuration checks cases.
        eprintln!("cases checked: {counts:?}");
        assert!(
            counts.iter().all(|&n| n > 100_000),
            "too few cases: {counts:?}"
        );
    }

    /// Every pair of sorted three-pick lists over hashes 0..3 and columns
    /// 0..4, one pick per row: if all three of b's picks meet one of a's with
    /// the same hash at shift dx, dx gets three votes, and no other shift is
    /// returned.
    #[test]
    fn three_matched_rows_vote() {
        const SPAN: usize = 2;
        const WIDTH: usize = 2 * SPAN;
        let values: Vec<(u64, u32)> = (0..3).flat_map(|h| (0..4).map(move |x| (h, x))).collect();
        let mut lists = Vec::new();
        for i in 0..values.len() {
            for j in i..values.len() {
                for k in j..values.len() {
                    lists.push([values[i], values[j], values[k]]);
                }
            }
        }
        let mut voted = 0;
        for a in &lists {
            let fa = Fingerprints::from_sorted(a);
            for b in &lists {
                let fb = Fingerprints::from_sorted(b);
                let found = shifts::<SPAN>(&fa, WIDTH, &fb, WIDTH).unwrap_or_default();
                // A b pick meets at most one distinct a pick at a given shift,
                // so its match count is its vote count: exactly the shifts
                // with three matches must come back, in ascending order.
                let expected: Vec<i64> = (-3..=3)
                    .filter(|&dx| {
                        b.iter()
                            .filter(|&&(h, xb)| {
                                a.iter()
                                    .any(|&(g, xa)| g == h && i64::from(xa) - i64::from(xb) == dx)
                            })
                            .count()
                            >= 3
                    })
                    .collect();
                voted += expected.len();
                assert_eq!(found, expected, "shifts with three votes: a={a:?} b={b:?}");
            }
        }
        assert!(voted > 1_000, "too few voting cases: {voted}");
    }
}
