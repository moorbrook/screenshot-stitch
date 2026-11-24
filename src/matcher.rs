use crate::NoOverlap;
use crate::prefilter;
use crate::signature::{BASE, Body, Signature};
use anyhow::Result;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;

#[derive(Clone, Copy, Debug, Default)]
pub struct Edge {
    /// Matching informative rows at this placement; 0 means no placement.
    pub score: usize,
    /// Informative rows on the side of the overlap that has more of them.
    pub evidence: usize,
    /// Columns compared: the shared span of the two frames at this shift.
    pub width: usize,
    pub dx: i64,
    pub dy: usize,
}
impl Edge {
    fn rank(self) -> impl Ord {
        (
            self.score,
            self.width,
            Reverse(self.dy),
            Reverse(self.dx.unsigned_abs()),
            Reverse(self.dx),
        )
    }
}

/// Placements of one pair: `[a then b, b then a, b inside a, a inside b]`.
/// A contained placement passes the same evidence rule as a join but is
/// never a join, because the inner frame adds no rows.
pub type Placements = [Edge; 4];

// Index both directions in a single scan. A negative vertical displacement
// is the reverse edge. Each matching nonconstant row casts one vote.
pub(crate) fn pair(a: &Body, b: &Body) -> Result<Placements> {
    pair_with(a, b, true)
}

// `prefilter: false` tries every shift; the prefilter claim says the result
// is the same.
fn pair_with(a: &Body, b: &Body, prefilter: bool) -> Result<Placements> {
    let common = a.width.min(b.width);
    let min_width = common.div_ceil(2).max(2);
    if common < min_width || a.height < 3 || b.height < 3 {
        return Ok([Edge::default(); 4]);
    }
    let candidates = prefilter
        .then(|| {
            prefilter::candidate_shifts(
                a.sig.fingerprints(),
                a.width,
                b.sig.fingerprints(),
                b.width,
            )
        })
        .flatten();
    pair_at_shifts(a, b, candidates.as_deref())
}

/// A crop can discard rows but cannot introduce a new pair of equal rows.
/// At every accepted placement at least three nonuniform whole-frame window
/// hashes therefore agree at a single vertical displacement. Count even
/// repeated rows here: a crop can turn a repeated row into an informative one.
pub(crate) fn scan_shifts(a: &Signature, b: &Signature) -> Result<Option<Vec<i64>>> {
    let Some(mut shifts) =
        prefilter::candidate_shifts(a.fingerprints(), a.width(), b.fingerprints(), b.width())
    else {
        return Ok(None);
    };
    if shifts.is_empty() {
        return Ok(Some(shifts));
    }
    let a = a.body(0..a.height());
    let b = b.body(0..b.height());
    let powers = powers(a.width.min(b.width));
    let mut heads = vec![usize::MAX; 4096];
    let mut rows = vec![(0, usize::MAX); a.height];
    let mut votes = vec![0u8; a.height + b.height];
    let bucket = |key: u64| (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize;
    let mut kept = Vec::new();
    for dx in shifts.drain(..) {
        let ax = usize::try_from(dx.max(0))?;
        let bx = usize::try_from((-dx).max(0))?;
        if ax >= a.width || bx >= b.width {
            continue;
        }
        let width = (a.width - ax).min(b.width - bx);
        if width < a.width.min(b.width).div_ceil(2).max(2) {
            continue;
        }
        let (power, ones) = powers[width];
        heads.fill(usize::MAX);
        votes.fill(0);
        for (y, key) in a.window(ax, width, power, ones).enumerate() {
            if let Some(k) = key {
                rows[y] = (k, std::mem::replace(&mut heads[bucket(k)], y));
            }
        }
        // A crowded bucket is inconclusive. Let the full matcher decide
        // instead of walking a quadratic list of colliding row hashes.
        let mut probes = 0;
        let probe_limit = a.height + b.height;
        let possible = b
            .window(bx, width, power, ones)
            .enumerate()
            .any(|(y, key)| {
                let Some(k) = key else { return false };
                let mut i = heads[bucket(k)];
                while i != usize::MAX {
                    probes += 1;
                    if probes > probe_limit {
                        return true;
                    }
                    let (other, next) = rows[i];
                    if other == k {
                        let count = &mut votes[b.height - y + i];
                        *count += 1;
                        if *count == 3 {
                            return true;
                        }
                    }
                    i = next;
                }
                false
            });
        if possible {
            kept.push(dx);
        }
    }
    Ok(Some(kept))
}

/// Cropping bars changes the evidence and the vertical placement, but the
/// shared columns and the full-frame fingerprints stay the same.
pub(crate) fn pair_at_shifts(a: &Body, b: &Body, candidates: Option<&[i64]>) -> Result<Placements> {
    let common = a.width.min(b.width);
    let min_width = common.div_ceil(2).max(2);
    if common < min_width || a.height < 3 || b.height < 3 || candidates == Some(&[]) {
        return Ok([Edge::default(); 4]);
    }
    let powers = powers(common);
    let shifts = (a.width - min_width) + (b.width - min_width) + 1;
    let offset = i64::try_from(b.width - min_width)?;
    let tried: Vec<usize> = match candidates {
        Some(dxs) => dxs
            .iter()
            .filter_map(|&dx| usize::try_from(dx + offset).ok())
            .filter(|&s| s < shifts)
            .collect(),
        None => (0..shifts).collect(),
    };
    let chunk = tried.len().div_ceil(4).max(1);
    tried
        .par_chunks(chunk)
        .map(|part| scan_offsets(a, b, &powers, offset, part))
        .try_reduce(
            || [Edge::default(); 4],
            |left, right| {
                Ok(std::array::from_fn(|i| {
                    if left[i].rank() >= right[i].rank() {
                        left[i]
                    } else {
                        right[i]
                    }
                }))
            },
        )
}

/// Fewest matching rows for a placement whose chrome is set aside: the
/// scan's join floor.
const CHROME_FLOOR: usize = 12;

#[derive(Default)]
struct Bucket {
    count_a: usize,
    count_b: usize,
    head: Option<usize>,
}
impl Bucket {
    // A row shared by both frames that repeats more than 32 times in either
    // (zebra stripes, a ruled background) fits many shifts, so it neither
    // votes nor counts as evidence. A short capture with few copies is still
    // caught by the other frame's count. Bucketed only for rows of `a`, so
    // `count_b > 0` means both frames hold the row.
    fn common(&self) -> bool {
        self.count_a.saturating_mul(self.count_b) > 32
    }
}

// A row identical to its vertical neighbour is a stationary run (a border
// column beside blank body, a box edge): any shift of the run matches it,
// so it carries no position and neither votes nor counts as evidence.
fn drop_runs(keys: &mut [Option<u64>]) {
    let mut previous = None;
    for i in 0..keys.len() {
        let key = keys[i];
        if key.is_some() && (key == previous || keys.get(i + 1) == Some(&key)) {
            keys[i] = None;
        }
        previous = key;
    }
}

// Vote and evidence tables for one horizontal shift, reused across shifts.
struct Tables {
    votes: Vec<usize>,
    a_ink: Vec<usize>,
    b_ink: Vec<usize>,
    index: FxHashMap<u64, Bucket>,
    a_keys: Vec<Option<u64>>,
    b_keys: Vec<Option<u64>>,
    links: Vec<usize>,
}

impl Tables {
    fn new(a: &Body, b: &Body) -> Self {
        Self {
            votes: vec![0; a.height + b.height],
            a_ink: vec![0; a.height + 1],
            b_ink: vec![0; b.height + 1],
            index: FxHashMap::default(),
            a_keys: Vec::with_capacity(a.height),
            b_keys: Vec::with_capacity(b.height),
            links: vec![usize::MAX; a.height],
        }
    }

    // Fills the tables for shift `dx` (b column c on a column c + dx) and
    // returns the shared window width. `votes[b.height + dy]` counts rows
    // matching with b placed `dy` rows down a (negative: a below b);
    // `a_ink`/`b_ink` are prefix counts of informative rows.
    fn fill(&mut self, a: &Body, b: &Body, powers: &[(u64, u64)], dx: i64) -> Result<usize> {
        let ax = usize::try_from(dx.max(0))?;
        let bx = usize::try_from((-dx).max(0))?;
        let width = (a.width - ax).min(b.width - bx);
        let (power, ones) = powers[width];
        let Self {
            votes,
            a_ink,
            b_ink,
            index,
            a_keys,
            b_keys,
            links,
        } = self;
        index.clear();
        votes.fill(0);
        a_keys.clear();
        b_keys.clear();
        a_keys.extend(a.window(ax, width, power, ones));
        b_keys.extend(b.window(bx, width, power, ones));
        // Repeats are counted over every window signature, runs included,
        // before the neighbour rule drops the runs.
        for key in a_keys.iter().flatten() {
            index.entry(*key).or_default().count_a += 1;
        }
        for key in b_keys.iter().flatten() {
            if let Some(bucket) = index.get_mut(key) {
                bucket.count_b += 1;
            }
        }
        drop_runs(a_keys);
        drop_runs(b_keys);
        for (y, key) in a_keys.iter().enumerate() {
            if let Some(bucket) = key.and_then(|k| index.get_mut(&k)) {
                links[y] = bucket.head.replace(y).unwrap_or(usize::MAX);
            }
        }
        for (y, key) in a_keys.iter().enumerate() {
            let informative = key.is_some_and(|k| !index[&k].common());
            a_ink[y + 1] = a_ink[y] + usize::from(informative);
        }
        for (y, key) in b_keys.iter().enumerate() {
            let bucket = key.and_then(|k| index.get(&k));
            let common = bucket.is_some_and(Bucket::common);
            b_ink[y + 1] = b_ink[y] + usize::from(key.is_some() && !common);
            if common {
                continue;
            }
            if let Some(mut other) = bucket.and_then(|b| b.head) {
                while other != usize::MAX {
                    votes[b.height - y + other] += 1;
                    other = links[other];
                }
            }
        }
        Ok(width)
    }

    // Matching rows and informative rows (the larger side) at a vote slot.
    /// Informative rows (the larger side) of the overlap at `(ay, by)` once
    /// the lower frame's top and the upper frame's bottom drop chrome: a
    /// block of rows with no matching informative row that starts at the
    /// edge of the frame's body and is no taller than the frame's taller
    /// fixed bar (a sticky header that changes from shot to shot under a
    /// fixed bar, a fade above a fixed footer, a status line whose text
    /// follows the scroll).
    /// Also returns the informative rows set aside on the side that loses
    /// more.
    fn without_chrome(
        &self,
        a: &Body,
        b: &Body,
        ay: usize,
        by: usize,
        overlap: usize,
    ) -> (usize, usize) {
        let lower_a = by > 0;
        let (lower, upper) = if lower_a { (a, b) } else { (b, a) };
        let matches = |j: usize| {
            let (ka, kb) = (self.a_keys[ay + j], self.b_keys[by + j]);
            ka.is_some()
                && ka == kb
                && !self
                    .index
                    .get(&ka.unwrap_or_default())
                    .is_some_and(Bucket::common)
        };
        // Chrome is no taller than the frame's taller fixed bar.
        let tallest = |f: &Body| {
            let (header, footer) = f.bars();
            header.max(footer)
        };
        let top = tallest(lower).min(overlap);
        let lead = (0..top).take_while(|&j| !matches(j)).count();
        // The upper frame's bottom is the overlap's end only where it ends.
        let ends = if lower_a {
            by + overlap == b.height
        } else {
            ay + overlap == a.height
        };
        let bottom = if ends {
            tallest(upper).min(overlap - lead)
        } else {
            0
        };
        let trail = (0..bottom)
            .take_while(|&k| !matches(overlap - 1 - k))
            .count();
        let (from, to) = (lead, overlap - trail);
        let kept_a = self.a_ink[ay + to] - self.a_ink[ay + from];
        let kept_b = self.b_ink[by + to] - self.b_ink[by + from];
        let all_a = self.a_ink[ay + overlap] - self.a_ink[ay];
        let all_b = self.b_ink[by + overlap] - self.b_ink[by];
        (kept_a.max(kept_b), (all_a - kept_a).max(all_b - kept_b))
    }

    fn at(&self, a: &Body, b: &Body, slot: usize) -> (usize, usize, bool, usize, usize, usize) {
        let (forward, ay, by) = if slot >= b.height {
            (true, slot - b.height, 0)
        } else {
            (false, 0, b.height - slot)
        };
        let overlap = (a.height.saturating_sub(ay)).min(b.height.saturating_sub(by));
        let evidence = (self.a_ink[ay + overlap] - self.a_ink[ay])
            .max(self.b_ink[by + overlap] - self.b_ink[by]);
        (self.votes[slot], evidence, forward, ay, by, overlap)
    }
}

pub(crate) fn powers(width: usize) -> Vec<(u64, u64)> {
    let mut powers = vec![(1u64, 0u64); width + 1];
    for i in 1..=width {
        let (p, o) = powers[i - 1];
        powers[i] = (p.wrapping_mul(BASE), o.wrapping_mul(BASE).wrapping_add(1));
    }
    powers
}

/// Matching informative rows and informative rows (larger side) with b
/// placed at `(dy, dx)` in a's body (negative `dy`: b starts above a).
/// `None` where the bodies share no rows or fewer than two columns.
pub(crate) fn placement(a: &Body, b: &Body, dy: i64, dx: i64) -> Result<Option<(usize, usize)>> {
    let ax = dx.max(0);
    let bx = (-dx).max(0);
    let width = (i64::try_from(a.width)? - ax).min(i64::try_from(b.width)? - bx);
    let slot = i64::try_from(b.height)? + dy;
    let slots = i64::try_from(a.height + b.height)?;
    if width < 2 || slot <= 0 || slot >= slots {
        return Ok(None);
    }
    let mut tables = Tables::new(a, b);
    tables.fill(a, b, &powers(usize::try_from(width)?), dx)?;
    let (score, evidence, ..) = tables.at(a, b, usize::try_from(slot)?);
    Ok(Some((score, evidence)))
}

fn scan_offsets(
    a: &Body,
    b: &Body,
    powers: &[(u64, u64)],
    offset: i64,
    shifts: &[usize],
) -> Result<Placements> {
    let mut best = [Edge::default(); 4];
    let mut tables = Tables::new(a, b);
    for &shift in shifts {
        let dx = i64::try_from(shift)? - offset;
        let width = tables.fill(a, b, powers, dx)?;
        for slot in 0..tables.votes.len() {
            if tables.votes[slot] < 3 {
                continue;
            }
            let (score, mut evidence, forward, ay, by, overlap) = tables.at(a, b, slot);
            if overlap == 0 {
                continue;
            }
            if score * 5 < evidence * 4 {
                // Chrome is set aside only for a join that rests on many
                // rows, so that a few rows matching by chance cannot.
                if score < CHROME_FLOOR {
                    continue;
                }
                let (rest, aside) = tables.without_chrome(a, b, ay, by, overlap);
                // The rows set aside on either side may not outnumber the
                // matching rows.
                if score * 5 < rest * 4 || aside >= score {
                    continue;
                }
                evidence = rest;
            }
            // Both frames must contribute content at a scrolling join;
            // otherwise one lies inside the other.
            // Equal heights at dy = 0: the narrower frame is the inner one.
            let a_inside = overlap == a.height && ay == 0 && a.width < b.width;
            let slot = if forward && overlap == b.height && !a_inside {
                2
            } else if overlap == a.height && (!forward || ay == 0) {
                3
            } else {
                usize::from(!forward)
            };
            let edge = Edge {
                score,
                evidence,
                width,
                dx: if slot == 0 || slot == 2 { dx } else { -dx },
                dy: ay + by,
            };
            let previous = &mut best[slot];
            if edge.rank() > previous.rank() {
                *previous = edge;
            }
        }
    }
    Ok(best)
}

/// Most chain prefixes the search extends. Past it the best chain is not
/// known, and `chain` refuses rather than guess.
pub(crate) const SEARCH_LIMIT: usize = 1 << 20;

struct Search<'a> {
    edges: &'a [Vec<Edge>],
    used: Vec<bool>,
    path: Vec<usize>,
    best: Vec<usize>,
    score: usize,
    incoming: Vec<usize>,
    order: Vec<usize>,
    visits: usize,
}
impl Search<'_> {
    /// Whether the frames not yet placed can still complete the chain:
    /// each needs a join from the last placed frame or another unplaced
    /// one, and all but one (the end) need a join to another unplaced one.
    fn feasible(&self) -> bool {
        let n = self.used.len();
        let last = self.path.last().copied();
        let mut ends = 0;
        for u in (0..n).filter(|&u| !self.used[u]) {
            let mut from = last.is_some_and(|l| self.edges[l][u].score > 0);
            let mut to = false;
            for v in (0..n).filter(|&v| v != u && !self.used[v]) {
                from = from || self.edges[v][u].score > 0;
                to = to || self.edges[u][v].score > 0;
            }
            // With nothing placed, one frame (the start) needs no join in.
            if !from && last.is_some() {
                return false;
            }
            ends += usize::from(!to);
        }
        let starts = (0..n)
            .filter(|&u| !self.used[u])
            .filter(|&u| !(0..n).any(|v| v != u && !self.used[v] && self.edges[v][u].score > 0))
            .count();
        ends <= 1 && (last.is_some() || starts <= 1)
    }

    fn visit(&mut self, score: usize, remaining: usize) {
        if self.path.len() == self.used.len() {
            if self.best.is_empty() || score > self.score {
                self.best.clone_from(&self.path);
                self.score = score;
            }
            return;
        }
        if !self.best.is_empty() && score + remaining <= self.score {
            return;
        }
        self.visits += 1;
        if self.visits > SEARCH_LIMIT || !self.feasible() {
            return;
        }
        for i in 0..self.order.len() {
            let id = self.order[i];
            if self.used[id] {
                continue;
            }
            let weight = if let Some(&last) = self.path.last() {
                let edge = self.edges[last][id];
                if edge.score == 0 {
                    continue;
                }
                edge.score
            } else {
                0
            };
            self.path.push(id);
            self.used[id] = true;
            self.visit(score + weight, remaining - self.incoming[id]);
            self.used[id] = false;
            self.path.pop();
        }
    }
}

pub(super) fn chain(
    signatures: &[&Signature],
    bars: &[(usize, usize)],
) -> Result<(Vec<usize>, Vec<Vec<Edge>>)> {
    let n = signatures.len();
    let mut edges = vec![vec![Edge::default(); n]; n];
    if n == 1 {
        return Ok((vec![0], edges));
    }
    let bodies: Vec<_> = signatures
        .iter()
        .zip(bars)
        .map(|(s, &(header, footer))| s.body(header..s.height() - footer))
        .collect();
    let rows = (0..n - 1)
        .into_par_iter()
        .map(|a| {
            (a + 1..n)
                .map(|b| {
                    if n == 2 {
                        pair(&bodies[a], &bodies[b])
                    } else {
                        let shifts = scan_shifts(signatures[a], signatures[b])?;
                        pair_at_shifts(&bodies[a], &bodies[b], shifts.as_deref())
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    for (a, row) in rows.into_iter().enumerate() {
        for (b, placements) in (a + 1..n).zip(row) {
            [edges[a][b], edges[b][a], ..] = placements;
        }
    }
    let mut connected = vec![false; n];
    connected[0] = true;
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        for j in 0..n {
            if !connected[j] && (edges[i][j].score > 0 || edges[j][i].score > 0) {
                connected[j] = true;
                pending.push(j);
            }
        }
    }
    if let Some(other) = connected.iter().position(|&seen| !seen) {
        return Err(NoOverlap(0, other).into());
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| {
        let a = &signatures[i];
        let b = &signatures[j];
        a.width()
            .cmp(&b.width())
            .then_with(|| a.content().cmp(b.content()))
    });
    let incoming: Vec<_> = (0..n)
        .map(|i| edges.iter().map(|r| r[i].score).max().unwrap_or_default())
        .collect();
    let bound = incoming.iter().sum();
    let mut search = Search {
        edges: &edges,
        used: vec![false; n],
        path: vec![],
        best: vec![],
        score: 0,
        incoming,
        order,
        visits: 0,
    };
    search.visit(0, bound);
    if search.visits > SEARCH_LIMIT {
        search.best.clear();
    }
    if search.best.is_empty() {
        let (a, b) = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .find(|&(a, b)| edges[a][b].score == 0 && edges[b][a].score == 0)
            .unwrap_or((0, 1));
        return Err(NoOverlap(a, b).into());
    }
    Ok((search.best, edges))
}

#[cfg(test)]
mod tests {
    use super::{Placements, pair_with};
    use crate::{Frame, Pixel, Signature, prefilter};
    use anyhow::Result;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
        }
        fn byte(&mut self, n: u8) -> u8 {
            u8::try_from(self.next() % u64::from(n)).unwrap_or(0)
        }
    }

    const BG: Pixel = [250, 250, 250, 255];

    // A tall page of text-like rows: glyph runs from a small palette (so
    // strips repeat across rows), blank lines, split rows whose only colour
    // change sits at a random column, and a left border column.
    fn page(rng: &mut Rng, width: usize, height: usize, tint: u8) -> Vec<Vec<Pixel>> {
        (0..height)
            .map(|_| {
                let mut row = vec![BG; width];
                match rng.below(8) {
                    0 => {}
                    1 => {
                        let split = 1 + rng.below(width - 1);
                        row[split..].fill([20, 20, tint, 255]);
                    }
                    _ => {
                        let mut x = 8 + rng.below(40);
                        while x + 12 < width {
                            let glyph = [rng.byte(4) * 60, tint, 30, 255];
                            let len = 2 + rng.below(9);
                            row[x..x + len].fill(glyph);
                            x += len + 1 + rng.below(30);
                        }
                    }
                }
                row[1] = [90, 90, 90, 255];
                row
            })
            .collect()
    }

    fn crop(page: &[Vec<Pixel>], x: usize, w: usize, y: usize, h: usize) -> Result<Signature> {
        let pixels = page[y..y + h]
            .iter()
            .flat_map(|row| row[x..x + w].iter().copied())
            .collect();
        Signature::new(&Frame::new(w, pixels)?)
    }

    fn both(a: &Signature, b: &Signature) -> Result<(Placements, Placements)> {
        let (a, b) = (a.body(0..a.height()), b.body(0..b.height()));
        Ok((pair_with(&a, &b, false)?, pair_with(&a, &b, true)?))
    }

    fn key(p: &Placements) -> Vec<(usize, usize, usize, i64, usize)> {
        p.iter()
            .map(|e| (e.score, e.evidence, e.width, e.dx, e.dy))
            .collect()
    }

    #[test]
    fn prefilter_never_changes_a_pair_result() -> Result<()> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut accepted, mut pruned, mut cases) = (0, 0, 0);
        for round in 0..60 {
            let width = 420 + rng.below(300);
            let text = page(&mut rng, width, 400, 7);
            let other = page(&mut rng, width, 400, 9);
            let wa = width - rng.below(30);
            let wb = width - rng.below(30);
            let (xa, xb) = (rng.below(width - wa + 1), rng.below(width - wb + 1));
            let ya = rng.below(100);
            let ha = 60 + rng.below(150);
            // Overlaps from none to most of a, including only a few rows.
            let yb = (ya + ha).saturating_sub(rng.below(ha)).min(399 - 40);
            let hb = (60 + rng.below(150)).min(400 - yb);
            let a = crop(&text, xa, wa, ya, ha)?;
            let mut pairs = vec![crop(&text, xb, wb, yb, hb)?, crop(&other, xb, wb, yb, hb)?];
            if round % 10 == 0 {
                // Common width either side of the claim's boundary.
                let narrow = 2 * prefilter::SPAN - 2 + round / 10 % 2;
                pairs.push(crop(&text, 0, narrow, yb, hb)?);
            }
            for b in &pairs {
                let (full, fast) = both(&a, b)?;
                assert_eq!(key(&full), key(&fast), "prefilter changed pair {round}");
                let shifts = super::scan_shifts(&a, b)?;
                let aa = a.body(1..a.height() - 2);
                let bb = b.body(3..b.height() - 1);
                let cropped = super::pair_at_shifts(&aa, &bb, shifts.as_deref())?;
                assert_eq!(
                    key(&pair_with(&aa, &bb, false)?),
                    key(&cropped),
                    "scan filter changed a cropped placement in pair {round}"
                );
                cases += 1;
                accepted += usize::from(full.iter().any(|e| e.score > 0));
                let shifts = prefilter::candidate_shifts(
                    a.fingerprints(),
                    a.width(),
                    b.fingerprints(),
                    b.width(),
                );
                pruned += usize::from(shifts.is_some_and(|s| s.len() < a.width()));
            }
        }
        assert!(accepted >= 20, "only {accepted} of {cases} pairs accepted");
        assert!(
            pruned >= 60,
            "prefilter pruned only {pruned} of {cases} pairs"
        );
        Ok(())
    }

    // Three informative rows whose only colour change sits at one column,
    // with blank rows between them.
    fn edge_rows(width: usize, column: usize) -> Result<Vec<Vec<Pixel>>> {
        let mut rows = vec![vec![BG; width]; 40];
        for (i, y) in [10usize, 20, 30].into_iter().enumerate() {
            let i = u8::try_from(i)?;
            rows[y][column..=column].fill([10, i, 10, 255]);
        }
        Ok(rows)
    }

    #[test]
    fn prefilter_keeps_three_rows_changing_at_the_window_edges() -> Result<()> {
        let width = 500;
        for (column, side) in [(width - 1, "right"), (0, "left")] {
            let rows = edge_rows(width, column)?;
            let (a, b) = (crop(&rows, 0, width, 0, 32)?, crop(&rows, 0, width, 8, 32)?);
            let (full, fast) = both(&a, &b)?;
            assert!(
                full[0].score >= 3,
                "{side} edge overlap should join: {:?}",
                full[0]
            );
            assert_eq!(
                key(&full),
                key(&fast),
                "prefilter changed the {side} edge overlap"
            );
        }
        Ok(())
    }

    #[test]
    fn prefilter_keeps_a_body_row_equal_to_the_footer() -> Result<()> {
        // a's last body row Z repeats as its first footer row. Inside the
        // body Z has no equal neighbour, so the matcher counts it as one of
        // exactly three matching rows. Each row changes colour only at its
        // last column, so it yields one fingerprint.
        let width = 400;
        let line = |i: usize| {
            let mut row = vec![BG; width];
            row[width - 1] = [10, u8::try_from(i).unwrap_or(0), 10, 255];
            row
        };
        // a: lines 0 1 2 3 4 | 4 (footer); b: lines 2 3 4 5 6.
        let a = crop(&[0, 1, 2, 3, 4, 4].map(line), 0, width, 0, 6)?;
        let b = crop(&[2, 3, 4, 5, 6].map(line), 0, width, 0, 5)?;
        let (a, b) = (a.body(0..5), b.body(0..5));
        let (full, fast) = (pair_with(&a, &b, false)?, pair_with(&a, &b, true)?);
        assert_eq!(
            full[0].score, 3,
            "the three rows should join: {:?}",
            full[0]
        );
        assert_eq!(
            key(&full),
            key(&fast),
            "prefilter lost the body row beside the footer"
        );
        Ok(())
    }

    #[test]
    fn prefilter_stays_off_below_its_width() -> Result<()> {
        // Frames 250 wide sharing a 125-column window: narrower than one
        // strip, so no fingerprint can lie inside it and only trying every
        // shift finds the join.
        let mut rng = Rng(7);
        let width = 250;
        let left = page(&mut rng, width, 40, 3);
        let mut right = page(&mut rng, width, 40, 5);
        for (row, source) in right.iter_mut().zip(&left) {
            row[..125].copy_from_slice(&source[125..]);
        }
        let a = crop(&left, 0, width, 0, 40)?;
        let b = crop(&right, 0, width, 0, 40)?;
        let (full, fast) = both(&a, &b)?;
        assert!(
            full.iter().any(|e| e.score >= 3 && e.width == 125),
            "the 125-column window should match: {full:?}"
        );
        assert_eq!(key(&full), key(&fast), "prefilter ran below its width");
        Ok(())
    }
}
