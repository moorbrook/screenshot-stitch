use crate::NoOverlap;
use crate::signature::{BASE, Body, Signature};
use anyhow::Result;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::ops::Range;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Edge {
    score: usize,
    width: usize,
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

// Index both directions in a single scan. A negative vertical displacement
// is the reverse edge. Each matching nonconstant row casts one vote.
fn pair(a: &Body, b: &Body) -> Result<[Edge; 2]> {
    let common = a.width.min(b.width);
    let min_width = common.div_ceil(2).max(2);
    if common < min_width || a.height < 3 || b.height < 3 {
        return Ok([Edge::default(); 2]);
    }
    let mut powers = vec![(1u64, 0u64); common + 1];
    for i in 1..=common {
        let (p, o) = powers[i - 1];
        powers[i] = (p.wrapping_mul(BASE), o.wrapping_mul(BASE).wrapping_add(1));
    }
    let shifts = (a.width - min_width) + (b.width - min_width) + 1;
    let offset = i64::try_from(b.width - min_width)?;
    let chunk = shifts.div_ceil(4);
    (0..shifts)
        .into_par_iter()
        .step_by(chunk)
        .map(|start| scan_offsets(a, b, &powers, offset, start..shifts.min(start + chunk)))
        .try_reduce(
            || [Edge::default(); 2],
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
        self.count_b > 0 && (self.count_a > 32 || self.count_b > 32)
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

fn scan_offsets(
    a: &Body,
    b: &Body,
    powers: &[(u64, u64)],
    offset: i64,
    shifts: Range<usize>,
) -> Result<[Edge; 2]> {
    let mut best = [Edge::default(); 2];
    let mut votes = vec![0usize; a.height + b.height];
    let mut a_ink = vec![0; a.height + 1];
    let mut b_ink = vec![0; b.height + 1];
    let mut index: FxHashMap<u64, Bucket> = FxHashMap::default();
    let mut a_keys = Vec::with_capacity(a.height);
    let mut b_keys = Vec::with_capacity(b.height);
    let mut links = vec![usize::MAX; a.height];
    for shift in shifts {
        let dx = i64::try_from(shift)? - offset;
        let ax = usize::try_from(dx.max(0))?;
        let bx = usize::try_from((-dx).max(0))?;
        let width = (a.width - ax).min(b.width - bx);
        let (power, ones) = powers[width];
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
        drop_runs(&mut a_keys);
        drop_runs(&mut b_keys);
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
        for (slot, &score) in votes.iter().enumerate().filter(|(_, s)| **s >= 3) {
            let (forward, ay, by) = if slot >= b.height {
                (true, slot - b.height, 0)
            } else {
                (false, 0, b.height - slot)
            };
            let overlap = (a.height - ay).min(b.height - by);
            if overlap == 0 {
                continue;
            }
            // Both frames must contribute content at a scrolling join.
            if (forward && (ay == 0 || overlap == b.height)) || (!forward && overlap == a.height) {
                continue;
            }
            let evidence = (a_ink[ay + overlap] - a_ink[ay]).max(b_ink[by + overlap] - b_ink[by]);
            if score * 5 < evidence * 4 {
                continue;
            }
            let edge = Edge {
                score,
                width,
                dx: if forward { dx } else { -dx },
                dy: ay + by,
            };
            let previous = &mut best[usize::from(!forward)];
            if edge.rank() > previous.rank() {
                *previous = edge;
            }
        }
    }
    Ok(best)
}

struct Search<'a> {
    edges: &'a [Vec<Edge>],
    used: Vec<bool>,
    path: Vec<usize>,
    best: Vec<usize>,
    score: usize,
    incoming: Vec<usize>,
    order: Vec<usize>,
}
impl Search<'_> {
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
    signatures: &[Signature],
    header: usize,
    footer: usize,
) -> Result<(Vec<usize>, Vec<Vec<Edge>>)> {
    let n = signatures.len();
    let mut edges = vec![vec![Edge::default(); n]; n];
    if n == 1 {
        return Ok((vec![0], edges));
    }
    let bodies: Vec<_> = signatures
        .iter()
        .map(|s| s.body(header..s.height() - footer))
        .collect();
    for a in 0..n {
        for b in a + 1..n {
            [edges[a][b], edges[b][a]] = pair(&bodies[a], &bodies[b])?;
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
    };
    search.visit(0, bound);
    if search.best.is_empty() {
        let (a, b) = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .find(|&(a, b)| edges[a][b].score == 0 && edges[b][a].score == 0)
            .unwrap_or((0, 1));
        return Err(NoOverlap(a, b).into());
    }
    Ok((search.best, edges))
}
