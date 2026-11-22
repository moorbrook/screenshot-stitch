use crate::{Frame, NoOverlap};
use anyhow::Result;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;

const BASE: u64 = 0x100_0000_01b3;

// Column-major prefix hashes let all rows answer the same column-window query
// in two contiguous reads. A constant row hashes to pixel * (1 + B + ...).
struct Rows {
    sums: Vec<u64>,
    colors: Vec<u32>,
    height: usize,
    width: usize,
}
impl Rows {
    fn new(frame: &Frame, header: usize, footer: usize) -> Self {
        let height = frame.height() - header - footer;
        let width = frame.width();
        let mut sums = vec![0u64; (width + 1) * height];
        let mut colors = vec![0; width * height];
        for x in 0..width {
            for y in 0..height {
                let i = x * height + y;
                let pixel = u32::from_le_bytes(frame.row(y + header)[x]);
                colors[i] = pixel;
                sums[i + height] = sums[i].wrapping_mul(BASE).wrapping_add(u64::from(pixel));
            }
        }
        Self {
            sums,
            colors,
            height,
            width,
        }
    }
    fn window(
        &self,
        x: usize,
        width: usize,
        power: u64,
        ones: u64,
    ) -> impl Iterator<Item = Option<u64>> + '_ {
        let i = x * self.height;
        let j = (x + width) * self.height;
        (0..self.height).map(move |y| {
            let hash = self.sums[j + y].wrapping_sub(self.sums[i + y].wrapping_mul(power));
            (hash != ones.wrapping_mul(u64::from(self.colors[i + y]))).then_some(hash)
        })
    }
}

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
fn pair(a: &Rows, b: &Rows) -> Result<[Edge; 2]> {
    let mut best = [Edge::default(); 2];
    let common = a.width.min(b.width);
    let min_width = common.div_ceil(2).max(2);
    if common < min_width || a.height < 3 || b.height < 3 {
        return Ok(best);
    }
    let mut powers = vec![(1u64, 0u64); common + 1];
    for i in 1..=common {
        let (p, o) = powers[i - 1];
        powers[i] = (p.wrapping_mul(BASE), o.wrapping_mul(BASE).wrapping_add(1));
    }
    let mut votes = vec![0usize; a.height + b.height];
    let mut a_ink = vec![0; a.height + 1];
    let mut b_ink = vec![0; b.height + 1];
    let mut index = FxHashMap::default();
    let mut links = vec![usize::MAX; a.height];
    for dx in -i64::try_from(b.width - min_width)?..=i64::try_from(a.width - min_width)? {
        let ax = usize::try_from(dx.max(0))?;
        let bx = usize::try_from((-dx).max(0))?;
        let width = (a.width - ax).min(b.width - bx);
        let (power, ones) = powers[width];
        index.clear();
        votes.fill(0);
        for (y, key) in a.window(ax, width, power, ones).enumerate() {
            a_ink[y + 1] = a_ink[y] + usize::from(key.is_some());
            if let Some(key) = key {
                links[y] = index.insert(key, y).unwrap_or(usize::MAX);
            }
        }
        for (y, key) in b.window(bx, width, power, ones).enumerate() {
            b_ink[y + 1] = b_ink[y] + usize::from(key.is_some());
            if let Some(mut other) = key.and_then(|k| index.get(&k).copied()) {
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
    frames: &[Frame],
    header: usize,
    footer: usize,
) -> Result<(Vec<usize>, Vec<Vec<Edge>>)> {
    let n = frames.len();
    let mut edges = vec![vec![Edge::default(); n]; n];
    if n == 1 {
        return Ok((vec![0], edges));
    }
    let signatures: Vec<_> = frames
        .iter()
        .map(|f| Rows::new(f, header, footer))
        .collect();
    for a in 0..n {
        for b in a + 1..n {
            [edges[a][b], edges[b][a]] = pair(&signatures[a], &signatures[b])?;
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
        let a = &frames[i];
        let b = &frames[j];
        a.width.cmp(&b.width).then_with(|| a.pixels.cmp(&b.pixels))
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
