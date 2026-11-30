//! Direct 2D `(dy, dx)` Hough peak proposal over winnowed `Anchor64` strips,
//! with a narrow-frame exact/quantized row-hash fallback and global inverted
//! index for `scan`.

use crate::Frame;
use crate::v2::sig::{PixelRef, PixelSource, ShotV2, edge_code, max_rgb_diff, mix64};
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

const MAX_BUCKET_PRODUCT: usize = 64;
const MAX_FOLDER_BUCKET: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peak {
    pub dy: i32,
    pub dx: i32,
    pub votes: u32,
    pub weight: u32,
    pub quadrants: u8,
    pub bands: u8,
}

#[derive(Clone, Debug, Default)]
pub struct PeakSet {
    pub window_peaks: Vec<Peak>,
    pub body_peaks: Vec<Peak>,
}

#[derive(Clone, Copy, Default)]
struct VoteAcc {
    raw_votes: u32,
    weighted_votes: u32,
    band_mask: u64,
    quadrants: u8,
}

impl VoteAcc {
    #[inline]
    fn add(&mut self, y_a: u16, height_a: usize, x_rel: usize, shared_w: usize, weight: u32) {
        self.raw_votes = self.raw_votes.saturating_add(1);
        self.weighted_votes = self.weighted_votes.saturating_add(weight);
        let band = (usize::from(y_a) * 64 / height_a.max(1)).min(63);
        self.band_mask |= 1u64 << band;
        let q = ((x_rel * 8) / shared_w.max(1)).min(7);
        self.quadrants |= 1u8 << q;
    }

    #[inline]
    fn score_key(self) -> (u32, u32, u32, u32) {
        (
            self.weighted_votes,
            self.band_mask.count_ones(),
            self.quadrants.count_ones(),
            self.raw_votes,
        )
    }
}

#[inline]
fn shared_span(wa: usize, wb: usize, dx: i32) -> Option<(usize, usize)> {
    let min_w = wa.min(wb).div_ceil(2).max(2);
    let ax = usize::try_from(dx.max(0)).ok()?;
    let bx = usize::try_from((-dx).max(0)).ok()?;
    if ax >= wa || bx >= wb {
        return None;
    }
    let w = (wa - ax).min(wb - bx);
    (w >= min_w).then_some((ax, w))
}

/// Proposes candidate `(dy, dx)` peaks (`a` row `y + dy` aligns with `b` row `y`,
/// `a` col `x + dx` aligns with `b` col `x`).
#[must_use]
pub fn propose_pair(a: &ShotV2, b: &ShotV2, fa: &Frame, fb: &Frame) -> PeakSet {
    propose_pair_src(a, b, fa, fb)
}

/// Generic version of [`propose_pair`] over any [`PixelSource`] (`Frame` or `CompactPlane`).
#[must_use]
pub fn propose_pair_src<P: PixelSource>(a: &ShotV2, b: &ShotV2, fa: &P, fb: &P) -> PeakSet {
    let min_w = a.width.min(b.width);
    let min_h = a.height.min(b.height);
    if min_w < 96 || min_h < 16 || a.anchor_scale == 0 || b.anchor_scale == 0 {
        return propose_narrow_fallback(fa.as_pixel_ref(), fb.as_pixel_ref());
    }
    if a.anchor_scale != b.anchor_scale || a.anchors.is_empty() || b.anchors.is_empty() {
        return PeakSet::default();
    }
    let peaks = propose_pair_anchors(a, b);
    if peaks.body_peaks.is_empty() && min_w < 190 {
        return propose_narrow_fallback(fa.as_pixel_ref(), fb.as_pixel_ref());
    }
    peaks
}

#[allow(clippy::too_many_arguments)]
fn vote_anchor_pairs(
    aa: &[crate::v2::sig::Anchor64],
    ab: &[crate::v2::sig::Anchor64],
    width_a: usize,
    width_b: usize,
    height_a: usize,
    min_dx: i32,
    max_dx: i32,
    skip: Option<(&[bool], &[bool])>,
) -> FxHashMap<(i32, i32), VoteAcc> {
    let mut votes: FxHashMap<(i32, i32), VoteAcc> =
        FxHashMap::with_capacity_and_hasher(2048, FxBuildHasher);
    let mut ia = 0usize;
    let mut ib = 0usize;

    while ia < aa.len() && ib < ab.len() {
        let ha = aa[ia].hash;
        let hb = ab[ib].hash;
        if ha < hb {
            ia += 1;
            continue;
        }
        if hb < ha {
            ib += 1;
            continue;
        }
        let mut ja = ia + 1;
        while ja < aa.len() && aa[ja].hash == ha {
            ja += 1;
        }
        let mut jb = ib + 1;
        while jb < ab.len() && ab[jb].hash == hb {
            jb += 1;
        }
        let prod = (ja - ia).saturating_mul(jb - ib);
        if prod <= MAX_BUCKET_PRODUCT {
            let weight = if prod == 1 {
                16
            } else if prod <= 4 {
                4
            } else if prod <= 16 {
                2
            } else {
                1
            };
            for (oa, pa) in aa[ia..ja].iter().enumerate() {
                if skip.is_some_and(|(sa, _)| sa[ia + oa]) {
                    continue;
                }
                for (ob, pb) in ab[ib..jb].iter().enumerate() {
                    if skip.is_some_and(|(_, sb)| sb[ib + ob]) {
                        continue;
                    }
                    let dy = i32::from(pa.y) - i32::from(pb.y);
                    let dx = i32::from(pa.x) - i32::from(pb.x);
                    if dx >= min_dx && dx <= max_dx {
                        let ax = usize::try_from(dx.max(0)).unwrap_or(0);
                        let bx = usize::try_from((-dx).max(0)).unwrap_or(0);
                        let sw = (width_a - ax).min(width_b - bx);
                        let x_rel = usize::from(pa.x).saturating_sub(ax);
                        votes
                            .entry((dy, dx))
                            .or_default()
                            .add(pa.y, height_a, x_rel, sw, weight);
                    }
                }
            }
        }
        ia = ja;
        ib = jb;
    }
    votes
}

fn mark_window_anchors(
    aa: &[crate::v2::sig::Anchor64],
    ab: &[crate::v2::sig::Anchor64],
    win_blocks: &[(i32, i32)],
) -> (Vec<bool>, Vec<bool>) {
    let mut used_a = vec![false; aa.len()];
    let mut used_b = vec![false; ab.len()];
    let mut ia = 0usize;
    let mut ib = 0usize;
    while ia < aa.len() && ib < ab.len() {
        let ha = aa[ia].hash;
        let hb = ab[ib].hash;
        if ha < hb {
            ia += 1;
            continue;
        }
        if hb < ha {
            ib += 1;
            continue;
        }
        let mut ja = ia + 1;
        while ja < aa.len() && aa[ja].hash == ha {
            ja += 1;
        }
        let mut jb = ib + 1;
        while jb < ab.len() && ab[jb].hash == hb {
            jb += 1;
        }
        if (ja - ia).saturating_mul(jb - ib) <= MAX_BUCKET_PRODUCT {
            for (oa, pa) in aa[ia..ja].iter().enumerate() {
                for (ob, pb) in ab[ib..jb].iter().enumerate() {
                    let dy = i32::from(pa.y) - i32::from(pb.y);
                    let dx = i32::from(pa.x) - i32::from(pb.x);
                    if win_blocks.contains(&(dy, dx)) {
                        used_a[ia + oa] = true;
                        used_b[ib + ob] = true;
                    }
                }
            }
        }
        ia = ja;
        ib = jb;
    }
    (used_a, used_b)
}

/// Computes `PeakSet` from two compatible shots' precomputed sorted anchor lists.
pub(crate) fn propose_pair_anchors(a: &ShotV2, b: &ShotV2) -> PeakSet {
    let min_w_req = a.width.min(b.width).div_ceil(2).max(2);
    if a.width < min_w_req || b.width < min_w_req {
        return PeakSet::default();
    }
    let min_dx = -i32::try_from(b.width - min_w_req).unwrap_or(i32::MAX);
    let max_dx = i32::try_from(a.width - min_w_req).unwrap_or(i32::MAX);
    let aa = &a.anchors;
    let ab = &b.anchors;

    let votes = vote_anchor_pairs(aa, ab, a.width, b.width, a.height, min_dx, max_dx, None);
    if votes.is_empty() {
        return PeakSet::default();
    }

    let pass1 = collect_peaks(votes, None);
    let has_large_body = pass1
        .body_peaks
        .iter()
        .any(|p| p.dy.abs() > 64 && p.votes >= 3);
    let win_blocks: Vec<(i32, i32)> = pass1
        .window_peaks
        .iter()
        .filter(|p| p.votes >= 8 && (p.dy == 0 || (has_large_body && p.dy.abs() <= 32)))
        .take(2)
        .map(|p| (p.dy, p.dx))
        .collect();
    if win_blocks.is_empty() {
        return pass1;
    }

    let (used_a, used_b) = mark_window_anchors(aa, ab, &win_blocks);
    let body_votes = vote_anchor_pairs(
        aa,
        ab,
        a.width,
        b.width,
        a.height,
        min_dx,
        max_dx,
        Some((&used_a, &used_b)),
    );
    if body_votes.is_empty() {
        return pass1;
    }
    let mut pass2 = collect_peaks(body_votes, Some(pass1.window_peaks.clone()));
    if pass2.body_peaks.is_empty() {
        return pass1;
    }
    for p in pass1.body_peaks {
        if let Some(existing) = pass2
            .body_peaks
            .iter_mut()
            .find(|q| q.dy == p.dy && q.dx == p.dx)
        {
            if existing.votes < 3 && p.votes >= 3 {
                *existing = p;
            }
        } else if p.votes >= 3 {
            pass2.body_peaks.push(p);
        }
    }
    pass2.body_peaks.sort_unstable_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| b.bands.cmp(&a.bands))
            .then_with(|| b.quadrants.count_ones().cmp(&a.quadrants.count_ones()))
            .then_with(|| b.votes.cmp(&a.votes))
    });
    pass2
}

fn select_diverse_dir_peaks(dir_peaks: &[Peak], max_out: usize) -> Vec<Peak> {
    let mut picked = Vec::with_capacity(max_out);
    let mut used = vec![false; dir_peaks.len()];
    // Top 4 by raw score first.
    for (i, &p) in dir_peaks.iter().enumerate().take(4.min(max_out)) {
        picked.push(p);
        used[i] = true;
    }
    // Reserve 1 slot per distinct 256px vertical macro-band before filling remaining slots.
    let mut seen_bands: u64 = 0;
    for p in &picked {
        let b = (p.dy.unsigned_abs() / 256).min(63);
        seen_bands |= 1u64 << b;
    }
    for (i, &p) in dir_peaks.iter().enumerate() {
        if picked.len() >= max_out {
            break;
        }
        if used[i] || p.votes < 3 || p.weight < 4 {
            continue;
        }
        let b = (p.dy.unsigned_abs() / 256).min(63);
        if (seen_bands & (1u64 << b)) == 0 {
            seen_bands |= 1u64 << b;
            picked.push(p);
            used[i] = true;
        }
    }
    for (i, &p) in dir_peaks.iter().enumerate() {
        if picked.len() >= max_out {
            break;
        }
        if !used[i] {
            picked.push(p);
        }
    }
    picked
}

fn collect_peaks(
    votes: FxHashMap<(i32, i32), VoteAcc>,
    override_windows: Option<Vec<Peak>>,
) -> PeakSet {
    let mut small_dy: Vec<(Peak, (u32, u32, u32, u32))> = Vec::new();
    let mut large_dy: Vec<(Peak, (u32, u32, u32, u32))> = Vec::new();

    for ((dy, dx), acc) in votes {
        let key = acc.score_key();
        let peak = Peak {
            dy,
            dx,
            votes: acc.raw_votes,
            weight: acc.weighted_votes,
            quadrants: acc.quadrants,
            bands: u8::try_from(acc.band_mask.count_ones()).unwrap_or(64),
        };
        if dy.abs() <= 64 {
            small_dy.push((peak, key));
        } else {
            large_dy.push((peak, key));
        }
    }

    let cmp_desc = |x: &(Peak, (u32, u32, u32, u32)), y: &(Peak, (u32, u32, u32, u32))| {
        y.1.cmp(&x.1)
            .then_with(|| y.0.votes.cmp(&x.0.votes))
            .then_with(|| x.0.dy.abs().cmp(&y.0.dy.abs()))
            .then_with(|| x.0.dx.abs().cmp(&y.0.dx.abs()))
    };

    small_dy.sort_unstable_by(cmp_desc);
    large_dy.sort_unstable_by(cmp_desc);

    let window_peaks: Vec<Peak> =
        override_windows.unwrap_or_else(|| small_dy.iter().take(4).map(|(p, _)| *p).collect());

    let mut body_peaks: Vec<Peak> = Vec::with_capacity(20);
    for &(p, _) in small_dy.iter().filter(|(p, _)| p.dy > 0).take(3) {
        body_peaks.push(p);
    }
    for &(p, _) in small_dy.iter().filter(|(p, _)| p.dy < 0).take(3) {
        body_peaks.push(p);
    }

    let fwd_large: Vec<Peak> = large_dy
        .iter()
        .filter(|(p, _)| p.dy > 0)
        .map(|(p, _)| *p)
        .collect();
    let rev_large: Vec<Peak> = large_dy
        .iter()
        .filter(|(p, _)| p.dy < 0)
        .map(|(p, _)| *p)
        .collect();
    body_peaks.extend(select_diverse_dir_peaks(&fwd_large, 8));
    body_peaks.extend(select_diverse_dir_peaks(&rev_large, 8));

    body_peaks.sort_unstable_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| b.bands.cmp(&a.bands))
            .then_with(|| b.quadrants.count_ones().cmp(&a.quadrants.count_ones()))
            .then_with(|| b.votes.cmp(&a.votes))
    });
    PeakSet {
        window_peaks,
        body_peaks,
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn propose_narrow_fallback(fa: PixelRef<'_>, fb: PixelRef<'_>) -> PeakSet {
    const BASE: u64 = 0x100_0000_01b3;
    let (wa, ha) = (fa.src_width(), fa.src_height());
    let (wb, hb) = (fb.src_width(), fb.src_height());
    if wa < 2 || wb < 2 || ha == 0 || hb == 0 {
        return PeakSet::default();
    }
    let crisp = wa.min(wb) < 32
        || ((wa.min(wb) < 96 || ha.min(hb) < 16)
            && fa.raw_row(0).is_some()
            && fb.raw_row(0).is_some());
    let tol = if crisp { 0 } else { 2 };
    let min_w = wa.min(wb).div_ceil(2).max(2);
    let min_dx = -i32::try_from(wb - min_w).unwrap_or(i32::MAX);
    let max_dx = i32::try_from(wa - min_w).unwrap_or(i32::MAX);

    let max_w = wa.max(wb);
    let mut pow = vec![1u64; max_w + 1];
    for k in 1..=max_w {
        pow[k] = pow[k - 1].wrapping_mul(BASE);
    }

    let build_prefix = |frame: PixelRef<'_>, w: usize, h: usize| -> (Vec<u64>, Vec<u32>) {
        let stride = w + 1;
        let mut pref = vec![0u64; h * stride];
        let mut diff_pref = vec![0u32; h * stride];
        for y in 0..h {
            let base = y * stride;
            let mut h_acc = 0u64;
            let mut d_acc = 0u32;
            let mut prev_px = frame.px_approx(y, 0);
            for x in 0..w {
                let px = frame.px_approx(y, x);
                if x > 0 && max_rgb_diff(px, prev_px) > tol {
                    d_acc += 1;
                }
                prev_px = px;
                let sym = if crisp {
                    u64::from(u32::from_le_bytes([px[0], px[1], px[2], 255])) + 1
                } else if x >= 4 {
                    u64::from(edge_code(px, frame.px_approx(y, x - 4), false)) + 1
                } else {
                    1
                };
                h_acc = h_acc.wrapping_mul(BASE).wrapping_add(sym);
                pref[base + x + 1] = h_acc;
                diff_pref[base + x + 1] = d_acc;
            }
        }
        (pref, diff_pref)
    };

    let (pref_a, diff_a) = build_prefix(fa, wa, ha);
    let (pref_b, diff_b) = build_prefix(fb, wb, hb);

    let row_key = |frame: PixelRef<'_>,
                   w: usize,
                   pref: &[u64],
                   diff_pref: &[u32],
                   y: usize,
                   x0: usize,
                   sw: usize|
     -> Option<u64> {
        let base = y * (w + 1);
        let non_uniform = diff_pref[base + x0 + sw] > diff_pref[base + x0 + 1]
            || (!crisp
                && max_rgb_diff(frame.px_approx(y, x0), frame.px_approx(y, x0 + sw - 1)) > tol);
        if !non_uniform {
            return None;
        }
        let h = if !crisp && sw <= 4 {
            let first = frame.px_approx(y, x0);
            let mut acc = 0u64;
            for off in 0..sw {
                let px = frame.px_approx(y, x0 + off);
                let sym = u64::from(edge_code(px, first, false)) + 1;
                acc = acc.wrapping_mul(BASE).wrapping_add(sym);
            }
            acc
        } else {
            let l = if crisp { x0 } else { x0 + 4 };
            let r = x0 + sw;
            pref[base + r].wrapping_sub(pref[base + l].wrapping_mul(pow[r - l]))
        };
        Some(mix64(h))
    };

    let mut votes: FxHashMap<(i32, i32), VoteAcc> = FxHashMap::default();
    for dx in min_dx..=max_dx {
        let Some((ax, sw)) = shared_span(wa, wb, dx) else {
            continue;
        };
        let bx = usize::try_from((-dx).max(0)).unwrap_or(0);
        let mut map_a: FxHashMap<u64, Vec<u16>> = FxHashMap::default();
        for ya in 0..ha {
            if let Some(k) = row_key(fa, wa, &pref_a, &diff_a, ya, ax, sw)
                && let Ok(ya16) = u16::try_from(ya)
            {
                map_a.entry(k).or_default().push(ya16);
            }
        }
        let mut map_b: FxHashMap<u64, Vec<u16>> = FxHashMap::default();
        for yb in 0..hb {
            if let Some(k) = row_key(fb, wb, &pref_b, &diff_b, yb, bx, sw)
                && let Ok(yb16) = u16::try_from(yb)
                && map_a.contains_key(&k)
            {
                map_b.entry(k).or_default().push(yb16);
            }
        }
        for (k, ys_b) in map_b {
            if let Some(ys_a) = map_a.get(&k)
                && ys_a.len().saturating_mul(ys_b.len()) <= MAX_BUCKET_PRODUCT
            {
                for &ya in ys_a {
                    for &yb in &ys_b {
                        let dy = i32::from(ya) - i32::from(yb);
                        votes.entry((dy, dx)).or_default().add(ya, ha, 0, sw, 1);
                    }
                }
            }
        }
    }

    collect_peaks(votes, None)
}

type FolderAnchorEntry = (u32, u16, u16);

/// Global inverted-index candidate pair proposal across a folder of shots (`scan`),
/// bucketed by `(anchor_scale, hash)` so `Anchor64` and `Anchor16` never collide.
#[must_use]
pub fn propose_folder_pairs(shots: &[ShotV2], min_votes: u32) -> Vec<(usize, usize, PeakSet)> {
    propose_folder_pairs_with_hits(shots, min_votes).0
}

pub(crate) type FolderPairsWithHits = (Vec<(usize, usize, PeakSet)>, FxHashSet<(usize, usize)>);

pub(crate) fn propose_folder_pairs_with_hits(
    shots: &[ShotV2],
    min_votes: u32,
) -> FolderPairsWithHits {
    let n = shots.len();
    if n < 2 {
        return (Vec::new(), FxHashSet::default());
    }
    let mut index: FxHashMap<(u8, u32), Vec<FolderAnchorEntry>> = FxHashMap::default();
    for (idx, shot) in shots.iter().enumerate() {
        if shot.anchor_scale == 0 {
            continue;
        }
        let Ok(sid) = u32::try_from(idx) else {
            continue;
        };
        for a in &shot.anchors {
            index
                .entry((shot.anchor_scale, a.hash))
                .or_default()
                .push((sid, a.y, a.x));
        }
    }

    let mut pair_hits = vec![0u32; n.saturating_mul(n)];
    for bucket in index.values() {
        if bucket.len() < 2 || bucket.len() > MAX_FOLDER_BUCKET {
            continue;
        }
        for i in 0..bucket.len() {
            let (sa, ya, _) = bucket[i];
            for &(sb, yb, _) in &bucket[i + 1..] {
                if sa == sb || ya == yb {
                    continue;
                }
                let a = (sa as usize).min(sb as usize);
                let b = (sa as usize).max(sb as usize);
                let slot = a * n + b;
                pair_hits[slot] = pair_hits[slot].saturating_add(1);
            }
        }
    }

    let mut cand_pairs = Vec::new();
    let mut any_hits = FxHashSet::default();
    for a in 0..n {
        for b in (a + 1)..n {
            let hits = pair_hits[a * n + b];
            if shots[a].anchor_scale > 0
                && shots[a].anchor_scale == shots[b].anchor_scale
                && hits > 0
            {
                any_hits.insert((a, b));
                if hits >= min_votes {
                    cand_pairs.push((a, b));
                }
            }
        }
    }

    let mut out: Vec<(usize, usize, PeakSet)> = cand_pairs
        .into_par_iter()
        .filter_map(|(a, b)| {
            let ps = propose_pair_anchors(&shots[a], &shots[b]);
            if ps.body_peaks.iter().any(|p| p.votes >= min_votes) {
                Some((a, b, ps))
            } else {
                None
            }
        })
        .collect();
    out.sort_unstable_by_key(|&(a, b, _)| (a, b));
    (out, any_hits)
}
