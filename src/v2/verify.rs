//! V2 2D disagreement topology verifier, connectedness-based Excision-and-Clean-Core,
//! uniqueness-weighted MDL scorer, and 2-shot clean donor tiebreaker.
#![allow(clippy::similar_names)]

use crate::v2::sig::{CompactPlane, PixelRef, PixelSource, edge_code, luma, max_rgb_diff, mix64};
use crate::{Frame, Pixel};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const CELL_H: usize = 8;
pub const CELL_W: usize = 16;
const BAND_ROWS: usize = 8;
const MAX_TRANSIENT_BOXES: usize = 2;
const PENALTY_BOX: f64 = 8.0;
const PENALTY_EXCISED_CELL: f64 = 0.35;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellBox {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
}

impl CellBox {
    #[must_use]
    pub fn area_cells(self) -> usize {
        (self.r1 - self.r0 + 1) * (self.c1 - self.c0 + 1)
    }

    #[must_use]
    pub fn contains(self, r: usize, c: usize) -> bool {
        r >= self.r0 && r <= self.r1 && c >= self.c0 && c <= self.c1
    }
}

/// Exact overlap-relative body pixel rectangle `[y0..y1) x [x0..x1)` to verify
/// after fixed chrome edges have been trimmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyRegion {
    pub y0: usize,
    pub y1: usize,
    pub x0: usize,
    pub x1: usize,
}

#[derive(Clone, Debug)]
pub struct VerifyResult {
    pub dy: i32,
    pub dx: i32,
    pub mdl_score: f64,
    pub match_info_cells: usize,
    pub diff_info_cells: usize,
    pub match_pixel_rows: usize,
    pub transient_boxes: Vec<CellBox>,
    pub floating_repair_boxes: Vec<CellBox>,
    pub top_band_box: Option<CellBox>,
    pub edge_band_rows: usize,
    pub detected_left_sidebar_px: usize,
    pub detected_right_sidebar_px: usize,
    pub scrollbar_left: bool,
    pub scrollbar_right: bool,
    pub cell_h: usize,
    pub cell_w: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VerifyCtx<'a> {
    pub win_shift: Option<(i32, i32)>,
    pub allow_floating_win_chrome: bool,
    pub shot_freqs: Option<(&'a [u8], usize, &'a [u8], usize)>,
    pub has_edge_bars: (bool, bool),
    pub strong_win: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellState {
    Chrome,
    Flat,
    Match,
    Diff,
}

#[inline]
pub(crate) fn cell_matches(n_gt2: usize, max_diff: i32, cell_px: usize, crisp: bool) -> bool {
    if crisp {
        max_diff == 0
    } else if cell_px < 64 {
        max_diff <= 2
    } else {
        n_gt2 <= 2 && n_gt2.saturating_mul(64) <= cell_px && max_diff <= 12
    }
}

#[inline]
#[must_use]
pub fn grid_dims_for_body(body: BodyRegion, crisp: bool) -> (usize, usize, usize, usize) {
    let bw = body.x1.saturating_sub(body.x0);
    let bh = body.y1.saturating_sub(body.y0);
    let cell_h = if crisp { 1 } else { CELL_H };
    let cell_w = if crisp { 4.min(bw).max(1) } else { CELL_W };
    (bh.div_ceil(cell_h), bw.div_ceil(cell_w), cell_h, cell_w)
}

struct RowClassifyCtx<'a> {
    upper: PixelRef<'a>,
    lower: PixelRef<'a>,
    dy: usize,
    ax0: usize,
    bx0: usize,
    body: BodyRegion,
    grid_cols: usize,
    cell_h: usize,
    cell_w: usize,
    crisp: bool,
    vert_thresh: i32,
}

struct BandScratch {
    n_gt2: Vec<usize>,
    max_diff: Vec<i32>,
    edge_x: Vec<bool>,
    edge_y: Vec<bool>,
    cell_hash: Vec<u64>,
}

impl BandScratch {
    fn new(grid_cols: usize) -> Self {
        Self {
            n_gt2: vec![0usize; grid_cols],
            max_diff: vec![0i32; grid_cols],
            edge_x: vec![false; grid_cols],
            edge_y: vec![false; grid_cols],
            cell_hash: vec![0u64; grid_cols],
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn classify_cell_band_compact(
    ctx: &RowClassifyCtx<'_>,
    cu: &CompactPlane,
    cl: &CompactPlane,
    r_start: usize,
    r_end: usize,
    floating_mask: &[bool],
    states_out: &mut [CellState],
    sigs_out: &mut [u32],
    row_cell_active_out: &mut [bool],
    row_vert_active_out: &mut [bool],
) {
    let grid_cols = ctx.grid_cols;
    let body = ctx.body;
    let bw = body.x1 - body.x0;
    let vert_thresh = ctx.vert_thresh;
    let ax_off = ctx.ax0 + body.x0;
    let bx_off = ctx.bx0 + body.x0;

    for r in r_start..r_end {
        let r_rel = r - r_start;
        let cs = r_rel * grid_cols;
        let ce = cs + grid_cols;
        let fm_r = &floating_mask[cs..ce];
        let row_states = &mut states_out[cs..ce];
        let row_sigs = &mut sigs_out[cs..ce];
        let rca_r = &mut row_cell_active_out[cs..ce];
        let y_rel_base = r_rel * ctx.cell_h;

        let y0 = body.y0 + r * ctx.cell_h;
        let y1 = (y0 + ctx.cell_h).min(body.y1);
        let cell_h_actual = y1 - y0;

        'cols: for c in 0..grid_cols {
            if fm_r[c] {
                row_states[c] = CellState::Chrome;
                continue;
            }
            let x_start = c * ctx.cell_w;
            let x_end = (x_start + ctx.cell_w).min(bw);

            // Stage 1: SIMD slice equality + luma-first diff check; bail on md > 12.
            let mut c_max_diff = 0i32;
            let mut c_n_gt2 = 0usize;
            for y in y0..y1 {
                let uy = ctx.dy + y;
                let u_off = uy * cu.width + ax_off;
                let l_off = y * cl.width + bx_off;
                let upper_y = &cu.y[u_off..];
                let lower_y = &cl.y[l_off..];
                let upper_cc = &cu.cbcr[u_off..];
                let lower_cc = &cl.cbcr[l_off..];
                if upper_y[x_start..x_end] == lower_y[x_start..x_end]
                    && upper_cc[x_start..x_end] == lower_cc[x_start..x_end]
                {
                    continue;
                }
                for x in x_start..x_end {
                    let mut md = (i32::from(upper_y[x]) - i32::from(lower_y[x])).abs();
                    if md <= 12 {
                        md = md.max(CompactPlane::cbcr_byte_diff(upper_cc[x], lower_cc[x]));
                    }
                    if md > 12 {
                        row_states[c] = CellState::Diff;
                        row_sigs[c] = 0;
                        continue 'cols;
                    }
                    if md > c_max_diff {
                        c_max_diff = md;
                    }
                    if md > 2 {
                        c_n_gt2 += 1;
                    }
                }
            }

            // Stage 2: Edge-X check over packed 2-bit edge mask; skip flat background cells.
            let ex_start = x_start.max(4);
            let has_edge_x = ex_start < x_end
                && (y0..y1).any(|y| {
                    cu.span_has_edge(ctx.dy + y, ax_off + ex_start, ax_off + x_end)
                        || cl.span_has_edge(y, bx_off + ex_start, bx_off + x_end)
                });
            if !has_edge_x {
                row_states[c] = CellState::Flat;
                row_sigs[c] = 0;
                continue;
            }

            // Stage 3: Vertical edge activity + hash on surviving textured cells.
            let mut c_edge_y = false;
            let mut c_hash = 0x9e37_79b9_7f4a_7c15u64;
            for (y_local, y) in (y0..y1).enumerate() {
                let uy = ctx.dy + y;
                let u_base = uy * cu.width + ax_off;
                let l_base = y * cl.width + bx_off;
                let upper_y = &cu.y[u_base..];
                let lower_y = &cl.y[l_base..];
                let upper_cc = &cu.cbcr[u_base..];
                let lower_cc = &cl.cbcr[l_base..];

                let nb_y = if y > body.y0 {
                    Some(y - 1)
                } else if y + 1 < body.y1 {
                    Some(y + 1)
                } else {
                    None
                };
                let upper_nb_y = nb_y.map(|ny| &cu.y[(ctx.dy + ny) * cu.width + ax_off..]);
                let lower_nb_y = nb_y.map(|ny| &cl.y[ny * cl.width + bx_off..]);
                let upper_nb_cc = nb_y.map(|ny| &cu.cbcr[(ctx.dy + ny) * cu.width + ax_off..]);
                let lower_nb_cc = nb_y.map(|ny| &cl.cbcr[ny * cl.width + bx_off..]);

                let mut row_hash = 0u64;
                let mut row_act = false;
                for x in x_start..x_end {
                    let yuv_u = upper_y[x];
                    if (x & 1) == 0 {
                        let edge_u = if x >= 4 {
                            let uidx = u_base + x;
                            match (cu.edges[uidx >> 2] >> ((uidx & 3) * 2)) & 3 {
                                0 => 0u8,
                                1 => 1,
                                2 => 3,
                                _ => 5,
                            }
                        } else {
                            0
                        };
                        let q_luma = u64::from((yuv_u >> 4) & 15);
                        row_hash = row_hash
                            .wrapping_mul(131)
                            .wrapping_add(u64::from(edge_u) + 1 + q_luma * 7);
                    }
                    if let (Some(yun), Some(yln), Some(uccn), Some(lccn)) =
                        (upper_nb_y, lower_nb_y, upper_nb_cc, lower_nb_cc)
                    {
                        let v_act = (i32::from(yuv_u) - i32::from(yun[x])).abs() > vert_thresh
                            || (i32::from(lower_y[x]) - i32::from(yln[x])).abs() > vert_thresh
                            || CompactPlane::cbcr_byte_diff(upper_cc[x], uccn[x]) > vert_thresh
                            || CompactPlane::cbcr_byte_diff(lower_cc[x], lccn[x]) > vert_thresh;
                        if v_act {
                            c_edge_y = true;
                            row_act = true;
                        }
                    }
                }
                c_hash = mix64(c_hash ^ row_hash);
                if row_act {
                    let yr = y_rel_base + y_local;
                    row_vert_active_out[yr] = true;
                    if y > body.y0 && yr > 0 {
                        row_vert_active_out[yr - 1] = true;
                    }
                }
            }

            row_sigs[c] = (c_hash >> 32) as u32;
            if c_edge_y {
                rca_r[c] = true;
                let cell_px = cell_h_actual * (x_end - x_start);
                row_states[c] = if cell_matches(c_n_gt2, c_max_diff, cell_px, false) {
                    CellState::Match
                } else {
                    CellState::Diff
                };
            } else {
                row_states[c] = CellState::Flat;
            }
        }
    }
}

#[cold]
fn crisp_row_has_matched_texture(ctx: &RowClassifyCtx<'_>, y: usize, fm_r: &[bool]) -> bool {
    let bw = ctx.body.x1 - ctx.body.x0;
    let mut matched_first: Option<Pixel> = None;
    let mut observe = |px: Pixel| -> bool {
        match matched_first {
            None => {
                matched_first = Some(px);
                false
            }
            Some(first) => first != px,
        }
    };
    if let (Some(ru_full), Some(rl_full)) = (ctx.upper.raw_row(ctx.dy + y), ctx.lower.raw_row(y)) {
        let ru = &ru_full[ctx.ax0 + ctx.body.x0..ctx.ax0 + ctx.body.x1];
        let rl = &rl_full[ctx.bx0 + ctx.body.x0..ctx.bx0 + ctx.body.x1];
        for (c, &masked) in fm_r.iter().enumerate() {
            if masked {
                continue;
            }
            let x_start = c * ctx.cell_w;
            let x_end = (x_start + ctx.cell_w).min(bw);
            for x in x_start..x_end {
                let pu = ru[x];
                if pu == rl[x] && observe(pu) {
                    return true;
                }
            }
        }
    } else {
        for (c, &masked) in fm_r.iter().enumerate() {
            if masked {
                continue;
            }
            let x_start = c * ctx.cell_w;
            let x_end = (x_start + ctx.cell_w).min(bw);
            for x in x_start..x_end {
                let ux = ctx.ax0 + ctx.body.x0 + x;
                let lx = ctx.bx0 + ctx.body.x0 + x;
                if ctx.upper.px_max_diff(ctx.dy + y, ux, &ctx.lower, y, lx) == 0
                    && observe(ctx.upper.px_approx(ctx.dy + y, ux))
                {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn classify_cell_band(
    ctx: &RowClassifyCtx<'_>,
    r_start: usize,
    r_end: usize,
    floating_mask: &[bool],
    scratch: &mut BandScratch,
    states_out: &mut [CellState],
    sigs_out: &mut [u32],
    row_cell_active_out: &mut [bool],
    row_vert_active_out: &mut [bool],
) {
    let grid_cols = ctx.grid_cols;
    let body = ctx.body;
    let bw = body.x1 - body.x0;
    let crisp = ctx.crisp;
    let vert_thresh = ctx.vert_thresh;
    let lag = if crisp { 1 } else { 4 };

    if !crisp && let (Some(cu), Some(cl)) = (ctx.upper.compact_plane(), ctx.lower.compact_plane()) {
        classify_cell_band_compact(
            ctx,
            cu,
            cl,
            r_start,
            r_end,
            floating_mask,
            states_out,
            sigs_out,
            row_cell_active_out,
            row_vert_active_out,
        );
        return;
    }

    let n_gt2 = &mut scratch.n_gt2;
    let max_diff = &mut scratch.max_diff;
    let edge_x = &mut scratch.edge_x;
    let edge_y = &mut scratch.edge_y;
    let cell_hash = &mut scratch.cell_hash;

    for r in r_start..r_end {
        let r_rel = r - r_start;
        let cs = r_rel * grid_cols;
        let ce = cs + grid_cols;
        let fm_r = &floating_mask[cs..ce];
        let row_states = &mut states_out[cs..ce];
        let row_sigs = &mut sigs_out[cs..ce];
        let rca_r = &mut row_cell_active_out[cs..ce];
        let y_rel_base = r_rel * ctx.cell_h;

        let y0 = body.y0 + r * ctx.cell_h;
        let y1 = (y0 + ctx.cell_h).min(body.y1);
        let cell_h_actual = y1 - y0;

        n_gt2.fill(0);
        max_diff.fill(0);
        edge_x.fill(false);
        edge_y.fill(false);
        cell_hash.fill(0x9e37_79b9_7f4a_7c15u64);

        for (y_local, y) in (y0..y1).enumerate() {
            let nb_y = if y > body.y0 {
                Some(y - 1)
            } else if y + 1 < body.y1 {
                Some(y + 1)
            } else {
                None
            };

            let mut any_row_active = false;
            if let (Some(ru_full), Some(rl_full)) =
                (ctx.upper.raw_row(ctx.dy + y), ctx.lower.raw_row(y))
            {
                let ru = &ru_full[ctx.ax0 + body.x0..ctx.ax0 + body.x1];
                let rl = &rl_full[ctx.bx0 + body.x0..ctx.bx0 + body.x1];
                let up_nb = nb_y.and_then(|ny| {
                    ctx.upper
                        .raw_row(ctx.dy + ny)
                        .map(|r| &r[ctx.ax0 + body.x0..ctx.ax0 + body.x1])
                });
                let lo_nb = nb_y.and_then(|ny| {
                    ctx.lower
                        .raw_row(ny)
                        .map(|r| &r[ctx.bx0 + body.x0..ctx.bx0 + body.x1])
                });

                for c in 0..grid_cols {
                    if fm_r[c] {
                        continue;
                    }
                    let x_start = c * ctx.cell_w;
                    let x_end = (x_start + ctx.cell_w).min(bw);
                    let mut row_hash = 0u64;
                    let mut cell_row_act = false;

                    for x in x_start..x_end {
                        let pu: Pixel = ru[x];
                        let pl: Pixel = rl[x];
                        let same_px = pu == pl;
                        if !same_px {
                            let md = max_rgb_diff(pu, pl);
                            if md > max_diff[c] {
                                max_diff[c] = md;
                            }
                            if if crisp { md > 0 } else { md > 2 } {
                                n_gt2[c] += 1;
                            }
                        }

                        let hash_px = crisp || (x & 1) == 0;
                        if hash_px || !edge_x[c] {
                            let ref_idx = if !crisp && x >= 4 {
                                Some(x - 4)
                            } else if x > 0 {
                                Some(x - 1)
                            } else {
                                None
                            };
                            let (ref_u, ref_l) = match ref_idx {
                                Some(ri) => (ru[ri], rl[ri]),
                                None => (pu, pl),
                            };
                            let cu = if pu == ref_u {
                                0
                            } else {
                                edge_code(pu, ref_u, crisp)
                            };
                            let cl = if same_px && ref_u == ref_l {
                                cu
                            } else if pl == ref_l {
                                0
                            } else {
                                edge_code(pl, ref_l, crisp)
                            };
                            if cu != 0 || cl != 0 {
                                edge_x[c] = true;
                            }
                            if hash_px {
                                let sym = if crisp {
                                    u64::from(pu[0])
                                        | (u64::from(pu[1]) << 8)
                                        | (u64::from(pu[2]) << 16)
                                } else {
                                    let q_luma =
                                        u64::from(u32::try_from((luma(pu) >> 6) & 15).unwrap_or(0));
                                    u64::from(cu) + 1 + q_luma * 7
                                };
                                row_hash = row_hash.wrapping_mul(131).wrapping_add(sym);
                            }
                        }

                        let v_act = up_nb
                            .is_some_and(|p| p[x] != pu && max_rgb_diff(pu, p[x]) > vert_thresh)
                            || lo_nb.is_some_and(|p| {
                                p[x] != pl && max_rgb_diff(pl, p[x]) > vert_thresh
                            });
                        if v_act {
                            edge_y[c] = true;
                            cell_row_act = true;
                        }
                    }
                    if cell_row_act {
                        any_row_active = true;
                        rca_r[c] = true;
                    }
                    cell_hash[c] = mix64(cell_hash[c] ^ row_hash);
                }
            } else {
                for c in 0..grid_cols {
                    if fm_r[c] {
                        continue;
                    }
                    let x_start = c * ctx.cell_w;
                    let x_end = (x_start + ctx.cell_w).min(bw);
                    let mut row_hash = 0u64;
                    let mut cell_row_act = false;

                    for x in x_start..x_end {
                        let ux = ctx.ax0 + body.x0 + x;
                        let lx = ctx.bx0 + body.x0 + x;
                        let md = ctx.upper.px_max_diff(ctx.dy + y, ux, &ctx.lower, y, lx);
                        if md > max_diff[c] {
                            max_diff[c] = md;
                        }
                        if if crisp { md > 0 } else { md > 2 } {
                            n_gt2[c] += 1;
                        }

                        let hash_px = crisp || (x & 1) == 0;
                        if hash_px || !edge_x[c] {
                            let cu = if x >= lag {
                                ctx.upper.px_edge_code(ctx.dy + y, ux, lag, crisp)
                            } else {
                                0
                            };
                            let cl = if x >= lag {
                                ctx.lower.px_edge_code(y, lx, lag, crisp)
                            } else {
                                0
                            };
                            if cu != 0 || cl != 0 {
                                edge_x[c] = true;
                            }
                            if hash_px {
                                let q_luma = u64::from(
                                    u32::try_from((ctx.upper.px_luma(ctx.dy + y, ux) >> 6) & 15)
                                        .unwrap_or(0),
                                );
                                let sym = u64::from(cu) + 1 + q_luma * 7;
                                row_hash = row_hash.wrapping_mul(131).wrapping_add(sym);
                            }
                        }

                        if let Some(ny) = nb_y {
                            let v_act =
                                ctx.upper
                                    .px_max_diff(ctx.dy + y, ux, &ctx.upper, ctx.dy + ny, ux)
                                    > vert_thresh
                                    || ctx.lower.px_max_diff(y, lx, &ctx.lower, ny, lx)
                                        > vert_thresh;
                            if v_act {
                                edge_y[c] = true;
                                cell_row_act = true;
                            }
                        }
                    }
                    if cell_row_act {
                        any_row_active = true;
                        rca_r[c] = true;
                    }
                    cell_hash[c] = mix64(cell_hash[c] ^ row_hash);
                }
            }
            if any_row_active {
                row_vert_active_out[y_rel_base + y_local] = true;
                if y > body.y0 && y_rel_base + y_local > 0 {
                    row_vert_active_out[y_rel_base + y_local - 1] = true;
                }
            }
        }

        let row_has_matched_texture = crisp && crisp_row_has_matched_texture(ctx, y0, fm_r);
        for c in 0..grid_cols {
            if fm_r[c] {
                row_states[c] = CellState::Chrome;
                continue;
            }
            let x_start = c * ctx.cell_w;
            let x_end = (x_start + ctx.cell_w).min(bw);
            let cell_px = cell_h_actual * (x_end - x_start);
            let is_info = if crisp {
                (row_has_matched_texture && edge_y[c]) || max_diff[c] > 0
            } else {
                (edge_x[c] && edge_y[c]) || max_diff[c] > 12
            };
            row_sigs[c] = (cell_hash[c] >> 32) as u32;
            if !is_info {
                row_states[c] = CellState::Flat;
            } else if cell_matches(n_gt2[c], max_diff[c], cell_px, crisp) {
                row_states[c] = CellState::Match;
            } else {
                row_states[c] = CellState::Diff;
            }
        }
    }
}

/// Fast coarse body rejection check over the interior 60%×60% core (16 evenly spaced rows
/// and stride-8 columns). Returns `false` if >= 24 informative pixels were sampled and fewer
/// than `min_pct`% match.
#[must_use]
pub(crate) fn coarse_body_match_ratio_ok_src(
    upper: PixelRef<'_>,
    lower: PixelRef<'_>,
    dy: usize,
    dx: i32,
    body: BodyRegion,
    min_pct: usize,
) -> bool {
    if upper.src_width().min(lower.src_width()) < 32
        || body.y1.saturating_sub(body.y0) < 16
        || body.x1.saturating_sub(body.x0) < 64
    {
        return true;
    }
    let Ok(ax0) = usize::try_from(dx.max(0)) else {
        return false;
    };
    let Ok(bx0) = usize::try_from((-dx).max(0)) else {
        return false;
    };
    if dy >= upper.src_height() || ax0 >= upper.src_width() || bx0 >= lower.src_width() {
        return false;
    }
    let ov_h = (upper.src_height() - dy).min(lower.src_height());
    let ov_w = (upper.src_width() - ax0).min(lower.src_width() - bx0);
    if body.y1 > ov_h || body.x1 > ov_w {
        return false;
    }

    let bh = body.y1 - body.y0;
    let bw = body.x1 - body.x0;
    let (core_y0, core_y1) = if bh >= 40 {
        (body.y0 + bh / 5, body.y1 - bh / 5)
    } else {
        (body.y0, body.y1)
    };
    let (core_x0, core_x1) = if bw >= 160 {
        (body.x0 + bw / 5, body.x1 - bw / 5)
    } else {
        (body.x0, body.x1)
    };
    let step_y = ((core_y1 - core_y0) / 16).max(1);
    let mut info_px = 0usize;
    let mut match_px = 0usize;

    for y in (core_y0..core_y1).step_by(step_y) {
        if let (Some(ru), Some(rl)) = (upper.raw_row(dy + y), lower.raw_row(y)) {
            for x in (core_x0..core_x1).step_by(8) {
                let rx = x.saturating_sub(4);
                let pu = ru[ax0 + x];
                let pl = rl[bx0 + x];
                let is_info = (pu != pl && max_rgb_diff(pu, pl) > 12)
                    || (pu != ru[ax0 + rx] && max_rgb_diff(pu, ru[ax0 + rx]) > 12)
                    || (pl != rl[bx0 + rx] && max_rgb_diff(pl, rl[bx0 + rx]) > 12);
                if is_info {
                    info_px += 1;
                    if pu == pl || max_rgb_diff(pu, pl) <= 2 {
                        match_px += 1;
                    }
                }
            }
        } else {
            for x in (core_x0..core_x1).step_by(8) {
                let rx = x.saturating_sub(4);
                let px_diff = upper.px_max_diff(dy + y, ax0 + x, &lower, y, bx0 + x);
                let is_info = px_diff > 12
                    || upper.px_max_diff(dy + y, ax0 + x, &upper, dy + y, ax0 + rx) > 12
                    || lower.px_max_diff(y, bx0 + x, &lower, y, bx0 + rx) > 12;
                if is_info {
                    info_px += 1;
                    if px_diff <= 2 {
                        match_px += 1;
                    }
                }
            }
        }
    }

    info_px < 24 || match_px * 100 >= info_px * min_pct
}

/// Evaluates candidate placement `(dy, dx)` (`lower` at `(dy, dx)` in `upper`)
/// over exact pixel bounds `body`, applying `floating_mask` (length `grid_rows * grid_cols`).
#[must_use]
pub fn verify_overlap(
    upper: &Frame,
    lower: &Frame,
    dy: usize,
    dx: i32,
    body: BodyRegion,
    floating_mask: &[bool],
    min_rows: usize,
) -> Option<VerifyResult> {
    verify_overlap_src(upper, lower, dy, dx, body, floating_mask, min_rows)
}

#[inline]
fn cell_has_win_edge_src(src: PixelRef<'_>, y0: usize, y1: usize, x0: usize, x1: usize) -> bool {
    if let Some(cp) = src.compact_plane() {
        let sx0 = x0.max(4);
        if (y0..y1).any(|y| cp.span_has_edge(y, sx0, x1)) {
            return true;
        }
    } else if let Some(first_row) = src.raw_row(y0) {
        let _ = first_row;
        let sx0 = x0.max(4);
        for y in y0..y1 {
            if let Some(row) = src.raw_row(y)
                && (sx0..x1).any(|x| max_rgb_diff(row[x], row[x - 4]) > 12)
            {
                return true;
            }
        }
    }
    // Check vertical edge against previous row (catches horizontal rules & borders).
    for y in y0..y1 {
        if y == 0 {
            continue;
        }
        for x in (x0..x1).step_by(2) {
            if src.px_max_diff(y, x, &src, y - 1, x) > 12 {
                return true;
            }
        }
    }
    false
}

#[inline]
fn px_eq_cell(
    a: PixelRef<'_>,
    ay: usize,
    ax: usize,
    b: PixelRef<'_>,
    by: usize,
    bx: usize,
    cp: Option<(&CompactPlane, &CompactPlane)>,
) -> bool {
    match cp {
        Some((ca, cb)) => ca.compact_max_diff(ay, ax, cb, by, bx) <= 2,
        None => a.px_max_diff(ay, ax, &b, by, bx) <= 2,
    }
}

/// Checks if a horizontal border or bar spans across both outer 10% wings and >= 85% of width.
#[allow(clippy::too_many_arguments)]
fn has_full_width_band_boundary(
    upper: PixelRef<'_>,
    lower: PixelRef<'_>,
    dy: usize,
    ax0: usize,
    bx0: usize,
    body: BodyRegion,
    is_top: bool,
    band_cells: usize,
    cell_h: usize,
) -> bool {
    let bw = body.x1.saturating_sub(body.x0);
    if bw < 80 || band_cells == 0 {
        return false;
    }
    let bh = body.y1.saturating_sub(body.y0);
    let check_px = (band_cells * cell_h + 8).min(bh);
    let (py0, py1) = if is_top {
        (body.y0, (body.y0 + check_px).min(body.y1))
    } else {
        (body.y1.saturating_sub(check_px), body.y1)
    };
    let wing = (bw / 10).max(8);
    let left_x = body.x0 + wing / 2;
    let right_x = body.x1 - wing / 2;
    // Reference clean body background row just inside body past the edge band.
    let ref_y = if is_top {
        (body.y0 + check_px + 4).min(body.y1 - 1)
    } else {
        body.y1.saturating_sub(check_px + 5).max(body.y0)
    };
    let step_x = (bw / 32).max(1);

    let check_side = |src: PixelRef<'_>, y_base: usize, x_base: usize| -> bool {
        for y_rel in py0..py1 {
            let y = y_base + y_rel;
            let ry = y_base + ref_y;
            let left_bar = src.px_max_diff(y, x_base + left_x, &src, ry, x_base + left_x) > 8
                || (y_rel + 1 < py1
                    && src.px_max_diff(y, x_base + left_x, &src, y + 1, x_base + left_x) > 8);
            let right_bar = src.px_max_diff(y, x_base + right_x, &src, ry, x_base + right_x) > 8
                || (y_rel + 1 < py1
                    && src.px_max_diff(y, x_base + right_x, &src, y + 1, x_base + right_x) > 8);
            if !left_bar || !right_bar {
                continue;
            }
            let mut hit = 0usize;
            let mut tot = 0usize;
            for x_rel in (body.x0..body.x1).step_by(step_x) {
                tot += 1;
                if src.px_max_diff(y, x_base + x_rel, &src, ry, x_base + x_rel) > 8
                    || (y_rel + 1 < py1
                        && src.px_max_diff(y, x_base + x_rel, &src, y + 1, x_base + x_rel) > 8)
                {
                    hit += 1;
                }
            }
            if tot > 0 && hit * 100 >= tot * 85 {
                return true;
            }
        }
        false
    };

    check_side(lower, 0, bx0) || check_side(upper, dy, ax0)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn apply_win_chrome_attribution(
    upper: PixelRef<'_>,
    lower: PixelRef<'_>,
    dy: usize,
    ax0: usize,
    bx0: usize,
    body: BodyRegion,
    grid_rows: usize,
    grid_cols: usize,
    cell_h: usize,
    cell_w: usize,
    wy: i32,
    wx: i32,
    allow_floating: bool,
    strong_win: bool,
    states: &mut [CellState],
) -> (Vec<CellBox>, usize, usize) {
    let total_cells = grid_rows * grid_cols;
    let mut win_lower_ok = vec![false; total_cells];
    let mut win_lower_edge = vec![false; total_cells];
    let mut win_upper_ok = vec![false; total_cells];
    let mut win_upper_edge = vec![false; total_cells];
    let mut win_top_anchored = vec![false; total_cells];
    let cp = upper.compact_plane().zip(lower.compact_plane());
    let (fh_u, fw_u) = (upper.src_height(), upper.src_width());
    let (fh_l, fw_l) = (lower.src_height(), lower.src_width());
    let Ok(fh_u_i) = isize::try_from(fh_u) else {
        return (Vec::new(), 0, 0);
    };
    let Ok(fh_l_i) = isize::try_from(fh_l) else {
        return (Vec::new(), 0, 0);
    };

    let cell_win_eq =
        |yu0: usize, xu0: usize, yl0: usize, xl0: usize, h: usize, w: usize| -> bool {
            for (dy_c, dx_c) in [(0, 0), (h - 1, w - 1)] {
                if !px_eq_cell(
                    upper,
                    yu0 + dy_c,
                    xu0 + dx_c,
                    lower,
                    yl0 + dy_c,
                    xl0 + dx_c,
                    cp,
                ) {
                    return false;
                }
            }
            (0..h).all(|dy_c| {
                (0..w).all(|dx_c| {
                    px_eq_cell(
                        upper,
                        yu0 + dy_c,
                        xu0 + dx_c,
                        lower,
                        yl0 + dy_c,
                        xl0 + dx_c,
                        cp,
                    )
                })
            })
        };

    for r in 0..grid_rows {
        let y0 = body.y0 + r * cell_h;
        let y1 = (y0 + cell_h).min(body.y1);
        for c in 0..grid_cols {
            let idx = r * grid_cols + c;
            if states[idx] != CellState::Diff {
                continue;
            }
            let x0 = body.x0 + c * cell_w;
            let x1 = (x0 + cell_w).min(body.x1);
            let ch = y1 - y0;
            let cw = x1 - x0;

            // 1) Try LowerWinChrome: lower(y, xl) == upper(y + wy, xl + wx)
            let lo_in_bounds = i32::try_from(y0).is_ok_and(|y0i| {
                i32::try_from(y1 - 1).is_ok_and(|y1i| {
                    usize::try_from(y0i + wy).is_ok_and(|v| v < fh_u)
                        && usize::try_from(y1i + wy).is_ok_and(|v| v < fh_u)
                })
            }) && i32::try_from(bx0 + x0).is_ok_and(|x0i| {
                i32::try_from(bx0 + x1 - 1).is_ok_and(|x1i| {
                    usize::try_from(x0i + wx).is_ok_and(|v| v < fw_u)
                        && usize::try_from(x1i + wx).is_ok_and(|v| v < fw_u)
                })
            });
            if lo_in_bounds {
                let yu0 = usize::try_from(i32::try_from(y0).unwrap_or(0) + wy).unwrap_or(0);
                let xu0 = usize::try_from(i32::try_from(bx0 + x0).unwrap_or(0) + wx).unwrap_or(0);
                if cell_win_eq(yu0, xu0, y0, bx0 + x0, ch, cw) {
                    let has_e = cell_has_win_edge_src(lower, y0, y1, bx0 + x0, bx0 + x1)
                        || cell_has_win_edge_src(upper, yu0, yu0 + ch, xu0, xu0 + cw);
                    win_lower_ok[idx] = true;
                    win_lower_edge[idx] = has_e;
                    win_top_anchored[idx] = true;
                    if has_e {
                        continue;
                    }
                }
            }

            // 2) Try UpperWinChrome: upper(dy + y, ax0 + x) == lower(yl_w, xu - wx)
            //    Check top-anchored (yu - wy) AND properly signed bottom-anchored (fh_l - (fh_u - yu)).
            let x_in_bounds = i32::try_from(ax0 + x0).is_ok_and(|x0i| {
                i32::try_from(ax0 + x1 - 1).is_ok_and(|x1i| {
                    usize::try_from(x0i - wx).is_ok_and(|v| v < fw_l)
                        && usize::try_from(x1i - wx).is_ok_and(|v| v < fw_l)
                })
            });
            if x_in_bounds {
                let top_shift = -isize::try_from(wy).unwrap_or(0);
                let bot_shift = fh_l_i - fh_u_i;
                let xu0 = ax0 + x0;
                let xl0 = usize::try_from(i32::try_from(xu0).unwrap_or(0) - wx).unwrap_or(0);
                for y_shift in [top_shift, bot_shift] {
                    let yu0 = dy + y0;
                    let Some(yl0) = isize::try_from(yu0)
                        .ok()
                        .and_then(|v| usize::try_from(v + y_shift).ok())
                        .filter(|&v| v + ch <= fh_l)
                    else {
                        continue;
                    };
                    if cell_win_eq(yu0, xu0, yl0, xl0, ch, cw) {
                        win_upper_ok[idx] = true;
                        win_top_anchored[idx] |= y_shift == top_shift;
                        win_upper_edge[idx] =
                            cell_has_win_edge_src(upper, yu0, yu0 + ch, xu0, xu0 + cw)
                                || cell_has_win_edge_src(lower, yl0, yl0 + ch, xl0, xl0 + cw);
                        break;
                    }
                }
            }
        }
    }

    // Separate 8-connected flood-fills for LowerWinChrome and UpperWinChrome, seeded only by
    // cells with edge texture (`edge_mask`).
    let build_active = |ok_mask: &[bool], edge_mask: &[bool]| -> Vec<bool> {
        let mut mask = vec![false; total_cells];
        let mut q = VecDeque::new();
        for idx in 0..total_cells {
            if ok_mask[idx] && edge_mask[idx] {
                mask[idx] = true;
                q.push_back((idx / grid_cols, idx % grid_cols));
            }
        }
        while let Some((cr, cc)) = q.pop_front() {
            for nr in cr.saturating_sub(1)..=(cr + 1).min(grid_rows - 1) {
                for nc in cc.saturating_sub(1)..=(cc + 1).min(grid_cols - 1) {
                    let nidx = nr * grid_cols + nc;
                    if ok_mask[nidx] && !mask[nidx] {
                        mask[nidx] = true;
                        q.push_back((nr, nc));
                    }
                }
            }
        }

        let third = grid_cols / 3;
        let mut col_has = vec![false; grid_cols];
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                if mask[r * grid_cols + c] {
                    col_has[c] = true;
                }
            }
        }
        for r in 0..grid_rows {
            for (c, &has_col) in col_has.iter().enumerate() {
                let idx = r * grid_cols + c;
                if (c < third || c + third >= grid_cols) && ok_mask[idx] && has_col {
                    mask[idx] = true;
                }
            }
        }
        mask
    };
    let win_any_ok: Vec<bool> = win_lower_ok
        .iter()
        .zip(&win_upper_ok)
        .map(|(&a, &b)| a || b)
        .collect();
    let win_any_edge: Vec<bool> = win_lower_edge
        .iter()
        .zip(&win_upper_edge)
        .map(|(&a, &b)| a || b)
        .collect();
    let active_win = build_active(&win_any_ok, &win_any_edge);
    let active_lower = build_active(&win_lower_ok, &win_lower_edge);
    let active_upper = build_active(&win_upper_ok, &win_upper_edge);
    let third = grid_cols / 3;

    // Mark active win_matched cells as Chrome and track sidebar candidates.
    for idx in 0..total_cells {
        if active_win[idx] {
            states[idx] = CellState::Chrome;
        }
    }

    // 2D Sidebar column closure in outer thirds (`0..third` and `grid_cols - third..grid_cols`).
    let mut sidebar_col = vec![false; grid_cols];
    if strong_win && wy.abs() <= 24 && grid_cols >= 6 && third > 0 {
        let col_stats =
            |c: usize, st: &[CellState]| -> (usize, usize, usize, usize, usize, usize) {
                let mut wc = 0usize;
                let mut wc_edge = 0usize;
                let mut bm = 0usize;
                let mut diff_c = 0usize;
                let mut min_r = usize::MAX;
                let mut max_r = 0usize;
                for r in 0..grid_rows {
                    let idx = r * grid_cols + c;
                    if st[idx] == CellState::Chrome && win_top_anchored[idx] {
                        wc += 1;
                        if win_any_edge[idx] {
                            wc_edge += 1;
                        }
                        min_r = min_r.min(r);
                        max_r = max_r.max(r);
                    } else if st[idx] == CellState::Match {
                        bm += 1;
                    } else if st[idx] == CellState::Diff {
                        diff_c += 1;
                    }
                }
                (wc, wc_edge, bm, diff_c, min_r, max_r)
            };

        let mut seed_col = vec![false; grid_cols];
        for (c, sc) in seed_col.iter_mut().enumerate() {
            if c >= third && c + third < grid_cols {
                continue;
            }
            let (wc, wc_edge, bm, diff_c, min_r, max_r) = col_stats(c, states);
            let r_span = if wc > 0 { max_r - min_r + 1 } else { 0 };
            if wc >= 4
                && wc_edge >= 2
                && wc >= bm * 3
                && wc >= diff_c * 2
                && (r_span * 2 >= grid_rows || r_span >= 16)
            {
                *sc = true;
            }
        }

        let mut close_span = |range: std::ops::Range<usize>| -> usize {
            let mut clean_span = true;
            let mut sum_wc = 0usize;
            let mut sum_wc_edge = 0usize;
            let mut sum_diff = 0usize;
            for c in range.clone() {
                let (wc, wc_edge, bm, diff_c, _, _) = col_stats(c, states);
                if (bm > 0 && wc <= bm * 3) || diff_c > wc.max(2) * 2 {
                    clean_span = false;
                    break;
                }
                sum_wc += wc;
                sum_wc_edge += wc_edge;
                sum_diff += diff_c;
            }
            if clean_span && sum_wc_edge >= 6 && sum_wc >= sum_diff * 2 {
                sidebar_col[range].fill(true);
                sum_wc_edge
            } else {
                0
            }
        };

        let left_edge_sum = (0..third)
            .rfind(|&c| seed_col[c])
            .map_or(0, |max_c| close_span(0..max_c + 1));
        let right_edge_sum = ((grid_cols - third)..grid_cols)
            .find(|&c| seed_col[c])
            .map_or(0, |min_c| close_span(min_c..grid_cols));

        // Combined left+right sidebars must not swallow > 55% of width.
        let left_span = (0..grid_cols).take_while(|&c| sidebar_col[c]).count();
        let right_span = (0..grid_cols).rev().take_while(|&c| sidebar_col[c]).count();
        if left_span > 0 && right_span > 0 && (left_span + right_span) * 100 > grid_cols * 55 {
            if left_edge_sum < 12 && right_edge_sum < 12 {
                sidebar_col[..left_span].fill(false);
                sidebar_col[(grid_cols - right_span)..grid_cols].fill(false);
            } else if left_edge_sum <= right_edge_sum {
                sidebar_col[..left_span].fill(false);
            } else {
                sidebar_col[(grid_cols - right_span)..grid_cols].fill(false);
            }
        }

        // Absorb short vertical Diff highlights (`<= 8` cell rows, e.g. `#toc .on` active link)
        // inside sidebar columns as Chrome only when backed by enough top-anchored chrome cells.
        for c in 0..grid_cols {
            if !sidebar_col[c] {
                continue;
            }
            let col_wc = (0..grid_rows)
                .filter(|&r| {
                    let idx = r * grid_cols + c;
                    states[idx] == CellState::Chrome && win_top_anchored[idx]
                })
                .count();
            let mut runs = Vec::new();
            let mut total_absorbed = 0usize;
            let mut r = 0usize;
            while r < grid_rows {
                if states[r * grid_cols + c] != CellState::Diff {
                    r += 1;
                    continue;
                }
                let start = r;
                while r < grid_rows && states[r * grid_cols + c] == CellState::Diff {
                    r += 1;
                }
                if r - start <= 8 {
                    runs.push((start, r));
                    total_absorbed += r - start;
                }
            }
            if total_absorbed > 0 && col_wc >= total_absorbed * 2 {
                for (start, end) in runs {
                    for rr in start..end {
                        states[rr * grid_cols + c] = CellState::Chrome;
                    }
                }
            }
        }
    }

    let mut left_cols = (0..grid_cols).take_while(|&c| sidebar_col[c]).count();
    let mut right_cols = (0..grid_cols).rev().take_while(|&c| sidebar_col[c]).count();
    let col_is_flat = |col: usize| -> bool {
        (0..grid_rows).all(|r| states[r * grid_cols + col] == CellState::Flat)
    };
    if left_cols > 0 {
        while left_cols < third && col_is_flat(left_cols) {
            left_cols += 1;
        }
    }
    if right_cols > 0 {
        while right_cols < third && col_is_flat(grid_cols - 1 - right_cols) {
            right_cols += 1;
        }
    }
    let detected_left_px = if left_cols > 0 {
        (left_cols * cell_w).min(body.x1 - body.x0)
    } else {
        0
    };
    let detected_right_px = if right_cols > 0 {
        (right_cols * cell_w).min(body.x1 - body.x0)
    } else {
        0
    };

    // Build interior floating repair boxes from LowerWinChrome cells outside sidebar_cols.
    let mut lower_repair_mask = vec![false; total_cells];
    let mut has_lower_repair = false;
    for r in 0..grid_rows {
        for (c, &is_sb) in sidebar_col.iter().enumerate() {
            let idx = r * grid_cols + c;
            if is_sb {
                continue;
            }
            if active_lower[idx] && !active_upper[idx] {
                if allow_floating {
                    lower_repair_mask[idx] = true;
                    has_lower_repair = true;
                } else {
                    // Revert non-sidebar LowerWinChrome to Diff when floating chrome wasn't backed by strong peak.
                    states[idx] = CellState::Diff;
                }
            } else if active_upper[idx]
                && !allow_floating
                && r >= grid_rows / 3
                && r < grid_rows - grid_rows / 3
            {
                states[idx] = CellState::Diff;
            }
        }
    }

    let mut floating_repair_boxes = Vec::new();
    if has_lower_repair {
        let mut vis = vec![false; total_cells];
        let mut stack = Vec::new();
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                let start = r * grid_cols + c;
                if !lower_repair_mask[start] || vis[start] {
                    continue;
                }
                vis[start] = true;
                stack.push((r, c));
                let mut comp = Vec::new();
                let (mut r0, mut r1, mut c0, mut c1) = (r, r, c, c);
                while let Some((cr, cc)) = stack.pop() {
                    comp.push((cr, cc));
                    r0 = r0.min(cr);
                    r1 = r1.max(cr);
                    c0 = c0.min(cc);
                    c1 = c1.max(cc);
                    for nr in cr.saturating_sub(1)..=(cr + 1).min(grid_rows - 1) {
                        for nc in cc.saturating_sub(1)..=(cc + 1).min(grid_cols - 1) {
                            let nidx = nr * grid_cols + nc;
                            if lower_repair_mask[nidx] && !vis[nidx] {
                                vis[nidx] = true;
                                stack.push((nr, nc));
                            }
                        }
                    }
                }
                let y1_px = (body.y0 + (r1 + 1) * cell_h).min(body.y1);
                let is_upper_bot_band =
                    (r1 + 3 >= grid_rows || y1_px + 16 >= body.y1) && r0 * 2 >= grid_rows;
                if is_upper_bot_band {
                    // Band near bottom of `upper` is upper's footer, never lower's floating chrome.
                } else if comp.len() >= 4 {
                    floating_repair_boxes.push(CellBox { r0, c0, r1, c1 });
                } else {
                    for (cr, cc) in comp {
                        states[cr * grid_cols + cc] = CellState::Diff;
                    }
                }
            }
        }
    }

    (floating_repair_boxes, detected_left_px, detected_right_px)
}

/// Generic version of [`verify_overlap`] over any [`PixelSource`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn verify_overlap_src<P: PixelSource>(
    upper: &P,
    lower: &P,
    dy: usize,
    dx: i32,
    body: BodyRegion,
    floating_mask: &[bool],
    min_rows: usize,
) -> Option<VerifyResult> {
    verify_overlap_with_ctx_src(
        upper.as_pixel_ref(),
        lower.as_pixel_ref(),
        dy,
        dx,
        body,
        floating_mask,
        min_rows,
        VerifyCtx::default(),
    )
}

#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn verify_overlap_with_ctx_src(
    upper: PixelRef<'_>,
    lower: PixelRef<'_>,
    dy: usize,
    dx: i32,
    body: BodyRegion,
    floating_mask: &[bool],
    min_rows: usize,
    ctx: VerifyCtx<'_>,
) -> Option<VerifyResult> {
    let Ok(ax0) = usize::try_from(dx.max(0)) else {
        return None;
    };
    let Ok(bx0) = usize::try_from((-dx).max(0)) else {
        return None;
    };
    if dy >= upper.src_height() || ax0 >= upper.src_width() || bx0 >= lower.src_width() {
        return None;
    }
    let ov_h = (upper.src_height() - dy).min(lower.src_height());
    let ov_w = (upper.src_width() - ax0).min(lower.src_width() - bx0);
    let min_w = upper.src_width().min(lower.src_width()).div_ceil(2).max(2);
    if ov_h < 3 || ov_w < min_w {
        return None;
    }
    if body.y1 > ov_h || body.x1 > ov_w || body.y1 <= body.y0 + 2 || body.x1 <= body.x0 + 1 {
        return None;
    }
    let body_h = body.y1 - body.y0;
    let body_w = body.x1 - body.x0;
    let exact_small = (upper.src_width().min(lower.src_width()) < 96
        || upper.src_height().min(lower.src_height()) < 16)
        && upper.raw_row(0).is_some()
        && lower.raw_row(0).is_some();
    let crisp = exact_small || upper.src_width().min(lower.src_width()) < 32;
    let (grid_rows, grid_cols, cell_h, cell_w) = grid_dims_for_body(body, crisp);
    let floating_fallback;
    let floating_slice = if exact_small && !floating_mask.iter().any(|&m| m) {
        floating_fallback = vec![false; grid_rows * grid_cols];
        floating_fallback.as_slice()
    } else {
        floating_mask
    };
    let floating_mask = floating_slice;
    if floating_mask.len() != grid_rows * grid_cols {
        return None;
    }
    let min_coarse_pct = if ctx.win_shift.is_some() { 25 } else { 15 };
    if !crisp
        && !floating_mask.iter().any(|&m| m)
        && !coarse_body_match_ratio_ok_src(upper, lower, dy, dx, body, min_coarse_pct)
    {
        return None;
    }

    let total_cells = grid_rows * grid_cols;
    let mut states = vec![CellState::Flat; total_cells];
    let mut sigs = vec![0u32; total_cells];
    let mut row_vert_active = vec![false; body_h];
    let mut row_cell_active = vec![false; total_cells];

    let vert_thresh = if crisp { 0 } else { 2 };
    let row_ctx = RowClassifyCtx {
        upper,
        lower,
        dy,
        ax0,
        bx0,
        body,
        grid_cols,
        cell_h,
        cell_w,
        crisp,
        vert_thresh,
    };

    let check_early_abort = !crisp && !ctx.allow_floating_win_chrome && grid_cols >= 6;
    let has_win_shift = ctx.win_shift.is_some();
    let bad_rows = AtomicUsize::new(0);
    let abort_limit = if has_win_shift {
        ((grid_rows * 3) / 5).max(24)
    } else {
        (grid_rows / 2).max(20)
    };
    let (c_lo, c_hi) = if has_win_shift {
        let third = grid_cols / 3;
        (third, grid_cols - third)
    } else {
        (0, grid_cols)
    };
    let check_cols = (c_hi - c_lo).max(1);
    let tally_band_bad = |r_start: usize, r_end: usize, st_b: &[CellState]| {
        if !check_early_abort {
            return;
        }
        let mut local_bad = 0usize;
        for r in r_start..r_end {
            let row_st = &st_b[(r - r_start) * grid_cols..(r - r_start + 1) * grid_cols];
            let mut match_cnt = 0usize;
            let mut diff_cnt = 0usize;
            for &st in &row_st[c_lo..c_hi] {
                if st == CellState::Match {
                    match_cnt += 1;
                } else if st == CellState::Diff {
                    diff_cnt += 1;
                }
            }
            if match_cnt == 0 && diff_cnt * 2 > check_cols {
                local_bad += 1;
            }
        }
        if local_bad > 0 {
            bad_rows.fetch_add(local_bad, Ordering::Relaxed);
        }
    };

    if grid_rows >= 32 && upper.compact_plane().is_none() {
        let band_cells = BAND_ROWS * grid_cols;
        let band_px_h = BAND_ROWS * cell_h;
        states
            .par_chunks_mut(band_cells)
            .zip(sigs.par_chunks_mut(band_cells))
            .zip(row_cell_active.par_chunks_mut(band_cells))
            .zip(row_vert_active.par_chunks_mut(band_px_h))
            .zip(floating_mask.par_chunks(band_cells))
            .enumerate()
            .for_each_init(
                || BandScratch::new(grid_cols),
                |scratch, (b, ((((st_b, sg_b), rca_b), rva_b), fm_b))| {
                    if check_early_abort && bad_rows.load(Ordering::Relaxed) > abort_limit {
                        return;
                    }
                    let r_start = b * BAND_ROWS;
                    let r_end = (r_start + BAND_ROWS).min(grid_rows);
                    classify_cell_band(
                        &row_ctx, r_start, r_end, fm_b, scratch, st_b, sg_b, rca_b, rva_b,
                    );
                    tally_band_bad(r_start, r_end, st_b);
                },
            );
    } else {
        let mut scratch = BandScratch::new(grid_cols);
        let n_bands = grid_rows.div_ceil(BAND_ROWS);
        for b in 0..n_bands {
            if check_early_abort && bad_rows.load(Ordering::Relaxed) > abort_limit {
                return None;
            }
            let r_start = b * BAND_ROWS;
            let r_end = (r_start + BAND_ROWS).min(grid_rows);
            let cell_lo = r_start * grid_cols;
            let cell_hi = r_end * grid_cols;
            let px_lo = r_start * cell_h;
            let px_hi = (r_end * cell_h).min(body_h);
            classify_cell_band(
                &row_ctx,
                r_start,
                r_end,
                &floating_mask[cell_lo..cell_hi],
                &mut scratch,
                &mut states[cell_lo..cell_hi],
                &mut sigs[cell_lo..cell_hi],
                &mut row_cell_active[cell_lo..cell_hi],
                &mut row_vert_active[px_lo..px_hi],
            );
            tally_band_bad(r_start, r_end, &states[cell_lo..cell_hi]);
        }
    }
    if check_early_abort && bad_rows.load(Ordering::Relaxed) > abort_limit {
        return None;
    }

    let (floating_repair_boxes, detected_left_sidebar_px, detected_right_sidebar_px) = if !crisp
        && body_w >= 64
        && let Some((wy, wx)) = ctx.win_shift
    {
        apply_win_chrome_attribution(
            upper,
            lower,
            dy,
            ax0,
            bx0,
            body,
            grid_rows,
            grid_cols,
            cell_h,
            cell_w,
            wy,
            wx,
            ctx.allow_floating_win_chrome,
            ctx.strong_win,
            &mut states,
        )
    } else {
        (Vec::new(), 0, 0)
    };

    // Optional edge scrollbar strip excision (<= 24px -> 2 cells wide on left or right).
    let (mut scrollbar_left, mut scrollbar_right) = (false, false);
    let mut excised = vec![false; total_cells];

    if !crisp && grid_cols >= 6 {
        for (c0, c1, guard, flag) in [
            (0usize, 1usize, 2usize, &mut scrollbar_left),
            (
                grid_cols - 1,
                grid_cols - 2,
                grid_cols - 3,
                &mut scrollbar_right,
            ),
        ] {
            let diffs: Vec<usize> = (0..grid_rows)
                .filter(|&r| {
                    states[r * grid_cols + c0] == CellState::Diff
                        || states[r * grid_cols + c1] == CellState::Diff
                })
                .collect();
            if diffs.len() >= 2
                && diffs
                    .iter()
                    .all(|&r| states[r * grid_cols + guard] != CellState::Diff)
            {
                *flag = true;
                for r in diffs {
                    excised[r * grid_cols + c0] = true;
                    excised[r * grid_cols + c1] = true;
                }
            }
        }
    }

    let max_top_edge = if crisp {
        if ctx.has_edge_bars.0 {
            (grid_rows / 3).clamp(2, 12).min(grid_rows)
        } else {
            2
        }
    } else {
        ((grid_rows * 2) / 5).clamp(3, 18).min(grid_rows)
    };
    let max_bot_edge = if crisp {
        2
    } else {
        ((grid_rows * 2) / 5).clamp(3, 18).min(grid_rows)
    };
    let has_sidebars = detected_left_sidebar_px > 0 || detected_right_sidebar_px > 0;

    // Topological connectedness: dilate remaining DIFF cells by radius 1 and extract 8-CCs FIRST
    // so bottom pills/badges (like reference `"↓ 25 lines"`) are never severed across rows.
    let mut dilated = vec![false; total_cells];
    let mut has_any_diff = false;
    for r in 0..grid_rows {
        for c in 0..grid_cols {
            let idx = r * grid_cols + c;
            if states[idx] == CellState::Diff && !excised[idx] {
                has_any_diff = true;
                let dr0 = r.saturating_sub(1);
                let dr1 = (r + 1).min(grid_rows - 1);
                let dc0 = c.saturating_sub(1);
                let dc1 = (c + 1).min(grid_cols - 1);
                for rr in dr0..=dr1 {
                    for cc in dc0..=dc1 {
                        dilated[rr * grid_cols + cc] = true;
                    }
                }
            }
        }
    }

    let mut raw_boxes: Vec<CellBox> = Vec::new();
    if has_any_diff {
        let mut visited = vec![false; total_cells];
        let mut queue = VecDeque::new();
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                let start = r * grid_cols + c;
                if states[start] != CellState::Diff || excised[start] || visited[start] {
                    continue;
                }
                let mut r0 = r;
                let mut r1 = r;
                let mut c0 = c;
                let mut c1 = c;
                visited[start] = true;
                queue.push_back((r, c));
                while let Some((cr, cc)) = queue.pop_front() {
                    let cidx = cr * grid_cols + cc;
                    if states[cidx] == CellState::Diff && !excised[cidx] {
                        r0 = r0.min(cr);
                        r1 = r1.max(cr);
                        c0 = c0.min(cc);
                        c1 = c1.max(cc);
                    }
                    let nr0 = cr.saturating_sub(1);
                    let nr1 = (cr + 1).min(grid_rows - 1);
                    let nc0 = cc.saturating_sub(1);
                    let nc1 = (cc + 1).min(grid_cols - 1);
                    for nr in nr0..=nr1 {
                        for nc in nc0..=nc1 {
                            let nidx = nr * grid_cols + nc;
                            if dilated[nidx] && !visited[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nr, nc));
                            }
                        }
                    }
                }
                raw_boxes.push(CellBox { r0, c0, r1, c1 });
            }
        }
    }

    let full_width_top = !(crisp || ctx.has_edge_bars.0 || ctx.strong_win || has_sidebars)
        && raw_boxes.iter().any(|b| b.r1 < max_top_edge)
        && has_full_width_band_boundary(
            upper,
            lower,
            dy,
            ax0,
            bx0,
            body,
            true,
            max_top_edge,
            cell_h,
        );
    let full_width_bot = !(crisp || ctx.has_edge_bars.1 || ctx.strong_win || has_sidebars)
        && raw_boxes
            .iter()
            .any(|b| b.r0 >= grid_rows.saturating_sub(max_bot_edge))
        && has_full_width_band_boundary(
            upper,
            lower,
            dy,
            ax0,
            bx0,
            body,
            false,
            max_bot_edge,
            cell_h,
        );
    let allow_top_band = ctx.has_edge_bars.0 || ctx.strong_win || has_sidebars || full_width_top;
    let allow_bot_band = ctx.has_edge_bars.1 || ctx.strong_win || has_sidebars || full_width_bot;

    // Consolidate fragmented or detached full-bleed top/bottom chrome bands (`#head`, `#bar`, `.fade`)
    // and zero-match outer sidebar fragments.
    let mut top_band_box: Option<CellBox> = None;
    let mut edge_band_rows = 0usize;
    let top_limit = if allow_top_band { max_top_edge } else { 0 };
    let bot_start = if allow_bot_band {
        grid_rows.saturating_sub(max_bot_edge)
    } else {
        grid_rows
    };
    let has_detached_top = allow_top_band && raw_boxes.iter().any(|b| b.r0 > 0 && b.r1 < top_limit);
    let has_detached_bot = allow_bot_band
        && raw_boxes
            .iter()
            .any(|b| b.r1 + 1 < grid_rows && b.r0 >= bot_start);
    let need_band_merge = has_detached_top
        || has_detached_bot
        || raw_boxes.len() > MAX_TRANSIENT_BOXES
        || raw_boxes
            .iter()
            .filter(|b| b.r0 > 0 && b.r1 + 1 < grid_rows && b.c0 > 1 && b.c1 + 2 < grid_cols)
            .count()
            > 1;
    let row_has_few_matches = |r: usize| -> bool {
        (0..grid_cols)
            .filter(|&c| states[r * grid_cols + c] == CellState::Match)
            .count()
            < 4
    };
    let mut transient_boxes: Vec<CellBox> = Vec::new();
    if need_band_merge {
        let mut merged_top_r1: Option<usize> = None;
        let mut merged_bot_r0: Option<usize> = None;
        let top_hits = raw_boxes.iter().filter(|b| b.r1 < top_limit).count();
        let bot_hits = raw_boxes.iter().filter(|b| b.r0 >= bot_start).count();
        for &b in &raw_boxes {
            if (top_hits >= 2 || has_detached_top)
                && b.r1 < top_limit
                && (0..=b.r1).all(row_has_few_matches)
            {
                merged_top_r1 = Some(merged_top_r1.map_or(b.r1, |prev| prev.max(b.r1)));
            } else if (bot_hits >= 2 || has_detached_bot)
                && b.r0 >= bot_start
                && (b.r0..grid_rows).all(row_has_few_matches)
            {
                merged_bot_r0 = Some(merged_bot_r0.map_or(b.r0, |prev| prev.min(b.r0)));
            } else {
                transient_boxes.push(b);
            }
        }
        if let Some(r1) = merged_top_r1 {
            for r in 0..=r1 {
                for c in 0..grid_cols {
                    excised[r * grid_cols + c] = true;
                }
            }
            edge_band_rows += (r1 + 1) * cell_h;
            top_band_box = Some(CellBox {
                r0: 0,
                c0: 0,
                r1,
                c1: grid_cols - 1,
            });
        }
        if let Some(r0) = merged_bot_r0 {
            for r in r0..grid_rows {
                for c in 0..grid_cols {
                    excised[r * grid_cols + c] = true;
                }
            }
            edge_band_rows += (grid_rows - r0) * cell_h;
        }
    } else {
        transient_boxes = raw_boxes;
    }

    if !crisp && grid_cols >= 12 && transient_boxes.len() > 1 {
        let edge_lim = grid_cols / 4;
        let right_start = grid_cols - edge_lim;
        for is_left in [true, false] {
            let in_edge = |b: &CellBox| {
                if is_left {
                    b.c1 < edge_lim
                } else {
                    b.c0 >= right_start
                }
            };
            let cnt = transient_boxes.iter().filter(|b| in_edge(b)).count();
            if cnt < 2 {
                continue;
            }
            let (col_lo, col_hi) = if is_left {
                let max_c = transient_boxes
                    .iter()
                    .filter(|b| in_edge(b))
                    .map(|b| b.c1)
                    .max()
                    .unwrap_or(0);
                (0, max_c)
            } else {
                let min_c = transient_boxes
                    .iter()
                    .filter(|b| in_edge(b))
                    .map(|b| b.c0)
                    .min()
                    .unwrap_or(grid_cols);
                (min_c, grid_cols - 1)
            };
            let mut sum_match = 0usize;
            let mut sum_diff = 0usize;
            let mut edge_cols_ok = true;
            for c in col_lo..=col_hi {
                let mut col_match = 0usize;
                let mut col_diff = 0usize;
                for r in 0..grid_rows {
                    match states[r * grid_cols + c] {
                        CellState::Match => col_match += 1,
                        CellState::Diff => col_diff += 1,
                        CellState::Flat | CellState::Chrome => {}
                    }
                }
                if col_match > 0 && col_diff < col_match.saturating_mul(4) {
                    edge_cols_ok = false;
                    break;
                }
                sum_match += col_match;
                sum_diff += col_diff;
            }
            if edge_cols_ok && sum_diff > 0 && sum_diff >= sum_match.saturating_mul(6) {
                let mut merged: Option<CellBox> = None;
                let mut next = Vec::with_capacity(transient_boxes.len() - cnt + 1);
                for &b in &transient_boxes {
                    if in_edge(&b) {
                        merged = Some(match merged {
                            None => b,
                            Some(m) => CellBox {
                                r0: m.r0.min(b.r0),
                                c0: m.c0.min(b.c0),
                                r1: m.r1.max(b.r1),
                                c1: m.c1.max(b.c1),
                            },
                        });
                    } else {
                        next.push(b);
                    }
                }
                if let Some(m) = merged {
                    next.push(m);
                }
                transient_boxes = next;
            }
        }
    }

    if transient_boxes.len() > MAX_TRANSIENT_BOXES {
        return None;
    }

    // Per-component width-survival, area cap, and excision budget (no area-density cap rejecting hollow borders).
    let mut interior_excised_info = 0usize;
    let mut interior_excised_area = 0usize;
    let mut interior_boxes = 0usize;
    let non_chrome_total = states.iter().filter(|&&s| s != CellState::Chrome).count();
    for b in &transient_boxes {
        let bh = b.r1 - b.r0 + 1;
        let bw = b.c1 - b.c0 + 1;
        let touches_v_edge = (b.r0 == 0 && bh <= max_top_edge && allow_top_band)
            || (b.r1 + 1 == grid_rows && b.r0 > 0 && bh <= max_bot_edge && allow_bot_band);
        let touches_any_edge =
            b.r0 == 0 || b.r1 + 1 == grid_rows || b.c0 <= 1 || b.c1 + 2 >= grid_cols;
        if !touches_any_edge {
            interior_boxes += 1;
            if interior_boxes > 1 {
                return None;
            }
        }

        if !touches_v_edge {
            if !crisp && b.area_cells().saturating_mul(4) > non_chrome_total.max(1) {
                return None;
            }
            let small_edge_widget =
                ((b.c0 <= 1 || b.c1 + 2 >= grid_cols) && bw * 4 <= grid_cols && bh <= 14)
                    || ((b.c0 <= 4 || b.c1 + 5 >= grid_cols)
                        && (b.r0 <= 4 || b.r1 + 8 >= grid_rows)
                        && bw * 6 <= grid_cols
                        && bh <= 14
                        && b.area_cells().saturating_mul(20) <= non_chrome_total);
            let thin_line_hover = bh <= 2 && bw * 2 <= grid_cols;
            let bottom_edge_badge = b.r1 + 3 >= grid_rows
                && b.r0 > 0
                && bh <= 12
                && b.area_cells() * 6 <= non_chrome_total;
            let mut diff_rows_in_b = 0usize;
            let mut match_ge2_rows = 0usize;
            for r in b.r0..=b.r1 {
                let row_has_diff = (b.c0..=b.c1).any(|c| {
                    let idx = r * grid_cols + c;
                    states[idx] == CellState::Diff && !excised[idx]
                });
                let mut clean_cols = 0usize;
                let mut clean_match_info = 0usize;
                for c in 0..grid_cols {
                    if b.contains(r, c) {
                        continue;
                    }
                    let idx = r * grid_cols + c;
                    if excised[idx] || states[idx] == CellState::Chrome {
                        continue;
                    }
                    clean_cols += 1;
                    if states[idx] == CellState::Match {
                        clean_match_info += 1;
                    }
                }
                if clean_cols * 2 < grid_cols && clean_match_info < 4 {
                    return None;
                }
                if row_has_diff {
                    diff_rows_in_b += 1;
                    if clean_match_info >= 2 {
                        match_ge2_rows += 1;
                    }
                }
            }
            if !crisp
                && !small_edge_widget
                && !thin_line_hover
                && !bottom_edge_badge
                && diff_rows_in_b > 0
                && match_ge2_rows.saturating_mul(2) < diff_rows_in_b
            {
                return None;
            }
        }

        let mut bbox_diff = 0usize;
        for r in b.r0..=b.r1 {
            for c in b.c0..=b.c1 {
                let idx = r * grid_cols + c;
                excised[idx] = true;
                if states[idx] == CellState::Diff {
                    bbox_diff += 1;
                }
            }
        }
        if touches_v_edge {
            edge_band_rows += bh * cell_h;
            if b.r0 == 0 && top_band_box.is_none() {
                top_band_box = Some(*b);
            }
        } else {
            interior_excised_info += bbox_diff;
            interior_excised_area += b.area_cells();
        }
    }

    // Final tallies over un-excised non-chrome cells.
    // For narrow/crisp inputs (`cell_h == 1`), suppress rows whose un-excised columns repeat > 32 shifts.
    let repeated_crisp_row: Option<Vec<bool>> = if crisp {
        let bw = body.x1 - body.x0;
        let col_keep: Vec<bool> = (0..grid_cols)
            .map(|c| {
                let exc_cnt = (0..grid_rows)
                    .filter(|&r| excised[r * grid_cols + c])
                    .count();
                exc_cnt * 2 < grid_rows
            })
            .collect();
        let hash_row = |src: PixelRef<'_>, y: usize, x0: usize| -> u64 {
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            if let Some(row) = src.raw_row(y) {
                for (x, &px) in row[x0..x0 + bw].iter().enumerate() {
                    if col_keep[x / cell_w] {
                        h = mix64(h ^ u64::from(u32::from_le_bytes(px)));
                    }
                }
            } else {
                for x in 0..bw {
                    if col_keep[x / cell_w] {
                        h = mix64(h ^ u64::from(u32::from_le_bytes(src.px_approx(y, x0 + x))));
                    }
                }
            }
            h
        };
        let mut cnt_u: FxHashMap<u64, usize> = FxHashMap::default();
        for y in 0..upper.src_height() {
            *cnt_u.entry(hash_row(upper, y, ax0 + body.x0)).or_default() += 1;
        }
        let mut cnt_l: FxHashMap<u64, usize> = FxHashMap::default();
        for y in 0..lower.src_height() {
            *cnt_l.entry(hash_row(lower, y, bx0 + body.x0)).or_default() += 1;
        }
        let mut rep = vec![false; grid_rows];
        for (r, flag) in rep.iter_mut().enumerate() {
            let y = body.y0 + r;
            let hu = hash_row(upper, dy + y, ax0 + body.x0);
            let hl = hash_row(lower, y, bx0 + body.x0);
            if hu == hl {
                let cu = cnt_u.get(&hu).copied().unwrap_or(0);
                let cl = cnt_l.get(&hl).copied().unwrap_or(0);
                if cu.saturating_mul(cl) > 32 {
                    *flag = true;
                }
            }
        }
        Some(rep)
    } else {
        None
    };

    let mut non_chrome_cells = 0usize;
    let mut match_info_cells = 0usize;
    let mut diff_info_cells = 0usize;
    let mut col_sigs: Vec<(u16, u32, f64)> = Vec::with_capacity(total_cells / 2);
    let mut first_sig: Option<u32> = None;
    let mut has_two_sigs = false;
    let mut has_non_repeated_cell = false;

    for r in 0..grid_rows {
        let row_suppressed = repeated_crisp_row.as_ref().is_some_and(|rep| rep[r]);
        let yu_cell = (dy + body.y0 + r * cell_h) / CELL_H;
        let yl_cell = (body.y0 + r * cell_h) / CELL_H;
        for c in 0..grid_cols {
            let idx = r * grid_cols + c;
            if states[idx] == CellState::Chrome {
                continue;
            }
            non_chrome_cells += 1;
            if excised[idx] {
                if states[idx] == CellState::Diff {
                    diff_info_cells += 1;
                }
                continue;
            }
            match states[idx] {
                CellState::Match => {
                    if row_suppressed {
                        continue;
                    }
                    match_info_cells += 1;
                    let sig = sigs[idx];
                    match first_sig {
                        None => first_sig = Some(sig),
                        Some(fs) if fs != sig => has_two_sigs = true,
                        _ => {}
                    }
                    let shot_wt = if !crisp
                        && let Some((uf, uc, lf, lc)) = ctx.shot_freqs
                        && uc > 0
                        && lc > 0
                    {
                        let xu_cell = (ax0 + body.x0 + c * cell_w) / CELL_W;
                        let xl_cell = (bx0 + body.x0 + c * cell_w) / CELL_W;
                        let fu = uf.get(yu_cell * uc + xu_cell).copied().unwrap_or(1);
                        let fl = lf.get(yl_cell * lc + xl_cell).copied().unwrap_or(1);
                        let prod = u32::from(fu).saturating_mul(u32::from(fl));
                        if prod > 32 {
                            0.0
                        } else {
                            has_non_repeated_cell = true;
                            1.0 / f64::from(prod).sqrt()
                        }
                    } else {
                        has_non_repeated_cell = true;
                        1.0
                    };
                    col_sigs.push((u16::try_from(c).unwrap_or(u16::MAX), sig, shot_wt));
                }
                CellState::Diff => return None,
                CellState::Flat | CellState::Chrome => {}
            }
        }
    }

    if match_info_cells == 0 || (!crisp && !has_non_repeated_cell) {
        return None;
    }

    // Count clean informative pixel rows.
    let mut match_pixel_rows = 0usize;
    for (y_off, &active) in row_vert_active.iter().enumerate() {
        if !active {
            continue;
        }
        let r = y_off / cell_h;
        if repeated_crisp_row.as_ref().is_some_and(|rep| rep[r]) {
            continue;
        }
        let has_clean_match = (0..grid_cols).any(|c| {
            let idx = r * grid_cols + c;
            !excised[idx] && states[idx] == CellState::Match && row_cell_active[idx]
        });
        if has_clean_match {
            match_pixel_rows += 1;
        }
    }
    if match_pixel_rows < min_rows {
        return None;
    }

    let edge_mult = if !crisp && (full_width_top || full_width_bot) {
        5usize
    } else if !crisp && (ctx.strong_win || ctx.has_edge_bars.0 || ctx.has_edge_bars.1) {
        3usize
    } else {
        2usize
    };
    if edge_band_rows > 0
        && ((match_pixel_rows < 24 && edge_band_rows >= match_pixel_rows)
            || edge_band_rows > match_pixel_rows.saturating_mul(edge_mult))
    {
        return None;
    }
    if interior_excised_info > 0 {
        let interior_total_info = match_info_cells + interior_excised_info;
        if interior_excised_info * 100 >= interior_total_info * 45
            || interior_excised_area * 100 > non_chrome_cells.max(1) * 40
        {
            return None;
        }
    }

    let as_f64 = |n: usize| f64::from(u32::try_from(n).unwrap_or(u32::MAX));

    // Non-periodic diversity check & uniqueness-weighted MDL score with zero HashMaps.
    if match_info_cells >= 4 && !has_two_sigs {
        return None;
    }
    col_sigs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut unique_weight_sum = 0.0f64;
    let mut i = 0usize;
    while i < col_sigs.len() {
        let key = (col_sigs[i].0, col_sigs[i].1);
        let mut wt_sum = col_sigs[i].2;
        let mut j = i + 1;
        while j < col_sigs.len() && (col_sigs[j].0, col_sigs[j].1) == key {
            wt_sum += col_sigs[j].2;
            j += 1;
        }
        let freq = j - i;
        let mean_wt = wt_sum / as_f64(freq);
        unique_weight_sum += mean_wt * (1.0 + 0.5 * as_f64(freq - 1).ln_1p());
        i = j;
    }
    if unique_weight_sum < as_f64(min_rows) * 0.45 {
        return None;
    }

    let extra_box_pen = usize::from(top_band_box.is_some());
    let mdl_score = unique_weight_sum
        - PENALTY_BOX * as_f64(transient_boxes.len() + extra_box_pen)
        - PENALTY_EXCISED_CELL * as_f64(interior_excised_info)
        - 0.25 * as_f64(edge_band_rows);

    Some(VerifyResult {
        dy: i32::try_from(dy).ok()?,
        dx,
        mdl_score,
        match_info_cells,
        diff_info_cells,
        match_pixel_rows,
        transient_boxes,
        floating_repair_boxes,
        top_band_box,
        edge_band_rows,
        detected_left_sidebar_px,
        detected_right_sidebar_px,
        scrollbar_left,
        scrollbar_right,
        cell_h,
        cell_w,
    })
}

/// 2-shot clean-donor tiebreaker for a localized transient box `box_px = (y0, x0, y1, x1)`
/// in overlap-relative coordinates. Returns `true` to take `upper`, `false` to take `lower`.
#[must_use]
pub fn choose_clean_donor(
    upper: &Frame,
    lower: &Frame,
    dy: usize,
    dx: i32,
    box_px: (usize, usize, usize, usize),
) -> bool {
    choose_clean_donor_src(upper, lower, dy, dx, box_px)
}

/// Generic version of [`choose_clean_donor`] over any [`PixelSource`].
#[must_use]
pub fn choose_clean_donor_src<P: PixelSource>(
    upper: &P,
    lower: &P,
    dy: usize,
    dx: i32,
    box_px: (usize, usize, usize, usize),
) -> bool {
    choose_clean_donor_ref(upper.as_pixel_ref(), lower.as_pixel_ref(), dy, dx, box_px)
}

pub(crate) fn choose_clean_donor_ref(
    upper: PixelRef<'_>,
    lower: PixelRef<'_>,
    dy: usize,
    dx: i32,
    box_px: (usize, usize, usize, usize),
) -> bool {
    let Ok(ax0) = usize::try_from(dx.max(0)) else {
        return false;
    };
    let Ok(bx0) = usize::try_from((-dx).max(0)) else {
        return false;
    };
    let ov_h = (upper.src_height().saturating_sub(dy)).min(lower.src_height());
    let ov_w = (upper.src_width().saturating_sub(ax0)).min(lower.src_width().saturating_sub(bx0));
    let (y0, x0, y1, x1) = (
        box_px.0.min(ov_h),
        box_px.1.min(ov_w),
        box_px.2.min(ov_h),
        box_px.3.min(ov_w),
    );
    if y1 <= y0 || x1 <= x0 {
        return false;
    }
    if y0 <= 8 {
        return true;
    }
    if y1 + 8 >= ov_h {
        return false;
    }

    let mut tex_upper = 0usize;
    let mut tex_lower = 0usize;
    let stride_y = ((y1 - y0) / 16).max(1);
    let stride_x = ((x1 - x0) / 16).max(1);
    for y in (y0..y1).step_by(stride_y) {
        for x in (x0..x1).step_by(stride_x) {
            if x >= x0 + 2 {
                if (upper.px_luma(dy + y, ax0 + x) - upper.px_luma(dy + y, ax0 + x - 2)).abs() > 12
                {
                    tex_upper += 1;
                }
                if (lower.px_luma(y, bx0 + x) - lower.px_luma(y, bx0 + x - 2)).abs() > 12 {
                    tex_lower += 1;
                }
            }
            if y > y0 {
                if (upper.px_luma(dy + y, ax0 + x) - upper.px_luma(dy + y - 1, ax0 + x)).abs() > 12
                {
                    tex_upper += 1;
                }
                if (lower.px_luma(y, bx0 + x) - lower.px_luma(y - 1, bx0 + x)).abs() > 12 {
                    tex_lower += 1;
                }
            }
        }
    }
    let tex_lo = tex_upper.min(tex_lower);
    let tex_hi = tex_upper.max(tex_lower);
    if tex_lo <= 4 && tex_lo * 4 < tex_hi {
        return tex_upper > tex_lower;
    }

    let mut dev_upper = 0i64;
    let mut dev_lower = 0i64;
    let step_y = ((y1 - y0) / 16).max(1);
    for y in (y0..y1).step_by(step_y) {
        let ref_x = if x0 >= 16 {
            x0 - 8
        } else if x1 + 8 < ov_w {
            x1 + 8
        } else {
            continue;
        };
        let ref_luma = i64::from(lower.px_luma(y, bx0 + ref_x));
        let step_x = ((x1 - x0) / 16).max(1);
        for x in (x0..x1).step_by(step_x) {
            dev_upper += (i64::from(upper.px_luma(dy + y, ax0 + x)) - ref_luma).abs();
            dev_lower += (i64::from(lower.px_luma(y, bx0 + x)) - ref_luma).abs();
        }
    }
    // Lower shot wins on tie (matches base painter's order).
    dev_upper < dev_lower
}

/// Checks whether two same-size frames are near-duplicates (>= 90% of informative rows
/// identical at the same height `(dy=0, dx=0)`).
#[must_use]
pub fn is_near_duplicate_src<P: PixelSource>(a: &P, b: &P) -> bool {
    is_near_duplicate_ref(a.as_pixel_ref(), b.as_pixel_ref())
}

#[allow(clippy::too_many_lines)]
pub(crate) fn is_near_duplicate_ref(a: PixelRef<'_>, b: PixelRef<'_>) -> bool {
    let w = a.src_width();
    let h = a.src_height();
    if w != b.src_width() || h != b.src_height() || w < 2 || h == 0 {
        return false;
    }
    let exact_raw = a.raw_row(0).is_some() && b.raw_row(0).is_some();
    let crisp = exact_raw || w < 32;
    let diff_thresh = if crisp { 0 } else { 2 };
    let lag = if w < 32 { 1 } else { 4 };
    let compact_pair = (!exact_raw)
        .then(|| a.compact_plane().zip(b.compact_plane()))
        .flatten();

    let mut rows: Vec<(bool, bool, bool, u64, u64)> = Vec::with_capacity(h);
    let mut diff_rows = 0usize;

    for y in 0..h {
        let (row_diff, uni_a, uni_b, ha, hb) =
            if let (Some(ra), Some(rb)) = (a.raw_row(y), b.raw_row(y)) {
                let first_a = ra[0];
                let first_b = rb[0];
                let mut ua = true;
                let mut ub = true;
                let mut rd = false;
                let mut h_a = 0x9e37_79b9_7f4a_7c15u64;
                let mut h_b = 0x9e37_79b9_7f4a_7c15u64;
                for x in 0..w {
                    let pa = ra[x];
                    let pb = rb[x];
                    if ua && pa != first_a {
                        ua = false;
                    }
                    if ub && pb != first_b {
                        ub = false;
                    }
                    if pa != pb {
                        rd = true;
                    }
                    h_a = mix64(h_a ^ u64::from(u32::from_le_bytes(pa)));
                    h_b = mix64(h_b ^ u64::from(u32::from_le_bytes(pb)));
                }
                (rd, ua, ub, h_a, h_b)
            } else if let Some((ca, cb)) = compact_pair {
                let off = y * ca.width;
                let ya = &ca.y[off..off + w];
                let yb = &cb.y[off..off + w];
                let cca = &ca.cbcr[off..off + w];
                let ccb = &cb.cbcr[off..off + w];
                let rd = if ya == yb && cca == ccb {
                    false
                } else {
                    (0..w).any(|x| {
                        (i32::from(ya[x]) - i32::from(yb[x])).abs() > 2
                            || CompactPlane::cbcr_byte_diff(cca[x], ccb[x]) > 2
                    })
                };
                let ua = w <= 4 || !ca.span_has_edge(y, 4, w);
                let ub = w <= 4 || !cb.span_has_edge(y, 4, w);
                let mut h_a = 0x9e37_79b9_7f4a_7c15u64;
                let mut h_b = 0x9e37_79b9_7f4a_7c15u64;
                for x in 0..w {
                    h_a = mix64(h_a ^ (u64::from(ya[x]) | (u64::from(cca[x]) << 8)));
                    h_b = mix64(h_b ^ (u64::from(yb[x]) | (u64::from(ccb[x]) << 8)));
                }
                (rd, ua, ub, h_a, h_b)
            } else {
                let mut ua = true;
                let mut ub = true;
                let mut rd = false;
                let mut h_a = 0x9e37_79b9_7f4a_7c15u64;
                let mut h_b = 0x9e37_79b9_7f4a_7c15u64;
                for x in 0..w {
                    if ua && x >= lag && a.px_edge_code(y, x, lag, w < 32) != 0 {
                        ua = false;
                    }
                    if ub && x >= lag && b.px_edge_code(y, x, lag, w < 32) != 0 {
                        ub = false;
                    }
                    if a.px_max_diff(y, x, &b, y, x) > diff_thresh {
                        rd = true;
                    }
                    h_a = mix64(h_a ^ u64::from(u32::from_le_bytes(a.px_approx(y, x))));
                    h_b = mix64(h_b ^ u64::from(u32::from_le_bytes(b.px_approx(y, x))));
                }
                (rd, ua, ub, h_a, h_b)
            };

        if row_diff {
            diff_rows += 1;
            if diff_rows * 10 > h {
                return false;
            }
        }
        rows.push((row_diff, uni_a, uni_b, ha, hb));
    }

    let mut cnt_a: FxHashMap<u64, usize> = FxHashMap::default();
    let mut cnt_b: FxHashMap<u64, usize> = FxHashMap::default();
    for &(_, _, _, ha, hb) in &rows {
        *cnt_a.entry(ha).or_default() += 1;
        *cnt_b.entry(hb).or_default() += 1;
    }

    let mut info_rows = 0usize;
    let mut match_rows = 0usize;
    for (y, &(row_diff, uni_a, uni_b, ha, hb)) in rows.iter().enumerate() {
        if row_diff {
            info_rows += 1;
            continue;
        }
        if uni_a && uni_b {
            continue;
        }
        let stat_a = (y > 0 && rows[y - 1].3 == ha) || (y + 1 < h && rows[y + 1].3 == ha);
        let stat_b = (y > 0 && rows[y - 1].4 == hb) || (y + 1 < h && rows[y + 1].4 == hb);
        if stat_a && stat_b {
            continue;
        }
        let ca = cnt_a.get(&ha).copied().unwrap_or(0);
        let cb = cnt_b.get(&hb).copied().unwrap_or(0);
        if ca.saturating_mul(cb) > 32 {
            continue;
        }
        info_rows += 1;
        match_rows += 1;
    }

    info_rows > 0 && match_rows * 100 >= info_rows * 90
}

/// Checks whether `inner` is strictly contained inside `outer` (`>= 12` matching rows,
/// `>= 95%` of informative rows matched, columns inside `outer`).
#[must_use]
pub fn check_containment_src<P: PixelSource>(
    outer: &P,
    inner: &P,
    dy: usize,
    dx: usize,
    floor_rows: usize,
) -> Option<(usize, usize)> {
    check_containment_ref(
        outer.as_pixel_ref(),
        inner.as_pixel_ref(),
        dy,
        dx,
        floor_rows,
    )
}

pub(crate) fn check_containment_ref(
    outer: PixelRef<'_>,
    inner: PixelRef<'_>,
    dy: usize,
    dx: usize,
    floor_rows: usize,
) -> Option<(usize, usize)> {
    let dx_i32 = i32::try_from(dx).ok()?;
    let (ow, iw) = (outer.src_width(), inner.src_width());
    if dx + iw > ow {
        return None;
    }
    check_containment_pct_ref(outer, inner, dy, dx_i32, floor_rows, 95)
}

/// Checks containment/possible-containment over an overlap at `(dy, dx: i32)` (possibly
/// overhanging columns for `possibly_contained`) matching `>= floor_rows` and `>= min_pct%`.
#[must_use]
pub fn check_containment_pct_src<P: PixelSource>(
    outer: &P,
    inner: &P,
    dy: usize,
    dx: i32,
    floor_rows: usize,
    min_pct: usize,
) -> Option<(usize, usize)> {
    check_containment_pct_ref(
        outer.as_pixel_ref(),
        inner.as_pixel_ref(),
        dy,
        dx,
        floor_rows,
        min_pct,
    )
}

pub(crate) fn check_containment_pct_ref(
    outer: PixelRef<'_>,
    inner: PixelRef<'_>,
    dy: usize,
    dx: i32,
    floor_rows: usize,
    min_pct: usize,
) -> Option<(usize, usize)> {
    let (ow, oh) = (outer.src_width(), outer.src_height());
    let (iw, ih) = (inner.src_width(), inner.src_height());
    let ox0 = usize::try_from(dx.max(0)).ok()?;
    let ix0 = usize::try_from((-dx).max(0)).ok()?;
    if dy + ih > oh || ox0 >= ow || ix0 >= iw || ih == 0 {
        return None;
    }
    let ov_w = (ow - ox0).min(iw - ix0);
    if ov_w < iw.div_ceil(2).max(2) {
        return None;
    }
    let exact_raw = outer.raw_row(0).is_some() && inner.raw_row(0).is_some();
    let crisp = exact_raw || ov_w < 32;
    let diff_thresh = if crisp { 0 } else { 2 };
    let lag = if ov_w < 32 { 1 } else { 4 };
    let mut info_rows = 0usize;
    let mut match_rows = 0usize;
    let mut diff_rows = 0usize;

    for y in 0..ih {
        let mut row_info = false;
        let mut row_diff = false;
        if let (Some(ro), Some(ri)) = (outer.raw_row(dy + y), inner.raw_row(y)) {
            let first = ri[ix0];
            for x in 0..ov_w {
                if max_rgb_diff(ri[ix0 + x], first) > diff_thresh {
                    row_info = true;
                }
                if max_rgb_diff(ro[ox0 + x], ri[ix0 + x]) > diff_thresh {
                    row_diff = true;
                    if row_info {
                        break;
                    }
                }
            }
        } else {
            for x in 0..ov_w {
                if x >= lag && inner.px_edge_code(y, ix0 + x, lag, crisp) != 0 {
                    row_info = true;
                }
                if outer.px_max_diff(dy + y, ox0 + x, &inner, y, ix0 + x) > diff_thresh {
                    row_diff = true;
                    if row_info {
                        break;
                    }
                }
            }
        }
        if row_info || row_diff {
            info_rows += 1;
            if row_diff {
                diff_rows += 1;
                if diff_rows * 100 > ih * (100 - min_pct) {
                    return None;
                }
            } else {
                match_rows += 1;
            }
        }
    }

    if match_rows >= floor_rows && info_rows > 0 && match_rows * 100 >= info_rows * min_pct {
        Some((match_rows, info_rows))
    } else {
        None
    }
}
