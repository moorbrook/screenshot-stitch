//! V2 unified dual-peak chrome discovery and `solve_pair`.
#![allow(clippy::similar_names)]

use crate::Frame;
use crate::v2::hough::{Peak, PeakSet, propose_pair_src};
use crate::v2::sig::{CompactPlane, PixelRef, PixelSource, ShotV2, max_rgb_diff};
use crate::v2::verify::{
    BodyRegion, CellBox, VerifyCtx, VerifyResult, grid_dims_for_body, verify_overlap_with_ctx_src,
};
use rustc_hash::{FxHashMap, FxHashSet};

const MAX_BAR_SHIFT: i32 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChromeInsets {
    pub top: usize,
    pub bottom: usize,
    pub left: usize,
    pub right: usize,
}

#[derive(Clone, Debug)]
pub struct PairSolution {
    pub forward: bool,
    pub dy: usize,
    pub dx: i32,
    pub win_shift: Option<(i32, i32)>,
    pub upper_insets: ChromeInsets,
    pub lower_insets: ChromeInsets,
    pub floating_boxes: Vec<CellBox>,
    pub verify: VerifyResult,
}

#[derive(Clone, Copy)]
struct BodyCand {
    forward: bool,
    dy: usize,
    dx: i32,
    votes: u32,
    weight: u32,
    quads: u32,
    bands: u8,
}

#[derive(Clone, Copy)]
struct WinCand {
    wy: i32,
    wx: i32,
    from_peak: bool,
    votes: u32,
}

#[derive(Clone, Copy)]
enum BarMode {
    Both,
    KeepUpperFooter,
    KeepLowerHeader,
}

/// Solves a single pair `(fa, fb)` cleanly using both `window_peaks` and
/// `body_peaks` from `propose_pair`.
#[must_use]
pub fn solve_pair(
    sa: &ShotV2,
    fa: &Frame,
    sb: &ShotV2,
    fb: &Frame,
    min_rows: usize,
) -> Option<PairSolution> {
    solve_pair_src(sa, fa, sb, fb, min_rows)
}

/// Generic version of [`solve_pair`] over any [`PixelSource`] (`Frame` or `CompactPlane`).
#[must_use]
pub fn solve_pair_src<P: PixelSource>(
    sa: &ShotV2,
    fa: &P,
    sb: &ShotV2,
    fb: &P,
    min_rows: usize,
) -> Option<PairSolution> {
    let peaks = propose_pair_src(sa, sb, fa, fb);
    let fa_ref = fa.as_pixel_ref();
    let fb_ref = fb.as_pixel_ref();
    if let Some(sol) = solve_pair_with_peaks_ref(sa, fa_ref, sb, fb_ref, &peaks, min_rows) {
        return Some(sol);
    }
    let min_w = sa.width.min(sb.width);
    if (96..190).contains(&min_w) && sa.height.min(sb.height) >= 16 {
        let fb_peaks = crate::v2::hough::propose_narrow_fallback(fa_ref, fb_ref);
        return solve_pair_with_peaks_ref(sa, fa_ref, sb, fb_ref, &fb_peaks, min_rows);
    }
    None
}

/// Solves a single pair `(fa, fb)` reusing a precomputed [`PeakSet`] (e.g. from `propose_folder_pairs`).
#[must_use]
pub fn solve_pair_with_peaks_src<P: PixelSource>(
    sa: &ShotV2,
    fa: &P,
    sb: &ShotV2,
    fb: &P,
    peaks: &PeakSet,
    min_rows: usize,
) -> Option<PairSolution> {
    solve_pair_with_peaks_ref(
        sa,
        fa.as_pixel_ref(),
        sb,
        fb.as_pixel_ref(),
        peaks,
        min_rows,
    )
}

#[allow(clippy::too_many_lines)]
pub(crate) fn solve_pair_with_peaks_ref(
    sa: &ShotV2,
    fa: PixelRef<'_>,
    sb: &ShotV2,
    fb: PixelRef<'_>,
    peaks: &PeakSet,
    min_rows: usize,
) -> Option<PairSolution> {
    let min_cand_votes = if sa.anchor_scale == 64 && sb.anchor_scale == 64 {
        if min_rows >= 12 { 3 } else { 2 }
    } else {
        1
    };
    let mut all_cands: Vec<BodyCand> = Vec::new();
    let mut seen_body = FxHashSet::default();

    for forward in [true, false] {
        let fu = if forward { fa } else { fb };
        for p in &peaks.body_peaks {
            if p.votes < min_cand_votes {
                continue;
            }
            let (bdy, bdx) = if forward {
                (p.dy, p.dx)
            } else {
                (-p.dy, -p.dx)
            };
            if bdy > 0
                && let Ok(udy) = usize::try_from(bdy)
                && udy < fu.src_height()
                && seen_body.insert((forward, udy, bdx))
            {
                all_cands.push(BodyCand {
                    forward,
                    dy: udy,
                    dx: bdx,
                    votes: p.votes,
                    weight: p.weight,
                    quads: p.quadrants.count_ones(),
                    bands: p.bands,
                });
            }
        }
    }
    if all_cands.is_empty() {
        return None;
    }
    let sort_cands = |v: &mut Vec<BodyCand>| {
        v.sort_unstable_by(|a, b| {
            b.weight
                .cmp(&a.weight)
                .then_with(|| b.bands.cmp(&a.bands))
                .then_with(|| b.quads.cmp(&a.quads))
                .then_with(|| b.votes.cmp(&a.votes))
        });
    };
    let mut fwd_cands: Vec<BodyCand> = all_cands.iter().copied().filter(|c| c.forward).collect();
    let mut rev_cands: Vec<BodyCand> = all_cands.iter().copied().filter(|c| !c.forward).collect();
    sort_cands(&mut fwd_cands);
    sort_cands(&mut rev_cands);
    let mut balanced_cands: Vec<BodyCand> = Vec::with_capacity(12);
    for (i, c) in fwd_cands.into_iter().take(6).enumerate() {
        let _ = i;
        balanced_cands.push(c);
    }
    for c in rev_cands.into_iter().take(6) {
        balanced_cands.push(c);
    }
    sort_cands(&mut balanced_cands);

    let max_strong_win_votes = peaks
        .window_peaks
        .iter()
        .map(|p| p.votes)
        .max()
        .unwrap_or(0);
    let steps_before_match = |us: &[crate::v2::sig::StepRow], ls: &[crate::v2::sig::StepRow]| {
        us.iter().any(|su| {
            ls.iter().any(|sl| {
                max_rgb_diff(
                    [su.before[0], su.before[1], su.before[2], 255],
                    [sl.before[0], sl.before[1], sl.before[2], 255],
                ) <= 2
            })
        })
    };
    let has_matching_top_steps = steps_before_match(&sa.top_steps, &sb.top_steps);
    let has_matching_bot_steps = steps_before_match(&sa.bot_steps, &sb.bot_steps);
    let has_matching_steps = has_matching_top_steps || has_matching_bot_steps;

    let mut best: Option<PairSolution> = None;
    let mut best_votes: u32 = 0;
    let mut win_cache_fwd: FxHashMap<(i32, i32), WinBarCache> = FxHashMap::default();
    let mut win_cache_rev: FxHashMap<(i32, i32), WinBarCache> = FxHashMap::default();

    for cand in balanced_cands {
        if let Some(ref b) = best
            && b.verify.match_info_cells >= 200
            && cand.votes.saturating_mul(4) < best_votes
        {
            break;
        }
        let (su, fu, sl, fl, win_cache) = if cand.forward {
            (sa, fa, sb, fb, &mut win_cache_fwd)
        } else {
            (sb, fb, sa, fa, &mut win_cache_rev)
        };
        let win_cands =
            build_win_candidates_src(su, fu, sl, fl, peaks, cand.forward, Some(cand.dx));
        let shot_freqs = if !su.cell_freq.is_empty() && !sl.cell_freq.is_empty() {
            Some((
                su.cell_freq.as_slice(),
                su.cell_cols,
                sl.cell_freq.as_slice(),
                sl.cell_cols,
            ))
        } else {
            None
        };

        let mut clean_cand = evaluate_hypothesis_src(
            fu,
            fl,
            cand.dy,
            cand.dx,
            None,
            None,
            min_rows,
            cand.forward,
            false,
            shot_freqs,
            false,
            BarMode::Both,
        );
        let chrome_kind = if clean_cand.is_some() {
            classify_pure_chrome_overlap(fu, fl, cand.dy, cand.dx, &win_cands, win_cache)
        } else {
            PureChromeKind::None
        };
        if chrome_kind == PureChromeKind::BothBars {
            continue;
        }
        let pure_chrome = chrome_kind == PureChromeKind::OneSided;
        if pure_chrome {
            clean_cand = None;
        }
        let mut need_chrome = clean_cand.is_none();
        if let Some(ref c) = clean_cand {
            let is_clean = c.verify.transient_boxes.is_empty()
                && c.verify.floating_repair_boxes.is_empty()
                && c.verify.top_band_box.is_none()
                && !c.verify.scrollbar_left
                && !c.verify.scrollbar_right;
            if is_better(c, best.as_ref()) {
                best_votes = best_votes.max(cand.votes);
                best = Some(c.clone());
            }
            if is_clean {
                continue;
            }
            let (ov_h, ov_w) = (
                (fu.src_height() - cand.dy).min(fl.src_height()),
                (fu.src_width() - usize::try_from(cand.dx.max(0)).unwrap_or(0))
                    .min(fl.src_width() - usize::try_from((-cand.dx).max(0)).unwrap_or(0)),
            );
            let body = BodyRegion {
                y0: 0,
                y1: ov_h,
                x0: 0,
                x1: ov_w,
            };
            let crisp = fu.src_width().min(fl.src_width()) < 32;
            let (gr, gc, _, _) = grid_dims_for_body(body, crisp);
            let has_edge_band = c.verify.top_band_box.is_some()
                || c.verify.edge_band_rows > 0
                || c.verify
                    .transient_boxes
                    .iter()
                    .any(|b| b.r0 == 0 || (b.r1 + 1 == gr && (b.c1 - b.c0 + 1) * 3 >= gc));
            need_chrome = max_strong_win_votes >= 6 || has_matching_steps || has_edge_band;
        }

        if !need_chrome {
            continue;
        }

        for &win in &win_cands {
            if win.wy == i32::try_from(cand.dy).unwrap_or(i32::MAX) && win.wx == cand.dx {
                continue;
            }
            let cache_entry = win_cache
                .entry((win.wy, win.wx))
                .or_insert_with(|| WinBarCache::build(fu, fl, win.wy, win.wx));
            let has_bars = detect_top_bottom_bars_cached(
                fu,
                fl,
                cand.dy,
                cand.dx,
                win.wy,
                win.wx,
                Some(cache_entry),
            )
            .is_some_and(|(tl, tu, bu, bl)| tl > 0 || tu > 0 || bu > 0 || bl > 0);
            if clean_cand.is_none() && (!win.from_peak || pure_chrome) && !has_bars {
                continue;
            }
            let strong_thresh = if fu.src_height().min(fl.src_height()) < 512 {
                4
            } else {
                6
            };
            let strong_win = win.from_peak && win.votes >= strong_thresh;
            let allow_floating = strong_win;
            let primary = evaluate_hypothesis_src(
                fu,
                fl,
                cand.dy,
                cand.dx,
                Some((win.wy, win.wx)),
                Some(cache_entry),
                min_rows,
                cand.forward,
                allow_floating,
                shot_freqs,
                strong_win,
                BarMode::Both,
            );
            if let Some(ref sol) = primary
                && is_better(sol, best.as_ref())
            {
                best_votes = best_votes.max(cand.votes);
                best = Some(sol.clone());
            }

            let ov_h = (fu.src_height() - cand.dy).min(fl.src_height());
            let cut_body_short = detect_top_bottom_bars_cached(
                fu,
                fl,
                cand.dy,
                cand.dx,
                win.wy,
                win.wx,
                Some(cache_entry),
            )
            .is_some_and(|(top_l, _, bot_u, _)| {
                let bot_yl = if bot_u > 0 {
                    fu.src_height()
                        .saturating_sub(bot_u)
                        .saturating_sub(cand.dy)
                        .min(ov_h)
                } else {
                    ov_h
                };
                (top_l > 0 || bot_u > 0) && bot_yl.saturating_sub(top_l) < 12
            });
            if cut_body_short
                || primary
                    .as_ref()
                    .is_some_and(|s| s.verify.match_pixel_rows < 12)
            {
                for mode in [BarMode::KeepUpperFooter, BarMode::KeepLowerHeader] {
                    if let Some(sol) = evaluate_hypothesis_src(
                        fu,
                        fl,
                        cand.dy,
                        cand.dx,
                        Some((win.wy, win.wx)),
                        Some(cache_entry),
                        min_rows,
                        cand.forward,
                        allow_floating,
                        shot_freqs,
                        strong_win,
                        mode,
                    ) {
                        let upgrades_weak = best.as_ref().is_some_and(|b| {
                            b.verify.match_pixel_rows < 12 && sol.verify.match_pixel_rows >= 12
                        });
                        if upgrades_weak || is_better(&sol, best.as_ref()) {
                            best_votes = best_votes.max(cand.votes);
                            best = Some(sol);
                        }
                    }
                }
            }
        }
    }

    best
}

fn effective_mdl(sol: &PairSolution) -> f64 {
    let float_pen = f64::from(u32::try_from(sol.floating_boxes.len()).unwrap_or(u32::MAX)) * 6.0;
    let band_pen = if sol.verify.top_band_box.is_some() || sol.verify.edge_band_rows > 0 {
        20.0 + 0.75 * f64::from(u32::try_from(sol.verify.edge_band_rows).unwrap_or(u32::MAX))
    } else {
        0.0
    };
    sol.verify.mdl_score - float_pen - band_pen
}

fn is_better(cand: &PairSolution, current: Option<&PairSolution>) -> bool {
    let Some(cur) = current else {
        return true;
    };
    let delta = effective_mdl(cand) - effective_mdl(cur);
    if delta.abs() > 1.5 {
        return delta > 0.0;
    }
    let cand_has_chrome = cand.win_shift.is_some();
    let cur_has_chrome = cur.win_shift.is_some();
    if cand_has_chrome != cur_has_chrome {
        return !cand_has_chrome;
    }
    cand.verify
        .match_info_cells
        .cmp(&cur.verify.match_info_cells)
        .then_with(|| cur.dy.cmp(&cand.dy))
        .then_with(|| cur.dx.unsigned_abs().cmp(&cand.dx.unsigned_abs()))
        .is_gt()
}

fn build_win_candidates_src(
    su: &ShotV2,
    fu: PixelRef<'_>,
    sl: &ShotV2,
    fl: PixelRef<'_>,
    peaks: &PeakSet,
    forward: bool,
    top_bdx: Option<i32>,
) -> Vec<WinCand> {
    let min_w = fu.src_width().min(fl.src_width()).div_ceil(2).max(2);
    let min_wx = -i32::try_from(fl.src_width().saturating_sub(min_w)).unwrap_or(i32::MAX);
    let max_wx = i32::try_from(fu.src_width().saturating_sub(min_w)).unwrap_or(i32::MAX);
    let mut cands: Vec<WinCand> = Vec::with_capacity(6);
    let push_win = |out: &mut Vec<WinCand>, wy: i32, wx: i32, from_peak: bool, votes: u32| {
        let wx_plausible = wx.abs() <= 64 || top_bdx.is_some_and(|bdx| (wx - bdx).abs() <= 64);
        if wy.abs() <= MAX_BAR_SHIFT && wx >= min_wx && wx <= max_wx && wx_plausible {
            if let Some(existing) = out.iter_mut().find(|c| c.wy == wy && c.wx == wx) {
                existing.from_peak |= from_peak;
                existing.votes = existing.votes.max(votes);
            } else {
                out.push(WinCand {
                    wy,
                    wx,
                    from_peak,
                    votes,
                });
            }
        }
    };

    for &Peak { dy, dx, votes, .. } in &peaks.window_peaks {
        if votes >= 3 {
            let (wy, wx) = if forward { (dy, dx) } else { (-dy, -dx) };
            push_win(&mut cands, wy, wx, true, votes);
            if cands.len() >= 2 {
                break;
            }
        }
    }

    if let Some(bdx) = top_bdx
        && bdx != 0
    {
        push_win(&mut cands, 0, bdx, false, 0);
    }
    push_win(&mut cands, 0, 0, false, 0);

    // Boundary-step fallbacks for solid bars (3zbf) only when few window peaks exist.
    if let (Some(st_u), Some(st_l)) = (su.top_steps.first(), sl.top_steps.first())
        && max_rgb_diff(
            [st_u.before[0], st_u.before[1], st_u.before[2], 255],
            [st_l.before[0], st_l.before[1], st_l.before[2], 255],
        ) <= 2
    {
        let wy = i32::try_from(st_u.y).unwrap_or(0) - i32::try_from(st_l.y).unwrap_or(0);
        if let Some(bdx) = top_bdx {
            push_win(&mut cands, wy, bdx, false, 0);
        }
        push_win(&mut cands, wy, 0, false, 0);
    }
    cands
}

#[derive(Default)]
pub struct ChromeAnalysis {
    pub body: Option<BodyRegion>,
    pub upper_insets: ChromeInsets,
    pub lower_insets: ChromeInsets,
}

#[derive(Clone)]
struct WinBarCache {
    top_aligned: (Vec<bool>, Vec<bool>),
    top_shifted: Option<(Vec<bool>, Vec<bool>)>,
    bot_aligned: (Vec<bool>, Vec<bool>),
    bot_shifted: Option<(Vec<bool>, Vec<bool>)>,
}

impl WinBarCache {
    fn build(fu: PixelRef<'_>, fl: PixelRef<'_>, wy: i32, wx: i32) -> Self {
        let empty = || (Vec::new(), Vec::new());
        let crisp = fu.src_width().min(fl.src_width()) < 32;
        let max_bar_h = fu.src_height().min(fl.src_height()) / 3;
        let (Some(ax0), Some(bx0)) = (
            usize::try_from(wx.max(0)).ok(),
            usize::try_from((-wx).max(0)).ok(),
        ) else {
            return Self {
                top_aligned: empty(),
                top_shifted: None,
                bot_aligned: empty(),
                bot_shifted: None,
            };
        };
        if ax0 >= fu.src_width() || bx0 >= fl.src_width() {
            return Self {
                top_aligned: empty(),
                top_shifted: None,
                bot_aligned: empty(),
                bot_shifted: None,
            };
        }
        let win_w = (fu.src_width() - ax0).min(fl.src_width() - bx0);
        if win_w < fu.src_width().min(fl.src_width()).div_ceil(2).max(2) {
            return Self {
                top_aligned: empty(),
                top_shifted: None,
                bot_aligned: empty(),
                bot_shifted: None,
            };
        }

        let scan_top = |delta: i32| -> (Vec<bool>, Vec<bool>) {
            let (Some(yl0), Some(yu0)) = (
                usize::try_from((-delta).max(0)).ok(),
                usize::try_from(delta.max(0)).ok(),
            ) else {
                return empty();
            };
            if yl0 >= max_bar_h
                || yu0 >= max_bar_h
                || yu0 >= fu.src_height()
                || yl0 >= fl.src_height()
            {
                return empty();
            }
            let max_k = (max_bar_h - yl0.max(yu0))
                .min(fu.src_height() - yu0)
                .min(fl.src_height() - yl0);
            scan_bar_rows(fu, fl, yu0, yl0, 1, max_k, ax0, bx0, win_w, crisp, true)
        };

        let top_aligned = scan_top(0);
        let top_shifted = if wy == 0 { None } else { Some(scan_top(wy)) };

        let scan_bot = |delta: Option<i32>| -> (Vec<bool>, Vec<bool>) {
            let Some((yu_bot, yl_bot)) = bottom_bar_anchors(fu, fl, delta, max_bar_h) else {
                return empty();
            };
            let off_u = fu.src_height() - 1 - yu_bot;
            let off_l = fl.src_height() - 1 - yl_bot;
            let max_k = (max_bar_h.saturating_sub(off_u.max(off_l)))
                .min(yu_bot + 1)
                .min(yl_bot + 1);
            scan_bar_rows(
                fu, fl, yu_bot, yl_bot, -1, max_k, ax0, bx0, win_w, crisp, false,
            )
        };

        let bot_aligned = scan_bot(None);
        let bot_shifted = if wy == 0 {
            None
        } else {
            Some(scan_bot(Some(wy)))
        };
        Self {
            top_aligned,
            top_shifted,
            bot_aligned,
            bot_shifted,
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn evaluate_hypothesis_src(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    dy: usize,
    dx: i32,
    win_shift: Option<(i32, i32)>,
    win_cache: Option<&WinBarCache>,
    min_rows: usize,
    forward: bool,
    allow_floating: bool,
    shot_freqs: Option<(&[u8], usize, &[u8], usize)>,
    strong_win: bool,
    bar_mode: BarMode,
) -> Option<PairSolution> {
    let ax0 = usize::try_from(dx.max(0)).ok()?;
    let bx0 = usize::try_from((-dx).max(0)).ok()?;
    if dy >= fu.src_height() || ax0 >= fu.src_width() || bx0 >= fl.src_width() {
        return None;
    }
    let ov_h = (fu.src_height() - dy).min(fl.src_height());
    let ov_w = (fu.src_width() - ax0).min(fl.src_width() - bx0);
    let min_w = fu.src_width().min(fl.src_width()).div_ceil(2).max(2);
    if ov_h < 3 || ov_w < min_w {
        return None;
    }

    let crisp = fu.src_width().min(fl.src_width()) < 32;
    let mut analysis = match win_shift {
        None => ChromeAnalysis {
            body: Some(BodyRegion {
                y0: 0,
                y1: ov_h,
                x0: 0,
                x1: ov_w,
            }),
            ..ChromeAnalysis::default()
        },
        Some((wy, wx)) => {
            detect_edge_chrome_src_cached(fu, fl, dy, dx, wy, wx, ov_h, ov_w, win_cache, bar_mode)
        }
    };

    let body = analysis.body?;
    // Net scroll extension check after stripping chrome insets.
    let body_top_in_upper = dy + analysis.lower_insets.top;
    let body_top_in_lower = analysis.lower_insets.top;
    if body_top_in_upper <= analysis.upper_insets.top {
        return None;
    }
    let upper_body_end = fu.src_height().saturating_sub(analysis.upper_insets.bottom);
    let lower_body_end = fl.src_height().saturating_sub(analysis.lower_insets.bottom);
    if dy + lower_body_end <= upper_body_end || body_top_in_upper >= upper_body_end {
        return None;
    }
    if lower_body_end <= body_top_in_lower {
        return None;
    }

    let (grid_rows, grid_cols, _, _) = grid_dims_for_body(body, crisp);
    let empty_mask = vec![false; grid_rows * grid_cols];
    let has_top_bar = analysis.upper_insets.top > 0 || analysis.lower_insets.top > 0;
    let has_bot_bar = analysis.upper_insets.bottom > 0 || analysis.lower_insets.bottom > 0;
    let verify = verify_overlap_with_ctx_src(
        fu,
        fl,
        dy,
        dx,
        body,
        &empty_mask,
        min_rows,
        VerifyCtx {
            win_shift,
            allow_floating_win_chrome: allow_floating,
            shot_freqs,
            has_edge_bars: (has_top_bar, has_bot_bar),
            strong_win,
        },
    )?;

    if verify.detected_left_sidebar_px > 0 {
        let u_left = (ax0 + body.x0 + verify.detected_left_sidebar_px).min(fu.src_width() / 3);
        let l_left = (bx0 + body.x0 + verify.detected_left_sidebar_px).min(fl.src_width() / 3);
        analysis.upper_insets.left = analysis.upper_insets.left.max(u_left);
        analysis.lower_insets.left = analysis.lower_insets.left.max(l_left);
    }
    if verify.detected_right_sidebar_px > 0 {
        let u_trail = fu.src_width().saturating_sub(ax0 + body.x1);
        let l_trail = fl.src_width().saturating_sub(bx0 + body.x1);
        let u_right = (u_trail + verify.detected_right_sidebar_px).min(fu.src_width() / 3);
        let l_right = (l_trail + verify.detected_right_sidebar_px).min(fl.src_width() / 3);
        analysis.upper_insets.right = analysis.upper_insets.right.max(u_right);
        analysis.lower_insets.right = analysis.lower_insets.right.max(l_right);
    }

    let floating_boxes = verify.floating_repair_boxes.clone();
    Some(PairSolution {
        forward,
        dy,
        dx,
        win_shift,
        upper_insets: analysis.upper_insets,
        lower_insets: analysis.lower_insets,
        floating_boxes,
        verify,
    })
}

/// Checks whether two pixels match within noise tolerance (`0` crisp, `2` anti-aliased).
#[inline]
fn px_eq_src(
    a: PixelRef<'_>,
    ay: usize,
    ax: usize,
    b: PixelRef<'_>,
    by: usize,
    bx: usize,
    crisp: bool,
) -> bool {
    a.px_max_diff(ay, ax, &b, by, bx) <= if crisp { 0 } else { 2 }
}

/// Detects fixed top header (with animated sub-hole closure + solid-bar guard),
/// fixed bottom footer, and fixed left/right sidebars (`5w25`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn detect_edge_chrome_src<P: PixelSource>(
    fu: &P,
    fl: &P,
    body_dy: usize,
    body_dx: i32,
    wy: i32,
    wx: i32,
    ov_h: usize,
    ov_w: usize,
) -> ChromeAnalysis {
    detect_edge_chrome_src_cached(
        fu.as_pixel_ref(),
        fl.as_pixel_ref(),
        body_dy,
        body_dx,
        wy,
        wx,
        ov_h,
        ov_w,
        None,
        BarMode::Both,
    )
}

#[allow(clippy::too_many_arguments)]
fn detect_top_bottom_bars_cached(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    body_dy: usize,
    body_dx: i32,
    wy: i32,
    wx: i32,
    win_cache: Option<&WinBarCache>,
) -> Option<(usize, usize, usize, usize)> {
    let crisp = fu.src_width().min(fl.src_width()) < 32;
    let max_bar_h = fu.src_height().min(fl.src_height()) / 3;
    let win_ax0 = usize::try_from(wx.max(0)).ok()?;
    let win_bx0 = usize::try_from((-wx).max(0)).ok()?;
    if win_ax0 >= fu.src_width() || win_bx0 >= fl.src_width() {
        return None;
    }
    let win_w = (fu.src_width() - win_ax0).min(fl.src_width() - win_bx0);
    if win_w < fu.src_width().min(fl.src_width()).div_ceil(2).max(2) {
        return None;
    }
    let top_aligned = detect_edge_bar(
        fu,
        fl,
        body_dy,
        body_dx,
        Some(0),
        win_ax0,
        win_bx0,
        win_w,
        max_bar_h,
        crisp,
        win_cache.map(|c| &c.top_aligned),
        true,
    );
    let (top_l, top_u) = if wy == 0 {
        top_aligned
    } else {
        let top_shifted = detect_edge_bar(
            fu,
            fl,
            body_dy,
            body_dx,
            Some(wy),
            win_ax0,
            win_bx0,
            win_w,
            max_bar_h,
            crisp,
            win_cache.and_then(|c| c.top_shifted.as_ref()),
            true,
        );
        if (top_shifted.0 > 0 || top_shifted.1 > 0)
            && top_shifted.0 + top_shifted.1 >= top_aligned.0 + top_aligned.1
        {
            top_shifted
        } else {
            top_aligned
        }
    };
    let bot_aligned = detect_edge_bar(
        fu,
        fl,
        body_dy,
        body_dx,
        None,
        win_ax0,
        win_bx0,
        win_w,
        max_bar_h,
        crisp,
        win_cache.map(|c| &c.bot_aligned),
        false,
    );
    let (bot_u, bot_l) = if wy == 0 {
        bot_aligned
    } else {
        let bot_shifted = detect_edge_bar(
            fu,
            fl,
            body_dy,
            body_dx,
            Some(wy),
            win_ax0,
            win_bx0,
            win_w,
            max_bar_h,
            crisp,
            win_cache.and_then(|c| c.bot_shifted.as_ref()),
            false,
        );
        if bot_shifted.0 >= bot_aligned.0 {
            bot_shifted
        } else {
            bot_aligned
        }
    };
    Some((top_l, top_u, bot_u, bot_l))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureChromeKind {
    None,
    OneSided,
    BothBars,
}

fn classify_pure_chrome_overlap(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    cand_dy: usize,
    cand_dx: i32,
    win_cands: &[WinCand],
    win_cache: &mut FxHashMap<(i32, i32), WinBarCache>,
) -> PureChromeKind {
    let mut kind = PureChromeKind::None;
    for &win in win_cands {
        let cache_entry = win_cache
            .entry((win.wy, win.wx))
            .or_insert_with(|| WinBarCache::build(fu, fl, win.wy, win.wx));
        let Some((top_l, top_u, bot_u, bot_l)) = detect_top_bottom_bars_cached(
            fu,
            fl,
            cand_dy,
            cand_dx,
            win.wy,
            win.wx,
            Some(cache_entry),
        ) else {
            continue;
        };
        if top_l == 0 && top_u == 0 && bot_u == 0 && bot_l == 0 {
            continue;
        }
        let body_start = (cand_dy + top_l).max(top_u);
        let body_end = (cand_dy + fl.src_height().saturating_sub(bot_l))
            .min(fu.src_height().saturating_sub(bot_u));
        if body_end.saturating_sub(body_start) < 3 {
            let ov_h = (fu.src_height().saturating_sub(cand_dy)).min(fl.src_height());
            if ov_h.saturating_sub(top_l) < 3
                && fu
                    .src_height()
                    .saturating_sub(bot_u)
                    .saturating_sub(cand_dy)
                    < 3
            {
                return PureChromeKind::BothBars;
            }
            kind = PureChromeKind::OneSided;
        }
    }
    kind
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn detect_edge_chrome_src_cached(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    body_dy: usize,
    body_dx: i32,
    wy: i32,
    wx: i32,
    ov_h: usize,
    ov_w: usize,
    win_cache: Option<&WinBarCache>,
    bar_mode: BarMode,
) -> ChromeAnalysis {
    let Some((top_l, top_u, bot_u, bot_l)) =
        detect_top_bottom_bars_cached(fu, fl, body_dy, body_dx, wy, wx, win_cache)
    else {
        return ChromeAnalysis::default();
    };

    let (y0, bot_start_yl, upper_insets, lower_insets) = match bar_mode {
        BarMode::Both => {
            let bot_yl = if bot_u > 0 {
                fu.src_height()
                    .saturating_sub(bot_u)
                    .saturating_sub(body_dy)
                    .min(ov_h)
            } else {
                ov_h
            };
            (
                top_l,
                bot_yl,
                ChromeInsets {
                    top: top_u,
                    bottom: bot_u,
                    left: 0,
                    right: 0,
                },
                ChromeInsets {
                    top: top_l,
                    bottom: bot_l,
                    left: 0,
                    right: 0,
                },
            )
        }
        BarMode::KeepUpperFooter | BarMode::KeepLowerHeader => {
            let ax0 = usize::try_from(body_dx.max(0)).unwrap_or(0);
            let bx0 = usize::try_from((-body_dx).max(0)).unwrap_or(0);
            let crisp = fu.src_width().min(fl.src_width()) < 32
                || ((fu.src_width().min(fl.src_width()) < 96
                    || fu.src_height().min(fl.src_height()) < 16)
                    && fu.raw_row(0).is_some()
                    && fl.raw_row(0).is_some());
            let compact_pair = if crisp {
                None
            } else {
                fu.compact_plane().zip(fl.compact_plane())
            };
            match bar_mode {
                BarMode::KeepUpperFooter => {
                    if bot_u == 0 {
                        return ChromeAnalysis::default();
                    }
                    let upper_cut_yl = fu
                        .src_height()
                        .saturating_sub(bot_u)
                        .saturating_sub(body_dy)
                        .min(ov_h);
                    let mut bot_yl = fl.src_height().saturating_sub(bot_l).min(ov_h);
                    while bot_yl > upper_cut_yl && bot_yl > top_l {
                        if eval_bar_row_src(
                            fu,
                            fl,
                            compact_pair,
                            body_dy + (bot_yl - 1),
                            bot_yl - 1,
                            ax0,
                            bx0,
                            ov_w,
                            crisp,
                            false,
                        )
                        .0
                        {
                            break;
                        }
                        bot_yl -= 1;
                    }
                    let rem_upper_bot = fu.src_height().saturating_sub(body_dy + bot_yl);
                    (
                        top_l,
                        bot_yl,
                        ChromeInsets {
                            top: top_u,
                            bottom: rem_upper_bot,
                            left: 0,
                            right: 0,
                        },
                        ChromeInsets {
                            top: top_l,
                            bottom: bot_l,
                            left: 0,
                            right: 0,
                        },
                    )
                }
                BarMode::KeepLowerHeader => {
                    if top_l == 0 {
                        return ChromeAnalysis::default();
                    }
                    let mut y0 = top_u.saturating_sub(body_dy);
                    while y0 < top_l && y0 < ov_h {
                        if eval_bar_row_src(
                            fu,
                            fl,
                            compact_pair,
                            body_dy + y0,
                            y0,
                            ax0,
                            bx0,
                            ov_w,
                            crisp,
                            true,
                        )
                        .0
                        {
                            break;
                        }
                        y0 += 1;
                    }
                    let bot_yl = if bot_u > 0 {
                        fu.src_height()
                            .saturating_sub(bot_u)
                            .saturating_sub(body_dy)
                            .min(ov_h)
                    } else {
                        ov_h
                    };
                    (
                        y0,
                        bot_yl,
                        ChromeInsets {
                            top: top_u,
                            bottom: bot_u,
                            left: 0,
                            right: 0,
                        },
                        ChromeInsets {
                            top: y0,
                            bottom: bot_l,
                            left: 0,
                            right: 0,
                        },
                    )
                }
                BarMode::Both => unreachable!(),
            }
        }
    };
    if bot_start_yl <= y0 + 2 {
        return ChromeAnalysis::default();
    }

    ChromeAnalysis {
        body: Some(BodyRegion {
            y0,
            y1: bot_start_yl,
            x0: 0,
            x1: ov_w,
        }),
        upper_insets,
        lower_insets,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_bar_row_compact(
    cu: &CompactPlane,
    yu: usize,
    ax0: usize,
    cl: &CompactPlane,
    yl: usize,
    bx0: usize,
    win_w: usize,
    info_from_lower: bool,
) -> (bool, bool) {
    let yu_off = yu * cu.width + ax0;
    let yl_off = yl * cl.width + bx0;
    let yu_row = &cu.y[yu_off..yu_off + win_w];
    let yl_row = &cl.y[yl_off..yl_off + win_w];
    let cu_cc = &cu.cbcr[yu_off..yu_off + win_w];
    let cl_cc = &cl.cbcr[yl_off..yl_off + win_w];

    let (info_y_row, info_cc_row) = if info_from_lower {
        (yl_row, cl_cc)
    } else {
        (yu_row, cu_cc)
    };
    let ref_y = i32::from(info_y_row[0]);
    let ref_cc = info_cc_row[0];

    let compute_info = || -> bool {
        info_y_row.iter().any(|&v| (i32::from(v) - ref_y).abs() > 4)
            || info_cc_row
                .iter()
                .any(|&cc| CompactPlane::cbcr_byte_diff(cc, ref_cc) > 4)
    };

    if yu_row == yl_row && cu_cc == cl_cc {
        return (true, compute_info());
    }

    if win_w >= 64 {
        let mut c_bad = 0usize;
        for off in (0..win_w).step_by(4) {
            let bad = (i32::from(yu_row[off]) - i32::from(yl_row[off])).abs() > 2
                || CompactPlane::cbcr_byte_diff(cu_cc[off], cl_cc[off]) > 2;
            if bad {
                c_bad += 1;
                if c_bad * 100 > win_w {
                    return (false, false);
                }
            }
        }
    }

    let mut n_bad = 0usize;
    let mut info = false;
    for off in 0..win_w {
        let bad = (i32::from(yu_row[off]) - i32::from(yl_row[off])).abs() > 2
            || CompactPlane::cbcr_byte_diff(cu_cc[off], cl_cc[off]) > 2;
        if bad {
            n_bad += 1;
        }
        if !info
            && ((i32::from(info_y_row[off]) - ref_y).abs() > 4
                || CompactPlane::cbcr_byte_diff(info_cc_row[off], ref_cc) > 4)
        {
            info = true;
        }
    }
    (n_bad * 100 <= win_w, info)
}

#[allow(clippy::too_many_arguments)]
fn eval_bar_row_src(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    compact_pair: Option<(&CompactPlane, &CompactPlane)>,
    yu: usize,
    yl: usize,
    ax0: usize,
    bx0: usize,
    win_w: usize,
    crisp: bool,
    info_from_lower: bool,
) -> (bool, bool) {
    if let Some((cu, cl)) = compact_pair {
        return eval_bar_row_compact(cu, yu, ax0, cl, yl, bx0, win_w, info_from_lower);
    }
    let diff_tol = if crisp { 0 } else { 2 };
    let info_tol = if crisp { 0 } else { 4 };
    if let (Some(ru_full), Some(rl_full)) = (fu.raw_row(yu), fl.raw_row(yl)) {
        let ru = &ru_full[ax0..ax0 + win_w];
        let rl = &rl_full[bx0..bx0 + win_w];
        let info_row = if info_from_lower { rl } else { ru };
        let ref_px = info_row[0];
        if ru == rl {
            let info = info_row
                .iter()
                .any(|&p| p != ref_px && max_rgb_diff(p, ref_px) > info_tol);
            return (true, info);
        }
        if !crisp && win_w >= 64 {
            let mut c_bad = 0usize;
            for off in (0..win_w).step_by(4) {
                let pu = ru[off];
                let pl = rl[off];
                if pu != pl && max_rgb_diff(pu, pl) > 2 {
                    c_bad += 1;
                    if c_bad * 100 > win_w {
                        return (false, false);
                    }
                }
            }
        }
        let mut n_bad = 0usize;
        let mut info = false;
        for off in 0..win_w {
            let pu = ru[off];
            let pl = rl[off];
            if pu != pl && max_rgb_diff(pu, pl) > diff_tol {
                n_bad += 1;
            }
            if !info {
                let ip = info_row[off];
                if ip != ref_px && max_rgb_diff(ip, ref_px) > info_tol {
                    info = true;
                }
            }
        }
        let matched = if crisp {
            n_bad == 0
        } else {
            n_bad * 100 <= win_w
        };
        return (matched, info);
    }
    if !crisp && win_w >= 64 {
        let mut c_bad = 0usize;
        for off in (0..win_w).step_by(4) {
            if fu.px_max_diff(yu, ax0 + off, &fl, yl, bx0 + off) > 2 {
                c_bad += 1;
                if c_bad * 100 > win_w {
                    return (false, false);
                }
            }
        }
    }

    let mut n_bad = 0usize;
    let mut info = false;
    for off in 0..win_w {
        if fu.px_max_diff(yu, ax0 + off, &fl, yl, bx0 + off) > diff_tol {
            n_bad += 1;
        }
        if !info {
            let is_i = if info_from_lower {
                fl.px_max_diff(yl, bx0 + off, &fl, yl, bx0) > info_tol
            } else {
                fu.px_max_diff(yu, ax0 + off, &fu, yu, ax0) > info_tol
            };
            if is_i {
                info = true;
            }
        }
    }
    let matched = if crisp {
        n_bad == 0
    } else {
        n_bad * 100 <= win_w
    };
    (matched, info)
}

#[allow(clippy::too_many_arguments)]
fn scan_bar_rows(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    yu_start: usize,
    yl_start: usize,
    step: isize,
    max_k: usize,
    ax0: usize,
    bx0: usize,
    win_w: usize,
    crisp: bool,
    info_from_lower: bool,
) -> (Vec<bool>, Vec<bool>) {
    let mut rows_match = Vec::with_capacity(max_k.min(128));
    let mut rows_info = Vec::with_capacity(max_k.min(128));
    let compact_pair = (!crisp)
        .then(|| fu.compact_plane().zip(fl.compact_plane()))
        .flatten();
    let mut mismatch_run = 0usize;

    for k in 0..max_k {
        let (yu, yl) = if step > 0 {
            (yu_start + k, yl_start + k)
        } else {
            (yu_start - k, yl_start - k)
        };
        let (matched, info) = eval_bar_row_src(
            fu,
            fl,
            compact_pair,
            yu,
            yl,
            ax0,
            bx0,
            win_w,
            crisp,
            info_from_lower,
        );
        rows_match.push(matched);
        rows_info.push(info);
        if matched {
            mismatch_run = 0;
        } else {
            mismatch_run += 1;
            if mismatch_run > 48 {
                break;
            }
        }
    }
    (rows_match, rows_info)
}

fn bottom_bar_anchors(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    wy: Option<i32>,
    max_bar_h: usize,
) -> Option<(usize, usize)> {
    if fu.src_height() == 0 || fl.src_height() == 0 {
        return None;
    }
    match wy {
        None => Some((fu.src_height() - 1, fl.src_height() - 1)),
        Some(delta) => {
            let yu_max = i32::try_from(fu.src_height() - 1).ok()?;
            let yl_max = i32::try_from(fl.src_height() - 1).ok()?;
            let yu_b = yu_max.min(yl_max.saturating_add(delta));
            let yl_b = yu_b.saturating_sub(delta);
            let yu_u = usize::try_from(yu_b).ok()?;
            let yl_u = usize::try_from(yl_b).ok()?;
            if yu_u >= fu.src_height() || yl_u >= fl.src_height() {
                return None;
            }
            let off_u = fu.src_height() - 1 - yu_u;
            let off_l = fl.src_height() - 1 - yl_u;
            if off_u >= max_bar_h || off_l >= max_bar_h {
                return None;
            }
            Some((yu_u, yl_u))
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn detect_edge_bar(
    fu: PixelRef<'_>,
    fl: PixelRef<'_>,
    body_dy: usize,
    body_dx: i32,
    wy: Option<i32>,
    ax0: usize,
    bx0: usize,
    win_w: usize,
    max_bar_h: usize,
    crisp: bool,
    cached: Option<&(Vec<bool>, Vec<bool>)>,
    is_top: bool,
) -> (usize, usize) {
    let (yu_start, yl_start, max_k) = if is_top {
        let delta = wy.unwrap_or(0);
        let yl0 = usize::try_from((-delta).max(0)).unwrap_or(0);
        let yu0 = usize::try_from(delta.max(0)).unwrap_or(0);
        if yl0 >= max_bar_h || yu0 >= max_bar_h || yu0 >= fu.src_height() || yl0 >= fl.src_height()
        {
            return (0, 0);
        }
        let mk = (max_bar_h - yl0.max(yu0))
            .min(fu.src_height() - yu0)
            .min(fl.src_height() - yl0);
        (yu0, yl0, mk)
    } else {
        let Some((yu0, yl0)) = bottom_bar_anchors(fu, fl, wy, max_bar_h) else {
            return (0, 0);
        };
        let off_u = fu.src_height() - 1 - yu0;
        let off_l = fl.src_height() - 1 - yl0;
        let mk = (max_bar_h.saturating_sub(off_u.max(off_l)))
            .min(yu0 + 1)
            .min(yl0 + 1);
        (yu0, yl0, mk)
    };
    if max_k == 0 {
        return (0, 0);
    }

    let mut rows_match = Vec::with_capacity(max_k.min(128));
    let mut rows_info = Vec::with_capacity(max_k.min(128));
    let mut rows_body_diff = Vec::with_capacity(max_k.min(128));
    let mut row_ys: Vec<usize> = Vec::with_capacity(max_k.min(128));

    let bax = usize::try_from(body_dx.max(0)).unwrap_or(0);
    let bbx = usize::try_from((-body_dx).max(0)).unwrap_or(0);
    let bw = (fu.src_width().saturating_sub(bax)).min(fl.src_width().saturating_sub(bbx));
    let mut mismatch_run = 0usize;

    let compact_pair = (!crisp)
        .then(|| fu.compact_plane().zip(fl.compact_plane()))
        .flatten();
    let row_lim = cached.map_or(max_k, |(m, _)| max_k.min(m.len()));

    for k in 0..row_lim {
        let (yu, yl) = if is_top {
            (yu_start + k, yl_start + k)
        } else {
            (yu_start - k, yl_start - k)
        };
        let (matched, info) = if let Some((cm, ci)) = cached {
            (cm[k], ci[k])
        } else {
            eval_bar_row_src(fu, fl, compact_pair, yu, yl, ax0, bx0, win_w, crisp, is_top)
        };
        let bdiff = matched
            && bw > 0
            && if is_top {
                body_dy + yl < fu.src_height()
                    && (0..bw).step_by(4).any(|off| {
                        !px_eq_src(fu, body_dy + yl, bax + off, fl, yl, bbx + off, crisp)
                    })
            } else {
                yu >= body_dy
                    && yu - body_dy < fl.src_height()
                    && (0..bw).step_by(4).any(|off| {
                        !px_eq_src(fu, yu, bax + off, fl, yu - body_dy, bbx + off, crisp)
                    })
            };

        rows_match.push(matched);
        rows_info.push(info);
        rows_body_diff.push(bdiff);
        row_ys.push(if is_top { yl } else { yu });

        if matched {
            mismatch_run = 0;
        } else {
            mismatch_run += 1;
            if mismatch_run > 48 {
                break;
            }
        }
    }

    let (count, has_hole_band) = find_bar_extent(&rows_match, &rows_info, &rows_body_diff);
    if count == 0 || (!is_top && (count > yu_start || count > yl_start)) {
        return (0, 0);
    }

    let (yu_in, yu_out, yl_in, yl_out, ret) = if is_top {
        let yl_end = yl_start + count;
        let yu_end = yu_start + count;
        (
            yu_end - 1,
            yu_end,
            yl_end - 1,
            yl_end,
            (yl_end.min(fl.src_height()), yu_end.min(fu.src_height())),
        )
    } else {
        let yu_last = yu_start + 1 - count;
        let yl_last = yl_start + 1 - count;
        (
            yu_last,
            yu_last - 1,
            yl_last,
            yl_last - 1,
            (fu.src_height() - yu_last, fl.src_height() - yl_last),
        )
    };

    if !has_hole_band && !rows_info[..count].iter().any(|&i| i) {
        if !rows_body_diff[..count].iter().any(|&d| d) {
            return (0, 0);
        }
        let y0 = row_ys[0];
        let has_two_colors = row_ys[1..count].iter().any(|&yr| {
            if is_top {
                fl.px_max_diff(yr, bx0, &fl, y0, bx0) > 3
            } else {
                fu.px_max_diff(yr, ax0, &fu, y0, ax0) > 3
            }
        });
        if !has_two_colors {
            if is_top && (yu_out >= fu.src_height() || yl_out >= fl.src_height()) {
                return (0, 0);
            }
            let u_step =
                (0..win_w).any(|off| fu.px_max_diff(yu_in, ax0 + off, &fu, yu_out, ax0 + off) > 3);
            let l_step =
                (0..win_w).any(|off| fl.px_max_diff(yl_in, bx0 + off, &fl, yl_out, bx0 + off) > 3);
            if !u_step || !l_step {
                return (0, 0);
            }
        }
    }
    ret
}

/// Extends an edge bar through small enclosed animated sub-regions (`z1bd` search
/// placeholder) when `>= 16` rows (including `>= 2` informative rows differing from
/// body scroll) continue cleanly below the hole.
fn find_bar_extent(rows_match: &[bool], rows_info: &[bool], rows_bdiff: &[bool]) -> (usize, bool) {
    let lead = rows_match.iter().take_while(|&&m| m).count();
    let mut end = lead;
    let mut cursor = lead;
    let mut used_hole = false;

    // Allow closing small localized animated holes (up to 48 rows) inside the header band
    // when a solid `>= 24`-row matching chrome run with body disagreement follows.
    while cursor < rows_match.len() {
        let gap_end = (cursor..rows_match.len())
            .take_while(|&y| !rows_match[y])
            .count()
            + cursor;
        let gap = gap_end - cursor;
        if gap == 0 || gap > 48 || gap_end >= rows_match.len() {
            break;
        }
        let next_run = (gap_end..rows_match.len())
            .take_while(|&y| rows_match[y])
            .count();
        let next_info = (gap_end..gap_end + next_run)
            .filter(|&y| rows_info[y])
            .count();
        let next_bdiff = (gap_end..gap_end + next_run)
            .filter(|&y| rows_info[y] && rows_bdiff[y])
            .count();
        if next_run >= 16 && next_info >= 4 && next_bdiff >= 4 {
            end = gap_end + next_run;
            cursor = end;
            used_hole = true;
        } else {
            break;
        }
    }
    (end, used_hole)
}
