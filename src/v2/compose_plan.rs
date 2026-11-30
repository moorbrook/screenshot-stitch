//! 3-phase `BlitRect` composition planner (Base active body -> Reverse-order 2D
//! repairs -> Canonical fixed chrome) with Kani bounds verification.

use crate::v2::chrome::ChromeInsets;
use crate::{Frame, Pixel, png_io};
use anyhow::{Result, ensure};
use rustc_hash::FxHashMap;
use std::ops::Range;

/// One axis-aligned pixel rectangle copied from `frame[src_x..src_x+width, src_y..src_y+height]`
/// onto `canvas[dst_x..dst_x+width, dst_y..dst_y+height]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitRect {
    pub frame: usize,
    pub src_x: usize,
    pub src_y: usize,
    pub dst_x: usize,
    pub dst_y: usize,
    pub width: usize,
    pub height: usize,
}

/// Relative 2D patch copied from the upper frame `order[k]` onto the canvas to
/// repair lower's top-of-overlap chrome, floating chrome islands, or hovered cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairSpec {
    pub src_x: usize,
    pub src_y: usize,
    pub dst_x_rel: usize,
    pub dst_y_rel: usize,
    pub width: usize,
    pub height: usize,
}

/// Directed chain step from frame `order[k]` to `order[k + 1]` in whole-frame coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainLink {
    pub dy: usize,
    pub dx: i64,
    pub repairs: Vec<RepairSpec>,
}

/// Verified painter's list of `BlitRect` transfers and target canvas geometry.
#[derive(Clone, Debug)]
pub struct ComposePlan {
    pub width: usize,
    pub height: usize,
    pub background: Pixel,
    pub blits: Vec<BlitRect>,
    pub phase1_blits: usize,
}

struct ComposePhases {
    width: usize,
    height: usize,
    phase1: Vec<BlitRect>,
    repairs: Vec<BlitRect>,
    header: Option<BlitRect>,
    footer: Option<BlitRect>,
}

/// Computes the 3-phase composition geometry as fixed-slot arrays (one `phase1` entry per frame
/// and one `repairs` entry per input `RepairSpec`) so Kani can verify bounds with constant indices.
#[allow(clippy::too_many_lines)]
fn build_compose_phases(
    sizes: &[(usize, usize)],
    order: &[usize],
    insets: &[ChromeInsets],
    links: &[ChainLink],
) -> std::result::Result<ComposePhases, &'static str> {
    if order.is_empty() || links.len() + 1 != order.len() {
        return Err("invalid chain length for composition");
    }

    let mut fx = 0i64;
    let mut fy = 0usize;
    let mut min_x = 0i64;
    let mut max_right = 0i64;
    let mut max_bot = 0usize;
    let mut pos_x = Vec::with_capacity(order.len());
    let mut pos_y = Vec::with_capacity(order.len());

    for (k, &id) in order.iter().enumerate() {
        let &(w, h) = sizes.get(id).ok_or("frame index out of range")?;
        let ins = insets.get(id).ok_or("insets index out of range")?;
        if w == 0 || h == 0 {
            return Err("zero-sized frame");
        }
        let v_sum = ins
            .top
            .checked_add(ins.bottom)
            .ok_or("vertical inset overflow")?;
        let h_sum = ins
            .left
            .checked_add(ins.right)
            .ok_or("horizontal inset overflow")?;
        if v_sum >= h || h_sum >= w {
            return Err("chrome insets consume entire frame");
        }
        let w_i64 = i64::try_from(w).map_err(|_| "frame width exceeds i64")?;
        let right = fx.checked_add(w_i64).ok_or("canvas horizontal overflow")?;
        if k == 0 {
            min_x = fx;
            max_right = right;
        } else {
            min_x = min_x.min(fx);
            max_right = max_right.max(right);
        }
        let bot = fy.checked_add(h).ok_or("canvas vertical overflow")?;
        max_bot = max_bot.max(bot);
        pos_x.push(fx);
        pos_y.push(fy);

        if let Some(link) = links.get(k) {
            fx = fx.checked_add(link.dx).ok_or("frame dx overflow")?;
            fy = fy.checked_add(link.dy).ok_or("frame dy overflow")?;
        }
    }

    let canvas_w = usize::try_from(max_right.abs_diff(min_x)).map_err(|_| "canvas too wide")?;
    let last_idx = order.len() - 1;
    let last_bot = pos_y[last_idx]
        .checked_add(sizes[order[last_idx]].1)
        .ok_or("last bottom overflow")?;
    if max_bot > last_bot {
        return Err("earlier frame overhangs final frame");
    }
    let canvas_h = max_bot;
    if canvas_w == 0 || canvas_h == 0 {
        return Err("empty canvas");
    }

    let mut x_off = Vec::with_capacity(order.len());
    for (k, &id) in order.iter().enumerate() {
        let (w, h) = sizes[id];
        let x0 = usize::try_from(pos_x[k].abs_diff(min_x)).map_err(|_| "x offset overflow")?;
        if pos_x[k] < min_x || x0.checked_add(w).is_none_or(|r| r > canvas_w) {
            return Err("horizontal placement out of canvas");
        }
        if pos_y[k].checked_add(h).is_none_or(|b| b > canvas_h) {
            return Err("vertical placement out of canvas");
        }
        x_off.push(x0);
    }

    let last = order.len() - 1;
    let mut phase1 = Vec::with_capacity(order.len());

    // Phase 1: Base body strips in content chain order.
    if order.len() == 1 {
        let id = order[0];
        let (w, h) = sizes[id];
        phase1.push(BlitRect {
            frame: id,
            src_x: 0,
            src_y: 0,
            dst_x: x_off[0],
            dst_y: pos_y[0],
            width: w,
            height: h,
        });
        return Ok(ComposePhases {
            width: canvas_w,
            height: canvas_h,
            phase1,
            repairs: Vec::new(),
            header: None,
            footer: None,
        });
    }

    for (k, &id) in order.iter().enumerate() {
        let (w, h) = sizes[id];
        let ins = insets[id];
        let (src_x, blit_w, src_y_start, src_y_end) = if k == 0 {
            let next_id = order[1];
            let next_body_top = pos_y[1]
                .checked_add(insets[next_id].top)
                .ok_or("next body top overflow")?;
            if next_body_top < pos_y[0] {
                return Err("join moves upward before frame start");
            }
            let end_y = next_body_top - pos_y[0];
            if end_y < ins.top || end_y > h {
                return Err("first frame join out of bounds");
            }
            (0usize, w, 0usize, end_y)
        } else if k < last {
            let next_id = order[k + 1];
            let next_body_top = pos_y[k + 1]
                .checked_add(insets[next_id].top)
                .ok_or("next body top overflow")?;
            if next_body_top < pos_y[k] {
                return Err("join moves upward before frame start");
            }
            let end_y = next_body_top - pos_y[k];
            if end_y < ins.top || end_y > h {
                return Err("middle frame join out of bounds");
            }
            (0usize, w, ins.top, end_y)
        } else {
            let end_y = h.checked_sub(ins.bottom).ok_or("bottom inset underflow")?;
            if end_y < ins.top {
                return Err("last frame bottom inset exceeds top");
            }
            (0usize, w, ins.top, end_y)
        };

        let bh = src_y_end - src_y_start;
        let dst_x = x_off[k]
            .checked_add(src_x)
            .ok_or("phase 1 dst_x overflow")?;
        let dst_y = pos_y[k]
            .checked_add(src_y_start)
            .ok_or("phase 1 dst_y overflow")?;
        if dst_x.checked_add(blit_w).is_none_or(|r| r > canvas_w)
            || dst_y.checked_add(bh).is_none_or(|b| b > canvas_h)
        {
            return Err("phase 1 blit outside canvas");
        }
        phase1.push(BlitRect {
            frame: id,
            src_x,
            src_y: src_y_start,
            dst_x,
            dst_y,
            width: blit_w,
            height: bh,
        });
    }

    // Phase 2: Reverse-order 2D transient/chrome repairs from upper onto lower.
    let total_repairs: usize = links.iter().map(|l| l.repairs.len()).sum();
    let mut repairs = Vec::with_capacity(total_repairs);
    for (k, link) in links.iter().enumerate().rev() {
        let id = order[k];
        let (w, h) = sizes[id];
        for &rep in &link.repairs {
            if rep.width == 0 || rep.height == 0 {
                repairs.push(BlitRect {
                    frame: id,
                    src_x: 0,
                    src_y: 0,
                    dst_x: 0,
                    dst_y: 0,
                    width: 0,
                    height: 0,
                });
                continue;
            }
            if rep.src_x.checked_add(rep.width).is_none_or(|r| r > w)
                || rep.src_y.checked_add(rep.height).is_none_or(|b| b > h)
            {
                return Err("repair source outside frame");
            }
            let dst_x = x_off[k]
                .checked_add(rep.dst_x_rel)
                .ok_or("repair dst_x overflow")?;
            let dst_y = pos_y[k]
                .checked_add(rep.dst_y_rel)
                .ok_or("repair dst_y overflow")?;
            if dst_x.checked_add(rep.width).is_none_or(|r| r > canvas_w)
                || dst_y.checked_add(rep.height).is_none_or(|b| b > canvas_h)
            {
                return Err("repair destination outside canvas");
            }
            repairs.push(BlitRect {
                frame: id,
                src_x: rep.src_x,
                src_y: rep.src_y,
                dst_x,
                dst_y,
                width: rep.width,
                height: rep.height,
            });
        }
    }

    // Phase 3: Canonical fixed header from first shot and footer from last shot.
    let first_id = order[0];
    let first_top = insets[first_id].top;
    let header = if first_top > 0 {
        let w0 = sizes[first_id].0;
        if x_off[0].checked_add(w0).is_none_or(|r| r > canvas_w)
            || pos_y[0].checked_add(first_top).is_none_or(|b| b > canvas_h)
        {
            return Err("header outside canvas");
        }
        Some(BlitRect {
            frame: first_id,
            src_x: 0,
            src_y: 0,
            dst_x: x_off[0],
            dst_y: pos_y[0],
            width: w0,
            height: first_top,
        })
    } else {
        None
    };

    let last_id = order[last];
    let last_bot = insets[last_id].bottom;
    let footer = if last_bot > 0 {
        let (wl, hl) = sizes[last_id];
        let src_y = hl.checked_sub(last_bot).ok_or("footer src_y underflow")?;
        let dst_y = pos_y[last]
            .checked_add(src_y)
            .ok_or("footer dst_y overflow")?;
        if x_off[last].checked_add(wl).is_none_or(|r| r > canvas_w)
            || dst_y.checked_add(last_bot).is_none_or(|b| b > canvas_h)
        {
            return Err("footer outside canvas");
        }
        Some(BlitRect {
            frame: last_id,
            src_x: 0,
            src_y,
            dst_x: x_off[last],
            dst_y,
            width: wl,
            height: last_bot,
        })
    } else {
        None
    };

    Ok(ComposePhases {
        width: canvas_w,
        height: canvas_h,
        phase1,
        repairs,
        header,
        footer,
    })
}

/// Builds the 3-phase `BlitRect` painter's list from validated chain geometry.
/// Returns `(canvas_w, canvas_h, blits, phase1_blits)` and a static error string
/// (without `anyhow`) so Kani 0.68 can model-check it.
///
/// # Errors
/// Returns an error if any index, inset, offset, or repair lies outside its frame or canvas.
pub fn build_compose_plan(
    sizes: &[(usize, usize)],
    order: &[usize],
    insets: &[ChromeInsets],
    links: &[ChainLink],
) -> std::result::Result<(usize, usize, Vec<BlitRect>, usize), &'static str> {
    let phases = build_compose_phases(sizes, order, insets, links)?;
    let cap = phases
        .phase1
        .len()
        .checked_add(phases.repairs.len())
        .and_then(|v| v.checked_add(2))
        .ok_or("blit list overflow")?;
    let mut blits = Vec::with_capacity(cap);
    blits.extend(phases.phase1);
    let phase1_blits = blits.len();
    for b in phases.repairs {
        if b.width > 0 && b.height > 0 {
            blits.push(b);
        }
    }
    if let Some(b) = phases.header {
        blits.push(b);
    }
    if let Some(b) = phases.footer {
        blits.push(b);
    }
    Ok((phases.width, phases.height, blits, phase1_blits))
}

/// Checks canvas pixel limits (same bounds as V1 `canvas_size`).
///
/// # Errors
/// Returns an error if the canvas exceeds `png_io::MAX_PIXELS` or 4x placed pixels.
pub fn check_canvas_budget(width: usize, height: usize, placed_pixels: usize) -> Result<usize> {
    let size = width.saturating_mul(height);
    ensure!(
        size <= png_io::MAX_PIXELS,
        "canvas {width}x{height} is over the limit of {} pixels",
        png_io::MAX_PIXELS
    );
    ensure!(
        size <= placed_pixels.saturating_mul(4),
        "canvas {width}x{height} is over 4 times the {placed_pixels} pixels placed on it"
    );
    Ok(size)
}

/// Chooses canvas margin fill colour from left/right body edges of the first frame.
#[must_use]
pub fn background_for_body(frame: &Frame, rows: Range<usize>) -> Pixel {
    let w = frame.width();
    if w == 0 || rows.start >= rows.end || rows.end > frame.height() {
        return frame.row(0)[0];
    }
    let mut counts = FxHashMap::<u32, usize>::default();
    let mut best_px = u32::from_le_bytes(frame.row(rows.start)[0]);
    let mut most = 0usize;
    for y in rows {
        let row = frame.row(y);
        for px in [row[0], row[w - 1]] {
            let key = u32::from_le_bytes(px);
            let c = counts.entry(key).or_insert(0);
            *c += 1;
            if *c > most {
                most = *c;
                best_px = key;
            }
        }
    }
    best_px.to_le_bytes()
}

/// Executes a verified [`ComposePlan`] using copy-only row slices and fallible allocation.
///
/// # Errors
/// Returns an error on out-of-bounds blit, canvas budget violation, or allocation failure.
pub fn compose_blits(frames: &[Frame], plan: &ComposePlan) -> Result<Frame> {
    let placed: usize = plan
        .blits
        .iter()
        .map(|b| b.width.saturating_mul(b.height))
        .fold(0usize, usize::saturating_add)
        .max(
            frames
                .iter()
                .map(|f| f.width().saturating_mul(f.height()))
                .max()
                .unwrap_or(0),
        );
    compose_blits_with_placed(frames, plan, placed)
}

/// Executes a verified [`ComposePlan`] against an explicit placed-pixel budget.
///
/// # Errors
/// Returns an error on out-of-bounds blit, canvas budget violation, or allocation failure.
pub fn compose_blits_with_placed(
    frames: &[Frame],
    plan: &ComposePlan,
    placed: usize,
) -> Result<Frame> {
    let size = check_canvas_budget(plan.width, plan.height, placed)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(size)?;
    pixels.resize(size, plan.background);

    for b in &plan.blits {
        let frame = frames
            .get(b.frame)
            .ok_or_else(|| anyhow::anyhow!("blit frame {} out of range", b.frame))?;
        ensure!(
            b.src_x.saturating_add(b.width) <= frame.width()
                && b.src_y.saturating_add(b.height) <= frame.height(),
            "blit source outside frame"
        );
        ensure!(
            b.dst_x.saturating_add(b.width) <= plan.width
                && b.dst_y.saturating_add(b.height) <= plan.height,
            "blit destination outside canvas"
        );
        for row_off in 0..b.height {
            let src_row = &frame.row(b.src_y + row_off)[b.src_x..b.src_x + b.width];
            let dst_start = (b.dst_y + row_off) * plan.width + b.dst_x;
            pixels[dst_start..dst_start + b.width].copy_from_slice(src_row);
        }
    }

    Frame::new(plan.width, pixels)
}

#[cfg(kani)]
mod proofs {
    use super::{ChainLink, ChromeInsets, RepairSpec, build_compose_phases};

    fn verify_n<const N: usize, const WITH_REPAIRS: bool>() {
        let sizes: [(usize, usize); N] = std::array::from_fn(|_| {
            let (w, h): (usize, usize) = (kani::any(), kani::any());
            kani::assume(w > 0 && h > 0);
            (w, h)
        });
        let insets: [ChromeInsets; N] = std::array::from_fn(|_| ChromeInsets {
            top: kani::any(),
            bottom: kani::any(),
            left: kani::any(),
            right: kani::any(),
        });
        let order: [usize; N] = std::array::from_fn(|i| i);
        let links: Vec<ChainLink> = (0..N.saturating_sub(1))
            .map(|_| ChainLink {
                dy: kani::any(),
                dx: kani::any(),
                repairs: if WITH_REPAIRS {
                    vec![RepairSpec {
                        src_x: kani::any(),
                        src_y: kani::any(),
                        dst_x_rel: kani::any(),
                        dst_y_rel: kani::any(),
                        width: kani::any(),
                        height: kani::any(),
                    }]
                } else {
                    Vec::new()
                },
            })
            .collect();

        if let Ok(phases) = build_compose_phases(&sizes, &order, &insets, &links) {
            let cw = phases.width;
            let ch = phases.height;
            assert!(phases.phase1.len() == N);
            let mut cursor = 0usize;
            for k in 0..N {
                let b = &phases.phase1[k];
                assert!(b.frame == k);
                let (fw, fh) = sizes[k];
                assert!(b.src_x + b.width <= fw);
                assert!(b.src_y + b.height <= fh);
                assert!(b.dst_x + b.width <= cw);
                assert!(b.dst_y + b.height <= ch);
                assert!(b.dst_y == cursor);
                cursor += b.height;
            }
            if WITH_REPAIRS {
                assert!(phases.repairs.len() == N.saturating_sub(1));
                for k in 0..N.saturating_sub(1) {
                    let expected_frame = N - 2 - k;
                    let b = &phases.repairs[k];
                    assert!(b.frame == expected_frame);
                    let (fw, fh) = sizes[expected_frame];
                    assert!(b.src_x + b.width <= fw);
                    assert!(b.src_y + b.height <= fh);
                    assert!(b.dst_x + b.width <= cw);
                    assert!(b.dst_y + b.height <= ch);
                }
            } else {
                assert!(phases.repairs.is_empty());
            }
            if let Some(b) = phases.header {
                assert!(b.frame == 0);
                let (fw, fh) = sizes[0];
                assert!(b.src_x + b.width <= fw);
                assert!(b.src_y + b.height <= fh);
                assert!(b.dst_x + b.width <= cw);
                assert!(b.dst_y + b.height <= ch);
            }
            if let Some(b) = phases.footer {
                assert!(b.frame == N - 1);
                let (fw, fh) = sizes[N - 1];
                assert!(b.src_x + b.width <= fw);
                assert!(b.src_y + b.height <= fh);
                assert!(b.dst_x + b.width <= cw);
                assert!(b.dst_y + b.height <= ch);
                assert!(b.dst_y == cursor);
                cursor += b.height;
            }
            assert!(cursor == ch);
        }
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn compose_plan_1() {
        verify_n::<1, false>();
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn compose_plan_2() {
        verify_n::<2, true>();
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn compose_plan_3() {
        verify_n::<3, false>();
    }
}
