//! Content-based placement and composition of scrolling screenshots.
mod bars;
mod matcher;
pub mod png_io;
pub mod prefilter;
pub mod scan;
mod signature;

pub use bars::fixed_bars;
pub use matcher::Edge;
pub use signature::Signature;

use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::ops::Range;

/// Input indices on opposite sides of a failed join.
#[derive(Debug)]
pub struct NoOverlap(pub usize, pub usize);
impl std::fmt::Display for NoOverlap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "no confirmed overlap chain (inputs {} and {})",
            self.0 + 1,
            self.1 + 1
        )
    }
}
impl std::error::Error for NoOverlap {}

pub type Pixel = [u8; 4];

#[derive(Debug)]
pub struct Frame {
    width: usize,
    pixels: Vec<Pixel>,
}

impl Frame {
    /// # Errors
    /// Returns an error for empty or incomplete rows.
    pub fn new(width: usize, pixels: Vec<Pixel>) -> Result<Self> {
        ensure!(
            width > 0 && !pixels.is_empty() && pixels.len().is_multiple_of(width),
            "invalid frame dimensions"
        );
        Ok(Self { width, pixels })
    }
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }
    #[must_use]
    pub fn height(&self) -> usize {
        self.pixels.len() / self.width
    }
    #[must_use]
    pub fn row(&self, y: usize) -> &[Pixel] {
        &self.pixels[y * self.width..(y + 1) * self.width]
    }
}

#[derive(Debug, Clone)]
pub struct Placement {
    pub frame: usize,
    pub x: usize,
    pub y: usize,
    pub rows: Range<usize>,
}

#[derive(Debug, Clone)]
pub struct Plan {
    background: Pixel,
    pub width: usize,
    pub height: usize,
    pub placements: Vec<Placement>,
    /// Rows of an upper shot drawn over the lower shot's chrome, after the
    /// placements.
    pub overlays: Vec<Placement>,
    /// The join between each placement and the next, between their bodies:
    /// the next frame's row `headers[next]` lies on the previous frame's row
    /// `headers[previous] + dy`.
    pub joins: Vec<Edge>,
    /// Fixed header rows of each input frame.
    pub headers: Vec<usize>,
}

/// Finds a complete chain; the error names two input indices at the break.
/// # Errors
/// Refuses disconnected inputs and unrepresentable canvas dimensions.
pub fn plan(frames: &[Frame]) -> Result<Plan> {
    if let [frame] = frames {
        // One frame has nothing to match, so it needs no signature.
        canvas_size(frame.width(), frame.height(), frame.pixels.len())?;
        let pixel = |x, y| u32::from_le_bytes(frame.row(y)[x]);
        return Ok(Plan {
            background: background(frame.width(), 0..frame.height(), pixel),
            width: frame.width(),
            height: frame.height(),
            placements: vec![Placement {
                frame: 0,
                x: 0,
                y: 0,
                rows: 0..frame.height(),
            }],
            overlays: vec![],
            joins: vec![],
            headers: vec![0],
        });
    }
    let signatures = frames
        .par_iter()
        .map(Signature::new)
        .collect::<Result<Vec<_>>>()?;
    plan_signatures(&signatures)
}

/// [`plan`] over signatures, which hold everything the planner reads.
/// # Errors
/// Refuses disconnected inputs and unrepresentable canvas dimensions.
pub fn plan_signatures(frames: &[Signature]) -> Result<Plan> {
    plan_refs(&frames.iter().collect::<Vec<_>>())
}

/// [`plan_signatures`] over borrowed signatures, so a caller can plan any
/// subset of the signatures it holds.
/// # Errors
/// Refuses disconnected inputs and unrepresentable canvas dimensions.
pub fn plan_refs(frames: &[&Signature]) -> Result<Plan> {
    ensure!(!frames.is_empty(), "no input frames");
    let bars = bars::fixed_bars(frames);
    let (order, edges) = matcher::chain(frames, &bars)?;
    let headers: Vec<usize> = bars.iter().map(|&(header, _)| header).collect();
    let sizes: Vec<(usize, usize)> = frames.iter().map(|f| (f.width(), f.height())).collect();
    let joins: Vec<Edge> = order.windows(2).map(|w| edges[w[0]][w[1]]).collect();
    let cuts = order
        .windows(2)
        .zip(&joins)
        .map(|(w, &e)| upper_chrome(frames[w[0]], bars[w[0]], frames[w[1]], bars[w[1]], e))
        .collect::<Result<Vec<_>>>()?;
    let steps: Vec<Step> = order
        .windows(2)
        .zip(joins.iter().zip(&cuts))
        .map(|(w, (e, cut))| Step {
            end: headers[w[0]] + e.dy,
            start: headers[w[1]],
            dx: e.dx,
            cover: cut.clone(),
        })
        .collect();
    let (width, height, placements, overlays) =
        place(&sizes, &order, &steps).map_err(anyhow::Error::msg)?;
    let placed = sizes
        .iter()
        .map(|&(w, h)| w.saturating_mul(h))
        .fold(0usize, usize::saturating_add);
    canvas_size(width, height, placed)?;
    let first = &frames[order[0]];
    let (header, footer) = bars[order[0]];
    Ok(Plan {
        joins,
        background: background(first.width(), header..first.height() - footer, |x, y| {
            first.pixel(x, y)
        }),
        width,
        height,
        placements,
        overlays,
        headers,
    })
}

/// Rows at the top of `below`'s body to draw again from `above`, at the
/// join `e`. Chrome lies near a screen edge: a block of rows that differ
/// between the two shots (rows of one colour that match do not split it)
/// belongs to the shot whose edge it is nearer, and a block at the top of
/// the overlap to the lower shot. Another block in the upper half
/// of the overlap is the lower shot's (a sticky header that changes from
/// shot to shot) and is drawn from the upper shot; a block in the lower
/// half is the upper shot's (a badge or a fade above a footer) and is
/// drawn from the lower shot, as every overlap row is by default.
fn upper_chrome(
    above: &Signature,
    (above_header, above_footer): (usize, usize),
    below: &Signature,
    (below_header, below_footer): (usize, usize),
    e: Edge,
) -> Result<Range<usize>> {
    let above_body = above.height() - above_header - above_footer;
    let below_body = below.height() - below_header - below_footer;
    let overlap = above_body.saturating_sub(e.dy).min(below_body);
    let ax = usize::try_from(e.dx.max(0))?;
    let bx = usize::try_from((-e.dx).max(0))?;
    let width = (above.width() - ax).min(below.width() - bx);
    let (power, ones) = (0..width).fold((1u64, 0u64), |(p, o), _| {
        (
            p.wrapping_mul(signature::BASE),
            o.wrapping_mul(signature::BASE).wrapping_add(1),
        )
    });
    let mut cut: Option<Range<usize>> = None;
    let mut take = |start: usize, end: usize| {
        cut = Some(cut.as_ref().map_or(start, |c| c.start)..end);
    };
    // A block that starts at the top of the overlap touches the lower
    // shot's top: its chrome, wherever the block ends.
    let mut leading = true;
    let mut block: Option<(usize, usize)> = None;
    for j in 0..=overlap {
        let differs = j < overlap && {
            let y = below_header + j;
            let hash = below.segment(y, bx, width, power);
            let equal = hash == above.segment(above_header + e.dy + j, ax, width, power);
            if equal && hash == ones.wrapping_mul(u64::from(below.pixel(bx, y))) {
                // Matching blank rows continue a block, but end the
                // overlap's top before one starts.
                leading = leading && block.is_some();
                continue;
            }
            !equal
        };
        if !differs && j < overlap && leading {
            leading = false;
            if let Some((start, end)) = block.take() {
                take(start, end);
            }
            continue;
        }
        match (differs, block) {
            (true, Some((start, _))) => block = Some((start, j + 1)),
            (true, None) => block = Some((j, j + 1)),
            (false, Some((start, end))) => {
                if start + end < overlap {
                    take(start, end);
                }
                block = None;
            }
            (false, None) => {}
        }
    }
    Ok(cut.unwrap_or(0..0))
}

/// One join of the chain, in frame rows: the upper frame is drawn down to
/// its row `end`, the lower one from its row `start` on, `dx` columns to
/// the right, and the upper frame's rows `end + cover` (rows after `end`)
/// are drawn again over the lower frame's rows `start + cover`.
#[derive(Clone, Debug)]
struct Step {
    end: usize,
    start: usize,
    dx: i64,
    cover: Range<usize>,
}

/// Canvas width, height, placements and overlays for the frames of `sizes`
/// (width, height) taken in `order`, joined by `steps`. The first frame
/// starts at its top and the last ends at its bottom. Overlays come in
/// reverse chain order, so that a higher frame's rows are drawn last.
///
/// Every placement and overlay it returns lies inside the canvas and inside
/// its frame, and the placements tile the canvas height, so [`compose`]
/// indexes in bounds (`proofs::place_fits_the_canvas`). It returns a plain
/// message rather than an anyhow error, whose construction Kani 0.68
/// cannot compile.
#[allow(clippy::type_complexity)]
fn place(
    sizes: &[(usize, usize)],
    order: &[usize],
    steps: &[Step],
) -> std::result::Result<(usize, usize, Vec<Placement>, Vec<Placement>), &'static str> {
    if order.is_empty() || steps.len() + 1 != order.len() {
        return Err("no join between each pair of placed frames");
    }
    let mut x = 0i64;
    let mut y = 0usize;
    let mut left = 0;
    let mut right = 0;
    let mut spans = Vec::with_capacity(order.len());
    for (i, &id) in order.iter().enumerate() {
        let &(width, height) = sizes.get(id).ok_or("frame out of range")?;
        let start = i
            .checked_sub(1)
            .and_then(|p| steps.get(p))
            .map_or(0, |s| s.start);
        let end = steps.get(i).map_or(height, |s| s.end);
        if start > end || end > height {
            return Err("join outside its frame's rows");
        }
        left = left.min(x);
        right = right.max(
            i64::try_from(width)
                .ok()
                .and_then(|w| x.checked_add(w))
                .ok_or("canvas width overflow")?,
        );
        spans.push((id, x, y, start..end));
        y = y.checked_add(end - start).ok_or("canvas height overflow")?;
        if let Some(step) = steps.get(i) {
            x = x.checked_add(step.dx).ok_or("canvas offset overflow")?;
        }
    }
    let mut covers = Vec::with_capacity(steps.len());
    for (i, step) in steps.iter().enumerate().rev() {
        let (id, x, _, _) = spans[i];
        let (_, _, below, _) = spans[i + 1];
        let &(_, height) = sizes.get(id).ok_or("frame out of range")?;
        let shift = |r: usize| step.end.checked_add(r).ok_or("cover overflow");
        let rows = shift(step.cover.start)?..shift(step.cover.end)?;
        let at = below
            .checked_add(step.cover.start)
            .ok_or("cover overflow")?;
        if rows.start > rows.end
            || rows.end > height
            || at.checked_add(rows.len()).is_none_or(|b| b > y)
        {
            return Err("cover outside its frame's rows or the canvas");
        }
        covers.push((id, x, at, rows));
    }
    let width = usize::try_from(right.abs_diff(left)).map_err(|_| "canvas too wide")?;
    let at = |(frame, x, y, rows): (usize, i64, usize, Range<usize>)| {
        Ok(Placement {
            frame,
            x: usize::try_from(x.abs_diff(left)).map_err(|_| "canvas too wide")?,
            y,
            rows,
        })
    };
    let placements = spans
        .into_iter()
        .map(at)
        .collect::<std::result::Result<_, &'static str>>()?;
    let overlays = covers
        .into_iter()
        .map(at)
        .collect::<std::result::Result<_, &'static str>>()?;
    Ok((width, y, placements, overlays))
}

/// The commonest colour on the left and right edges of the scrolling rows
/// (the first such row on a tie), so a coloured fixed bar never fills margins.
fn background(width: usize, rows: Range<usize>, pixel: impl Fn(usize, usize) -> u32) -> Pixel {
    let mut counts = rustc_hash::FxHashMap::default();
    let mut background = pixel(0, rows.start);
    let mut most = 0;
    for row in rows {
        for color in [pixel(0, row), pixel(width - 1, row)] {
            let count = counts.entry(color).or_insert(0usize);
            *count += 1;
            if *count > most {
                most = *count;
                background = color;
            }
        }
    }
    background.to_le_bytes()
}

/// Checks a canvas of `width` x `height` with `placed` pixels drawn on it
/// and returns its size. Most of a canvas is drawn from the frames, so four
/// times their pixels bounds the background a staircase of sideways shifts
/// can add; and a canvas over [`png_io::MAX_PIXELS`] could not be read again.
fn canvas_size(width: usize, height: usize, placed: usize) -> Result<usize> {
    let size = width.saturating_mul(height);
    ensure!(
        size <= png_io::MAX_PIXELS,
        "canvas {width}x{height} is over the limit of {} pixels",
        png_io::MAX_PIXELS
    );
    ensure!(
        size <= placed.saturating_mul(4),
        "canvas {width}x{height} is over 4 times the {placed} pixels placed on it"
    );
    Ok(size)
}

/// # Errors
/// Returns an error if the canvas is over the limits of `canvas_size`, or
/// memory.
pub fn compose(frames: &[Frame], plan: &Plan) -> Result<Frame> {
    let placed = plan
        .placements
        .iter()
        .map(|p| frames[p.frame].pixels.len())
        .fold(0usize, usize::saturating_add);
    let size = canvas_size(plan.width, plan.height, placed)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(size)?;
    pixels.resize(size, plan.background);
    for p in plan.placements.iter().chain(&plan.overlays) {
        let frame = &frames[p.frame];
        for (i, row) in p.rows.clone().enumerate() {
            let start = (p.y + i) * plan.width + p.x;
            pixels[start..start + frame.width].copy_from_slice(frame.row(row));
        }
    }
    Frame::new(plan.width, pixels)
}

#[cfg(test)]
mod tests {
    use super::{canvas_size, png_io::MAX_PIXELS};

    #[test]
    fn canvas_is_capped_at_the_read_limit() {
        assert_eq!(canvas_size(16384, 16384, usize::MAX).ok(), Some(MAX_PIXELS));
        let over = canvas_size(16384, 16385, usize::MAX).map_err(|e| e.to_string());
        assert!(
            over.as_ref()
                .is_err_and(|e| e.contains("16384x16385") && e.contains("limit")),
            "canvas over the read limit accepted: {over:?}"
        );
        let one = super::Frame::new(16384, vec![[0; 4]; MAX_PIXELS + 16384]).ok();
        let planned = one.map(|f| super::plan(&[f]).map(|_| ()).map_err(|e| e.to_string()));
        assert!(
            planned
                .as_ref()
                .is_some_and(|p| p.as_ref().is_err_and(|e| e.contains("limit"))),
            "a single frame over the read limit planned: {planned:?}"
        );
        let wrapped = canvas_size(usize::MAX, 2, usize::MAX).map_err(|e| e.to_string());
        assert!(wrapped.is_err(), "overflowing canvas accepted");
    }
}

#[cfg(kani)]
mod proofs {
    use super::{Step, place};

    /// For N frames of any size, joined in order by any steps (full integer
    /// ranges), `place` either refuses or returns placements that lie
    /// inside their frames and the canvas and cover its height exactly, and
    /// overlays that lie inside their frames and the canvas. The order is fixed, because a symbolic frame count
    /// exhausts CBMC's memory; each frame's size is independently symbolic,
    /// so only the out-of-range-id branch goes unchecked.
    ///
    /// `compose` then indexes in bounds: it allocates `width * height`
    /// (checked) and copies row i of a placement to `(y + i) * width + x`,
    /// `w` wide, so with `y + rows <= height` and `x + w <= width` the last
    /// copy ends at most at `height * width`; overlays are copied the same
    /// way within the same bounds. That step is argued here, not
    /// model-checked: symbolic 64-bit products exhaust CBMC's memory.
    fn place_fits_the_canvas<const N: usize>() {
        let sizes: [(usize, usize); N] = std::array::from_fn(|_| {
            let (w, h): (usize, usize) = (kani::any(), kani::any());
            kani::assume(w > 0 && h > 0);
            (w, h)
        });
        let order: [usize; N] = std::array::from_fn(|i| i);
        let steps: Vec<Step> = (1..N)
            .map(|_| Step {
                end: kani::any(),
                start: kani::any(),
                dx: kani::any(),
                cover: kani::any::<usize>()..kani::any::<usize>(),
            })
            .collect();
        let Ok((width, height, placements, overlays)) = place(&sizes, &order, &steps) else {
            return;
        };
        for p in &overlays {
            let (w, h) = sizes[p.frame];
            assert!(p.rows.end <= h, "cover outside the frame");
            assert!(
                p.x.checked_add(w).is_some_and(|r| r <= width),
                "cover past the canvas width"
            );
            assert!(
                p.y.checked_add(p.rows.len()).is_some_and(|b| b <= height),
                "cover past the canvas height"
            );
        }
        let mut rows = 0usize;
        for p in &placements {
            let (w, h) = sizes[p.frame];
            assert_eq!(p.y, rows, "placement does not start where the last ended");
            assert!(
                p.rows.start <= p.rows.end && p.rows.end <= h,
                "rows outside the frame"
            );
            assert!(
                p.x.checked_add(w).is_some_and(|r| r <= width),
                "past the canvas width"
            );
            assert!(
                p.y.checked_add(p.rows.len()).is_some_and(|b| b <= height),
                "past the canvas height"
            );
            rows += p.rows.len();
        }
        assert_eq!(rows, height, "placements do not tile the canvas height");
        if N == 1 {
            kani::cover!(!placements.is_empty(), "one frame placed");
        } else {
            kani::cover!(placements.iter().any(|p| p.x > 0), "a frame shifted right");
        }
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn place_one_frame() {
        place_fits_the_canvas::<1>();
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn place_two_frames() {
        place_fits_the_canvas::<2>();
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn place_three_frames() {
        place_fits_the_canvas::<3>();
    }
}
