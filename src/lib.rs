//! Content-based placement and composition of scrolling screenshots.
mod matcher;
pub mod png_io;
pub mod prefilter;
pub mod scan;
mod signature;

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

#[derive(Debug)]
pub struct Placement {
    pub frame: usize,
    pub x: usize,
    pub y: usize,
    pub rows: Range<usize>,
}

#[derive(Debug)]
pub struct Plan {
    background: Pixel,
    pub width: usize,
    pub height: usize,
    pub placements: Vec<Placement>,
    /// The join between each placement and the next.
    pub joins: Vec<Edge>,
}

fn fixed_rows(frames: &[&Signature], limit: usize, bottom: bool) -> usize {
    let width = frames.iter().map(|f| f.width()).min().unwrap_or_default();
    let mut ink = false;
    let count = (0..limit)
        .take_while(|&i| {
            let row = |f: &Signature| if bottom { f.height() - 1 - i } else { i };
            let y = row(frames[0]);
            let equal = frames[1..]
                .iter()
                .all(|f| frames[0].same_prefix(y, f, row(f), width));
            ink = ink || (equal && !frames[0].uniform_prefix(y, width));
            equal
        })
        .count();
    // Full rows can be compared directly at equal widths. Across different
    // widths a strip of the scrolling background alone cannot identify a bar.
    let distinct_band = count > 0
        && count < limit
        && frames.iter().all(|f| {
            let (last, next) = if bottom {
                (f.height() - count, f.height() - count - 1)
            } else {
                (count - 1, count)
            };
            f.pixel(0, last) != f.pixel(0, next)
        });
    if ink || distinct_band || frames.iter().all(|f| f.width() == width) {
        count
    } else {
        0
    }
}

/// Rows of fixed header and footer shared by every frame.
pub(crate) fn fixed_header_footer(frames: &[&Signature]) -> (usize, usize) {
    if frames.len() < 2 {
        return (0, 0);
    }
    let min_height = frames.iter().map(|f| f.height()).min().unwrap_or_default();
    let header = fixed_rows(frames, min_height, false);
    (header, fixed_rows(frames, min_height - header, true))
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
            joins: vec![],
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
    let (header, footer) = fixed_header_footer(frames);
    let (order, edges) = matcher::chain(frames, header, footer)?;
    let sizes: Vec<(usize, usize)> = frames.iter().map(|f| (f.width(), f.height())).collect();
    let steps: Vec<(usize, i64)> = order
        .windows(2)
        .map(|w| (edges[w[0]][w[1]].dy, edges[w[0]][w[1]].dx))
        .collect();
    let (width, height, placements) =
        place(&sizes, &order, &steps, header).map_err(anyhow::Error::msg)?;
    let placed = sizes
        .iter()
        .map(|&(w, h)| w.saturating_mul(h))
        .fold(0usize, usize::saturating_add);
    canvas_size(width, height, placed)?;
    let joins = order.windows(2).map(|w| edges[w[0]][w[1]]).collect();
    let first = &frames[order[0]];
    Ok(Plan {
        joins,
        background: background(first.width(), header..first.height() - footer, |x, y| {
            first.pixel(x, y)
        }),
        width,
        height,
        placements,
    })
}

/// Canvas width, height and placements for the frames of `sizes` (width,
/// height) taken in `order`, where `steps[i]` is the (dy, dx) of frame
/// `order[i + 1]` in the scrolling body of `order[i]`. Header rows are kept
/// only from the first frame; each later frame starts below its header, and
/// each frame but the last ends where the next one starts.
///
/// Every placement it returns lies inside the canvas and inside its frame,
/// so [`compose`] indexes in bounds (`proofs::place_fits_the_canvas`). It
/// returns a plain message rather than an anyhow error, whose construction
/// Kani 0.68 cannot compile.
fn place(
    sizes: &[(usize, usize)],
    order: &[usize],
    steps: &[(usize, i64)],
    header: usize,
) -> std::result::Result<(usize, usize, Vec<Placement>), &'static str> {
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
        let start = if i == 0 { 0 } else { header };
        let end = match steps.get(i) {
            Some(&(dy, _)) => header.checked_add(dy),
            None => Some(height),
        }
        .filter(|&end| start <= end && end <= height)
        .ok_or("join outside its frame's rows")?;
        left = left.min(x);
        right = right.max(
            i64::try_from(width)
                .ok()
                .and_then(|w| x.checked_add(w))
                .ok_or("canvas width overflow")?,
        );
        spans.push((id, x, y, start..end));
        y = y.checked_add(end - start).ok_or("canvas height overflow")?;
        if let Some(&(_, dx)) = steps.get(i) {
            x = x.checked_add(dx).ok_or("canvas offset overflow")?;
        }
    }
    let width = usize::try_from(right.abs_diff(left)).map_err(|_| "canvas too wide")?;
    let placements = spans
        .into_iter()
        .map(|(frame, x, y, rows)| {
            Ok(Placement {
                frame,
                x: usize::try_from(x.abs_diff(left)).map_err(|_| "canvas too wide")?,
                y,
                rows,
            })
        })
        .collect::<std::result::Result<_, &'static str>>()?;
    Ok((width, y, placements))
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
    for p in &plan.placements {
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
    use super::place;

    /// For N frames of any size, joined in order by any (dy, dx), with any
    /// header (full integer ranges), `place` either refuses or returns
    /// placements that lie inside their frames and the canvas and cover its
    /// height exactly. The order is fixed, because a symbolic frame count
    /// exhausts CBMC's memory; each frame's size is independently symbolic,
    /// so only the out-of-range-id branch goes unchecked.
    ///
    /// `compose` then indexes in bounds: it allocates `width * height`
    /// (checked) and copies row i of a placement to `(y + i) * width + x`,
    /// `w` wide, so with `y + rows <= height` and `x + w <= width` the last
    /// copy ends at most at `height * width`. That step is argued here, not
    /// model-checked: symbolic 64-bit products exhaust CBMC's memory.
    fn place_fits_the_canvas<const N: usize>() {
        let sizes: [(usize, usize); N] = std::array::from_fn(|_| {
            let (w, h): (usize, usize) = (kani::any(), kani::any());
            kani::assume(w > 0 && h > 0);
            (w, h)
        });
        let order: [usize; N] = std::array::from_fn(|i| i);
        let steps: Vec<(usize, i64)> = (1..N).map(|_| (kani::any(), kani::any())).collect();
        let header: usize = kani::any();
        let Ok((width, height, placements)) = place(&sizes, &order, &steps, header) else {
            return;
        };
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
