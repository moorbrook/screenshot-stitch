//! Content-based 2D placement and composition of scrolling screenshots.
pub mod png_io;
pub mod scan;
pub mod v2;

use anyhow::{Result, ensure};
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

/// Compact V2 signature and `YCbCr420` pixel representation for folder scanning.
#[derive(Debug)]
pub struct Signature(pub(crate) v2::ShotBundle);

impl Signature {
    /// Extracts the V2 signature and compact pixel plane for `frame`.
    ///
    /// # Errors
    /// Returns an error if signature extraction or fallible allocation fails.
    pub fn new(frame: &Frame) -> Result<Self> {
        Ok(Self(v2::ShotBundle::from_frame(frame)?))
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.0.shot.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.0.shot.height
    }

    /// Verifies that `frame` matches the stored compact signature (used by `--stitch` to catch moved/modified files).
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names
    )]
    pub fn matches_frame(&self, frame: &Frame) -> bool {
        let w = frame.width();
        let h = frame.height();
        if w != self.width() || h != self.height() {
            return false;
        }
        let plane = &self.0.plane;
        if let Some(ref raw) = plane.raw_pixels {
            return (0..h).all(|y| frame.row(y) == &raw[y * w..(y + 1) * w]);
        }
        for row_y in 0..h {
            let row = frame.row(row_y);
            let y_off = row_y * w;
            for (x, &px) in row.iter().enumerate() {
                let (l, cbcr) = v2::sig::encode_y_cbcr_pixel(px);
                if l != plane.y[y_off + x] || cbcr != plane.cbcr[y_off + x] {
                    return false;
                }
            }
        }
        true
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
    pub width: usize,
    pub height: usize,
    pub placements: Vec<Placement>,
    pub order: Vec<usize>,
    pub joins: Vec<v2::V2Join>,
    pub(crate) compose: v2::ComposePlan,
}

/// Converts a [`v2::V2Plan`] into a public [`Plan`], mapping Phase-1 base body strips
/// into canvas-tiling [`Placement`] descriptors.
pub(crate) fn plan_from_v2(v2_plan: v2::V2Plan) -> Plan {
    let n = v2_plan.order.len();
    let last = n.saturating_sub(1);
    let p1 = v2_plan
        .compose
        .phase1_blits
        .min(v2_plan.compose.blits.len());
    let placements: Vec<Placement> = v2_plan.compose.blits[..p1]
        .iter()
        .enumerate()
        .map(|(k, b)| {
            let end_y = if k == last {
                v2_plan.compose.height.saturating_sub(b.dst_y) + b.src_y
            } else {
                b.src_y + b.height
            };
            Placement {
                frame: b.frame,
                x: b.dst_x.saturating_sub(b.src_x),
                y: b.dst_y,
                rows: b.src_y..end_y,
            }
        })
        .collect();
    Plan {
        width: v2_plan.compose.width,
        height: v2_plan.compose.height,
        placements,
        order: v2_plan.order,
        joins: v2_plan.joins,
        compose: v2_plan.compose,
    }
}

/// Finds a complete chain; the error names two input indices at the break.
///
/// # Errors
/// Refuses disconnected inputs and unrepresentable canvas dimensions.
pub fn plan(frames: &[Frame]) -> Result<Plan> {
    v2::plan_v2(frames).map(plan_from_v2)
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

/// Renders the final stitched canvas from `frames` and `plan`.
///
/// # Errors
/// Returns an error if the canvas exceeds [`png_io::MAX_PIXELS`], 4x placed pixels,
/// or out-of-bounds blit geometry.
pub fn compose(frames: &[Frame], plan: &Plan) -> Result<Frame> {
    let placed = plan
        .placements
        .iter()
        .map(|p| frames.get(p.frame).map_or(0, |f| f.pixels.len()))
        .fold(0usize, usize::saturating_add);
    let _ = canvas_size(plan.width, plan.height, placed)?;
    let mut cp = plan.compose.clone();
    cp.width = plan.width;
    cp.height = plan.height;
    v2::compose_plan::compose_blits_with_placed(frames, &cp, placed)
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
