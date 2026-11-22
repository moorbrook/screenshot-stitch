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
    let signatures: Vec<_> = frames.par_iter().map(Signature::new).collect();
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
    let mut x = 0i64;
    let mut y = 0usize;
    let mut left = 0;
    let mut right = 0;
    let mut spans = Vec::new();
    for (i, &id) in order.iter().enumerate() {
        let start = if i == 0 { 0 } else { header };
        let end = if let Some(&next) = order.get(i + 1) {
            header + edges[id][next].dy
        } else {
            frames[id].height()
        };
        left = left.min(x);
        right = right.max(
            x.checked_add(i64::try_from(frames[id].width())?)
                .ok_or_else(|| anyhow::anyhow!("canvas width overflow"))?,
        );
        spans.push((id, x, y, start..end));
        y = y
            .checked_add(end - start)
            .ok_or_else(|| anyhow::anyhow!("canvas height overflow"))?;
        if let Some(&next) = order.get(i + 1) {
            x = x
                .checked_add(edges[id][next].dx)
                .ok_or_else(|| anyhow::anyhow!("canvas offset overflow"))?;
        }
    }
    let width = usize::try_from(right.abs_diff(left))?;
    let placements = spans
        .into_iter()
        .map(|(frame, x, y, rows)| {
            Ok(Placement {
                frame,
                x: usize::try_from(x.abs_diff(left))?,
                y,
                rows,
            })
        })
        .collect::<Result<_>>()?;
    let joins = order.windows(2).map(|w| edges[w[0]][w[1]]).collect();
    let first = &frames[order[0]];
    Ok(Plan {
        joins,
        background: background(first.width(), header..first.height() - footer, |x, y| {
            first.pixel(x, y)
        }),
        width,
        height: y,
        placements,
    })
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

/// # Errors
/// Returns an error if the composed image exceeds available address space.
pub fn compose(frames: &[Frame], plan: &Plan) -> Result<Frame> {
    let size = plan
        .width
        .checked_mul(plan.height)
        .ok_or_else(|| anyhow::anyhow!("canvas too large"))?;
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
