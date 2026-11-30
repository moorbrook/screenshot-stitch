//! V2 per-shot signature: dither-immune horizontal edge codes, 2D winnowed
//! `Anchor64`/`Anchor16` strips for direct `(dy, dx)` voting, edge color steps
//! for solid fixed bars (`3zbf`), and low-RAM `CompactPlane` (`Y8` + packed `Cb4Cr4` + 2-bit edges).

use crate::{Frame, Pixel};
use anyhow::Result;
use rayon::prelude::*;

pub const STRIP_W_64: usize = 64;
pub const WIN_X_64: usize = 64;
pub const WIN_Y_64: usize = 3;

pub const STRIP_W_16: usize = 16;
pub const WIN_X_16: usize = 8;
pub const WIN_Y_16: usize = 2;

const MAX_ANCHOR_FREQ: usize = 64;
const HASH_BASE: u64 = 0x100_0000_01b3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Anchor64 {
    pub hash: u32,
    pub y: u16,
    pub x: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRow {
    pub y: u32,
    pub before: [u8; 3],
    pub after: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct ShotV2 {
    pub width: usize,
    pub height: usize,
    pub anchor_scale: u8,
    pub anchors: Vec<Anchor64>,
    pub top_steps: Vec<StepRow>,
    pub bot_steps: Vec<StepRow>,
    pub content_hash: u64,
    pub cell_freq: Vec<u8>,
    pub cell_cols: usize,
}

/// Low-RAM per-shot pixel representation (~2.25 bytes/px = ~390 MB for 98 PNGs vs 1.4 GB V1):
/// full-res 8-bit luma `y`, full-res packed 4+4-bit `cbcr` (parity-invariant), and 2-bit edge codes.
/// For small frames (`width * height <= 65_536`), keeps `raw_pixels` for bit-exact small-crop checks.
#[derive(Debug)]
pub struct CompactPlane {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub cbcr: Vec<u8>,
    pub edges: Vec<u8>,
    pub raw_pixels: Option<Vec<Pixel>>,
}

/// Combined signature + compact pixel representation for low-RAM multi-shot `scan` and `parts`.
#[derive(Debug)]
pub struct ShotBundle {
    pub shot: ShotV2,
    pub plane: CompactPlane,
}

impl ShotBundle {
    /// Builds `ShotV2` and `CompactPlane` for one input frame.
    ///
    /// # Errors
    /// Returns an error if signature extraction or fallible allocation fails.
    pub fn from_frame(frame: &Frame) -> Result<Self> {
        Ok(Self {
            shot: ShotV2::new(frame)?,
            plane: CompactPlane::from_frame(frame)?,
        })
    }
}

/// Non-owning uniform reference over `Frame` (RGBA) or `CompactPlane` (`YCbCr420`),
/// avoiding multi-instantiation monomorphization across `verify`, `chrome`, and `graph`.
#[derive(Clone, Copy, Debug)]
pub enum PixelRef<'a> {
    Frame(&'a Frame),
    Compact(&'a CompactPlane),
}

/// Uniform zero-cost pixel read interface across `Frame` (RGBA) and `CompactPlane` (`YCbCr420`).
pub trait PixelSource: Sync {
    fn as_pixel_ref(&self) -> PixelRef<'_>;
    fn src_width(&self) -> usize;
    fn src_height(&self) -> usize;
    fn px_approx(&self, y: usize, x: usize) -> Pixel;
    fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32;
    fn px_luma(&self, y: usize, x: usize) -> i32;
    fn px_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> u8;
    fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool;
    fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering;
    fn raw_row(&self, y: usize) -> Option<&[Pixel]>;
    #[inline]
    fn compact_plane(&self) -> Option<&CompactPlane> {
        None
    }
}

impl PixelSource for Frame {
    #[inline]
    fn as_pixel_ref(&self) -> PixelRef<'_> {
        PixelRef::Frame(self)
    }
    #[inline]
    fn src_width(&self) -> usize {
        self.width()
    }
    #[inline]
    fn src_height(&self) -> usize {
        self.height()
    }
    #[inline]
    fn px_approx(&self, y: usize, x: usize) -> Pixel {
        self.row(y)[x]
    }
    #[inline]
    fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32 {
        let a = self.row(ay)[ax];
        let b = other.row(by)[bx];
        if a == b { 0 } else { max_rgb_diff(a, b) }
    }
    #[inline]
    fn px_luma(&self, y: usize, x: usize) -> i32 {
        luma(self.row(y)[x])
    }
    #[inline]
    fn px_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> u8 {
        if x < lag {
            return 0;
        }
        let row = self.row(y);
        let px = row[x];
        let ref_px = row[x - lag];
        if px == ref_px {
            0
        } else {
            edge_code(px, ref_px, crisp)
        }
    }
    #[inline]
    fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool {
        self.row(y) == other.row(oy)
    }
    #[inline]
    fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering {
        self.row(y).cmp(other.row(oy))
    }
    #[inline]
    fn raw_row(&self, y: usize) -> Option<&[Pixel]> {
        Some(self.row(y))
    }
}

impl PixelSource for CompactPlane {
    #[inline]
    fn as_pixel_ref(&self) -> PixelRef<'_> {
        PixelRef::Compact(self)
    }
    #[inline]
    fn src_width(&self) -> usize {
        self.width
    }
    #[inline]
    fn src_height(&self) -> usize {
        self.height
    }
    #[inline]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names
    )]
    fn px_approx(&self, y: usize, x: usize) -> Pixel {
        if let Some(ref raw) = self.raw_pixels {
            return raw[y * self.width + x];
        }
        let idx = y * self.width + x;
        let l = i32::from(self.y[idx]);
        let cc = self.cbcr[idx];
        let cb = i32::from(cc & 0xF0) - 128;
        let cr = i32::from((cc & 0x0F) << 4) - 128;
        let r = (l + ((359 * cr + 128) >> 8)).clamp(0, 255) as u8;
        let g = (l - ((88 * cb + 183 * cr + 128) >> 8)).clamp(0, 255) as u8;
        let b = (l + ((454 * cb + 128) >> 8)).clamp(0, 255) as u8;
        [r, g, b, 255]
    }
    #[inline]
    fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32 {
        if self.raw_pixels.is_some()
            && other.raw_pixels.is_some()
            && let Some(d) = self.raw_max_diff(ay, ax, other, by, bx)
        {
            return d;
        }
        self.compact_max_diff(ay, ax, other, by, bx)
    }
    #[inline]
    fn px_luma(&self, y: usize, x: usize) -> i32 {
        if let Some(ref raw) = self.raw_pixels {
            return luma(raw[y * self.width + x]);
        }
        i32::from(self.y[y * self.width + x]) << 2
    }
    #[inline]
    fn px_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> u8 {
        if self.raw_pixels.is_some()
            && let Some(c) = self.raw_edge_code(y, x, lag, crisp)
        {
            return c;
        }
        if x < lag {
            return 0;
        }
        let step_lag = if crisp { 1 } else { 4 };
        if lag == step_lag {
            let idx = y * self.width + x;
            let c = (self.edges[idx >> 2] >> ((idx & 3) * 2)) & 3;
            match c {
                0 => 0,
                1 => 1,
                2 => 3,
                _ => 5,
            }
        } else {
            let pa = self.px_approx(y, x);
            let pb = self.px_approx(y, x - lag);
            edge_code(pa, pb, crisp)
        }
    }
    #[inline]
    fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool {
        self.width == other.width && self.row_planes(y) == other.row_planes(oy)
    }
    #[inline]
    fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering {
        self.row_planes(y).cmp(&other.row_planes(oy))
    }
    #[inline]
    fn raw_row(&self, y: usize) -> Option<&[Pixel]> {
        self.raw_pixels
            .as_deref()
            .map(|raw| &raw[y * self.width..(y + 1) * self.width])
    }
    #[inline]
    fn compact_plane(&self) -> Option<&CompactPlane> {
        if self.raw_pixels.is_none() {
            Some(self)
        } else {
            None
        }
    }
}

impl CompactPlane {
    #[inline]
    fn row_planes(&self, y: usize) -> (&[u8], &[u8]) {
        let s = y * self.width;
        let e = s + self.width;
        if let Some(ref raw) = self.raw_pixels {
            (bytemuck::cast_slice(&raw[s..e]), &[])
        } else {
            (&self.y[s..e], &self.cbcr[s..e])
        }
    }
}

macro_rules! delegate_pixel_ref {
    ($($fn:ident($($arg:ident: $ty:ty),*) -> $ret:ty);* $(;)?) => {
        $(
            #[inline]
            fn $fn(&self, $($arg: $ty),*) -> $ret {
                match *self {
                    Self::Frame(f) => f.$fn($($arg),*),
                    Self::Compact(c) => c.$fn($($arg),*),
                }
            }
        )*
    };
}

impl PixelSource for PixelRef<'_> {
    #[inline]
    fn as_pixel_ref(&self) -> PixelRef<'_> {
        *self
    }
    delegate_pixel_ref!(
        src_width() -> usize;
        src_height() -> usize;
        px_approx(y: usize, x: usize) -> Pixel;
        px_luma(y: usize, x: usize) -> i32;
        px_edge_code(y: usize, x: usize, lag: usize, crisp: bool) -> u8;
        raw_row(y: usize) -> Option<&[Pixel]>;
    );
    #[inline]
    fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32 {
        match (*self, *other) {
            (Self::Frame(a), Self::Frame(b)) => a.px_max_diff(ay, ax, b, by, bx),
            (Self::Compact(a), Self::Compact(b)) => a.px_max_diff(ay, ax, b, by, bx),
            _ => max_rgb_diff(self.px_approx(ay, ax), other.px_approx(by, bx)),
        }
    }
    #[inline]
    fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool {
        match (*self, *other) {
            (Self::Frame(a), Self::Frame(b)) => a.row_exact_eq(y, b, oy),
            (Self::Compact(a), Self::Compact(b)) => a.row_exact_eq(y, b, oy),
            _ => {
                let w = self.src_width();
                w == other.src_width()
                    && (0..w).all(|x| self.px_approx(y, x) == other.px_approx(oy, x))
            }
        }
    }
    #[inline]
    fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering {
        match (*self, *other) {
            (Self::Frame(a), Self::Frame(b)) => a.row_lex_cmp(y, b, oy),
            (Self::Compact(a), Self::Compact(b)) => a.row_lex_cmp(y, b, oy),
            _ => {
                let w = self.src_width().min(other.src_width());
                for x in 0..w {
                    let ord = self.px_approx(y, x).cmp(&other.px_approx(oy, x));
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                self.src_width().cmp(&other.src_width())
            }
        }
    }
    #[inline]
    fn compact_plane(&self) -> Option<&CompactPlane> {
        match *self {
            Self::Frame(_) => None,
            Self::Compact(c) => c.compact_plane(),
        }
    }
}

#[inline]
pub(crate) fn luma(px: Pixel) -> i32 {
    i32::from(px[0]) + 2 * i32::from(px[1]) + i32::from(px[2])
}

#[inline]
pub(crate) fn max_rgb_diff(a: Pixel, b: Pixel) -> i32 {
    let dr = (i32::from(a[0]) - i32::from(b[0])).abs();
    let dg = (i32::from(a[1]) - i32::from(b[1])).abs();
    let db = (i32::from(a[2]) - i32::from(b[2])).abs();
    dr.max(dg).max(db)
}

#[inline]
pub(crate) fn edge_code(px: Pixel, ref_px: Pixel, crisp: bool) -> u8 {
    let dc = max_rgb_diff(px, ref_px);
    if crisp {
        return u8::from(dc > 0);
    }
    let dl = luma(px) - luma(ref_px);
    if dl > 96 {
        2
    } else if dl > 12 {
        1
    } else if dl < -96 {
        4
    } else if dl < -12 {
        3
    } else if dc > 8 {
        5
    } else {
        0
    }
}

#[inline]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl ShotV2 {
    /// Builds `ShotV2` in a single row-major pass over `frame`.
    /// # Errors
    /// Returns an error on arithmetic conversion overflow or allocation failure.
    pub fn new(frame: &Frame) -> Result<Self> {
        let width = frame.width();
        let height = frame.height();
        let content_hash = compute_content_hash(frame);
        let (top_steps, bot_steps) = detect_edge_steps(frame);

        if width > usize::from(u16::MAX) || height > usize::from(u16::MAX) {
            return Ok(Self {
                width,
                height,
                anchor_scale: 0,
                anchors: Vec::new(),
                top_steps,
                bot_steps,
                content_hash,
                cell_freq: Vec::new(),
                cell_cols: width.div_ceil(16),
            });
        }

        let (anchor_scale, strip_w, win_x, win_y) = if width >= 96 && height >= WIN_Y_64 {
            (64u8, STRIP_W_64, WIN_X_64, WIN_Y_64)
        } else if width >= 24 && height >= WIN_Y_16 {
            (16u8, STRIP_W_16, WIN_X_16, WIN_Y_16)
        } else {
            return Ok(Self {
                width,
                height,
                anchor_scale: 0,
                anchors: Vec::new(),
                top_steps,
                bot_steps,
                content_hash,
                cell_freq: Vec::new(),
                cell_cols: width.div_ceil(16),
            });
        };

        let (anchors, cell_freq, cell_cols) = extract_anchors(frame, strip_w, win_x, win_y)?;
        Ok(Self {
            width,
            height,
            anchor_scale,
            anchors,
            top_steps,
            bot_steps,
            content_hash,
            cell_freq,
            cell_cols,
        })
    }

    #[must_use]
    pub(crate) fn clone_without_cell_freq(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            anchor_scale: self.anchor_scale,
            anchors: self.anchors.clone(),
            top_steps: self.top_steps.clone(),
            bot_steps: self.bot_steps.clone(),
            content_hash: self.content_hash,
            cell_freq: Vec::new(),
            cell_cols: 0,
        }
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation
)]
fn extract_anchors(
    frame: &Frame,
    strip_w: usize,
    win_x_max: usize,
    win_y: usize,
) -> Result<(Vec<Anchor64>, Vec<u8>, usize)> {
    let width = frame.width();
    let height = frame.height();
    let band_h = 256usize;
    let mut anchors = if height >= band_h {
        let n_bands = height.div_ceil(band_h);
        let parts = (0..n_bands)
            .into_par_iter()
            .map(|b| {
                let emit_start = b * band_h;
                let emit_end = ((b + 1) * band_h).min(height);
                extract_anchors_band(frame, strip_w, win_x_max, win_y, emit_start, emit_end)
            })
            .collect::<Result<Vec<_>>>()?;
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total);
        for mut part in parts {
            merged.append(&mut part);
        }
        merged
    } else {
        extract_anchors_band(frame, strip_w, win_x_max, win_y, 0, height)?
    };

    anchors.par_sort_unstable_by_key(|a| (a.hash, a.y, a.x));
    anchors.dedup();
    let (cell_freq, cell_cols) = build_cell_freq(width, height, &anchors, strip_w);
    let mut kept = Vec::with_capacity(anchors.len());
    let mut i = 0;
    while i < anchors.len() {
        let h = anchors[i].hash;
        let mut j = i + 1;
        while j < anchors.len() && anchors[j].hash == h {
            j += 1;
        }
        if j - i <= MAX_ANCHOR_FREQ {
            kept.extend_from_slice(&anchors[i..j]);
        }
        i = j;
    }
    Ok((kept, cell_freq, cell_cols))
}

#[allow(clippy::cast_possible_truncation)]
fn build_cell_freq(
    width: usize,
    height: usize,
    anchors: &[Anchor64],
    strip_w: usize,
) -> (Vec<u8>, usize) {
    let cell_cols = width.div_ceil(16);
    let cell_rows = height.div_ceil(8);
    if cell_cols == 0 || cell_rows == 0 {
        return (Vec::new(), cell_cols);
    }
    let mut cell_freq = vec![u8::MAX; cell_rows * cell_cols];
    let mut i = 0usize;
    while i < anchors.len() {
        let h = anchors[i].hash;
        let mut j = i + 1;
        while j < anchors.len() && anchors[j].hash == h {
            j += 1;
        }
        let mut distinct_y = 1usize;
        for pair in anchors[i..j].windows(2) {
            if pair[0].y != pair[1].y {
                distinct_y += 1;
            }
        }
        let cnt = distinct_y.min(255) as u8;
        for a in &anchors[i..j] {
            let r = usize::from(a.y) / 8;
            if r >= cell_rows {
                continue;
            }
            let c0 = usize::from(a.x) / 16;
            let c1 =
                (usize::from(a.x) + strip_w.saturating_sub(1)).min(width.saturating_sub(1)) / 16;
            let base = r * cell_cols;
            for c in c0..=c1.min(cell_cols - 1) {
                cell_freq[base + c] = cell_freq[base + c].min(cnt);
            }
        }
        i = j;
    }
    for f in &mut cell_freq {
        if *f == u8::MAX {
            *f = 1;
        }
    }
    (cell_freq, cell_cols)
}

#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation
)]
fn extract_anchors_band(
    frame: &Frame,
    strip_w: usize,
    win_x_max: usize,
    win_y: usize,
    emit_start: usize,
    emit_end: usize,
) -> Result<Vec<Anchor64>> {
    let width = frame.width();
    let height = frame.height();
    let crisp = width < 32;
    let step_lag = if crisp { 1 } else { 4 };
    let vert_thresh = if crisp { 0 } else { 2 };

    let n_strips = width - strip_w + 1;
    let win_x = n_strips.min(win_x_max);
    let hmin_len = n_strips - win_x + 1;

    // `pow_strip = HASH_BASE^(strip_w - 1)` so removing `codes[x - 1]` from a
    // `strip_w`-element rolling hash subtracts `out_v * HASH_BASE^(strip_w - 1)`.
    let pow_strip = (0..strip_w - 1).fold(1u64, |acc, _| acc.wrapping_mul(HASH_BASE));

    let mut codes = vec![0u8; width];
    let mut edge_pref = vec![0u32; width + 1];
    let mut vert_pref = vec![0u32; width + 1];
    let mut deque = vec![(0u64, 0u16); n_strips];

    let _ = height;
    let mut hmin_ring: Vec<Vec<(u64, u16, u16)>> = (0..win_y)
        .map(|_| vec![(u64::MAX, 0, 0); hmin_len])
        .collect();
    let mut prev_best = vec![[(u64::MAX, 0u16, 0u16); 2]; hmin_len];
    let mut ring_valid = vec![false; win_y];
    let y_begin = emit_start.saturating_sub(win_y - 1);
    let mut anchors = Vec::with_capacity(((emit_end - emit_start) / 4).max(4) * 8);

    for y in y_begin..emit_end {
        let row = frame.row(y);
        let v_nb = (y > 0).then(|| frame.row(y - 1));

        let mut e_acc = 0u32;
        let mut v_acc = 0u32;
        edge_pref[0] = 0;
        vert_pref[0] = 0;

        for x in 0..width {
            let px = row[x];
            let code = if x >= step_lag {
                let ref_px = row[x - step_lag];
                if px == ref_px {
                    0
                } else {
                    edge_code(px, ref_px, crisp)
                }
            } else {
                0
            };
            codes[x] = code;
            e_acc += u32::from(code != 0);
            edge_pref[x + 1] = e_acc;

            let v_diff =
                v_nb.is_some_and(|nr| nr[x] != px && max_rgb_diff(px, nr[x]) > vert_thresh);
            v_acc += u32::from(v_diff);
            vert_pref[x + 1] = v_acc;
        }

        let ring_slot = y % win_y;
        if e_acc < 2 || v_acc == 0 {
            ring_valid[ring_slot] = false;
        } else {
            ring_valid[ring_slot] = true;
            let mut h = 0u64;
            for &c in &codes[..strip_w] {
                h = h.wrapping_mul(HASH_BASE).wrapping_add(u64::from(c) + 1);
            }
            let cur_hmin = &mut hmin_ring[ring_slot];
            let y16 = u16::try_from(y)?;
            let mut head = 0usize;
            let mut tail = 0usize;
            for x in 0..n_strips {
                if x > 0 {
                    let out_v = u64::from(codes[x - 1]) + 1;
                    let in_v = u64::from(codes[x + strip_w - 1]) + 1;
                    h = h
                        .wrapping_sub(out_v.wrapping_mul(pow_strip))
                        .wrapping_mul(HASH_BASE)
                        .wrapping_add(in_v);
                }
                let e_cnt = edge_pref[x + strip_w] - edge_pref[x];
                let v_cnt = vert_pref[x + strip_w] - vert_pref[x];
                let key = if e_cnt >= 2 && v_cnt >= 1 {
                    mix64(h).min(u64::MAX - 1)
                } else {
                    u64::MAX
                };
                while tail > head && deque[tail - 1].0 > key {
                    tail -= 1;
                }
                let x16 = u16::try_from(x)?;
                deque[tail] = (key, x16);
                tail += 1;
                if usize::from(deque[head].1) + win_x <= x {
                    head += 1;
                }
                if x + 1 >= win_x {
                    let (mk, mx) = deque[head];
                    cur_hmin[x + 1 - win_x] = (mk, y16, mx);
                }
            }
        }

        if y >= emit_start && y + 1 >= win_y && ring_valid.iter().any(|&v| v) {
            let mut prev_emitted = (u64::MAX, 0u16, 0u16);
            let hist_slot = y & 1;
            for wx in 0..hmin_len {
                let mut best = (u64::MAX, 0u16, 0u16);
                for (slot, ring_row) in hmin_ring.iter().enumerate() {
                    if ring_valid[slot] && ring_row[wx] < best {
                        best = ring_row[wx];
                    }
                }
                if best.0 < u64::MAX
                    && best != prev_emitted
                    && best != prev_best[wx][0]
                    && best != prev_best[wx][1]
                {
                    anchors.push(Anchor64 {
                        hash: (best.0 >> 32) as u32,
                        y: best.1,
                        x: best.2,
                    });
                    prev_emitted = best;
                }
                prev_best[wx][hist_slot] = best;
            }
        }
    }

    Ok(anchors)
}

/// Encodes one RGBA pixel into full-resolution 8-bit luma `y` and packed 4+4-bit `cbcr`.
#[inline]
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]
pub fn encode_y_cbcr_pixel(px: Pixel) -> (u8, u8) {
    let r = i32::from(px[0]);
    let g = i32::from(px[1]);
    let b = i32::from(px[2]);
    let l = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255) as u8;
    let cb = (128 + ((-43 * r - 85 * g + 128 * b + 128) >> 8))
        .saturating_add(8)
        .clamp(0, 255) as u8;
    let cr = (128 + ((128 * r - 107 * g - 21 * b + 128) >> 8))
        .saturating_add(8)
        .clamp(0, 255) as u8;
    (l, (cb & 0xF0) | (cr >> 4))
}

impl CompactPlane {
    /// Converts `frame` into full-res Y8 + packed `Cb4Cr4` + 2-bit packed deadzone edge codes.
    /// # Errors
    /// Returns an error if fallible memory reservation fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        clippy::similar_names
    )]
    pub fn from_frame(frame: &Frame) -> Result<Self> {
        let width = frame.width();
        let height = frame.height();
        let n_px = width
            .checked_mul(height)
            .ok_or_else(|| anyhow::anyhow!("plane overflow"))?;
        let n_edge_bytes = n_px.div_ceil(4);

        let mut y_buf = Vec::new();
        y_buf.try_reserve_exact(n_px)?;
        y_buf.resize(n_px, 0u8);

        let mut cbcr_buf = Vec::new();
        cbcr_buf.try_reserve_exact(n_px)?;
        cbcr_buf.resize(n_px, 0x88u8);

        let mut edges = Vec::new();
        edges.try_reserve_exact(n_edge_bytes)?;
        edges.resize(n_edge_bytes, 0u8);

        let crisp = width < 32;
        let step_lag = if crisp { 1 } else { 4 };

        for row_y in 0..height {
            let row = frame.row(row_y);
            let y_off = row_y * width;
            for (x, &px) in row.iter().enumerate() {
                let (l, cbcr) = encode_y_cbcr_pixel(px);
                let idx = y_off + x;
                y_buf[idx] = l;
                cbcr_buf[idx] = cbcr;
                if x >= step_lag {
                    let raw_c = edge_code(px, row[x - step_lag], crisp);
                    let c = match raw_c {
                        0 => 0,
                        1 | 2 => 1,
                        3 | 4 => 2,
                        _ => 3,
                    };
                    edges[idx >> 2] |= c << ((idx & 3) * 2);
                }
            }
        }

        let raw_pixels = if n_px <= 65_536 {
            let mut raw = Vec::new();
            raw.try_reserve_exact(n_px)?;
            for row_y in 0..height {
                raw.extend_from_slice(frame.row(row_y));
            }
            Some(raw)
        } else {
            None
        };

        Ok(Self {
            width,
            height,
            y: y_buf,
            cbcr: cbcr_buf,
            edges,
            raw_pixels,
        })
    }

    /// Packed 4+4-bit `CbCr` difference: `0` on exact bin match, `2` on adjacent-bin boundary
    /// straddle (within noise tolerance), and `(d - 1) * 16` (`>= 16`) on real color shifts.
    #[inline]
    #[must_use]
    pub fn cbcr_byte_diff(a: u8, b: u8) -> i32 {
        if a == b {
            return 0;
        }
        let dcb = (i32::from(a >> 4) - i32::from(b >> 4)).abs();
        let dcr = (i32::from(a & 0x0F) - i32::from(b & 0x0F)).abs();
        let d = dcb.max(dcr);
        if d <= 1 { 2 } else { (d - 1) * 16 }
    }

    /// Maximum Y/Cb/Cr channel difference at `(ay, ax)` vs `(by, bx)` in another `CompactPlane`.
    #[inline]
    #[must_use]
    pub fn compact_max_diff(
        &self,
        ay: usize,
        ax: usize,
        other: &Self,
        by: usize,
        bx: usize,
    ) -> i32 {
        let ai = ay * self.width + ax;
        let bi = by * other.width + bx;
        let dy = (i32::from(self.y[ai]) - i32::from(other.y[bi])).abs();
        dy.max(Self::cbcr_byte_diff(self.cbcr[ai], other.cbcr[bi]))
    }

    /// Returns `true` if any pixel in row `y`, columns `x0..x1` has a nonzero packed 2-bit edge.
    #[inline]
    #[must_use]
    pub fn span_has_edge(&self, y: usize, x0: usize, x1: usize) -> bool {
        if y >= self.height {
            return false;
        }
        let x_end = x1.min(self.width);
        if x0 >= x_end {
            return false;
        }
        let row_off = y * self.width;
        let p0 = row_off + x0;
        let p1 = row_off + x_end;
        let full_start = p0.div_ceil(4);
        let full_end = p1 / 4;
        if full_start < full_end && self.edges[full_start..full_end].iter().any(|&b| b != 0) {
            return true;
        }
        let lead_end = (full_start * 4).min(p1);
        for idx in p0..lead_end {
            if ((self.edges[idx >> 2] >> ((idx & 3) * 2)) & 3) != 0 {
                return true;
            }
        }
        let trail_start = (full_end * 4).max(lead_end);
        for idx in trail_start..p1 {
            if ((self.edges[idx >> 2] >> ((idx & 3) * 2)) & 3) != 0 {
                return true;
            }
        }
        false
    }

    #[cold]
    fn raw_max_diff(
        &self,
        ay: usize,
        ax: usize,
        other: &Self,
        by: usize,
        bx: usize,
    ) -> Option<i32> {
        let ra = self.raw_pixels.as_ref()?;
        let rb = other.raw_pixels.as_ref()?;
        let pa = ra[ay * self.width + ax];
        let pb = rb[by * other.width + bx];
        Some(if pa == pb { 0 } else { max_rgb_diff(pa, pb) })
    }

    #[cold]
    fn raw_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> Option<u8> {
        let raw = self.raw_pixels.as_ref()?;
        if x < lag {
            return Some(0);
        }
        let row = &raw[y * self.width..(y + 1) * self.width];
        let px = row[x];
        let ref_px = row[x - lag];
        Some(if px == ref_px {
            0
        } else {
            edge_code(px, ref_px, crisp)
        })
    }
}

fn compute_content_hash(frame: &Frame) -> u64 {
    let w = frame.width();
    let h = frame.height();
    let step_y = (h / 32).max(1);
    let step_x = (w / 32).max(1);
    let mut acc = ((w as u64) << 32) ^ (h as u64);
    for y in (0..h).step_by(step_y) {
        let row = frame.row(y);
        for x in (0..w).step_by(step_x) {
            let px = row[x];
            let v = u64::from(u32::from_le_bytes(px));
            acc = mix64(acc ^ v);
        }
    }
    acc
}

fn row_interior_span(len: usize) -> (usize, usize) {
    if len >= 16 {
        (len / 8, (len * 7) / 8)
    } else {
        (0, len)
    }
}

fn is_near_uniform_row(row: &[Pixel]) -> Option<[u8; 3]> {
    if row.is_empty() {
        return None;
    }
    let (x0, x1) = row_interior_span(row.len());
    let mid = usize::midpoint(x0, x1);
    let ref_px = row[mid];
    let span = x1 - x0;
    let step = (span / 64).max(1);
    let mut bad = 0usize;
    let mut total = 0usize;
    for x in (x0..x1).step_by(step) {
        total += 1;
        if max_rgb_diff(row[x], ref_px) > 2 {
            bad += 1;
        }
    }
    if bad * 20 <= total {
        Some([ref_px[0], ref_px[1], ref_px[2]])
    } else {
        None
    }
}

fn detect_edge_steps(frame: &Frame) -> (Vec<StepRow>, Vec<StepRow>) {
    let h = frame.height();
    let limit = h / 3;
    let mut top = Vec::new();
    let mut bot = Vec::new();
    if limit == 0 || h < 2 {
        return (top, bot);
    }

    let (x0, x1) = row_interior_span(frame.width());
    let mid = usize::midpoint(x0, x1);
    let step = ((x1 - x0) / 32).max(1);

    let mut prev_u = is_near_uniform_row(frame.row(0));
    for y in 1..=limit.min(h - 1) {
        let row = frame.row(y);
        let cur_u = is_near_uniform_row(row);
        if let Some(before) = prev_u {
            let after_px = cur_u.unwrap_or([row[mid][0], row[mid][1], row[mid][2]]);
            let sample_diff = (x0..x1)
                .step_by(step)
                .any(|x| max_rgb_diff(row[x], [before[0], before[1], before[2], 255]) >= 4);
            if sample_diff && let Ok(y32) = u32::try_from(y) {
                top.push(StepRow {
                    y: y32,
                    before,
                    after: after_px,
                });
                if top.len() >= 8 {
                    break;
                }
            }
        }
        prev_u = cur_u;
    }

    let mut prev_b = is_near_uniform_row(frame.row(h - 1));
    for offset in 1..=limit.min(h - 1) {
        let y = h - 1 - offset;
        let row = frame.row(y);
        let cur_u = is_near_uniform_row(row);
        if let Some(before) = prev_b {
            let after_px = cur_u.unwrap_or([row[mid][0], row[mid][1], row[mid][2]]);
            let sample_diff = (x0..x1)
                .step_by(step)
                .any(|x| max_rgb_diff(row[x], [before[0], before[1], before[2], 255]) >= 4);
            if sample_diff && let Ok(off32) = u32::try_from(offset) {
                bot.push(StepRow {
                    y: off32,
                    before,
                    after: after_px,
                });
                if bot.len() >= 8 {
                    break;
                }
            }
        }
        prev_b = cur_u;
    }

    (top, bot)
}

#[cfg(test)]
#[allow(clippy::similar_names)]
mod tests {
    use super::*;
    use rustc_hash::FxHashMap;

    #[test]
    fn anchor64_and_anchor16_shift_invariant() -> Result<()> {
        let make_rich = |w: usize, h: usize, dy: usize, dx: usize| -> Result<(Frame, Frame)> {
            let cw = w + dx + 8;
            let ch = h + dy + 8;
            let mut canvas = vec![[245u8, 245, 245, 255]; cw * ch];
            for y in 0..ch {
                for x in 0..cw {
                    // Rich non-periodic synthetic text lines with varying contrast per row/col
                    let seed =
                        (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(2_246_822_519)) >> 16;
                    if seed % 7 < 3 && (y % 12) < 9 {
                        canvas[y * cw + x] = [
                            u8::try_from(seed % 210).unwrap_or(0),
                            u8::try_from((seed / 7) % 210).unwrap_or(0),
                            u8::try_from((seed / 49) % 210).unwrap_or(0),
                            255,
                        ];
                    }
                }
            }
            let mut pa = Vec::with_capacity(w * h);
            let mut pb = Vec::with_capacity(w * h);
            for y in 0..h {
                pa.extend_from_slice(&canvas[y * cw..y * cw + w]);
                pb.extend_from_slice(&canvas[(y + dy) * cw + dx..(y + dy) * cw + dx + w]);
            }
            Ok((Frame::new(w, pa)?, Frame::new(w, pb)?))
        };

        // Anchor64 (>= 96 px)
        let (fa64, fb64) = make_rich(240, 120, 17, 13)?;
        let sa64 = ShotV2::new(&fa64)?;
        let sb64 = ShotV2::new(&fb64)?;
        assert_eq!(sa64.anchor_scale, 64);
        assert_ne!(sa64.anchors.len(), 0);
        let mut votes64: FxHashMap<(i32, i32), usize> = FxHashMap::default();
        for pa in &sa64.anchors {
            for pb in &sb64.anchors {
                if pa.hash == pb.hash {
                    *votes64
                        .entry((
                            i32::from(pa.y) - i32::from(pb.y),
                            i32::from(pa.x) - i32::from(pb.x),
                        ))
                        .or_default() += 1;
                }
            }
        }
        assert!(votes64.get(&(17, 13)).copied().unwrap_or(0) >= 10);

        // Anchor16 (24..95 px)
        let (fa16, fb16) = make_rich(48, 80, 11, 5)?;
        let sa16 = ShotV2::new(&fa16)?;
        let sb16 = ShotV2::new(&fb16)?;
        assert_eq!(sa16.anchor_scale, 16);
        assert_ne!(sa16.anchors.len(), 0);
        let mut votes16: FxHashMap<(i32, i32), usize> = FxHashMap::default();
        for pa in &sa16.anchors {
            for pb in &sb16.anchors {
                if pa.hash == pb.hash {
                    *votes16
                        .entry((
                            i32::from(pa.y) - i32::from(pb.y),
                            i32::from(pa.x) - i32::from(pb.x),
                        ))
                        .or_default() += 1;
                }
            }
        }
        assert!(votes16.get(&(11, 5)).copied().unwrap_or(0) >= 5);
        Ok(())
    }

    #[test]
    fn compact_plane_tolerates_dither_and_catches_color_diff() -> Result<()> {
        let mut px_a = vec![[120u8, 130, 140, 255]; 32 * 32];
        let mut px_dither = px_a.clone();
        for (i, p) in px_dither.iter_mut().enumerate() {
            let d = u8::from(i.is_multiple_of(2));
            p[0] += d;
            p[2] -= d;
        }
        px_a[10 * 32 + 10] = [10, 10, 10, 255];
        px_dither[10 * 32 + 10] = [10, 10, 10, 255];

        let mut px_text_diff = px_a.clone();
        px_text_diff[10 * 32 + 10] = [220, 40, 40, 255];

        let fa = CompactPlane::from_frame(&Frame::new(32, px_a)?)?;
        let fb = CompactPlane::from_frame(&Frame::new(32, px_dither)?)?;
        let fc = CompactPlane::from_frame(&Frame::new(32, px_text_diff)?)?;

        assert!(fa.compact_max_diff(5, 5, &fb, 5, 5) <= 2);
        assert!(fa.compact_max_diff(10, 10, &fc, 10, 10) >= 40);

        for row in [0usize, 5, 10] {
            for x0 in 0..=32 {
                for x1 in x0..=32 {
                    let expected = (x0..x1).any(|x| {
                        let idx = row * 32 + x;
                        ((fc.edges[idx >> 2] >> ((idx & 3) * 2)) & 3) != 0
                    });
                    assert_eq!(fc.span_has_edge(row, x0, x1), expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn compact_plane_odd_parity_chroma_matches_and_catches_patch_diff() -> Result<()> {
        let (cw, ch) = (320usize, 320usize);
        let mut canvas = vec![[250u8, 250, 250, 255]; cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                if (x + y * 3) % 7 < 3 && (y % 10) < 7 {
                    canvas[y * cw + x] = [
                        u8::try_from((x * 13 + y * 5) % 240)?,
                        u8::try_from((x * 7 + y * 19) % 220)?,
                        u8::try_from((x * 23 + y * 11) % 240)?,
                        255,
                    ];
                }
            }
        }
        let (w, h) = (280usize, 280usize);
        let (dy, dx) = (13usize, 7usize);
        let crop = |oy: usize, ox: usize| -> Vec<Pixel> {
            let mut out = Vec::with_capacity(w * h);
            for y in 0..h {
                out.extend_from_slice(&canvas[(oy + y) * cw + ox..(oy + y) * cw + ox + w]);
            }
            out
        };
        let px_a = crop(0, 0);
        let px_b = crop(dy, dx);
        let mut px_c = px_b.clone();
        for yy in 40..44 {
            for xx in 60..64 {
                px_c[yy * w + xx] = [20, 220, 40, 255];
            }
        }
        let ca = CompactPlane::from_frame(&Frame::new(w, px_a)?)?;
        let cb = CompactPlane::from_frame(&Frame::new(w, px_b)?)?;
        let cc = CompactPlane::from_frame(&Frame::new(w, px_c)?)?;

        for y in 0..(h - dy) {
            for x in 0..(w - dx) {
                assert_eq!(
                    ca.compact_max_diff(dy + y, dx + x, &cb, y, x),
                    0,
                    "odd-parity identical pixel at ({y}, {x})"
                );
            }
        }
        assert!(ca.compact_max_diff(dy + 41, dx + 61, &cc, 41, 61) > 20);
        Ok(())
    }
}
