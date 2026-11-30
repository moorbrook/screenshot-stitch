//! A synthetic scrolling page cut into overlapping shots, and the image a
//! correct stitch of those shots must produce.
#![allow(dead_code, clippy::all, clippy::pedantic)]
use screenshot_stitch::{Frame, Pixel};

pub const BG: Pixel = [250, 250, 250, 255];

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

pub type Rows = Vec<Vec<Pixel>>;

pub fn page(rng: &mut Rng, width: usize, height: usize) -> Rows {
    (0..height)
        .map(|_| {
            let mut row = vec![BG; width];
            if rng.below(6) > 0 {
                let mut x = 6 + rng.below(30);
                while x + 12 < width {
                    let shade = (rng.below(4) * 60) as u8;
                    let len = 2 + rng.below(9);
                    row[x..x + len].fill([shade, 7, 30, 255]);
                    x += len + 1 + rng.below(25);
                }
            }
            row
        })
        .collect()
}

pub fn bar(kind: u8, k: usize, width: usize) -> Vec<Pixel> {
    (0..width).map(|c| [kind, k as u8 * 17, (c * 7 % 251) as u8, 255]).collect()
}

#[derive(Clone, Debug)]
pub struct Cut {
    pub x: usize,
    pub w: usize,
    pub y: usize,
    pub h: usize,
}

#[derive(Debug)]
pub struct Case {
    pub seed: u64,
    pub page_width: usize,
    pub header: usize,
    pub footer: usize,
    /// In scroll order.
    pub cuts: Vec<Cut>,
    /// Input position of each cut.
    pub order: Vec<usize>,
}

pub fn case(bytes: &[u8]) -> Case {
    let mut b = bytes.iter().copied().chain(std::iter::repeat(0));
    let mut byte = || usize::from(b.next().unwrap_or(0));
    let seed = (0..8).fold(0u64, |s, _| (s << 8) | byte() as u64) | 1;
    // One case in two is wide enough for the prefilter (narrow frame >= 382).
    let page_width = if byte() % 2 == 0 { 80 + byte() * 220 / 256 } else { 400 + byte() * 500 / 256 };
    let n = 2 + byte() % 4;
    let header = byte() % 4;
    let footer = byte() % 4;
    let mut cuts: Vec<Cut> = Vec::new();
    for i in 0..n {
        let w = 40 + byte() * (page_width - 40) / 255;
        let x = byte() * (page_width - w) / 255;
        let mut h = 6 + byte() * 114 / 255;
        let y = match cuts.last() {
            None => 0,
            Some(prev) => {
                let y = prev.y + 1 + byte() * prev.h / 255;
                if y + h <= prev.y + prev.h {
                    h = prev.y + prev.h + 1 - y;
                }
                y
            }
        };
        let _ = i;
        cuts.push(Cut { x, w, y, h });
    }
    // Fisher-Yates from the input bytes.
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, byte() % (i + 1));
    }
    Case { seed, page_width, header, footer, cuts, order }
}

pub fn page_of(c: &Case) -> Rows {
    let height = c.cuts.iter().map(|k| k.y + k.h).max().unwrap_or(0);
    page(&mut Rng(c.seed), c.page_width, height)
}

pub fn shot(c: &Case, page: &Rows, k: &Cut) -> Frame {
    let mut px = Vec::new();
    for i in 0..c.header {
        px.extend(bar(201, i, k.w));
    }
    for row in &page[k.y..k.y + k.h] {
        px.extend_from_slice(&row[k.x..k.x + k.w]);
    }
    for i in 0..c.footer {
        px.extend(bar(202, i, k.w));
    }
    Frame::new(k.w, px).expect("frame")
}

/// Frames in input (shuffled) order.
pub fn frames(c: &Case, page: &Rows) -> Vec<Frame> {
    let mut slots: Vec<Option<Frame>> = (0..c.cuts.len()).map(|_| None).collect();
    for (k, &pos) in c.cuts.iter().zip(&c.order) {
        slots[pos] = Some(shot(c, page, k));
    }
    slots.into_iter().map(|f| f.expect("slot")).collect()
}

fn uniform(r: &[Pixel]) -> bool {
    r.iter().all(|p| *p == r[0])
}

/// A body row that every shot shows at the same screen row, over the
/// columns they share at the left: fixed-bar detection may take it, and
/// the rows beyond it that also agree, for a bar, which shrinks the
/// evidence left at the joins.
pub fn accidental_bar(c: &Case, page: &Rows) -> Option<String> {
    let w = c.cuts.iter().map(|k| k.w).min()?;
    let agree = |row: &dyn Fn(&Cut) -> usize| {
        let first = &c.cuts[0];
        c.cuts
            .iter()
            .all(|k| page[row(k)][k.x..k.x + w] == page[row(first)][first.x..first.x + w])
    };
    if agree(&|k| k.y) {
        return Some("every shot's first body row agrees".into());
    }
    if agree(&|k| k.y + k.h - 1) {
        return Some("every shot's last body row agrees".into());
    }
    None
}

/// Verify a selected strip directly from the frame pixels. Each frame shows
/// rows ending at the same inner edge, measured against a longest view.
fn shared_strip(frames: &[Frame], heights: &[usize], bottom: bool) -> bool {
    if frames
        .iter()
        .zip(heights)
        .any(|(f, &h)| h == 0 || h > f.height() / 3)
    {
        return false;
    }
    let longest = *heights.iter().max().expect("frames");
    heights
        .iter()
        .enumerate()
        .filter(|&(_, &h)| h == longest)
        .any(|(r, _)| {
            let reference = &frames[r];
            let mut previous_colours = Vec::new();
            let mut ink = false;
            for (i, frame) in frames.iter().enumerate().filter(|(i, _)| *i != r) {
                let h = heights[i];
                if longest - h > 64 {
                    return false;
                }
                let min_w = frame.width().min(reference.width()).div_ceil(2).max(2);
                let left = (frame.width() - min_w) as isize;
                let right = (reference.width() - min_w) as isize;
                let mut matched = false;
                let mut colours = Vec::new();
                for dx in -left..=right {
                    let x = (-dx).max(0) as usize;
                    let rx = dx.max(0) as usize;
                    let w = (frame.width() - x).min(reference.width() - rx);
                    let row = |f: &Frame, k| if bottom { f.height() - 1 - k } else { k };
                    if !(0..h).all(|k| {
                        frame.row(row(frame, k))[x..x + w]
                            == reference.row(row(reference, longest - h + k))[rx..rx + w]
                    }) {
                        continue;
                    }
                    matched = true;
                    let colour = frame.row(row(frame, 0))[x];
                    ink |= previous_colours.iter().any(|&p| p != colour);
                    for k in 0..h {
                        let pixels = &frame.row(row(frame, k))[x..x + w];
                        ink |= !uniform(pixels) || pixels[0] != colour;
                    }
                    if !colours.contains(&colour) {
                        colours.push(colour);
                    }
                    if ink {
                        break;
                    }
                }
                previous_colours.extend(colours);
                if !matched {
                    return false;
                }
            }
            ink
        })
}

/// Body rows consumed by shared aligned top/bottom fixed bars, in true scroll order.
pub fn shifted_bodies(c: &Case, frames: &[Frame]) -> Option<Vec<Cut>> {
    let min_h = frames.iter().map(Frame::height).min().unwrap_or(0) / 3;
    let min_w = frames.iter().map(Frame::width).min().unwrap_or(0);
    if frames.is_empty() || min_h == 0 || min_w == 0 {
        return None;
    }
    let f0 = &frames[0];
    let top_shared = (0..min_h)
        .take_while(|&r| {
            let row0 = &f0.row(r)[..min_w];
            frames[1..].iter().all(|f| &f.row(r)[..min_w] == row0)
        })
        .count();
    let bot_shared = (0..min_h)
        .take_while(|&k| {
            let r0 = f0.height() - 1 - k;
            let row0 = &f0.row(r0)[..min_w];
            frames[1..]
                .iter()
                .all(|f| &f.row(f.height() - 1 - k)[..min_w] == row0)
        })
        .count();
    let bars = vec![(top_shared, bot_shared); frames.len()];
    for (bottom, actual) in [(false, c.header), (true, c.footer)] {
        let heights: Vec<_> = bars.iter().map(|&(h, f)| if bottom { f } else { h }).collect();
        if heights.iter().any(|&h| h > actual) && !shared_strip(frames, &heights, bottom) {
            return None;
        }
    }
    let bodies: Vec<_> = c
        .cuts
        .iter()
        .zip(&c.order)
        .map(|(cut, &input)| {
            let (top, bottom) = bars[input];
            let head = top.saturating_sub(c.header);
            let foot = bottom.saturating_sub(c.footer);
            Cut {
                y: cut.y + head,
                h: cut.h.saturating_sub(head + foot),
                ..*cut
            }
        })
        .collect();
    bodies
        .iter()
        .zip(&c.cuts)
        .any(|(body, cut)| body.h < cut.h)
        .then_some(bodies)
}

/// Check the true joins again after a detected strip takes generated body rows.
pub fn shifted_bar_shortfall(bodies: &[Cut], page: &Rows) -> Option<String> {
    if bodies.iter().any(|k| k.h == 0)
        || bodies
            .windows(2)
            .any(|p| p[0].y >= p[1].y || p[0].y + p[0].h >= p[1].y + p[1].h)
    {
        return Some("shifted bar removes a body's extension".into());
    }
    overlap_shortfall(bodies, page, 3)
}

/// Why scan may leave a shot out of every report list, if it may: a
/// consecutive pair short of scan's join floor, as for the stitch overlap checks.
pub fn scan_may_omit(c: &Case, page: &Rows) -> Option<String> {
    shortfall(c, page, screenshot_stitch::scan::JOIN_FLOOR)
}

/// The size of the true canvas: the union box of the cuts, with the header
/// and footer once.
pub fn canvas(c: &Case) -> (usize, usize) {
    let left = c.cuts.iter().map(|k| k.x).min().unwrap_or(0);
    let right = c.cuts.iter().map(|k| k.x + k.w).max().unwrap_or(0);
    let (first, last) = (&c.cuts[0], &c.cuts[c.cuts.len() - 1]);
    (right - left, c.header + last.y + last.h - first.y + c.footer)
}

pub fn shortfall(c: &Case, page: &Rows, floor: usize) -> Option<String> {
    let (width, height) = canvas(c);
    let placed: usize = c.cuts.iter().map(|k| k.w * (c.header + k.h + c.footer)).sum();
    if width * height > screenshot_stitch::png_io::MAX_PIXELS || width * height > 4 * placed {
        return Some(format!("canvas {width}x{height} for {placed} placed pixels"));
    }
    overlap_shortfall(&c.cuts, page, floor)
}

fn overlap_shortfall(cuts: &[Cut], page: &Rows, floor: usize) -> Option<String> {
    for (i, p) in cuts.windows(2).enumerate() {
        let (a, b) = (&p[0], &p[1]);
        let lo = a.x.max(b.x);
        let hi = (a.x + a.w).min(b.x + b.w);
        let narrow = a.w.min(b.w);
        if hi <= lo || hi - lo < narrow.div_ceil(2).max(2) {
            return Some(format!("pair {i}: shared columns {}", hi.saturating_sub(lo)));
        }
        let win = |r: usize| &page[r][lo..hi];
        // Informative within one frame's body: not uniform, and not equal
        // to a neighbour inside that frame.
        let inf = |k: &Cut, r: usize| {
            !uniform(win(r))
                && (r == k.y || win(r - 1) != win(r))
                && (r + 1 == k.y + k.h || win(r + 1) != win(r))
        };
        let rows = b.y..a.y + a.h;
        let in_a = rows.clone().filter(|&r| inf(a, r)).count();
        let in_b = rows.clone().filter(|&r| inf(b, r)).count();
        let matched = rows.filter(|&r| inf(a, r) && inf(b, r)).count();
        if matched < floor || matched * 5 < in_a.max(in_b) * 4 {
            return Some(format!("pair {i}: {matched} matched of {in_a}/{in_b} informative"));
        }
    }
    None
}

/// The documented result: header from the first shot, each page row from
/// the lowest-starting shot that holds it, footer from the last shot, and
/// the first shot's edge background elsewhere.
fn expected(c: &Case, page: &Rows, bodies: &[Cut]) -> (usize, Vec<Vec<Pixel>>) {
    let left = c.cuts.iter().map(|k| k.x).min().unwrap_or(0);
    let (width, _) = canvas(c);
    let first = &c.cuts[0];
    let last = &c.cuts[c.cuts.len() - 1];
    // Commonest left/right edge colour of the first shot's body rows.
    let mut counts: Vec<(Pixel, usize)> = Vec::new();
    let mut bg = page[first.y][first.x];
    let mut most = 0;
    for r in bodies[0].y..bodies[0].y + bodies[0].h {
        for color in [page[r][first.x], page[r][first.x + first.w - 1]] {
            let n = match counts.iter_mut().find(|(p, _)| *p == color) {
                Some(e) => {
                    e.1 += 1;
                    e.1
                }
                None => {
                    counts.push((color, 1));
                    1
                }
            };
            if n > most {
                most = n;
                bg = color;
            }
        }
    }
    let mut out = Vec::new();
    let put = |row: &[Pixel], x: usize| {
        let mut full = vec![bg; width];
        full[x - left..x - left + row.len()].copy_from_slice(row);
        full
    };
    for i in 0..c.header {
        out.push(put(&bar(201, i, first.w), first.x));
    }
    for r in first.y..last.y + last.h {
        let k = bodies.iter().rev().find(|k| k.y <= r).unwrap_or(first);
        out.push(put(&page[r][k.x..k.x + k.w], k.x));
    }
    for i in 0..c.footer {
        out.push(put(&bar(202, i, last.w), last.x));
    }
    (width, out)
}

/// Compare the whole canvas, including margins, at the generated scroll positions.
pub fn check_image(c: &Case, page: &Rows, frames: &[Frame], img: &Frame) {
    let bodies = shifted_bodies(c, frames);
    let (width, rows) = expected(c, page, bodies.as_deref().unwrap_or(&c.cuts));
    assert_eq!((img.width(), img.height()), (width, rows.len()), "canvas size: {c:?}");
    for (y, row) in rows.iter().enumerate() {
        assert!(img.row(y) == row.as_slice(),
            "row {y} differs from the generated page at the verified fixed-bar seams: {c:?}");
    }
}

/// Whether this case gets a repeated passage ([`repeat_passage`]): one in
/// two of those whose last two cuts overlap (a cut can start below the one
/// above). Such a case lengthens its last cut, before the page is built, so
/// that the passage has room.
pub fn repeats(c: &Case) -> bool {
    let n = c.cuts.len();
    n >= 2
        && c.cuts[n - 2].y + c.cuts[n - 2].h > c.cuts[n - 1].y
        && Rng(c.seed ^ 0x9e37_79b9_7f4a_7c15).below(2) == 0
}

/// Whether the repeated passage goes at the top edge rather than the
/// bottom: a high bit of its own output, since the low bit of the first
/// output repeats the one [`repeats`] drew.
fn at_top(c: &Case) -> bool {
    (Rng(c.seed ^ 0x51ed_270b_27d4_eb2f).next() >> 40) & 1 == 0
}

/// Makes room for the repeated passage in the last two cuts. At the top,
/// the copy of the upper shot's first rows over the overlap must not
/// overlap its source, so the last cut starts at least half the upper cut
/// down. Either way the last cut is lengthened to extend below the one
/// above by more than their overlap, which leaves room at the bottom and a
/// row beside the copy that only the last shot shows. The last cut has no
/// cut below it, so the cuts stay in order.
pub fn make_room(c: &mut Case) {
    let n = c.cuts.len();
    let top = at_top(c);
    let (a, b) = (c.cuts[n - 2].clone(), &mut c.cuts[n - 1]);
    if top {
        b.y = b.y.max(a.y + a.h.div_ceil(2));
    }
    let overlap = a.y + a.h - b.y;
    b.h = b.h.max(a.y + a.h - b.y + overlap + 1);
}

/// Makes the last two shots show the same passage at the same screen rows
/// and columns of one edge, so that a pairwise comparison takes it for a
/// fixed bar covering their whole overlap (kata 74p2): at the bottom, the
/// overlap copied to the lower shot's last rows; at the top, when the
/// scroll step leaves room, the upper shot's first rows copied over the
/// overlap. The copy never overlaps its source, and columns are copied at
/// the same screen column. The page stays one page, so the documented
/// result is unchanged; only scan targets use this, since a repeated
/// passage can admit another stitch.
pub fn repeat_passage(c: &Case, page: &mut Rows) {
    let n = c.cuts.len();
    let (a, b) = (&c.cuts[n - 2], &c.cuts[n - 1]);
    let overlap = a.y + a.h - b.y;
    let top = at_top(c);
    assert!(!top || overlap <= b.y - a.y, "make_room leaves the top copy room");
    let (from, to) = if top { (a.y, b.y) } else { (b.y, b.y + b.h - overlap) };
    let cols = a.w.min(b.w);
    // The source rows are the upper shot's first rows or its last (the
    // overlap), read as the upper shot shows them: screen column x at page
    // column a.x + x.
    for k in 0..overlap {
        let passage: Vec<Pixel> = page[from + k][a.x..a.x + cols].to_vec();
        page[to + k][b.x..b.x + cols].copy_from_slice(&passage);
    }
    // The shots must differ at the opposite edge too, or a bar found there
    // takes rows from the retry that restores this one. With the passage at
    // the top, that edge is the bottom, where the lower shot's last row lies
    // below the upper shot; with it at the bottom, the upper shot's first
    // row lies above the lower one and outside the passage.
    let (far_a, far_b) = if top { (a.y + a.h - 1, b.y + b.h - 1) } else { (a.y, b.y) };
    if page[far_a][a.x..a.x + cols] == page[far_b][b.x..b.x + cols] {
        let p = if top { &mut page[far_b][b.x] } else { &mut page[far_a][a.x] };
        *p = [p[0] ^ 0x55, p[1] ^ 0xaa, p[2], 255];
    }
    // The apparent bar is to end at the passage: the next rows inward, the
    // upper shot's and the lower shot's, must differ, or the bar grows and
    // the evidence left at the join shrinks. The lower shot's row there is
    // below the upper shot, so changing it leaves the upper shot alone.
    let (upper, lower) = if top { (a.y + overlap, b.y + overlap) } else { (a.y + a.h - overlap - 1, to - 1) };
    if page[upper][a.x..a.x + cols] == page[lower][b.x..b.x + cols] {
        let p = &mut page[lower][b.x];
        *p = [p[0] ^ 0x55, p[1] ^ 0xaa, p[2], 255];
    }
}
