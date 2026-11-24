//! Fixed bars: a header or footer that stays at one edge of the window while
//! the body scrolls.
//!
//! A bar is found in one of two ways. Aligned: rows equal at the same row of
//! every frame over their common left-aligned columns, which suits captures
//! of a whole window. Shifted: each region capture is drag-selected, so
//! each frame shows the bar cut by its own crop. A frame then shows the
//! rows of one strip that lie next to the strip's inner edge (the edge that
//! meets the scrolling body), so between two frames the bar is moved by a
//! number of rows and a number of columns.
use crate::Signature;
use crate::matcher::powers;
use crate::prefilter;
use std::cmp::Reverse;

/// Most rows by which one frame's bar may be shifted against another's: the
/// difference between two region captures' top (or bottom) edges.
pub(crate) const MAX_SHIFT: usize = 64;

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

/// Rows of aligned fixed header and footer shared by every frame.
pub(crate) fn fixed_header_footer(frames: &[&Signature]) -> (usize, usize) {
    if frames.len() < 2 {
        return (0, 0);
    }
    let min_height = frames.iter().map(|f| f.height()).min().unwrap_or_default();
    let header = fixed_rows(frames, min_height, false);
    (header, fixed_rows(frames, min_height - header, true))
}

/// Each frame's fixed header and footer rows: the shifted bars where every
/// frame shows one, otherwise the aligned bars.
#[must_use]
pub fn fixed_bars(frames: &[&Signature]) -> Vec<(usize, usize)> {
    let n = frames.len();
    if n < 2 {
        return vec![(0, 0); n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        let (a, b) = (frames[i], frames[j]);
        a.width()
            .cmp(&b.width())
            .then_with(|| a.content().cmp(b.content()))
    });
    let widest = frames.iter().map(|f| f.width()).max().unwrap_or_default();
    let mut search = Search {
        frames,
        order,
        tables: powers(widest),
        shifts: vec![None; n * n],
    };
    let views = |bottom: bool, headers: &[usize]| -> Vec<View> {
        frames
            .iter()
            .zip(headers)
            .map(|(&sig, &header)| View {
                sig,
                bottom,
                limit: if bottom {
                    sig.height() - header
                } else {
                    sig.height()
                },
            })
            .collect()
    };
    let none = vec![0; n];
    let top = search.shifted(&views(false, &none), None);
    let min_height = frames.iter().map(|f| f.height()).min().unwrap_or_default();
    let mut headers = top.as_ref().map_or_else(
        || vec![fixed_rows(frames, min_height, false); n],
        |(bars, _)| bars.clone(),
    );
    let hints = top.as_ref().map(|(_, columns)| columns.as_slice());
    let mut bottom = search.shifted(&views(true, &headers), hints);
    // A frame whose part of a bar is one colour is placed by the columns of
    // the other bar: both are fixed to the window, so one crop moves both.
    if top.is_none()
        && let Some((_, columns)) = &bottom
        && let Some((bars, _)) = search.shifted(&views(false, &none), Some(columns))
    {
        headers = bars;
        bottom = search
            .shifted(&views(true, &headers), Some(columns))
            .or(bottom);
    }
    let footers = bottom.map_or_else(
        || {
            let limit = views(true, &headers)
                .iter()
                .map(|v| v.limit)
                .min()
                .unwrap_or_default();
            vec![fixed_rows(frames, limit, true); n]
        },
        |(bars, _)| bars,
    );
    headers.into_iter().zip(footers).collect()
}

/// One edge of a frame, read inward from the screen edge: row `k` is frame
/// row `k` at the top and `height - 1 - k` at the bottom. Rows from `limit`
/// on belong to the other bar.
#[derive(Clone, Copy)]
struct View<'a> {
    sig: &'a Signature,
    bottom: bool,
    limit: usize,
}

impl View<'_> {
    fn row(&self, k: usize) -> usize {
        if self.bottom {
            self.sig.height() - 1 - k
        } else {
            k
        }
    }

    /// Hash of edge row `k` over `width` columns from `x`; `power` is
    /// `BASE^width`.
    fn segment(&self, k: usize, x: usize, width: usize, power: u64) -> u64 {
        self.sig.segment(self.row(k), x, width, power)
    }

    /// Whether edge row `k` is one colour over `width` columns from `x`.
    fn uniform(&self, k: usize, x: usize, width: usize, (power, ones): (u64, u64)) -> bool {
        let y = self.row(k);
        self.segment(k, x, width, power) == ones.wrapping_mul(u64::from(self.sig.pixel(x, y)))
    }
}

/// A frame's edge against the reference's: the frame's edge row `k` lies on
/// the reference's row `k + rows`, its column `c` on the reference's
/// `c + columns`. `run` rows match from where both frames show the strip,
/// and the next row differs, unless `same`: the run reaches the end of one
/// frame's view, so the two show one view there (two shots at one scroll
/// position) and the run does not end the bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Align {
    rows: i64,
    columns: i64,
    run: usize,
    same: bool,
}

impl Align {
    const REFERENCE: Self = Self {
        rows: 0,
        columns: 0,
        run: 0,
        same: true,
    };

    /// Longest run, then the larger vertical shift (rows of one colour
    /// match at several shifts, and the largest reaches the inner edge),
    /// then the smaller horizontal shift.
    fn rank(self) -> impl Ord {
        (
            self.run,
            self.rows.unsigned_abs(),
            Reverse(self.columns.unsigned_abs()),
            self.rows,
            self.columns,
        )
    }
}

/// The columns two frames share at a horizontal shift: the start in the
/// frame, the start in the reference and the width.
fn window(frame: &Signature, reference: &Signature, columns: i64) -> (usize, usize, usize) {
    let x = usize::try_from(-columns.min(0)).unwrap_or(0);
    let rx = usize::try_from(columns.max(0)).unwrap_or(0);
    let width = frame
        .width()
        .saturating_sub(x)
        .min(reference.width().saturating_sub(rx));
    (x, rx, width)
}

struct Search<'a> {
    frames: &'a [&'a Signature],
    /// Frames by width, then content.
    order: Vec<usize>,
    /// `(BASE^w, 1 + BASE + ... + BASE^(w-1))` for every width `w`.
    tables: Vec<(u64, u64)>,
    /// Horizontal shifts worth trying, per ordered pair of frames.
    shifts: Vec<Option<Vec<i64>>>,
}

impl Search<'_> {
    /// Shifts (frame `i`'s column c on frame `r`'s column c + shift) whose
    /// shared window is at least half the narrower frame and two columns:
    /// those the prefilter lists, and no shift.
    fn shifts(&mut self, i: usize, r: usize) -> Vec<i64> {
        let n = self.frames.len();
        let (frame, reference) = (self.frames[i], self.frames[r]);
        self.shifts[i * n + r]
            .get_or_insert_with(|| {
                let (wf, wr) = (frame.width(), reference.width());
                let min = wf.min(wr).div_ceil(2).max(2);
                let low = -i64::try_from(wf.saturating_sub(min)).unwrap_or(0);
                let high = i64::try_from(wr.saturating_sub(min)).unwrap_or(0);
                let mut all = prefilter::candidate_shifts(
                    reference.fingerprints(),
                    wr,
                    frame.fingerprints(),
                    wf,
                )
                .unwrap_or_else(|| (low..=high).collect());
                // A bar of one colour gives the prefilter nothing.
                all.push(0);
                all.retain(|c| (low..=high).contains(c));
                all.sort_unstable();
                all.dedup();
                all
            })
            .clone()
    }

    /// Best alignment of `frame`'s edge against the reference's. Candidates
    /// are every vertical shift with no horizontal shift or with `hint`, and
    /// the shifts at which the first row of either frame that is not one
    /// colour, or differs from the row before it, in their shared window
    /// (within a third of the frame, the tallest bar) lies on a row of the
    /// other.
    fn align(
        &self,
        frame: View,
        reference: View,
        shifts: &[i64],
        hint: Option<i64>,
    ) -> Option<Align> {
        let max = i64::try_from(MAX_SHIFT).ok()?;
        let mut candidates: Vec<(i64, i64)> = (-max..=max)
            .flat_map(|rows| [Some((rows, 0)), hint.map(|columns| (rows, columns))])
            .flatten()
            .collect();
        for &columns in shifts {
            let (x, rx, width) = window(frame.sig, reference.sig, columns);
            let table = self.tables[width];
            // The first row that is not one colour or that differs from the
            // row before it (a header of solid bands has only the latter).
            let first = |v: View, x: usize| {
                (0..v.limit.min(v.sig.height() / 3 + 1)).find(|&k| {
                    !v.uniform(k, x, width, table)
                        || k > 0
                            && v.segment(k, x, width, table.0)
                                != v.segment(k - 1, x, width, table.0)
                })
            };
            // Each anchor as (row, whether it is the frame's).
            let anchors = [
                first(frame, x).map(|k| (k, true)),
                first(reference, rx).map(|k| (k, false)),
            ];
            for (k, own) in anchors.into_iter().flatten() {
                let k = i64::try_from(k).ok()?;
                for rows in -max..=max {
                    let (kf, kr) = if own { (k, k + rows) } else { (k - rows, k) };
                    if let (Ok(kf), Ok(kr)) = (usize::try_from(kf), usize::try_from(kr))
                        && kf < frame.limit
                        && kr < reference.limit
                        && frame.segment(kf, x, width, table.0)
                            == reference.segment(kr, rx, width, table.0)
                    {
                        candidates.push((rows, columns));
                    }
                }
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates
            .into_iter()
            .filter_map(|(rows, columns)| self.run(frame, reference, rows, columns))
            .max_by_key(|a| a.rank())
    }

    /// The alignment at `(rows, columns)`, if the shared window is at least
    /// half the narrower frame and two columns and one row matches.
    fn run(&self, frame: View, reference: View, rows: i64, columns: i64) -> Option<Align> {
        let (x, rx, width) = window(frame.sig, reference.sig, columns);
        if width
            < frame
                .sig
                .width()
                .min(reference.sig.width())
                .div_ceil(2)
                .max(2)
        {
            return None;
        }
        let power = self.tables[width].0;
        let kf = usize::try_from(-rows.min(0)).ok()?;
        let kr = usize::try_from(rows.max(0)).ok()?;
        let mut run = 0;
        while kf + run < frame.limit
            && kr + run < reference.limit
            && frame.segment(kf + run, x, width, power)
                == reference.segment(kr + run, rx, width, power)
        {
            run += 1;
        }
        let same = kf + run == frame.limit || kr + run == reference.limit;
        (run > 0).then_some(Align {
            rows,
            columns,
            run,
            same,
        })
    }

    /// Each frame's alignment against reference `r` and the rows of each
    /// frame's bar, which end where the shortest run ends. `hints` are the
    /// frames' column offsets from the other bar.
    fn joint(
        &mut self,
        views: &[View],
        r: usize,
        hints: Option<&[i64]>,
    ) -> Option<(Vec<Align>, Vec<usize>)> {
        let mut aligns = Vec::with_capacity(views.len());
        for (i, &view) in views.iter().enumerate() {
            if i == r {
                aligns.push(Align::REFERENCE);
                continue;
            }
            let shifts = self.shifts(i, r);
            let hint = hints.map(|h| h[i] - h[r]);
            aligns.push(self.align(view, views[r], &shifts, hint)?);
        }
        let end = aligns
            .iter()
            .filter(|a| !a.same)
            .map(|a| a.run + usize::try_from(a.rows.max(0)).unwrap_or(0))
            .min()?;
        let end = i64::try_from(end).ok()?;
        let bars = aligns
            .iter()
            .zip(views)
            .map(|(a, v)| {
                usize::try_from(end - a.rows)
                    .ok()
                    .filter(|&rows| rows > 0 && rows <= v.limit)
            })
            .collect::<Option<Vec<_>>>()?;
        Some((aligns, bars))
    }

    /// Shifted bars of `views` and each frame's column offset from the
    /// reference, or `None` unless every frame shows a part of one bar. The
    /// reference is the frame that shows most of the bar against the first
    /// frame in content order. Every frame's bar rows must equal the
    /// reference's pixel for pixel, the rows so compared must hold a row
    /// that is not one colour or rows of two colours (rows of the scrolling
    /// background alone cannot identify a bar), and a bar may take at most
    /// a third of each frame.
    fn shifted(&mut self, views: &[View], hints: Option<&[i64]>) -> Option<(Vec<usize>, Vec<i64>)> {
        let first = self.order[0];
        let (mut aligns, mut bars) = self.joint(views, first, hints)?;
        let most = *bars.iter().max()?;
        let r = *self.order.iter().find(|&&i| bars[i] == most)?;
        if r != first {
            (aligns, bars) = self.joint(views, r, hints)?;
        }
        let reference = views[r];
        let mut ink = false;
        let mut colour = None;
        for (i, (view, a)) in views.iter().zip(&aligns).enumerate() {
            if 3 * bars[i] > view.sig.height() {
                return None;
            }
            if i == r {
                continue;
            }
            let (x, rx, width) = window(view.sig, reference.sig, a.columns);
            let skip = usize::try_from(-a.rows.min(0)).ok()?;
            for k in skip..bars[i] {
                let kr = usize::try_from(i64::try_from(k).ok()? + a.rows).ok()?;
                let (y, yr) = (view.row(k), reference.row(kr));
                // Hashes found the run; pixels decide, as structured
                // differences can collide under the polynomial hash.
                if (0..width).any(|c| view.sig.pixel(x + c, y) != reference.sig.pixel(rx + c, yr)) {
                    return None;
                }
                if view.uniform(k, x, width, self.tables[width]) {
                    let here = view.sig.pixel(x, y);
                    ink = ink || colour.is_some_and(|c| c != here);
                    colour = Some(here);
                } else {
                    ink = true;
                }
            }
        }
        ink.then(|| (bars, aligns.iter().map(|a| a.columns).collect()))
    }
}
