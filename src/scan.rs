//! Finding which shots of a folder belong together, from content alone.
//!
//! Names order the work and pick which copy of a duplicate is kept; they
//! never decide whether two shots belong together.
use crate::v2::graph::{self, ScanV2Report};
use crate::v2::sig::{CompactPlane, PixelSource, ShotV2};
use crate::{Pixel, Signature};
use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;

/// Fewest matching rows for a scan to join a pair. `plan` accepts three,
/// which suits shots a person picked; across every pair of a folder that
/// admits joins on a repeated prompt or two, so the scan asks for more.
pub const JOIN_FLOOR: usize = graph::DEFAULT_SCAN_FLOOR;
/// Fewest matching rows, and least matched share (per cent), for a shot to
/// count as contained in another.
pub const CONTAIN_FLOOR: usize = graph::CONTAIN_FLOOR;
pub const CONTAIN_PERCENT: usize = 95;
/// Share (per cent) of informative rows identical at the same position for
/// two same-size shots to count as near-duplicates (a cursor or hover apart).
pub const NEAR_PERCENT: usize = 90;

/// One input: its name, used only for reporting and tie-breaks, and its
/// signature.
pub struct Shot {
    pub name: String,
    pub signature: Signature,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Join {
    pub from: String,
    pub to: String,
    /// Rows from the top of `from` to the top of `to`.
    pub dy: usize,
    /// Columns from the left of `from` to the left of `to`.
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Group {
    /// Shots in scroll order.
    pub shots: Vec<String>,
    /// Their indices in the scanned shots, so a caller can reopen the files
    /// without going through display names.
    #[serde(skip)]
    pub ids: Vec<usize>,
    pub joins: Vec<Join>,
    /// Checked plan, indexed in the same scroll order as `ids`.
    #[serde(skip)]
    pub plan: crate::Plan,
}

#[derive(Debug, Serialize)]
pub struct Duplicate {
    pub kept: String,
    pub copies: Vec<String>,
    /// Pixel-identical, rather than a cursor or hover apart.
    pub exact: bool,
}

#[derive(Debug, Serialize)]
pub struct Contained {
    pub inner: String,
    pub outer: String,
    pub dy: usize,
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Debug, Serialize)]
pub struct Ambiguous {
    pub shots: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Serialize, Default)]
pub struct Report {
    pub groups: Vec<Group>,
    pub duplicates: Vec<Duplicate>,
    pub contained: Vec<Contained>,
    pub ambiguous: Vec<Ambiguous>,
    /// Joins and containments below the scan's floors: listed, not acted on.
    pub weak: Vec<Join>,
    /// Containments short of the floor, or with columns outside the outer
    /// shot: listed, not acted on.
    pub possibly_contained: Vec<Contained>,
    pub unjoinable: Vec<Ambiguous>,
}

/// Zero-copy [`PixelSource`] view referencing each `Shot`'s compact pixel plane.
struct ShotPlane<'a>(&'a CompactPlane);

impl PixelSource for ShotPlane<'_> {
    #[inline]
    fn src_width(&self) -> usize {
        self.0.src_width()
    }
    #[inline]
    fn src_height(&self) -> usize {
        self.0.src_height()
    }
    #[inline]
    fn px_approx(&self, y: usize, x: usize) -> Pixel {
        self.0.px_approx(y, x)
    }
    #[inline]
    fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32 {
        self.0.px_max_diff(ay, ax, other.0, by, bx)
    }
    #[inline]
    fn px_luma(&self, y: usize, x: usize) -> i32 {
        self.0.px_luma(y, x)
    }
    #[inline]
    fn px_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> u8 {
        self.0.px_edge_code(y, x, lag, crisp)
    }
    #[inline]
    fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool {
        self.0.row_exact_eq(y, other.0, oy)
    }
    #[inline]
    fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering {
        self.0.row_lex_cmp(y, other.0, oy)
    }
    #[inline]
    fn raw_row(&self, y: usize) -> Option<&[Pixel]> {
        self.0.raw_row(y)
    }
    #[inline]
    fn compact_plane(&self) -> Option<&CompactPlane> {
        self.0.compact_plane()
    }
}

fn convert_report(rep: ScanV2Report) -> Report {
    let map_join = |j: graph::ScanV2Join| Join {
        from: j.from,
        to: j.to,
        dy: j.dy,
        dx: j.dx,
        matched: j.matched,
        informative: j.informative,
    };
    let map_amb = |a: graph::ScanV2Ambiguous| Ambiguous {
        shots: a.shots,
        reason: a.reason,
    };
    let map_cont = |c: graph::ScanV2Contained| Contained {
        inner: c.inner,
        outer: c.outer,
        dy: c.dy,
        dx: c.dx,
        matched: c.matched,
        informative: c.informative,
    };

    Report {
        groups: rep
            .groups
            .into_iter()
            .map(|g| {
                let mut plan = crate::plan_from_v2(g.plan);
                plan.order = (0..g.ids.len()).collect();
                Group {
                    shots: g.shots,
                    ids: g.ids,
                    joins: g.joins.into_iter().map(&map_join).collect(),
                    plan,
                }
            })
            .collect(),
        duplicates: rep
            .duplicates
            .into_iter()
            .map(|d| Duplicate {
                kept: d.kept,
                copies: d.copies,
                exact: d.exact,
            })
            .collect(),
        contained: rep.contained.into_iter().map(&map_cont).collect(),
        ambiguous: rep.ambiguous.into_iter().map(&map_amb).collect(),
        weak: rep.weak.into_iter().map(&map_join).collect(),
        possibly_contained: rep.possibly_contained.into_iter().map(map_cont).collect(),
        unjoinable: rep.unjoinable.into_iter().map(map_amb).collect(),
    }
}

/// Groups `shots` by visual content (`JOIN_FLOOR = 12`).
///
/// # Errors
/// Returns an error if internal planning encounters an arithmetic violation.
pub fn scan(shots: &[Shot]) -> Result<Report> {
    let names: Vec<String> = shots.iter().map(|s| s.name.clone()).collect();
    let v2_shots: Vec<ShotV2> = shots.iter().map(|s| s.signature.0.shot.clone()).collect();
    let planes: Vec<ShotPlane<'_>> = shots
        .iter()
        .map(|s| ShotPlane(&s.signature.0.plane))
        .collect();
    let rep = graph::scan_v2(&names, &v2_shots, &planes, JOIN_FLOOR)?;
    Ok(convert_report(rep))
}

/// Finds disjoint, individually stitchable parts of a selection (`--parts` / `--stitch`).
///
/// # Errors
/// Returns an error if internal planning encounters an arithmetic violation.
pub fn parts(shots: &[Shot], floor: usize) -> Result<Report> {
    let names: Vec<String> = shots.iter().map(|s| s.name.clone()).collect();
    let v2_shots: Vec<ShotV2> = shots.iter().map(|s| s.signature.0.shot.clone()).collect();
    let planes: Vec<ShotPlane<'_>> = shots
        .iter()
        .map(|s| ShotPlane(&s.signature.0.plane))
        .collect();
    let rep = graph::parts_v2(&names, &v2_shots, &planes, floor.max(3))?;
    Ok(convert_report(rep))
}

/// A folder's PNGs as signatures, and what was skipped.
pub struct Folder {
    pub shots: Vec<Shot>,
    /// The path of each shot, in the same order.
    pub paths: Vec<std::path::PathBuf>,
    /// Files without a `.png` extension.
    pub not_png: usize,
    /// PNGs that could not be read, with the reason.
    pub unreadable: Vec<(String, String)>,
}

/// Reads every PNG directly in `dir` (not subfolders), decoding each once
/// and keeping only its compact V2 signature and pixel plane.
///
/// # Errors
/// Reports a folder that cannot be listed.
pub fn load(dir: &std::path::Path) -> Result<Folder> {
    let mut not_png = 0;
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        let png = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        if png {
            paths.push(path);
        } else {
            not_png += 1;
        }
    }
    paths.sort();
    let read: Vec<_> = paths
        .par_iter()
        .map(|path| {
            let name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let signature = crate::png_io::read(path).and_then(|(frame, _)| Signature::new(&frame));
            (path, name, signature)
        })
        .collect();
    let mut shots = Vec::new();
    let mut kept = Vec::new();
    let mut unreadable = Vec::new();
    for (path, name, signature) in read {
        match signature {
            Ok(signature) => {
                shots.push(Shot { name, signature });
                kept.push(path.clone());
            }
            Err(err) => unreadable.push((name, format!("{err:#}"))),
        }
    }
    Ok(Folder {
        shots,
        paths: kept,
        not_png,
        unreadable,
    })
}
