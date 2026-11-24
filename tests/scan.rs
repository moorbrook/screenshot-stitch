use anyhow::Result;
use screenshot_stitch::scan::{Shot, scan};
use screenshot_stitch::{Frame, Pixel, Signature, compose, plan, png_io};
use std::process::Command;

mod common;

const BG: Pixel = [250, 250, 250, 255];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
    }
}

type Page = Vec<Vec<Pixel>>;

// Text-like rows: glyph runs at random columns, some blank lines.
fn page(rng: &mut Rng, width: usize, height: usize, tint: u8) -> Page {
    (0..height)
        .map(|_| {
            let mut row = vec![BG; width];
            if rng.below(6) > 0 {
                let mut x = 6 + rng.below(30);
                while x + 12 < width {
                    let shade = u8::try_from(rng.below(4) * 60).unwrap_or(0);
                    let len = 2 + rng.below(9);
                    row[x..x + len].fill([shade, tint, 30, 255]);
                    x += len + 1 + rng.below(25);
                }
            }
            row
        })
        .collect()
}

fn frame(rows: &[Vec<Pixel>]) -> Result<Frame> {
    let width = rows.first().map_or(0, Vec::len);
    Frame::new(width, rows.iter().flatten().copied().collect())
}

fn crop(page: &Page, x: usize, w: usize, y: usize, h: usize) -> Vec<Vec<Pixel>> {
    page[y..y + h]
        .iter()
        .map(|r| r[x..x + w].to_vec())
        .collect()
}

fn shot(name: &str, rows: &[Vec<Pixel>]) -> Result<Shot> {
    Ok(Shot {
        name: name.into(),
        signature: Signature::new(&frame(rows)?)?,
    })
}

fn sorted(mut shots: Vec<Shot>) -> Vec<Shot> {
    shots.sort_by(|a, b| a.name.cmp(&b.name));
    shots
}

// The same separator line every 7 rows of a page, as an app draws between
// entries: rows two unrelated pages share, which only the evidence rule
// keeps from joining them.
fn separated(mut page: Page) -> Page {
    for row in page.iter_mut().skip(3).step_by(7) {
        row.fill(BG);
        row[20..380].fill([120, 120, 120, 255]);
    }
    page
}

// Four overlapping shots down a page with sideways jitter: (x, y) of each.
const SLICES: [(usize, usize); 4] = [(4, 0), (0, 90), (7, 170), (2, 260)];
const W: usize = 400;
const H: usize = 140;

/// Shots, each page's shot names in scroll order, and the pages.
type Pages = (Vec<Shot>, Vec<Vec<String>>, Vec<Page>);

// Two tall pages sliced into shuffled names, plus unrelated distractors.
fn two_pages() -> Result<Pages> {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let pages = vec![
        separated(page(&mut rng, 420, 420, 7)),
        separated(page(&mut rng, 420, 420, 9)),
    ];
    let labels = ["q", "c", "m", "h", "x", "a", "k", "e"];
    let mut shots = Vec::new();
    let mut truth = Vec::new();
    for (p, page) in pages.iter().enumerate() {
        let mut order = Vec::new();
        for (s, &(x, y)) in SLICES.iter().enumerate() {
            let name = format!("{}.png", labels[p * 4 + s]);
            shots.push(shot(&name, &crop(page, x, W, y, H))?);
            order.push(name);
        }
        truth.push(order);
    }
    for (n, tint) in [3u8, 5, 11].into_iter().enumerate() {
        let other = page(&mut rng, 420, 200, tint);
        shots.push(shot(&format!("d{n}.png"), &crop(&other, 0, W, 0, H))?);
    }
    Ok((sorted(shots), truth, pages))
}

#[test]
fn sliced_pages_with_distractors_scan_to_two_ordered_groups() -> Result<()> {
    let (shots, truth, _) = two_pages()?;
    let report = scan(&shots)?;
    let mut groups: Vec<_> = report.groups.iter().map(|g| g.shots.clone()).collect();
    groups.sort();
    let mut expected = truth.clone();
    expected.sort();
    assert_eq!(groups, expected, "groups and their order");
    for g in &report.groups {
        let steps: Vec<_> = g.joins.iter().map(|j| (j.dy, j.dx)).collect();
        assert_eq!(
            steps,
            [(90, -4), (80, 7), (90, -5)],
            "joins of {:?}",
            g.shots
        );
    }
    Ok(())
}

#[test]
fn every_reported_group_stitches_to_its_page() -> Result<()> {
    let (shots, _, pages) = two_pages()?;
    let report = scan(&shots)?;
    assert_eq!(report.groups.len(), 2, "two groups to stitch");
    for g in &report.groups {
        let frames = g
            .shots
            .iter()
            .map(|name| {
                let (p, s) = locate(name);
                frame(&crop(&pages[p], SLICES[s].0, W, SLICES[s].1, H))
            })
            .collect::<Result<Vec<_>>>()?;
        let image = compose(&frames, &plan(&frames)?)?;
        let (p, _) = locate(&g.shots[0]);
        // Union of the slices: columns 0..407, rows 0..400 of the page.
        let original = crop(&pages[p], 0, W + 7, 0, 400);
        assert_eq!(
            (image.width(), image.height()),
            (W + 7, 400),
            "stitched size"
        );
        for (y, row) in original.iter().enumerate() {
            // Each row comes from the last slice that reaches it.
            let owner = SLICES.iter().rev().find(|&&(_, sy)| sy <= y);
            let covered = |x: usize| owner.is_some_and(|&(sx, _)| (sx..sx + W).contains(&x));
            for (x, pixel) in row.iter().enumerate() {
                if covered(x) {
                    assert_eq!(image.row(y)[x], *pixel, "stitched pixel ({x}, {y})");
                }
            }
        }
    }
    Ok(())
}

fn locate(name: &str) -> (usize, usize) {
    let labels = ["q", "c", "m", "h", "x", "a", "k", "e"];
    let i = labels
        .iter()
        .position(|l| name == format!("{l}.png"))
        .unwrap_or(usize::MAX);
    (i / 4, i % 4)
}

#[test]
fn no_pair_across_groups_is_accepted() -> Result<()> {
    let (shots, truth, _) = two_pages()?;
    let report = scan(&shots)?;
    let group_of = |name: &str| truth.iter().position(|g| g.iter().any(|n| n == name));
    let joins = report
        .groups
        .iter()
        .flat_map(|g| &g.joins)
        .chain(&report.weak)
        .map(|j| (&j.from, &j.to));
    let inside = report
        .contained
        .iter()
        .chain(&report.possibly_contained)
        .map(|c| (&c.inner, &c.outer));
    let mut within = 0;
    for (from, to) in joins.chain(inside) {
        let (a, b) = (group_of(from), group_of(to));
        assert!(
            a.is_some() && a == b,
            "{from} and {to} are from different pages but matched"
        );
        within += 1;
    }
    assert!(within >= 6, "only {within} joins within pages");
    Ok(())
}

// Unrelated pages behind the same 24-row header and 16-row footer.
#[test]
fn unrelated_shots_sharing_fixed_bars_form_no_group() -> Result<()> {
    let mut rng = Rng(99);
    let chrome = page(&mut rng, W, 40, 1);
    let shots = (0..5u8)
        .map(|n| {
            let body = page(&mut rng, W, 100, 20 + n);
            let mut rows = chrome[..24].to_vec();
            rows.extend(body);
            rows.extend(chrome[24..].iter().cloned());
            shot(&format!("s{n}.png"), &rows)
        })
        .collect::<Result<Vec<_>>>()?;
    let report = scan(&sorted(shots))?;
    assert!(
        report.groups.is_empty(),
        "unrelated shots grouped: {:?}",
        report.groups
    );
    // Sparse bodies: the shared 40 bar rows are 89% of each shot's
    // informative rows, short of the containment and near-duplicate bars.
    let sparse = (0..3u8)
        .map(|n| {
            let mut rows = chrome[..24].to_vec();
            let mut body = vec![vec![BG; W]; 100];
            for (i, row) in body.iter_mut().enumerate().step_by(20) {
                row[10 + i..20 + i].fill([n, 60, 60, 255]);
            }
            rows.extend(body);
            rows.extend(chrome[24..].iter().cloned());
            shot(&format!("p{n}.png"), &rows)
        })
        .collect::<Result<Vec<_>>>()?;
    let report = scan(&sorted(sparse))?;
    assert!(
        report.groups.is_empty() && report.contained.is_empty() && report.duplicates.is_empty(),
        "shared bars made sparse shots related: {report:?}"
    );
    // The same bars around one page's overlapping slices do join.
    let content = page(&mut rng, W, 300, 40);
    let framed = |y: usize| {
        let mut rows = chrome[..24].to_vec();
        rows.extend(crop(&content, 0, W, y, 100));
        rows.extend(chrome[24..].iter().cloned());
        rows
    };
    let report = scan(&sorted(vec![
        shot("u.png", &framed(0))?,
        shot("v.png", &framed(60))?,
    ]))?;
    assert_eq!(
        report.groups.len(),
        1,
        "framed slices of one page should join"
    );
    Ok(())
}

#[test]
fn duplicates_are_reported_not_joined() -> Result<()> {
    let mut rng = Rng(5);
    let content = page(&mut rng, W, 300, 13);
    let other = page(&mut rng, W, 300, 14);
    let first = crop(&content, 0, W, 0, H);
    let near = crop(&other, 0, W, 0, H);
    let mut cursor = near.clone();
    cursor[70][200..206].fill([0, 0, 0, 255]);
    let shots = sorted(vec![
        shot("a.png", &first)?,
        shot("b.png", &first)?,
        shot("d.png", &crop(&content, 0, W, 90, H))?,
        shot("n.png", &near)?,
        shot("o.png", &cursor)?,
    ]);
    let report = scan(&shots)?;
    let dupes: Vec<_> = report
        .duplicates
        .iter()
        .map(|d| (d.kept.as_str(), d.copies.clone(), d.exact))
        .collect();
    assert_eq!(
        dupes,
        [
            ("a.png", vec!["b.png".to_string()], true),
            ("n.png", vec!["o.png".to_string()], false),
        ],
        "duplicate sets"
    );
    let groups: Vec<_> = report.groups.iter().map(|g| g.shots.clone()).collect();
    assert_eq!(groups, [["a.png", "d.png"]], "one copy joins");
    Ok(())
}

#[test]
fn contained_shots_and_stitched_output_are_reported() -> Result<()> {
    let mut rng = Rng(17);
    let content = page(&mut rng, W, 300, 15);
    let top = frame(&crop(&content, 0, W, 0, H))?;
    let bottom = frame(&crop(&content, 0, W, 90, H))?;
    let frames = [top, bottom];
    let stitched = compose(&frames, &plan(&frames)?)?;
    let rows = |f: &Frame| {
        (0..f.height())
            .map(|y| f.row(y).to_vec())
            .collect::<Vec<_>>()
    };
    let shots = sorted(vec![
        shot("in-1.png", &rows(&frames[0]))?,
        shot("in-2.png", &rows(&frames[1]))?,
        shot("out.png", &rows(&stitched))?,
        shot("part.png", &crop(&content, 30, 300, 40, 60))?,
    ]);
    let report = scan(&shots)?;
    let mut contained: Vec<_> = report
        .contained
        .iter()
        .map(|c| (c.inner.as_str(), c.outer.as_str(), c.dy, c.dx))
        .collect();
    contained.sort_unstable();
    assert_eq!(
        contained,
        [
            ("in-1.png", "out.png", 0, 0),
            ("in-2.png", "out.png", 90, 0),
            ("part.png", "in-1.png", 40, 30),
            ("part.png", "out.png", 40, 30),
        ],
        "contained shots"
    );
    assert!(
        report.groups.is_empty(),
        "joined around containment: {:?}",
        report.groups
    );
    Ok(())
}

#[test]
fn two_continuations_are_ambiguous() -> Result<()> {
    let mut rng = Rng(23);
    let content = page(&mut rng, W, 300, 17);
    let fork = page(&mut rng, W, 300, 19);
    let start = crop(&content, 0, W, 0, H);
    // Both continue the start's last 50 rows, then diverge.
    let mut one = crop(&content, 0, W, 90, H);
    let mut two = crop(&content, 0, W, 90, H);
    one[50..].clone_from_slice(&crop(&fork, 0, W, 0, 90));
    two[50..].clone_from_slice(&crop(&fork, 0, W, 150, 90));
    let shots = sorted(vec![
        shot("a.png", &start)?,
        shot("b.png", &one)?,
        shot("c.png", &two)?,
    ]);
    let report = scan(&shots)?;
    assert!(
        report.groups.is_empty(),
        "guessed a continuation: {:?}",
        report.groups
    );
    let named: Vec<_> = report.ambiguous.iter().map(|a| a.shots.clone()).collect();
    assert_eq!(
        named,
        [["b.png", "c.png", "a.png"]],
        "ambiguity names the fork"
    );
    Ok(())
}

// Eight noise shots 20 wide, each 188 rows below and `dx` columns right of
// the last. With dx = 10 they make a 90x1516 canvas, over four times their
// 32000 pixels.
fn staircase(dx: usize) -> Result<Vec<Shot>> {
    let mut rng = Rng(41);
    let page: Page = (0..1516)
        .map(|_| {
            (0..90)
                .map(|_| {
                    let b = rng.next().to_le_bytes();
                    [b[0], b[1], b[2], 255]
                })
                .collect()
        })
        .collect();
    (0..8)
        .map(|i| shot(&format!("s{i}.png"), &crop(&page, dx * i, 20, 188 * i, 200)))
        .collect()
}

#[test]
fn group_over_the_canvas_cap_is_unjoinable() -> Result<()> {
    let straight = scan(&staircase(0)?)?;
    assert_eq!(
        straight
            .groups
            .iter()
            .map(|g| g.ids.len())
            .collect::<Vec<_>>(),
        [8],
        "straight column of shots"
    );
    let stairs = scan(&staircase(10)?)?;
    assert!(stairs.groups.is_empty(), "staircase over the cap grouped");
    assert!(
        stairs.unjoinable.iter().any(|u| u.shots.len() == 8
            && u.reason.contains("90x1516")
            && u.reason.contains("4 times")),
        "staircase not reported as unjoinable: {:?}",
        stairs
            .unjoinable
            .iter()
            .map(|u| &u.reason)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn oversized_png_is_unreadable_and_the_rest_still_groups() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut rng = Rng(37);
    let content = page(&mut rng, W, 300, 21);
    let meta = png_io::Metadata::default();
    png_io::write(
        &dir.path().join("one.png"),
        &frame(&crop(&content, 0, W, 0, H))?,
        &meta,
    )?;
    png_io::write(
        &dir.path().join("two.png"),
        &frame(&crop(&content, 0, W, 90, H))?,
        &meta,
    )?;
    std::fs::write(
        dir.path().join("tall.png"),
        common::header_only_png(16384, 2_147_483_647),
    )?;
    let out = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("scan")
        .arg(dir.path())
        .arg("--json")
        .output()?;
    assert!(
        out.status.success(),
        "scan failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(
        json["unreadable"][0][0], "tall.png",
        "oversized file listed"
    );
    assert!(
        json["unreadable"][0][1]
            .as_str()
            .is_some_and(|why| why.contains("limit")),
        "reason names the limit: {}",
        json["unreadable"][0][1]
    );
    assert_eq!(
        json["groups"][0]["shots"],
        serde_json::json!(["one.png", "two.png"]),
        "group"
    );
    Ok(())
}

#[test]
fn cli_scan_counts_skipped_files_and_writes_nothing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut rng = Rng(31);
    let content = page(&mut rng, W, 300, 21);
    let meta = png_io::Metadata::default();
    png_io::write(
        &dir.path().join("one.png"),
        &frame(&crop(&content, 0, W, 0, H))?,
        &meta,
    )?;
    png_io::write(
        &dir.path().join("two.png"),
        &frame(&crop(&content, 0, W, 90, H))?,
        &meta,
    )?;
    std::fs::write(dir.path().join("notes.txt"), "not an image")?;
    std::fs::write(
        dir.path().join("broken.png"),
        b"\x89PNG\r\n\x1a\nnot really",
    )?;
    let listing = || -> Result<Vec<String>> {
        let mut names = std::fs::read_dir(dir.path())?
            .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
            .collect::<Result<Vec<_>>>()?;
        names.sort();
        Ok(names)
    };
    let before = listing()?;
    let out = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("scan")
        .arg(dir.path())
        .arg("--json")
        .output()?;
    assert!(
        out.status.success(),
        "scan failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(listing()?, before, "scan wrote into the folder");
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(
        (&json["pngs"], &json["not_png"], &json["unreadable"][0][0]),
        (&3.into(), &1.into(), &"broken.png".into()),
        "skipped counts"
    );
    assert_eq!(
        json["groups"][0]["shots"],
        serde_json::json!(["one.png", "two.png"]),
        "group"
    );
    Ok(())
}

#[test]
fn deep_overlaps_with_badges_form_one_group() -> Result<()> {
    // Slices 50 rows apart overlap their second neighbour too, and each but
    // the last carries a badge on its bottom 10 rows, as a terminal draws
    // "↓ N lines". The later shot wins over the badge when stitched.
    let mut rng = Rng(41);
    let content = page(&mut rng, W, 300, 23);
    let mut shots = Vec::new();
    for (n, y) in [0usize, 50, 100].into_iter().enumerate() {
        let mut rows = crop(&content, 0, W, y, H);
        if n < 2 {
            for row in &mut rows[H - 10..] {
                row[150..250].fill([200, 40, 40, 255]);
            }
        }
        shots.push(shot(&format!("t{n}.png"), &rows)?);
    }
    let report = scan(&sorted(shots))?;
    let groups: Vec<_> = report.groups.iter().map(|g| g.shots.clone()).collect();
    assert_eq!(
        groups,
        [["t0.png", "t1.png", "t2.png"]],
        "badged deep overlaps: {report:?}"
    );
    Ok(())
}

#[test]
fn border_rows_do_not_make_near_duplicates() -> Result<()> {
    // Same size, 95 identical rows of blank body beside a border column,
    // and five text rows that all differ: the border rows carry no position,
    // so the shots are not near duplicates.
    let mut rng = Rng(53);
    let make = |tint: u8, rng: &mut Rng| {
        let mut rows = vec![vec![BG; W]; 100];
        for row in &mut rows {
            row[2] = [80, 80, 80, 255];
        }
        for (i, row) in page(rng, W, 5, tint).into_iter().enumerate() {
            rows[10 + 20 * i] = row;
        }
        rows
    };
    let (one, two) = (make(61, &mut rng), make(62, &mut rng));
    let report = scan(&sorted(vec![shot("b1.png", &one)?, shot("b2.png", &two)?]))?;
    assert!(
        report.duplicates.is_empty(),
        "border rows made near duplicates: {:?}",
        report.duplicates
    );
    Ok(())
}

#[test]
fn cli_stitch_writes_each_group_once_outside_the_folder() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = tempfile::tempdir()?;
    let mut rng = Rng(37);
    let content = page(&mut rng, W, 300, 27);
    let meta = png_io::Metadata::default();
    png_io::write(
        &dir.path().join("one.png"),
        &frame(&crop(&content, 0, W, 0, H))?,
        &meta,
    )?;
    png_io::write(
        &dir.path().join("two.png"),
        &frame(&crop(&content, 0, W, 90, H))?,
        &meta,
    )?;
    let run = |target: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_stitch"))
            .arg("scan")
            .arg(dir.path())
            .arg("--json")
            .arg("--stitch")
            .arg(target)
            .output()
    };
    let refused = run(dir.path())?;
    assert!(!refused.status.success(), "wrote into the scanned folder");
    let written = run(out.path())?;
    assert!(
        written.status.success(),
        "stitch failed: {}",
        String::from_utf8_lossy(&written.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&written.stdout)?;
    assert_eq!(
        json["groups"].as_array().map(Vec::len),
        Some(1),
        "one group in JSON"
    );
    let image = png_io::read(&out.path().join("one-stitched.png"))?.0;
    assert_eq!((image.width(), image.height()), (W, 230), "stitched group");
    let again = run(out.path())?;
    assert!(!again.status.success(), "overwrote an earlier stitch");
    let left: Vec<_> = std::fs::read_dir(out.path())?
        .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_>>()?;
    assert_eq!(
        left,
        ["one-stitched.png"],
        "files left in the output folder"
    );
    Ok(())
}

#[test]
fn layout_does_not_depend_on_which_name_sorts_first() -> Result<()> {
    // Page rows 80..100 repeat at 120..140, so the top and bottom shots also
    // match 20 rows at a wrong offset. The real joins match 40.
    let mut rng = Rng(71);
    let mut content = page(&mut rng, W, 260, 29);
    let repeat: Vec<_> = content[80..100].to_vec();
    content[120..140].clone_from_slice(&repeat);
    for (names, label) in [
        (["a", "b", "c"], "top first"),
        (["b", "a", "c"], "middle first"),
    ] {
        let shots = [0usize, 60, 120]
            .into_iter()
            .zip(names)
            .map(|(y, n)| shot(&format!("{n}.png"), &crop(&content, 0, W, y, 100)))
            .collect::<Result<Vec<_>>>()?;
        let report = scan(&sorted(shots))?;
        assert_eq!(report.groups.len(), 1, "{label}: {report:?}");
    }
    Ok(())
}

#[test]
fn an_equal_height_crop_is_contained_whichever_sorts_first() -> Result<()> {
    let mut rng = Rng(73);
    let content = page(&mut rng, W, 200, 31);
    let wide = crop(&content, 0, W, 0, H);
    let narrow = crop(&content, 50, 300, 0, H);
    let report = scan(&sorted(vec![
        shot("a-narrow.png", &narrow)?,
        shot("b-wide.png", &wide)?,
    ]))?;
    let contained: Vec<_> = report
        .contained
        .iter()
        .map(|c| (c.inner.as_str(), c.outer.as_str(), c.dy, c.dx))
        .collect();
    assert_eq!(
        contained,
        [("a-narrow.png", "b-wide.png", 0, 50)],
        "crop: {report:?}"
    );
    Ok(())
}

#[test]
fn stripes_and_colliding_rows_do_not_make_near_duplicates() -> Result<()> {
    let mut rng = Rng(79);
    // Alternating stripes repeat without touching; five text rows differ.
    let striped = |tint: u8, rng: &mut Rng| {
        let mut rows: Vec<Vec<Pixel>> = (0..100)
            .map(|y| {
                let mut row = vec![BG; W];
                row[2] = if y % 2 == 0 {
                    [80, 80, 80, 255]
                } else {
                    [90, 90, 90, 255]
                };
                row
            })
            .collect();
        for (i, row) in page(rng, W, 5, tint).into_iter().enumerate() {
            rows[10 + 20 * i] = row;
        }
        rows
    };
    let (one, two) = (striped(63, &mut rng), striped(64, &mut rng));
    let report = scan(&sorted(vec![shot("s1.png", &one)?, shot("s2.png", &two)?]))?;
    assert!(
        report.duplicates.is_empty(),
        "stripes: {:?}",
        report.duplicates
    );
    // The same five text rows over different stripes: differing rows count
    // against, so these are not near duplicates either.
    let text = page(&mut rng, W, 5, 65);
    let over = |phase: u8| {
        let mut rows: Vec<Vec<Pixel>> = (0..100u8)
            .map(|y| {
                let mut row = vec![BG; W];
                row[2] = if (y + phase).is_multiple_of(2) {
                    [80, 80, 80, 255]
                } else {
                    [90, 90, 90, 255]
                };
                row[3] = [phase, 0, 0, 255];
                row
            })
            .collect();
        for (i, row) in text.iter().enumerate() {
            rows[10 + 20 * i].clone_from(row);
        }
        rows
    };
    let report = scan(&sorted(vec![
        shot("v1.png", &over(0))?,
        shot("v2.png", &over(1))?,
    ]))?;
    assert!(
        report.duplicates.is_empty(),
        "different stripes: {:?}",
        report.duplicates
    );
    // Three rows per shot differ by deltas [1, -870, 435^2] that collide
    // under the hash base; the rest are blank.
    let collide = |shift: bool| {
        let mut rows = vec![vec![BG; W]; 30];
        for (y, k) in [(5, 0u32), (15, 1), (25, 2)] {
            let base = [0xFF00_1000 + 64 * k, 0xFF00_5000, 0xFF00_7000];
            let values = if shift {
                [base[0] + 1, base[1] - 870, base[2] + 189_225]
            } else {
                base
            };
            for (x, v) in values.into_iter().enumerate() {
                rows[y][x] = v.to_le_bytes();
            }
        }
        rows
    };
    let report = scan(&sorted(vec![
        shot("h1.png", &collide(false))?,
        shot("h2.png", &collide(true))?,
    ]))?;
    assert!(
        report.duplicates.is_empty(),
        "colliding rows: {:?}",
        report.duplicates
    );
    Ok(())
}

#[test]
fn layout_takes_the_stronger_direction_of_a_pair() -> Result<()> {
    // Page rows 0..20 repeat at 140..160, so the middle shot also places the
    // top one 20 rows below it, more weakly than the real join above it.
    let mut rng = Rng(83);
    let mut content = page(&mut rng, W, 260, 33);
    let repeat: Vec<_> = content[..20].to_vec();
    content[140..160].clone_from_slice(&repeat);
    for (names, label) in [
        (["a", "b", "c"], "top first"),
        (["b", "a", "c"], "middle first"),
    ] {
        let shots = [0usize, 60, 125]
            .into_iter()
            .zip(names)
            .map(|(y, n)| shot(&format!("{n}.png"), &crop(&content, 0, W, y, 100)))
            .collect::<Result<Vec<_>>>()?;
        let report = scan(&sorted(shots))?;
        assert_eq!(report.groups.len(), 1, "{label}: {report:?}");
    }
    Ok(())
}
