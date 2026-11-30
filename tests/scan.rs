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
fn identical_copies_alone_are_duplicates() -> Result<()> {
    let mut rng = Rng(5);
    let first = crop(&page(&mut rng, W, 300, 13), 0, W, 0, H);
    let report = scan(&sorted(vec![
        shot("a.png", &first)?,
        shot("b.png", &first)?,
    ]))?;
    let dupes: Vec<_> = report
        .duplicates
        .iter()
        .map(|d| (d.kept.as_str(), d.copies.clone(), d.exact))
        .collect();
    assert_eq!(dupes, [("a.png", vec!["b.png".to_string()], true)]);
    Ok(())
}

#[test]
fn two_views_with_near_copies_are_two_duplicates() -> Result<()> {
    let mut rng = Rng(5);
    let view = |rng: &mut Rng, seed| crop(&page(rng, W, 300, seed), 0, W, 0, H);
    let (a, b) = (view(&mut rng, 13), view(&mut rng, 14));
    let moved = |frame: &Vec<Vec<[u8; 4]>>| {
        let mut f = frame.clone();
        f[70][200..206].fill([0, 0, 0, 255]);
        f
    };
    let report = scan(&sorted(vec![
        shot("a0.png", &a)?,
        shot("a1.png", &moved(&a))?,
        shot("b0.png", &b)?,
        shot("b1.png", &moved(&b))?,
    ]))?;
    // Which of two near copies is kept follows content (kata zeye), so
    // only the sets are compared here.
    let mut sets: Vec<Vec<String>> = report
        .duplicates
        .iter()
        .map(|d| {
            let mut set = d.copies.clone();
            set.push(d.kept.clone());
            set.sort();
            set
        })
        .collect();
    sets.sort();
    assert_eq!(sets, [["a0.png", "a1.png"], ["b0.png", "b1.png"]]);
    assert!(report.ambiguous.is_empty());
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
    // Identical copies keep the first name; which of two near copies is
    // kept follows content (kata zeye), so only that set is compared.
    let dupes: Vec<_> = report
        .duplicates
        .iter()
        .map(|d| {
            let mut set = d.copies.clone();
            set.push(d.kept.clone());
            set.sort();
            (set, d.exact.then(|| d.kept.clone()))
        })
        .collect();
    assert_eq!(
        dupes,
        [
            (
                vec!["a.png".to_string(), "b.png".to_string()],
                Some("a.png".to_string())
            ),
            (vec!["n.png".to_string(), "o.png".to_string()], None),
        ],
        "duplicate sets"
    );
    let groups: Vec<_> = report.groups.iter().map(|g| g.shots.clone()).collect();
    assert_eq!(groups, [["a.png", "d.png"]], "one copy joins");
    Ok(())
}

// Three shots join a fourth at one height. The middle one matches each of
// the others well enough, the outer two do not match each other, and no
// two are near duplicates. Which neighbours the layout check compares must
// not follow the names, or a rename moves the group between ambiguous and
// unjoinable.
#[test]
fn shots_at_one_height_are_checked_in_content_order() -> Result<()> {
    let mut rng = Rng(23);
    let content = page(&mut rng, W, 300, 16);
    let other = page(&mut rng, W, 300, 17);
    let below = crop(&content, 0, W, 90, H);
    // A changed row near each edge keeps the pair's fixed-bar cut small.
    let altered = |edges: [usize; 2], rows: std::ops::Range<usize>| {
        let mut f = below.clone();
        for y in rows.chain(edges) {
            f[y].clone_from(&other[y]);
        }
        f
    };
    let (a, b, c) = (
        altered([3, 136], 60..72),
        below.clone(),
        altered([4, 135], 100..112),
    );
    let top = crop(&content, 0, W, 0, H);
    let disposition = |names: [&str; 3]| -> Result<(usize, usize, usize)> {
        let report = scan(&sorted(vec![
            shot(names[0], &a)?,
            shot(names[1], &b)?,
            shot(names[2], &c)?,
            shot("z.png", &top)?,
        ]))?;
        Ok((
            report.groups.len(),
            report.ambiguous.len(),
            report.unjoinable.len(),
        ))
    };
    let first = disposition(["a.png", "b.png", "c.png"])?;
    assert_eq!(
        first,
        disposition(["b.png", "a.png", "c.png"])?,
        "renaming changed the disposition"
    );
    assert_eq!(
        first,
        disposition(["a.png", "c.png", "b.png"])?,
        "renaming changed the disposition"
    );
    Ok(())
}

// Two near duplicates each match the other, so either could be kept: the
// choice follows content, and swapping their names keeps the same image
// (kata zeye).
#[test]
fn the_kept_near_duplicate_does_not_depend_on_names() -> Result<()> {
    let mut rng = Rng(5);
    let near = crop(&page(&mut rng, W, 300, 14), 0, W, 0, H);
    let mut cursor = near.clone();
    cursor[70][200..206].fill([0, 0, 0, 255]);
    let kept = |plain: &str, marked: &str| -> Result<String> {
        let report = scan(&sorted(vec![shot(plain, &near)?, shot(marked, &cursor)?]))?;
        let [d] = report.duplicates.as_slice() else {
            panic!("one duplicate set: {:?}", report.duplicates);
        };
        Ok(if d.kept == plain { "plain" } else { "marked" }.to_string())
    };
    assert_eq!(
        kept("n.png", "o.png")?,
        kept("o.png", "n.png")?,
        "same image kept"
    );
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
fn part_mode_writes_both_sides_of_a_break_pixel_for_pixel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let content = page(&mut Rng(213), W, 600, 19);
    let paths: Vec<_> = ["z", "m", "b", "a", "q"]
        .map(|name| dir.path().join(format!("{name}.png")))
        .into();
    for (path, y) in paths.iter().zip([0, 90, 260, 350, 495]) {
        let h = H.min(content.len() - y);
        png_io::write(
            path,
            &frame(&content[y..y + h])?,
            &png_io::Metadata::default(),
        )?;
    }
    let out = dir.path().join("parts");
    let result = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("--parts")
        .arg(&out)
        .args(paths.iter().rev())
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        String::from_utf8_lossy(&result.stdout)
            .lines()
            .any(|line| line.starts_with("outside parts: ") && line.ends_with("/q.png")),
        "isolated shot missing"
    );
    assert_eq!(
        std::fs::read_dir(&out)?.count(),
        2,
        "expected two parts across the break"
    );
    let mut starts = Vec::new();
    for name in ["part-001.png", "part-002.png"] {
        let (image, _) = png_io::read(&out.join(name))?;
        assert_eq!(
            (image.width(), image.height()),
            (W, H + 90),
            "part dimensions"
        );
        let start = [0, 260]
            .into_iter()
            .find(|&y| (0..image.height()).all(|i| image.row(i) == content[y + i]))
            .ok_or_else(|| anyhow::anyhow!("part differs from the source pixels"))?;
        starts.push(start);
    }
    starts.sort_unstable();
    assert_eq!(starts, [0, 260], "missing a side of the break");
    let scanned = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("scan")
        .arg(dir.path())
        .arg("--stitch")
        .arg(dir.path().join("scan-parts"))
        .arg("--json")
        .output()?;
    assert!(
        scanned.status.success(),
        "{}",
        String::from_utf8_lossy(&scanned.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&scanned.stdout)?;
    assert_eq!(
        report["groups"].as_array().map(Vec::len),
        Some(2),
        "scan must write both runs"
    );
    assert_eq!(
        report["unjoinable"],
        serde_json::json!([]),
        "an isolated shot is not a failed group"
    );
    Ok(())
}

#[test]
fn split_fork_covers_both_branches_separately_under_renaming() -> Result<()> {
    let mut rng = Rng(23);
    let base = page(&mut rng, W, 300, 17);
    let branch = page(&mut rng, W, 250, 19);
    let mut other = crop(&base, 0, W, 90, H);
    other[50..].clone_from_slice(&branch[..90]);
    let rows = [&base[..H], &base[90..90 + H], &other, &base[180..300]];
    for labels in [["z", "y", "x", "w"], ["a", "b", "c", "d"]] {
        let shots = sorted(
            rows.iter()
                .zip(labels)
                .map(|(r, n)| shot(n, r))
                .collect::<Result<_>>()?,
        );
        let report = screenshot_stitch::scan::parts(&shots, 12)?;
        assert!(!report.ambiguous.is_empty(), "fork was not reported");
        let mut groups: Vec<_> = report
            .groups
            .iter()
            .map(|g| {
                g.shots
                    .iter()
                    .map(|n| labels.iter().position(|&label| label == n).unwrap_or(4))
                    .collect::<Vec<_>>()
            })
            .collect();
        groups.sort();
        assert_eq!(
            groups,
            [vec![0, 2], vec![1, 3]],
            "fork branches must stay separate and cover all four shots"
        );
    }
    Ok(())
}

#[test]
fn bounded_part_search_keeps_its_cover_and_reports_the_limit() -> Result<()> {
    let row = |y: u16| {
        let [hi, lo] = y.to_be_bytes();
        (0..48).map(|x| [x, hi, lo, 255]).collect::<Vec<_>>()
    };
    let mut shots = Vec::new();
    for start in [0, 20, 40, 60] {
        let rows: Page = (start..start + 80).map(row).collect();
        shots.push(shot(&format!("base-{start:02}"), &rows)?);
    }
    // Only the last base shot can precede either continuation.
    for start in [1000, 2000] {
        let rows: Page = (120..140).chain(start..start + 60).map(row).collect();
        shots.push(shot(&format!("fork-{start}"), &rows)?);
    }
    let report = screenshot_stitch::scan::parts(&shots, 12)?;
    let mut placed: Vec<_> = report.groups.iter().flat_map(|g| &g.shots).collect();
    placed.sort();
    placed.dedup();
    assert_eq!(
        placed.len(),
        5,
        "keep the five-shot cover at the search limit"
    );
    assert!(
        report
            .ambiguous
            .iter()
            .any(|a| a.reason.contains("search reached its limit")
                && a.shots.len() == shots.len()
                && shots.iter().all(|s| a.shots.contains(&s.name))),
        "name the component that reached the part search limit"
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
    let mut named: Vec<_> = report
        .ambiguous
        .iter()
        .map(|a| {
            let mut s = a.shots.clone();
            s.sort();
            s
        })
        .collect();
    named.sort();
    assert_eq!(
        named,
        [["a.png", "b.png", "c.png"]],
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

fn noise(rng: &mut Rng, width: usize, height: usize) -> Page {
    (0..height)
        .map(|_| {
            (0..width)
                .map(|_| {
                    let b = rng.next().to_le_bytes();
                    [b[0], b[1], b[2], 255]
                })
                .collect()
        })
        .collect()
}

// Every name a report mentions as a shot it acted on or could not place.
fn listed(r: &screenshot_stitch::scan::Report) -> Vec<String> {
    let mut names: Vec<String> = r.groups.iter().flat_map(|g| g.shots.clone()).collect();
    names.extend(r.ambiguous.iter().flat_map(|a| a.shots.clone()));
    names.extend(r.unjoinable.iter().flat_map(|a| a.shots.clone()));
    names.extend(r.contained.iter().map(|c| c.inner.clone()));
    names.extend(r.duplicates.iter().flat_map(|d| d.copies.clone()));
    names.sort();
    names
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    permutations(n - 1)
        .into_iter()
        .flat_map(|p| {
            (0..n).map(move |i| {
                let mut q = p.clone();
                q.insert(i, n - 1);
                q
            })
        })
        .collect()
}

// Scans `crops` (in scroll order) under every assignment of `names`, and
// returns each naming's scroll order with the report.
fn under_every_naming(
    crops: &[Vec<Vec<Pixel>>],
    names: &[&str],
) -> Result<Vec<(Vec<String>, screenshot_stitch::scan::Report)>> {
    permutations(names.len())
        .into_iter()
        .map(|perm| {
            let order: Vec<String> = perm.iter().map(|&n| names[n].to_string()).collect();
            let shots = order
                .iter()
                .zip(crops)
                .map(|(name, rows)| shot(name, rows))
                .collect::<Result<_>>()?;
            Ok((order, scan(&sorted(shots))?))
        })
        .collect()
}

// Two shots of one size that match on 85 of 100 rows at the same place:
// short of a near duplicate and of a containment, so a possible
// containment. Each shot lies inside the other alike, so the report must
// not depend on which name sorts first.
#[test]
fn a_same_size_possible_containment_does_not_depend_on_names() -> Result<()> {
    let first = noise(&mut Rng(91), 400, 100);
    let mut second = first.clone();
    let other = noise(&mut Rng(92), 400, 100);
    for y in (5..100).step_by(7).take(15) {
        second[y] = other[y].clone();
    }
    let crops = [first, second];
    let mut outcomes = Vec::new();
    for (order, report) in under_every_naming(&crops, &["a.png", "b.png"])? {
        let crop = |name: &str| order.iter().position(|n| n == name);
        let possible: Vec<_> = report
            .possibly_contained
            .iter()
            .map(|c| (crop(&c.inner), crop(&c.outer), c.dy, c.dx, c.matched))
            .collect();
        outcomes.push(possible);
    }
    assert_eq!(outcomes[0].len(), 1, "{outcomes:?}");
    assert!(outcomes.iter().all(|o| *o == outcomes[0]), "{outcomes:?}");
    Ok(())
}

// Two shots of one size whose rows alternate two colours, the second in the
// opposite phase: shifting either way by one column matches every row, a
// tie. The offset reported for the pair must not follow the names.
#[test]
fn a_tied_same_size_containment_does_not_depend_on_names() -> Result<()> {
    let rows = |phase: usize| -> Vec<Vec<Pixel>> {
        (0..12u8)
            .map(|r| {
                (0..40)
                    .map(|x| {
                        if (x + phase).is_multiple_of(2) {
                            [r * 20, 10, 200, 255]
                        } else {
                            [10, r * 20, 90, 255]
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let crops = [rows(0), rows(1)];
    let mut outcomes = Vec::new();
    for (order, report) in under_every_naming(&crops, &["a.png", "b.png"])? {
        let crop = |name: &str| order.iter().position(|n| n == name);
        let mut placed: Vec<_> = report
            .possibly_contained
            .iter()
            .chain(&report.contained)
            .map(|c| (crop(&c.inner), crop(&c.outer), c.dy, c.dx))
            .collect();
        placed.sort();
        outcomes.push(placed);
    }
    assert_eq!(outcomes[0].len(), 1, "{outcomes:?}");
    assert!(outcomes.iter().all(|o| *o == outcomes[0]), "{outcomes:?}");
    Ok(())
}

// Shots at page rows 0, 50 and 110 of a page whose rows 0-119 repeat every
// 50 rows: the first two share a 70-row apparent header, taller than their
// 50-row step. Every shot is still reported, the same under every naming.
#[test]
fn a_repeat_taller_than_the_step_drops_no_shot() -> Result<()> {
    let mut page = noise(&mut Rng(81), 400, 210);
    for y in 50..120 {
        page[y] = page[y - 50].clone();
    }
    let crops: Vec<_> = [0, 50, 110]
        .iter()
        .map(|&y| crop(&page, 0, 400, y, 100))
        .collect();
    let names = ["a.png", "b.png", "c.png"];
    let mut outcomes = Vec::new();
    for (order, report) in under_every_naming(&crops, &names)? {
        assert_eq!(
            listed(&report),
            names,
            "{order:?}: each shot in exactly one list"
        );
        outcomes.push(report.groups.is_empty());
    }
    assert!(
        outcomes.iter().all(|o| *o == outcomes[0]),
        "outcome depends on names"
    );
    Ok(())
}

// A noise page whose rows 120-159 repeat rows 60-99, cut into 100-row shots
// at page rows 0, 60 and 120, and a fourth at 180 that joins only the third
// (kata 74p2). Each neighbouring pair of the first three holds the repeat
// at the same screen rows, where it looks like a fixed bar.
#[test]
fn repeated_passage_is_reported_the_same_under_every_naming() -> Result<()> {
    let mut rng = Rng(74);
    let mut page = noise(&mut rng, 400, 280);
    for y in 120..160 {
        page[y] = page[y - 60].clone();
    }
    // Then again with a real 30-row header on every shot.
    let header = noise(&mut rng, 400, 30);
    for bar in [0, 30] {
        let crops: Vec<Vec<Vec<Pixel>>> = [0, 60, 120, 180]
            .iter()
            .map(|&y| {
                header[..bar]
                    .iter()
                    .cloned()
                    .chain(crop(&page, 0, 400, y, 100))
                    .collect()
            })
            .collect();
        repeated_passage_under_every_naming(&crops, 280 + bar)?;
    }
    Ok(())
}

fn repeated_passage_under_every_naming(crops: &[Vec<Vec<Pixel>>], height: usize) -> Result<()> {
    let names = ["a.png", "b.png", "c.png", "d.png"];
    let mut outcomes = Vec::new();
    for (order, report) in under_every_naming(crops, &names)? {
        assert_eq!(
            listed(&report),
            names,
            "{order:?}: each shot in exactly one list"
        );
        let outcome = if let [group] = &report.groups[..] {
            assert_eq!(group.shots, order, "{order:?}: group order");
            let frames = crops
                .iter()
                .map(|rows| frame(rows))
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(
                compose(&frames, &plan(&frames)?)?.height(),
                height,
                "{order:?}: the group stitches to the page"
            );
            "group"
        } else {
            assert!(
                report.groups.is_empty() && report.ambiguous.len() == 1,
                "{order:?}: neither one group nor one ambiguity"
            );
            "ambiguous"
        };
        outcomes.push((order, outcome));
    }
    assert!(
        outcomes.iter().all(|(_, o)| *o == outcomes[0].1),
        "outcome depends on names: {outcomes:?}"
    );
    Ok(())
}

// Shots at page rows 0, 50 and 100 of a page whose rows 110-149 repeat
// rows 60-99, so the first two end in the same 40 rows, which look like a
// fixed footer between them; the repeat is weaker than the 50-row joins.
// Upside down, the same rows look like a fixed header instead. Either way
// the shots form one group that stitches to the page.
#[test]
fn a_repeat_at_the_same_screen_rows_still_joins() -> Result<()> {
    let mut page = noise(&mut Rng(79), 400, 200);
    for y in 110..150 {
        page[y] = page[y - 50].clone();
    }
    let upside_down: Page = page.iter().rev().cloned().collect();
    let names = ["a.png", "b.png", "c.png"];
    for (label, rows) in [("upright", &page), ("upside down", &upside_down)] {
        let crops: Vec<_> = [0, 50, 100]
            .iter()
            .map(|&y| crop(rows, 0, 400, y, 100))
            .collect();
        for (order, report) in under_every_naming(&crops, &names)? {
            assert_eq!(
                report
                    .groups
                    .iter()
                    .map(|g| g.shots.clone())
                    .collect::<Vec<_>>(),
                std::slice::from_ref(&order),
                "{label} {order:?}: one group in scroll order; ambiguous {:?}, unjoinable {:?}",
                report
                    .ambiguous
                    .iter()
                    .map(|a| &a.reason)
                    .collect::<Vec<_>>(),
                report
                    .unjoinable
                    .iter()
                    .map(|a| &a.reason)
                    .collect::<Vec<_>>()
            );
            let dys: Vec<usize> = report.groups[0].joins.iter().map(|j| j.dy).collect();
            assert_eq!(dys, [50, 50], "{label} {order:?}: join offsets");
        }
    }
    Ok(())
}

// Shots with the same 20-row chrome at top and bottom that share five
// scrolling rows: too few to join, but listed as a weak match, though the
// whole frames match 20 rows of chrome.
#[test]
fn a_weak_match_beside_shared_chrome_is_still_listed() -> Result<()> {
    let mut rng = Rng(80);
    let chrome = noise(&mut rng, 400, 20);
    let body = noise(&mut rng, 400, 155);
    let framed = |rows: &[Vec<Pixel>]| -> Vec<Vec<Pixel>> {
        chrome.iter().chain(rows).chain(&chrome).cloned().collect()
    };
    let shots = vec![
        shot("a.png", &framed(&body[0..80]))?,
        shot("b.png", &framed(&body[75..155]))?,
    ];
    let report = scan(&shots)?;
    assert!(report.groups.is_empty(), "five rows joined");
    assert!(
        report
            .weak
            .iter()
            .any(|j| j.from == "a.png" && j.to == "b.png" && j.dy == 75 && j.matched == 5),
        "weak match lost: {:?}",
        report
            .weak
            .iter()
            .map(|j| (&j.from, &j.to, j.dy, j.matched))
            .collect::<Vec<_>>()
    );
    Ok(())
}

// D, A, B and C at page rows 0, 85, 145 and 205: D joins A on 15 rows, A
// joins B and B joins C on 40, and A's last 20 rows repeat as C's first 20,
// a weaker join that disagrees. The layout must not depend on which shot
// the spanning tree starts from.
#[test]
fn a_weaker_repeat_beside_a_weak_join_does_not_depend_on_names() -> Result<()> {
    let mut page = noise(&mut Rng(75), 400, 305);
    for y in 205..225 {
        page[y] = page[y - 40].clone();
    }
    let crops: Vec<_> = [0, 85, 145, 205]
        .iter()
        .map(|&y| crop(&page, 0, 400, y, 100))
        .collect();
    let names = ["a.png", "b.png", "c.png", "d.png"];
    for (order, report) in under_every_naming(&crops, &names)? {
        assert_eq!(
            report
                .groups
                .iter()
                .map(|g| g.shots.clone())
                .collect::<Vec<_>>(),
            std::slice::from_ref(&order),
            "{order:?}: one group in scroll order; ambiguous: {:?}",
            report
                .ambiguous
                .iter()
                .map(|a| &a.reason)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

// Same-size shots A, B and C, where B differs from A in rows 0-5 and C from
// B in rows 6-11: A-B and B-C are near duplicates, A-C is not. D continues
// the page below their shared tail (kata 4vng). Which copies collapse, and
// so the groups, must not depend on the names.
#[test]
fn a_near_duplicate_chain_does_not_depend_on_names() -> Result<()> {
    let mut rng = Rng(77);
    let page = noise(&mut rng, 400, 160);
    let first = page[0..100].to_vec();
    let mut second = first.clone();
    second[0..6].clone_from_slice(&noise(&mut rng, 400, 6));
    let mut third = second.clone();
    third[6..12].clone_from_slice(&noise(&mut rng, 400, 6));
    let below = page[60..160].to_vec();
    let crops = [first, second, third, below];
    let names = ["a.png", "b.png", "c.png", "d.png"];
    let mut outcomes = Vec::new();
    for (order, report) in under_every_naming(&crops, &names)? {
        // The report with each name replaced by its shot's role, A to D.
        let role =
            |name: &String| ["A", "B", "C", "D"][order.iter().position(|n| n == name).unwrap_or(0)];
        let roles = |names: &[String]| names.iter().map(role).collect::<Vec<_>>().join("");
        let sorted_roles = |names: &[String]| {
            let mut r: Vec<_> = names.iter().map(role).collect();
            r.sort_unstable();
            r.join("")
        };
        let mut seen = listed(&report);
        seen.dedup();
        assert_eq!(seen.len(), 4, "{order:?}: every shot listed once: {seen:?}");
        outcomes.push((
            report
                .groups
                .iter()
                .map(|g| roles(&g.shots))
                .collect::<Vec<_>>(),
            report
                .duplicates
                .iter()
                .map(|d| format!("{}<{}", role(&d.kept), sorted_roles(&d.copies)))
                .collect::<Vec<_>>(),
            report
                .ambiguous
                .iter()
                .map(|a| sorted_roles(&a.shots))
                .collect::<Vec<_>>(),
        ));
    }
    assert!(
        outcomes.iter().all(|o| *o == outcomes[0]),
        "outcome depends on names: {:?}",
        outcomes.iter().collect::<std::collections::BTreeSet<_>>()
    );
    // B matches both others, so A and C collapse onto it and B joins D.
    assert_eq!(
        outcomes[0],
        (vec!["BD".to_string()], vec!["B<AC".to_string()], vec![]),
        "chain outcome"
    );
    Ok(())
}

// Four same-size shots, each differing from the one before in six more
// rows: a chain of near duplicates in which no shot matches all the others.
#[test]
fn a_near_duplicate_chain_without_a_centre_is_ambiguous() -> Result<()> {
    let mut rng = Rng(78);
    let mut shot_rows = vec![noise(&mut rng, 400, 100)];
    for k in 0..3 {
        let mut next = shot_rows[k].clone();
        next[6 * k..6 * k + 6].clone_from_slice(&noise(&mut rng, 400, 6));
        shot_rows.push(next);
    }
    let names = ["a.png", "b.png", "c.png", "d.png"];
    for (order, report) in under_every_naming(&shot_rows, &names)? {
        assert!(
            report.duplicates.is_empty() && report.ambiguous.len() == 1 && listed(&report) == names,
            "{order:?}: duplicates {:?}, ambiguous {:?}",
            report
                .duplicates
                .iter()
                .map(|d| (&d.kept, &d.copies))
                .collect::<Vec<_>>(),
            report
                .ambiguous
                .iter()
                .map(|a| &a.shots)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

// Shots whose 20-row header and footer are the same rows: a joins b through
// its body, and c shares only that chrome with them. Bottom chrome over top
// chrome matches 20 rows, which alone must not join c.
#[test]
fn shared_chrome_alone_joins_nothing() -> Result<()> {
    let mut rng = Rng(76);
    let chrome = noise(&mut rng, 400, 20);
    let body = noise(&mut rng, 400, 120);
    let other = noise(&mut rng, 400, 80);
    let framed = |rows: &[Vec<Pixel>]| -> Vec<Vec<Pixel>> {
        chrome.iter().chain(rows).chain(&chrome).cloned().collect()
    };
    let shots = vec![
        shot("a.png", &framed(&body[0..80]))?,
        shot("b.png", &framed(&body[40..120]))?,
        shot("c.png", &framed(&other))?,
    ];
    let report = scan(&shots)?;
    assert_eq!(
        report
            .groups
            .iter()
            .map(|g| g.shots.clone())
            .collect::<Vec<_>>(),
        [["a.png", "b.png"]],
        "chrome joined c; ambiguous: {:?}",
        report
            .ambiguous
            .iter()
            .map(|a| &a.reason)
            .collect::<Vec<_>>()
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
