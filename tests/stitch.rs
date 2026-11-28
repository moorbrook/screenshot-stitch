use anyhow::{Context, Result};

mod common;
use screenshot_stitch::{Frame, Pixel, compose, plan, png_io};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/reference")
        .join(name)
}

#[test]
fn reference_both_orders() -> Result<()> {
    let mut frames = [
        png_io::read(&fixture("top.png"))?.0,
        png_io::read(&fixture("bottom.png"))?.0,
    ];
    for first in [0, 1] {
        let layout = plan(&frames)?;
        let p = &layout.placements;
        assert_eq!(
            (p[0].frame, p[0].x, p[1].x, p[1].y),
            (first, 13, 0, 943),
            "reference order and offset"
        );
        let image = compose(&frames, &layout)?;
        assert_eq!(
            (image.width(), image.height()),
            (1988, 2500),
            "reference canvas"
        );
        let bg = frames[first].row(0)[0];
        for y in 0..2500 {
            let (src, x) = if y < 943 {
                (frames[first].row(y), 13)
            } else {
                (frames[1 - first].row(y - 943), 0)
            };
            let row = image.row(y);
            assert!(
                row[x..x + src.len()] == *src
                    && row[..x]
                        .iter()
                        .chain(&row[x + src.len()..])
                        .all(|p| *p == bg),
                "reference pixels at row {y}"
            );
        }
        frames.swap(0, 1);
    }
    Ok(())
}

#[test]
fn shuffled_crops_rebuild_original() -> Result<()> {
    const WIDTH: usize = 201;
    // A footer this tall is over 20% of the 30-row overlap, so it must be
    // recognised as fixed for the join to be accepted.
    const FOOTER: u8 = 12;
    let fixture = png_io::read(&fixture("top.png"))?.0;
    let bg = fixture.row(0)[0];
    let mut original = vec![vec![bg; WIDTH]; 181 + usize::from(FOOTER)];
    for (y, row) in original[1..181].iter_mut().enumerate() {
        row[16..188].copy_from_slice(&fixture.row(7 * y + 10)[48..220]);
    }
    let bar = |width: usize, color: Pixel| {
        let mut row = vec![bg; width];
        row[2] = color;
        row[0] = color;
        row
    };
    original[0][..194].copy_from_slice(&bar(194, [1; 4]));
    for k in 0..FOOTER {
        original[181 + usize::from(k)][4..].copy_from_slice(&bar(197, [2 + k; 4]));
    }
    let crop = |x: usize, w: usize, start: usize, end: usize| {
        let mut pixels = bar(w, [1; 4]);
        for row in &original[(start + 1)..=end] {
            pixels.extend_from_slice(&row[x..x + w]);
        }
        for k in 0..FOOTER {
            pixels.extend(bar(w, [2 + k; 4]));
        }
        Frame::new(w, pixels)
    };
    let shots = [
        crop(4, 197, 109, 180)?,
        crop(0, 194, 0, 87)?,
        crop(7, 187, 52, 139)?,
    ];
    let image = compose(&shots, &plan(&shots)?)?;
    assert_eq!(
        (image.width(), image.height()),
        (WIDTH, 181 + usize::from(FOOTER)),
        "shuffled canvas dimensions"
    );
    for (y, row) in original.iter().enumerate() {
        assert!(
            image.row(y) == row,
            "shuffled crop/header/footer pixels at row {y}"
        );
    }
    Ok(())
}

fn lines(ids: &[u8]) -> Result<Frame> {
    let bg = [0, 0, 0, 255];
    let mut pixels = vec![];
    for &id in ids {
        pixels.extend([bg, if id == 0 { bg } else { [id, 3, 1, 255] }, bg, bg]);
    }
    Frame::new(4, pixels)
}

#[test]
fn repeated_text_prefers_most_matching_rows() -> Result<()> {
    let frames = [
        lines(&[8, 1, 2, 1, 2, 1, 2, 1, 2])?,
        lines(&[1, 2, 1, 2, 1, 2, 9])?,
    ];
    let image = compose(&frames, &plan(&frames)?)?;
    assert_eq!(
        image.height(),
        10,
        "repeated text should retain longest supported overlap"
    );
    Ok(())
}

#[test]
fn cli_reference() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("joined.png");
    let result = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("-o")
        .arg(&out)
        .arg(fixture("bottom.png"))
        .arg(fixture("top.png"))
        .output()?;
    assert!(
        result.status.success(),
        "CLI rejected reference pair: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (image, meta) = png_io::read(&out)?;
    assert_eq!(
        (image.width(), image.height()),
        (1988, 2500),
        "CLI output dimensions"
    );
    let (_, input) = png_io::read(&fixture("bottom.png"))?;
    assert_eq!(
        (meta.srgb, meta.dimensions.map(|d| (d.xppu, d.yppu, d.unit))),
        (
            input.srgb,
            input.dimensions.map(|d| (d.xppu, d.yppu, d.unit))
        ),
        "CLI output PNG metadata"
    );
    Ok(())
}

#[test]
fn cli_text_reads_each_column_top_to_bottom() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let shot = dir.path().join("columns.png");
    let output = dir.path().join("stitched.png");
    let text = dir.path().join("stitched.txt");
    let width = 580;
    let mut pixels = vec![[255; 4]; width * 390];
    let glyph = |c| match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'G' => [14, 17, 16, 23, 17, 17, 14],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        _ => unreachable!("unknown fixture glyph {c}"),
    };
    for (word, left, top) in [
        ("ORANGEORANGEORANGE", 40, 25),
        ("APPLE", 40, 110),
        ("PEAR", 40, 210),
        ("GRAPE", 40, 310),
        ("ORANGE", 340, 135),
        ("GRAPE", 340, 235),
        ("APPLE", 340, 335),
    ] {
        for (i, c) in word.chars().enumerate() {
            for (row, mask) in glyph(c).into_iter().enumerate() {
                for col in 0..5 {
                    if mask & (16 >> col) != 0 {
                        let x = left + (i * 6 + col) * 4;
                        let y = top + row * 4;
                        for dy in 0..4 {
                            pixels[(y + dy) * width + x..][..4].fill([0, 0, 0, 255]);
                        }
                    }
                }
            }
        }
    }
    png_io::write(
        &shot,
        &Frame::new(width, pixels)?,
        &png_io::Metadata::default(),
    )?;
    std::fs::write(
        dir.path().join("json.py"),
        "with open(__file__ + '.imported', 'w'):\n    pass\n",
    )?;
    let result = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .current_dir(dir.path())
        .env("PYTHONPATH", dir.path())
        .arg("-o")
        .arg(&output)
        .arg("--text")
        .arg(&text)
        .arg(&shot)
        .output()?;
    assert!(
        !dir.path().join("json.py.imported").exists(),
        "OCR imported Python code from the input folder"
    );
    assert!(
        result.status.success(),
        "CLI rejected OCR fixture: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    verify_ocr_column_rows(&text, &dir.path().join("stitched.txt.boxes.json"))?;
    assert_eq!(std::fs::read(&output)?, std::fs::read(&shot)?);
    Ok(())
}

fn verify_ocr_column_rows(text: &Path, sidecar: &Path) -> Result<()> {
    let boxes: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(sidecar)?)?;
    let words: Vec<_> = boxes.iter().map(|line| line["text"].as_str()).collect();
    assert_eq!(
        words,
        std::fs::read_to_string(text)?
            .lines()
            .map(Some)
            .collect::<Vec<_>>(),
        "sidecar rows must follow the printed transcript"
    );
    assert_eq!(
        boxes.len(),
        7,
        "each rendered line needs a separate OCR row"
    );
    for (line, (left, top)) in boxes.iter().zip([
        (40, 25),
        (40, 110),
        (40, 210),
        (40, 310),
        (340, 135),
        (340, 235),
        (340, 335),
    ]) {
        let x = line["left"].as_u64().context("OCR row has no left edge")?;
        let y = line["top"].as_u64().context("OCR row has no top edge")?;
        assert!(
            x.abs_diff(left) < 40 && y.abs_diff(top) < 20,
            "OCR must read the heading, then down the left column before reading the right column"
        );
    }
    for line in boxes {
        let confidence = line["confidence"]
            .as_f64()
            .filter(|score| (0.0..=1.0).contains(score))
            .ok_or_else(|| anyhow::anyhow!("OCR box lacks a valid confidence"))?;
        assert_eq!(line["low_confidence"].as_bool(), Some(confidence < 0.8));
    }
    Ok(())
}

#[test]
fn blank_rows_cannot_connect_unrelated_shots() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("first.png");
    let b = dir.path().join("second.png");
    let out = dir.path().join("out.png");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_stitch"))
            .arg("-o")
            .arg(&out)
            .arg(&b)
            .arg(&a)
            .output()
    };
    let meta = png_io::Metadata::default();
    png_io::write(&a, &lines(&[1, 0, 0, 0, 2, 0, 3, 0, 4, 0])?, &meta)?;
    png_io::write(&b, &lines(&[5, 0, 0, 0, 6, 0, 7, 0, 8, 0])?, &meta)?;
    let refused = run()?;
    assert!(!refused.status.success(), "unrelated screenshots accepted");
    let msg = String::from_utf8_lossy(&refused.stderr);
    assert!(
        msg.contains("overlap") && msg.contains("first.png") && msg.contains("second.png"),
        "refusal must name the shots: {msg}"
    );
    assert!(!out.exists(), "refusal wrote output");
    let near = [
        lines(&[1, 0, 7, 0, 8, 0, 9, 0, 5, 0])?,
        lines(&[7, 0, 8, 0, 9, 0, 6, 0, 3, 0])?,
    ];
    assert!(
        plan(&near).is_err(),
        "blank rows lifted a 3-of-4 text match over the cutoff"
    );
    png_io::write(&b, &lines(&[2, 0, 3, 0, 4, 0, 8, 0])?, &meta)?;
    assert!(run()?.status.success(), "overlapping variant refused");
    assert_eq!(
        png_io::read(&out)?.0.height(),
        12,
        "overlapping variant height"
    );
    Ok(())
}

#[test]
fn stationary_border_is_insufficient_evidence() -> Result<()> {
    let capture = |start: u8, marker: u8, rows: u8| {
        let mut pixels = Vec::new();
        for offset in 0..rows {
            let id = start + offset;
            let ink = if id.is_multiple_of(11) {
                [id, marker, 1, 255]
            } else {
                [0, 0, 0, 255]
            };
            pixels.extend([[1, 1, 1, 255], [0, 0, 0, 255], ink, [0, 0, 0, 255]]);
        }
        Frame::new(4, pixels)
    };
    // The 35-row pair stays under the 32-repeat cutoff, so only the
    // neighbour rule removes its border rows.
    for (first, start, rows, height) in [(80, 35, 80, 115), (80, 55, 30, 85), (35, 11, 35, 46)] {
        let unrelated = [capture(0, 1, first)?, capture(start, 2, rows)?];
        assert!(
            plan(&unrelated).is_err(),
            "stationary border joined unrelated {rows}-row capture"
        );
        let overlapping = [capture(0, 1, first)?, capture(start, 1, rows)?];
        assert_eq!(
            plan(&overlapping)?.height,
            height,
            "distinctive rows should place bordered {rows}-row capture"
        );
    }
    Ok(())
}

#[test]
fn zebra_stripes_are_insufficient_evidence() -> Result<()> {
    // Alternating stripe rows repeat without touching, so only the sparse
    // ink rows (marked per capture) can place a join.
    let capture = |start: usize, rows: usize, marker: u8| {
        let mut pixels = Vec::new();
        for y in start..start + rows {
            let stripe = if y % 2 == 0 {
                [10, 10, 10, 255]
            } else {
                [20, 20, 20, 255]
            };
            for x in 0..64 {
                let ink = y % 7 == 0 && x == (y / 7) % 50;
                pixels.push(match (ink, x) {
                    (true, _) => [200, u8::try_from(y % 256)?, marker, 255],
                    (false, 3) => [9, 9, 9, 255],
                    _ => stripe,
                });
            }
        }
        Frame::new(64, pixels)
    };
    let unrelated = [capture(0, 200, 1)?, capture(160, 60, 2)?];
    assert!(
        plan(&unrelated).is_err(),
        "zebra stripes joined unrelated captures"
    );
    let overlapping = [capture(0, 200, 1)?, capture(160, 60, 1)?];
    assert_eq!(
        plan(&overlapping)?.height,
        220,
        "ink rows should place striped captures"
    );
    Ok(())
}

#[test]
fn stationary_run_counts_toward_row_repeats() -> Result<()> {
    // Row 5 appears 36 times in the first capture: a 33-row run and three
    // isolated copies. It repeats too often to place a join, even though
    // only the isolated copies survive the neighbour rule.
    let mut first = vec![1];
    first.extend([5; 33]);
    first.extend([2, 3, 4, 5, 0, 5, 0, 5]);
    let unrelated = [lines(&first)?, lines(&[5, 0, 5, 0, 5, 7, 8])?];
    assert!(
        plan(&unrelated).is_err(),
        "frequent row joined unrelated captures"
    );
    let overlapping = [lines(&first)?, lines(&[2, 3, 4, 5, 0, 5, 0, 5, 7, 8])?];
    assert_eq!(
        plan(&overlapping)?.height,
        44,
        "distinct rows should place the capture beside the frequent row"
    );
    Ok(())
}

#[test]
fn colliding_rows_are_not_a_fixed_header() -> Result<()> {
    // With the hash base B = 2^40 + 435, pixel deltas [1, -870, 435^2]
    // over three columns hash to zero mod 2^64, so `top` and `first`
    // collide while differing in every pixel. A distinct row separates
    // them in the first capture, so only the header comparison sees both.
    let row = |values: [u32; 3]| values.map(u32::to_le_bytes);
    let first = [0xFF00_1000, 0xFF00_5000, 0xFF00_7000];
    let top = [first[0] + 1, first[1] - 870, first[2] + 189_225];
    let rows = [
        first,
        [0xFF00_2000, 0xFF00_6000, 0xFF00_8000],
        [0xFF00_3000, 0xFF00_6100, 0xFF00_9000],
    ];
    let next = [0xFF00_4000, 0xFF00_6200, 0xFF00_A000];
    let a: Vec<Pixel> = [
        top,
        [0xFF00_0100, 0xFF00_0200, 0xFF00_0300],
        rows[0],
        rows[1],
        rows[2],
    ]
    .into_iter()
    .flat_map(row)
    .collect();
    let b: Vec<Pixel> = [rows[0], rows[1], rows[2], next]
        .into_iter()
        .flat_map(row)
        .collect();
    let frames = [Frame::new(3, a)?, Frame::new(3, b)?];
    assert_eq!(
        plan(&frames)?.height,
        6,
        "colliding top rows were taken for a fixed header"
    );
    Ok(())
}

fn stitch(args: &[&std::ffi::OsStr]) -> Result<std::process::Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_stitch"))
        .args(args)
        .output()?)
}

// Two shots that join to a 12-row image, as first.png and second.png.
fn small_pair(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let a = dir.join("first.png");
    let b = dir.join("second.png");
    let meta = png_io::Metadata::default();
    png_io::write(&a, &lines(&[1, 0, 0, 0, 2, 0, 3, 0, 4, 0])?, &meta)?;
    png_io::write(&b, &lines(&[2, 0, 3, 0, 4, 0, 8, 0])?, &meta)?;
    Ok((a, b))
}

fn names(dir: &Path) -> Result<Vec<String>> {
    let mut names = std::fs::read_dir(dir)?
        .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<Vec<_>>>()?;
    names.sort();
    Ok(names)
}

#[test]
fn existing_output_is_kept_unless_forced() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let out = dir.path().join("out.png");
    std::fs::write(&out, b"keep")?;
    #[cfg(unix)]
    std::fs::set_permissions(&out, std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    let refused = stitch(&["-o".as_ref(), out.as_ref(), a.as_ref(), b.as_ref()])?;
    let msg = String::from_utf8_lossy(&refused.stderr);
    assert!(
        !refused.status.success() && msg.contains("out.png") && msg.contains("exists"),
        "existing output overwritten or not named: {msg}"
    );
    assert_eq!(std::fs::read(&out)?, b"keep", "refusal changed the file");
    assert_eq!(
        names(dir.path())?,
        ["first.png", "out.png", "second.png"],
        "refusal left a file behind"
    );
    let forced = stitch(&[
        "--force".as_ref(),
        "-o".as_ref(),
        out.as_ref(),
        a.as_ref(),
        b.as_ref(),
    ])?;
    assert!(
        forced.status.success(),
        "--force refused: {}",
        String::from_utf8_lossy(&forced.stderr)
    );
    assert_eq!(png_io::read(&out)?.0.height(), 12, "forced output height");
    #[cfg(unix)]
    assert_eq!(
        std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&out)?.permissions()) & 0o777,
        0o600,
        "--force changed the replaced file's permissions"
    );
    assert_eq!(
        names(dir.path())?,
        ["first.png", "out.png", "second.png"],
        "forced write left a temporary file"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn forced_replace_keeps_group_and_mode() -> Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let out = dir.path().join("out.png");
    std::fs::write(&out, b"keep")?;
    // Another group this user is in, so the replaced file's group differs
    // from the one a new file gets.
    let ids = Command::new("id").arg("-G").output()?;
    let default = std::fs::metadata(&out)?.gid();
    let other = String::from_utf8_lossy(&ids.stdout)
        .split_whitespace()
        .filter_map(|g| g.parse::<u32>().ok())
        .find(|&g| g != default);
    if let Some(group) = other {
        std::os::unix::fs::chown(&out, None, Some(group))?;
    }
    std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o640))?;
    let before = std::fs::metadata(&out)?;
    let forced = stitch(&[
        "--force".as_ref(),
        "-o".as_ref(),
        out.as_ref(),
        a.as_ref(),
        b.as_ref(),
    ])?;
    assert!(forced.status.success(), "--force refused");
    let after = std::fs::metadata(&out)?;
    assert_eq!(
        (after.gid(), after.mode() & 0o777),
        (before.gid(), 0o640),
        "--force changed the replaced file's group or mode (other group {other:?})"
    );
    Ok(())
}

#[test]
fn output_with_a_trailing_slash_is_refused() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let target = dir.path().join("out.png");
    std::fs::write(&target, b"keep")?;
    for (out, force) in [("out.png/", false), ("out.png/", true), ("out.png/.", true)] {
        let out = format!("{}/{out}", dir.path().display());
        let mut args: Vec<&std::ffi::OsStr> =
            vec!["-o".as_ref(), out.as_ref(), a.as_ref(), b.as_ref()];
        if force {
            args.insert(0, "--force".as_ref());
        }
        let refused = stitch(&args)?;
        assert!(
            !refused.status.success(),
            "-o {out} accepted (force {force})"
        );
    }
    assert_eq!(
        names(dir.path())?,
        ["first.png", "out.png", "second.png"],
        "a folder-style name wrote a file"
    );
    assert_eq!(
        std::fs::read(&target)?,
        b"keep",
        "a folder-style name replaced out.png"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn output_symlink_is_replaced_not_written_through() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let precious = dir.path().join("precious.txt");
    std::fs::write(&precious, b"precious")?;
    let link = dir.path().join("link.png");
    std::os::unix::fs::symlink(&precious, &link)?;
    let refused = stitch(&["-o".as_ref(), link.as_ref(), a.as_ref(), b.as_ref()])?;
    assert!(
        !refused.status.success(),
        "wrote through a symlink without --force"
    );
    assert_eq!(
        std::fs::read(&precious)?,
        b"precious",
        "symlink target changed"
    );
    let forced = stitch(&[
        "--force".as_ref(),
        "-o".as_ref(),
        link.as_ref(),
        a.as_ref(),
        b.as_ref(),
    ])?;
    assert!(forced.status.success(), "--force onto a symlink refused");
    assert_eq!(
        std::fs::read(&precious)?,
        b"precious",
        "--force wrote through the symlink"
    );
    assert!(
        std::fs::symlink_metadata(&link)?.file_type().is_file(),
        "--force left the symlink in place"
    );
    assert_eq!(
        png_io::read(&link)?.0.height(),
        12,
        "replaced output height"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn the_library_writer_keeps_a_special_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let fifo = dir.path().join("pipe.png");
    assert!(
        Command::new("mkfifo").arg(&fifo).status()?.success(),
        "mkfifo failed"
    );
    let written = png_io::write(&fifo, &lines(&[1, 0, 2, 0])?, &png_io::Metadata::default())
        .map_or_else(|e| format!("{e:#}"), |()| "replaced".into());
    assert!(written.contains("not a regular file"), "{written}");
    assert!(
        std::os::unix::fs::FileTypeExt::is_fifo(&std::fs::symlink_metadata(&fifo)?.file_type()),
        "the FIFO is gone"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn a_special_file_at_the_output_is_kept() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let fifo = dir.path().join("pipe.png");
    assert!(
        Command::new("mkfifo").arg(&fifo).status()?.success(),
        "mkfifo failed"
    );
    let forced = stitch(&[
        "--force".as_ref(),
        "-o".as_ref(),
        fifo.as_ref(),
        a.as_ref(),
        b.as_ref(),
    ])?;
    let msg = String::from_utf8_lossy(&forced.stderr);
    assert!(
        !forced.status.success() && msg.contains("not a regular file"),
        "--force replaced a FIFO: {msg}"
    );
    assert!(
        std::os::unix::fs::FileTypeExt::is_fifo(&std::fs::symlink_metadata(&fifo)?.file_type()),
        "the FIFO is gone"
    );
    Ok(())
}

#[test]
fn output_naming_an_input_is_refused_even_with_force() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (a, b) = small_pair(dir.path())?;
    let before = std::fs::read(&a)?;
    let mut targets = vec![a.clone()];
    #[cfg(unix)]
    {
        let hard = dir.path().join("hard.png");
        std::fs::hard_link(&a, &hard)?;
        targets.push(hard);
        let link = dir.path().join("link.png");
        std::os::unix::fs::symlink(&a, &link)?;
        targets.push(link);
    }
    // On a case-insensitive file system this second name is the same file.
    let upper = dir.path().join("FIRST.png");
    if upper.exists() {
        targets.push(upper);
    }
    for target in &targets {
        let refused = stitch(&[
            "--force".as_ref(),
            "-o".as_ref(),
            target.as_ref(),
            a.as_ref(),
            b.as_ref(),
        ])?;
        let msg = String::from_utf8_lossy(&refused.stderr);
        assert!(
            !refused.status.success() && msg.contains("input"),
            "-o {} over an input accepted: {msg}",
            target.display()
        );
        assert_eq!(
            std::fs::read(&a)?,
            before,
            "input changed via {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn failed_write_leaves_no_file() -> Result<()> {
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out.png");
    let fail = |mut file: std::fs::File| -> Result<()> {
        file.write_all(b"partial")?;
        anyhow::bail!("encoder failed")
    };
    assert!(
        png_io::publish(&out, false, fail, || Ok(())).is_err(),
        "failed write reported success"
    );
    assert_eq!(
        names(dir.path())?,
        Vec::<String>::new(),
        "failed write left a file"
    );
    std::fs::write(&out, b"keep")?;
    let kept = png_io::publish(
        &out,
        false,
        |mut file| Ok(file.write_all(b"new")?),
        || Ok(()),
    );
    assert!(
        kept.is_err_and(|e| e.to_string().contains("exists")),
        "publish without replace overwrote an existing file"
    );
    assert_eq!(
        std::fs::read(&out)?,
        b"keep",
        "publish without replace changed the file"
    );
    assert!(
        png_io::publish(&out, true, fail, || Ok(())).is_err(),
        "failed replace reported success"
    );
    assert_eq!(
        std::fs::read(&out)?,
        b"keep",
        "failed replace changed the file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o600))?;
        let staged = png_io::publish(
            &out,
            true,
            |file| {
                let mode = file.metadata()?.permissions().mode() & 0o777;
                anyhow::ensure!(mode == 0o600, "staging file created {mode:o}, not 600");
                anyhow::bail!("stop before replacing")
            },
            || Ok(()),
        );
        let why = staged.map_or_else(|e| format!("{e:#}"), |()| "replaced".into());
        assert!(why.contains("stop before replacing"), "{why}");
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o644))?;
    }
    assert_eq!(
        names(dir.path())?,
        ["out.png"],
        "failed replace left a file"
    );
    // A write inside another write's encoder, in the same folder.
    let inner = dir.path().join("inner.png");
    png_io::publish(
        &out,
        true,
        |mut file| {
            png_io::publish(
                &inner,
                false,
                |mut file| Ok(file.write_all(b"inner")?),
                || Ok(()),
            )?;
            Ok(file.write_all(b"new")?)
        },
        || Ok(()),
    )?;
    assert_eq!(std::fs::read(&inner)?, b"inner", "nested write");
    std::fs::remove_file(&inner)?;
    assert_eq!(std::fs::read(&out)?, b"new", "replace did not write");
    assert_eq!(
        names(dir.path())?,
        ["out.png"],
        "replace left a temporary file"
    );
    Ok(())
}

#[test]
fn a_forced_write_keeps_a_file_that_appeared_meanwhile() -> Result<()> {
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out.png");
    let refused = png_io::publish(
        &out,
        true,
        |mut file| {
            std::fs::write(&out, b"someone else's")?;
            Ok(file.write_all(b"stitched")?)
        },
        || Ok(()),
    )
    .map_or_else(|e| format!("{e:#}"), |()| "replaced".into());
    assert!(refused.contains("appeared"), "{refused}");
    assert_eq!(
        std::fs::read(&out)?,
        b"someone else's",
        "the new file was replaced"
    );
    assert_eq!(
        names(dir.path())?,
        ["out.png"],
        "a refused publish left a file"
    );
    Ok(())
}

#[test]
fn ready_runs_after_the_write_and_can_refuse() -> Result<()> {
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    // `ready` sees the staged image and can still refuse it.
    let fresh = dir.path().join("fresh.png");
    let written = std::cell::Cell::new(false);
    let refused = png_io::publish(
        &fresh,
        false,
        |mut file| {
            file.write_all(b"staged")?;
            written.set(true);
            Ok(())
        },
        || {
            anyhow::ensure!(written.get(), "ready ran before the write");
            anyhow::bail!("refused when ready")
        },
    )
    .map_or_else(|e| format!("{e:#}"), |()| "published".into());
    assert!(refused.contains("refused when ready"), "{refused}");
    assert_eq!(
        names(dir.path())?,
        Vec::<String>::new(),
        "a refused publish left a file"
    );
    Ok(())
}

#[test]
fn oversized_header_is_refused_before_allocation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let tall = dir.path().join("tall.png");
    std::fs::write(&tall, common::header_only_png(16384, 2_147_483_647))?;
    let err = png_io::read(&tall).map_or_else(|e| e.to_string(), |_| "read".into());
    assert!(
        err.contains("16384x2147483647") && err.contains("limit"),
        "oversized image not refused by size: {err}"
    );
    let out = dir.path().join("out.png");
    let result = Command::new(env!("CARGO_BIN_EXE_stitch"))
        .arg("-o")
        .arg(&out)
        .arg(fixture("top.png"))
        .arg(&tall)
        .output()?;
    let msg = String::from_utf8_lossy(&result.stderr);
    assert_eq!(
        result.status.code(),
        Some(1),
        "stitch did not refuse cleanly: {msg}"
    );
    assert!(
        msg.contains("tall.png"),
        "refusal must name the file: {msg}"
    );
    assert!(!out.exists(), "refusal wrote output");
    Ok(())
}

#[test]
fn canvas_is_capped_at_four_times_the_input_pixels() -> Result<()> {
    let frames = [
        lines(&[1, 0, 2, 0, 3, 0, 4, 0])?,
        lines(&[2, 0, 3, 0, 4, 0, 8, 0])?,
    ];
    let mut layout = plan(&frames)?;
    assert_eq!((layout.width, layout.height), (4, 10), "plan");
    // 64 input pixels: 256 canvas pixels are allowed, 257 are not.
    layout.height = 64;
    assert_eq!(compose(&frames, &layout)?.height(), 64, "canvas at the cap");
    layout.width = 5;
    layout.height = 52;
    let err = compose(&frames, &layout).map_or_else(|e| e.to_string(), |_| "composed".into());
    assert!(
        err.contains("5x52") && err.contains("4 times"),
        "canvas over the cap accepted: {err}"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn a_fifo_is_refused_without_blocking() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let fifo = dir.path().join("pipe.png");
    let made = Command::new("mkfifo").arg(&fifo).status()?;
    assert!(made.success(), "mkfifo failed");
    let (send, receive) = std::sync::mpsc::channel();
    let path = fifo.clone();
    std::thread::spawn(move || {
        let _ = send.send(png_io::read(&path).map(|_| ()).map_err(|e| e.to_string()));
    });
    let read = receive.recv_timeout(std::time::Duration::from_secs(5));
    let err = read.map_err(|_| anyhow::anyhow!("reading a FIFO blocked"))?;
    assert!(
        err.as_ref()
            .is_err_and(|e| e.contains("not a regular file")),
        "FIFO read as an image: {err:?}"
    );
    Ok(())
}

/// A tall page of text-like rows on a light background, and the window
/// chrome of a page with a header and footer fixed to the window: each
/// region capture crops the window by its own top, bottom, left and right.
struct Window {
    page: Vec<Vec<Pixel>>,
    header: Vec<Vec<Pixel>>,
    footer: Vec<Vec<Pixel>>,
    width: usize,
    height: usize,
}

const PAGE_BG: Pixel = [250, 250, 250, 255];

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
    }
}

/// A copy of `frame`, as `Frame` is not `Clone`.
fn copy(frame: &Frame) -> Result<Frame> {
    let pixels = (0..frame.height())
        .flat_map(|y| frame.row(y).to_vec())
        .collect();
    Frame::new(frame.width(), pixels)
}

impl Window {
    fn new(width: usize, height: usize, page_rows: usize) -> Self {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let text = |rng: &mut Rng, bg: Pixel, ink: u8, from: usize, to: usize| {
            let mut row = vec![bg; width];
            let mut x = from + rng.below(20);
            while x + 12 < to {
                let len = 2 + rng.below(9);
                let shade = u8::try_from(rng.below(200)).unwrap_or(0);
                row[x..x + len].fill([ink, shade, 40, 255]);
                x += len + 1 + rng.below(25);
            }
            row
        };
        let page = (0..page_rows)
            .map(|_| match rng.below(5) {
                0 => vec![PAGE_BG; width],
                _ => text(&mut rng, PAGE_BG, 20, 30, width - 30),
            })
            .collect();
        // A dark header with a title at its left only, as on most sites.
        let dark = [34, 51, 68, 255];
        let header = (0..24)
            .map(|k| {
                if (6..18).contains(&k) {
                    text(&mut rng, dark, 230, 8, 150)
                } else {
                    vec![dark; width]
                }
            })
            .collect();
        // A grey footer under a border line, its text at the left.
        let grey = [238, 238, 238, 255];
        let footer = (0..16)
            .map(|k| match k {
                0 => vec![[200, 200, 200, 255]; width],
                6..=11 => text(&mut rng, grey, 60, 6, 120),
                _ => vec![grey; width],
            })
            .collect();
        Self {
            page,
            header,
            footer,
            width,
            height,
        }
    }

    /// Window row `r` at page scroll `scroll`.
    fn row(&self, scroll: usize, r: usize) -> &[Pixel] {
        let foot = self.height - self.footer.len();
        if r < self.header.len() {
            &self.header[r]
        } else if r >= foot {
            &self.footer[r - foot]
        } else {
            &self.page[scroll + r]
        }
    }

    /// A region capture: the window at `scroll`, cropped by `[top, bottom,
    /// left, right]` pixels.
    fn shot(&self, scroll: usize, [top, bottom, left, right]: [usize; 4]) -> Result<Frame> {
        let pixels = (top..self.height - bottom)
            .flat_map(|r| {
                self.row(scroll, r)[left..self.width - right]
                    .iter()
                    .copied()
            })
            .collect();
        Frame::new(self.width - left - right, pixels)
    }
}

#[test]
fn region_captures_find_shifted_bars() -> Result<()> {
    let window = Window::new(420, 300, 1000);
    // Scroll positions in scroll order, with crops that move the header by
    // up to 20 rows and the columns by up to 37. The second shot shows only
    // the footer's border and three grey rows, which no row of text places
    // sideways.
    let shots = [
        (0, [3, 0, 10, 4]),
        (150, [20, 12, 0, 30]),
        (310, [9, 5, 37, 0]),
        (470, [14, 2, 22, 11]),
    ];
    let frames = shots
        .iter()
        .map(|&(scroll, crop)| window.shot(scroll, crop))
        .collect::<Result<Vec<_>>>()?;
    // The page with the header drawn once from the first shot and the
    // footer once from the last, each row from the lowest-starting shot that
    // holds it, over that shot's columns.
    let left = shots.iter().map(|s| s.1[2]).min().unwrap_or(0);
    let right = window.width - shots.iter().map(|s| s.1[3]).min().unwrap_or(0);
    let (head, foot) = (window.header.len(), window.height - window.footer.len());
    let mut expected: Vec<Vec<Pixel>> = Vec::new();
    let mut owner_rows = |scroll: usize, crop: [usize; 4], rows: std::ops::Range<usize>| {
        for r in rows {
            let mut row = vec![PAGE_BG; right - left];
            let from = crop[2].max(left) - left;
            let to = window.width - crop[3] - left;
            row[from..to].copy_from_slice(&window.row(scroll, r)[crop[2]..window.width - crop[3]]);
            expected.push(row);
        }
    };
    for (i, &(scroll, crop)) in shots.iter().enumerate() {
        let start = if i == 0 { crop[0] } else { head };
        let end = shots
            .get(i + 1)
            .map_or(window.height - crop[1], |next| head + next.0 - scroll);
        owner_rows(scroll, crop, start..end.min(foot).max(start));
        if i + 1 == shots.len() {
            owner_rows(scroll, crop, foot..window.height - crop[1]);
        }
    }
    for order in [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]] {
        let input: Vec<Frame> = order
            .iter()
            .map(|&i| copy(&frames[i]))
            .collect::<Result<_>>()?;
        let image = compose(&input, &plan(&input)?)?;
        assert_eq!(
            (image.width(), image.height()),
            (right - left, expected.len()),
            "canvas for input order {order:?}"
        );
        for (y, row) in expected.iter().enumerate() {
            assert!(
                image.row(y) == row.as_slice(),
                "row {y} for input order {order:?}: a bar repeated or a shot misplaced"
            );
        }
    }
    Ok(())
}

#[test]
fn a_texture_repeating_every_few_rows_places_nothing() -> Result<()> {
    // A dithered gradient repeats every 8 rows. Two shots whose only shared
    // rows lie inside it fit every shift by a multiple of 8, and the one
    // with the most matching rows is not the scroll: refuse rather than
    // guess.
    let width = 300;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let page: Vec<Vec<Pixel>> = (0..320)
        .map(|y| {
            if (60..260).contains(&y) {
                let phase = u8::try_from(y % 8).unwrap_or(0);
                (0..width)
                    .map(|x| {
                        let level = u8::try_from(x * 200 / width).unwrap_or(0);
                        let dither = u8::from((x + usize::from(phase) * 3) % 8 < 3);
                        [level + dither, 120, 200 - level, 255]
                    })
                    .collect()
            } else {
                let mut row = vec![PAGE_BG; width];
                let mut x = 10 + rng.below(20);
                while x + 12 < width {
                    let len = 2 + rng.below(9);
                    row[x..x + len].fill([20, u8::try_from(rng.below(200)).unwrap_or(0), 40, 255]);
                    x += len + 1 + rng.below(25);
                }
                row
            }
        })
        .collect();
    let shot = |rows: std::ops::Range<usize>| {
        Frame::new(width, page[rows].iter().flatten().copied().collect())
    };
    // The shots share page rows 140..150, all inside the texture.
    let frames = [shot(0..150)?, shot(140..300)?];
    let planned = plan(&frames).map(|p| p.height);
    assert!(
        planned.is_err(),
        "placed shots that share only a repeating texture: {planned:?}"
    );
    Ok(())
}

#[test]
fn a_sticky_header_that_changes_is_drawn_from_the_shot_above() -> Result<()> {
    // Under the fixed bar, each shot but the first shows a sticky header
    // naming the current section, different in every shot, over 20 rows
    // that the shot above shows as page. A third of each overlap differs
    // there, so the join holds only with those rows set aside as chrome,
    // and the image shows the page there, not any shot's sticky header.
    let window = Window::new(420, 300, 1000);
    let crop = [6, 4, 10, 10];
    let scrolls = [0, 200, 400, 600];
    let head = window.header.len();
    let mut rng = Rng(77);
    let frames = scrolls
        .iter()
        .map(|&scroll| {
            let mut frame = window.shot(scroll, crop)?;
            if scroll > 0 {
                let width = frame.width();
                let mut pixels: Vec<Pixel> = (0..frame.height())
                    .flat_map(|y| frame.row(y).to_vec())
                    .collect();
                for r in head - crop[0]..head - crop[0] + 20 {
                    let row = &mut pixels[r * width..(r + 1) * width];
                    row.fill([240, 244, 248, 255]);
                    let mut x = 12 + rng.below(30);
                    while x + 12 < width / 2 {
                        let len = 2 + rng.below(9);
                        row[x..x + len].fill([
                            30,
                            30,
                            u8::try_from(rng.below(250)).unwrap_or(0),
                            255,
                        ]);
                        x += len + 1 + rng.below(12);
                    }
                }
                frame = Frame::new(width, pixels)?;
            }
            Ok(frame)
        })
        .collect::<Result<Vec<_>>>()?;
    let image = compose(&frames, &plan(&frames)?)?;
    let foot = window.height - window.footer.len();
    let last = scrolls[scrolls.len() - 1];
    let expected: Vec<&[Pixel]> = (crop[0]..head)
        .map(|r| window.row(0, r))
        .chain((head..foot).map(|r| window.row(0, r)))
        .chain(
            (head..last + foot)
                .filter(|&p| p >= foot)
                .map(|p| &window.page[p][..]),
        )
        .chain((foot..window.height - crop[1]).map(|r| window.row(last, r)))
        .collect();
    assert_eq!(image.height(), expected.len(), "canvas height");
    for (y, row) in expected.iter().enumerate() {
        assert!(
            image.row(y) == &row[crop[2]..window.width - crop[3]],
            "row {y}: a shot's sticky header drawn over the page"
        );
    }
    Ok(())
}

#[test]
fn two_versions_of_one_page_are_refused_quickly() -> Result<()> {
    // Two runs of one log differ in a single line, and each is shot from
    // top to bottom: many pairs join across the versions, but no single
    // scroll holds every shot. The chain search must find that without
    // trying every order.
    let one = Window::new(420, 300, 1000);
    let mut other = Window::new(420, 300, 1000);
    other.page[520] = vec![[200, 30, 30, 255]; 420];
    let mut frames = Vec::new();
    for window in [&one, &other] {
        for scroll in (0..=700).step_by(35) {
            frames.push(window.shot(scroll, [0, 0, 0, 0])?);
        }
    }
    let start = std::time::Instant::now();
    assert!(plan(&frames).is_err(), "joined shots of two versions");
    assert!(
        start.elapsed() < std::time::Duration::from_secs(20),
        "the chain search took {:?}",
        start.elapsed()
    );
    Ok(())
}

#[test]
fn a_badge_below_blank_rows_is_drawn_from_the_lower_shot() -> Result<()> {
    // The overlap opens with blank rows both shots share; the upper shot
    // then has a badge in the overlap's lower half. Blank rows are no
    // chrome of the lower shot, so the badge is not drawn back over the
    // lower shot's clean copy.
    let window = Window::new(420, 300, 1000);
    let mut page = window.page[..300].to_vec();
    for row in &mut page[100..180] {
        row.fill(PAGE_BG);
    }
    let shot = |rows: std::ops::Range<usize>, badge: bool| {
        let mut rows: Vec<Vec<Pixel>> = page[rows].to_vec();
        if badge {
            for row in &mut rows[180..186] {
                row[300..340].fill([220, 40, 40, 255]);
            }
        }
        Frame::new(420, rows.into_iter().flatten().collect())
    };
    let frames = [shot(0..240, true)?, shot(100..300, false)?];
    let image = compose(&frames, &plan(&frames)?)?;
    assert_eq!(image.height(), 300, "canvas height");
    for (y, row) in page.iter().enumerate().take(186).skip(180) {
        assert!(
            image.row(y) == row.as_slice(),
            "row {y}: the upper shot's badge was drawn over the lower shot"
        );
    }
    Ok(())
}
