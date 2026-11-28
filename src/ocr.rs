use anyhow::{Context, Result, ensure};
use screenshot_stitch::{Frame, png_io};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    fs,
    io::Write,
    process::{Command, Stdio},
};

const SCRIPT: &str = include_str!("ocr.py");
const LOW_CONFIDENCE: f32 = 0.8;
const MODELS: [(&str, &[u8]); 3] = [
    (
        "ppocr-v6-tiny-det.onnx",
        include_bytes!("../models/ppocr-v6-tiny-det.onnx"),
    ),
    (
        "ppocr-v6-tiny-rec.onnx",
        include_bytes!("../models/ppocr-v6-tiny-rec.onnx"),
    ),
    (
        "ppocr-v6-tiny-rec.json",
        include_bytes!("../models/ppocr-v6-tiny-rec.json"),
    ),
];

#[derive(Deserialize, Serialize)]
struct Line {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    text: String,
    confidence: f32,
    #[serde(default)]
    low_confidence: bool,
}

#[derive(Serialize)]
struct Row {
    #[serde(flatten)]
    line: Line,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    cells: Vec<Line>,
}

pub(crate) struct Transcript {
    pub text: String,
    pub boxes: Vec<u8>,
}

pub(crate) fn extract(image: &Frame) -> Result<Transcript> {
    let scratch = tempfile::tempdir().context("creating a private folder for RapidOCR")?;
    let folder = scratch.path().canonicalize()?;
    let input = folder.join("stitched.png");
    png_io::write(&input, image, &png_io::Metadata::default())?;
    for (name, bytes) in MODELS {
        fs::write(folder.join(name), bytes).with_context(|| format!("writing OCR model {name}"))?;
    }
    let mut child = Command::new("uv")
        .args([
            "run",
            "--offline",
            "--no-project",
            "--no-python-downloads",
            "--script",
            "-",
        ])
        .arg(input)
        .arg(&folder)
        .current_dir(folder)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONSTARTUP")
        .env("PYTHONSAFEPATH", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting RapidOCR with uv; see the OCR install step in the README")?;
    let supplied = child
        .stdin
        .take()
        .context("opening RapidOCR script input")?
        .write_all(SCRIPT.as_bytes());
    let output = child.wait_with_output().context("waiting for RapidOCR")?;
    ensure!(
        output.status.success(),
        "RapidOCR failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    supplied.context("sending the RapidOCR script")?;
    let lines: Vec<Line> =
        serde_json::from_slice(&output.stdout).context("reading RapidOCR line boxes")?;
    ensure!(
        lines.iter().all(|line| line.left < line.right
            && line.right <= image.width()
            && line.top < line.bottom
            && line.bottom <= image.height()
            && (0.0..=1.0).contains(&line.confidence)),
        "RapidOCR returned an invalid line box or confidence"
    );
    transcript(lines)
}

fn transcript(mut lines: Vec<Line>) -> Result<Transcript> {
    for line in &mut lines {
        line.low_confidence = line.confidence < LOW_CONFIDENCE;
    }
    let mut sizes = Vec::new();
    order(&mut lines, &mut sizes);
    let mut lines = lines.into_iter();
    let mut rows = Vec::with_capacity(sizes.len());
    let mut text = String::new();
    for size in sizes {
        let row = Row::from_cells(lines.by_ref().take(size).collect())?;
        text.push_str(&row.line.text);
        text.push('\n');
        rows.push(row);
    }
    Ok(Transcript {
        text,
        boxes: serde_json::to_vec(&rows)?,
    })
}

impl Row {
    fn from_cells(mut cells: Vec<Line>) -> Result<Self> {
        let first = cells.first().context("OCR layout emitted an empty row")?;
        if cells.len() == 1 {
            let line = cells.pop().context("OCR layout lost its single cell")?;
            return Ok(Self { line, cells });
        }
        let mut line = Line {
            left: first.left,
            top: first.top,
            right: first.right,
            bottom: first.bottom,
            text: first.text.clone(),
            confidence: first.confidence,
            low_confidence: first.low_confidence,
        };
        for cell in &cells[1..] {
            line.top = line.top.min(cell.top);
            line.right = line.right.max(cell.right);
            line.bottom = line.bottom.max(cell.bottom);
            line.text.push(' ');
            line.text.push_str(&cell.text);
            line.confidence = line.confidence.min(cell.confidence);
        }
        line.low_confidence = line.confidence < LOW_CONFIDENCE;
        Ok(Self { line, cells })
    }
}

fn order(lines: &mut [Line], sizes: &mut Vec<usize>) {
    if !order_columns(lines, sizes) {
        order_rows(lines, sizes);
    }
}

fn order_rows(lines: &mut [Line], sizes: &mut Vec<usize>) {
    lines.sort_by_key(row_position);
    let mut rest = lines;
    while let Some(first) = rest.first() {
        let next = rest
            .partition_point(|line| center(line) <= center(first) + (first.bottom - first.top) / 3);
        let (row, tail) = rest.split_at_mut(next);
        row.sort_by_key(|line| (line.left, line.top));
        sizes.push(row.len());
        rest = tail;
    }
}

fn gutter(lines: &[Line]) -> Option<(usize, usize)> {
    // Between consecutive x boundaries, each line ends on the left, starts
    // on the right or crosses the gap. A heading can be one such crossing.
    let mut edges: Vec<_> = lines
        .iter()
        .flat_map(|line| [(line.left, false), (line.right, true)])
        .collect();
    edges.sort_unstable();
    let (mut left, mut right) = (0, lines.len());
    let mut best = None;
    for edge in edges.windows(2) {
        let [(from, end), (to, _)] = edge else {
            continue;
        };
        if *end {
            left += 1;
        } else {
            right -= 1;
        }
        let crosses = lines.len() - left - right;
        let gap = to - from;
        let support = left.min(right);
        let score = (Reverse(crosses), gap, support);
        if gap >= 24 && support >= 2 && crosses < support && best.is_none_or(|(old, _)| score > old)
        {
            best = Some((score, (*from, *to)));
        }
    }
    best.map(|(_, gap)| gap)
}

fn order_columns(lines: &mut [Line], sizes: &mut Vec<usize>) -> bool {
    let Some((from, to)) = gutter(lines) else {
        return false;
    };
    let left = |line: &Line| line.right <= from;
    let right = |line: &Line| line.left >= to;
    let mut spans = [(usize::MAX, 0); 2];
    for line in lines.iter() {
        let (top, bottom) = if left(line) {
            &mut spans[0]
        } else if right(line) {
            &mut spans[1]
        } else {
            continue;
        };
        *top = (*top).min(line.top);
        *bottom = (*bottom).max(line.bottom);
    }
    let [(left_top, left_bottom), (right_top, right_bottom)] = spans;
    let top = left_top.min(right_top);
    let bottom = left_bottom.max(right_bottom);
    if left_top >= right_bottom
        || right_top >= left_bottom
        || lines
            .iter()
            .any(|line| !left(line) && !right(line) && line.top < bottom && line.bottom > top)
    {
        return false;
    }
    let band = |line: &Line| {
        if left(line) {
            1
        } else if right(line) {
            2
        } else if line.bottom <= top {
            0
        } else {
            3
        }
    };
    lines.sort_by_key(|line| (band(line), row_position(line)));
    let start = lines.partition_point(|line| band(line) == 0);
    let middle = lines.partition_point(|line| band(line) <= 1);
    let end = lines.partition_point(|line| band(line) <= 2);
    let (heading, body) = lines.split_at_mut(start);
    let (columns, footer) = body.split_at_mut(end - start);
    let (left, right) = columns.split_at_mut(middle - start);
    if aligned_rows(left, right) {
        return false;
    }
    order_rows(heading, sizes);
    order(left, sizes);
    order(right, sizes);
    order_rows(footer, sizes);
    true
}

fn center(line: &Line) -> usize {
    line.top + (line.bottom - line.top) / 2
}

fn row_position(line: &Line) -> (usize, usize, usize, usize) {
    (center(line), line.left, line.top, line.bottom)
}

fn aligned_rows(left: &[Line], right: &[Line]) -> bool {
    let mut left = left.iter().peekable();
    let mut right = right.iter().peekable();
    let min_lines = left.len().min(right.len());
    let mut aligned = 0;
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        let y1 = center(a);
        let y2 = center(b);
        let tolerance = (a.bottom - a.top).min(b.bottom - b.top) / 3;
        if y1.abs_diff(y2) <= tolerance {
            aligned += 1;
            left.next();
            right.next();
        } else if y1 < y2 {
            left.next();
        } else {
            right.next();
        }
    }
    aligned * 2 > min_lines
}

#[cfg(test)]
mod tests {
    use super::{Line, transcript};

    fn reading_order<const N: usize>(
        entries: [(&str, usize, usize, usize, usize); N],
    ) -> anyhow::Result<super::Transcript> {
        let lines = entries.map(|(text, left, top, right, bottom)| Line {
            left,
            top,
            right,
            bottom,
            text: text.into(),
            confidence: 0.9,
            low_confidence: false,
        });
        transcript(lines.into())
    }

    #[test]
    fn rows_above_and_below_columns_read_left_to_right() -> anyhow::Result<()> {
        let actual = reading_order([
            ("left heading", 0, 22, 190, 42),
            ("right heading", 100, 20, 300, 40),
            ("left one", 30, 80, 120, 100),
            ("left two", 30, 120, 120, 140),
            ("left three", 30, 160, 120, 180),
            ("left four", 30, 200, 120, 220),
            ("left five", 30, 240, 120, 260),
            ("right one", 180, 95, 270, 115),
            ("right two", 180, 135, 270, 155),
            ("right three", 180, 175, 270, 195),
            ("right four", 180, 215, 270, 235),
            ("right five", 180, 255, 270, 275),
            ("left footer", 0, 302, 190, 322),
            ("right footer", 100, 300, 300, 320),
        ])?;
        assert_eq!(
            actual.text.lines().collect::<Vec<_>>(),
            [
                "left heading right heading",
                "left one",
                "left two",
                "left three",
                "left four",
                "left five",
                "right one",
                "right two",
                "right three",
                "right four",
                "right five",
                "left footer right footer",
            ],
            "heading and footer fragments must read left to right around column-major body text"
        );
        Ok(())
    }

    #[test]
    fn aligned_cells_print_one_row() -> anyhow::Result<()> {
        let actual = reading_order([
            ("right top", 66, 20, 104, 140),
            ("left bottom", 0, 175, 40, 295),
            ("left top", 0, 20, 40, 140),
            ("right bottom", 66, 175, 104, 295),
        ])?;
        assert_eq!(
            actual.text, "left top right top\nleft bottom right bottom\n",
            "no join: boxes on one OCR row must print together"
        );
        let boxes: serde_json::Value = serde_json::from_slice(&actual.boxes)?;
        assert_eq!(boxes[0]["cells"][0]["text"], "left top");
        assert_eq!(boxes[0]["cells"][1]["text"], "right top");
        assert_eq!(boxes[0]["right"], 104);
        Ok(())
    }

    #[test]
    fn independent_columns_print_separate_rows() -> anyhow::Result<()> {
        let actual = reading_order([
            ("right one", 110, 24, 150, 32),
            ("left two", 6, 44, 46, 52),
            ("right two", 110, 54, 150, 62),
            ("left one", 6, 24, 46, 32),
            ("left three", 6, 64, 46, 72),
            ("right three", 110, 83, 150, 91),
        ])?;
        assert_eq!(
            actual.text, "left one\nleft two\nleft three\nright one\nright two\nright three\n",
            "join across gutter: independent columns must print separate rows in column order"
        );
        Ok(())
    }

    #[test]
    fn tied_centers_use_the_leftmost_row_anchor() -> anyhow::Result<()> {
        let actual = reading_order([
            ("Short", 80, 16, 104, 25),
            ("Tall", 6, 5, 46, 35),
            ("Later", 60, 23, 74, 27),
        ])?;
        assert_eq!(
            actual.text, "Tall Later Short\n",
            "equal centers must choose the leftmost box as the row anchor"
        );
        Ok(())
    }
}
