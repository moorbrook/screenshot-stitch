use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use screenshot_stitch::{compose, plan, png_io, scan};
use serde::Serialize;
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

mod ocr;

#[derive(Parser)]
#[command(
    about = "Join overlapping screenshots in content order",
    args_conflicts_with_subcommands = true
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Output PNG for the joined image. An existing file is kept unless
    /// --force is given; an input is never overwritten.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Write UTF-8 rows from the joined image using experimental offline OCR.
    #[arg(long, requires = "output", conflicts_with = "parts")]
    text: Option<PathBuf>,
    /// Write consistent runs to part-001.png, part-002.png, ... in this folder.
    #[arg(long, conflicts_with_all = ["output", "force"])]
    parts: Option<PathBuf>,
    /// Replace an existing output file.
    #[arg(long)]
    force: bool,
    /// Print decode, match, compose and encode times.
    #[arg(long)]
    timings: bool,
    /// Screenshots of one scrolling view, in any order.
    shots: Vec<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Report which screenshots in a folder join into one scroll. Writes
    /// nothing unless --stitch is given.
    Scan {
        dir: PathBuf,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Write one stitched PNG per group into this folder.
        #[arg(long)]
        stitch: Option<PathBuf>,
        /// Allow --stitch to write into the scanned folder itself.
        #[arg(long)]
        into_scanned_dir: bool,
        /// Print load and match times.
        #[arg(long)]
        timings: bool,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Some(Command::Scan {
            dir,
            json,
            stitch,
            into_scanned_dir,
            timings,
        }) => run_scan(&dir, json, stitch.as_deref(), into_scanned_dir, timings),
        None => {
            if let Some(dir) = args.parts {
                ensure!(!args.shots.is_empty(), "no screenshots given");
                return run_parts(&dir, args.shots, args.timings);
            }
            let Some(output) = args.output else {
                bail!("give -o <output.png> and the screenshots, or `stitch scan <dir>`");
            };
            ensure!(!args.shots.is_empty(), "no screenshots given");
            run_stitch(
                &output,
                args.text.as_deref(),
                &args.shots,
                args.force,
                args.timings,
            )
        }
    }
}

fn resolve_output(output: &Path) -> Result<PathBuf> {
    // Checked on the argument as given: Path drops a trailing "/" or "/.".
    let last = output
        .as_os_str()
        .as_encoded_bytes()
        .rsplit(|&b| std::path::is_separator(char::from(b)))
        .next()
        .unwrap_or_default();
    ensure!(
        !matches!(last, b"" | b"." | b".."),
        "{} names a folder; give a file name",
        output.display()
    );
    // The check and the write go through the same resolved folder, so a
    // folder symlink in `output` cannot point the write somewhere unchecked.
    let folder = match output.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let name = output
        .file_name()
        .with_context(|| format!("{} is not a file name", output.display()))?;
    Ok(std::fs::canonicalize(folder)
        .with_context(|| format!("finding {}", folder.display()))?
        .join(name))
}

fn run_stitch(
    output: &Path,
    text: Option<&Path>,
    shots: &[PathBuf],
    force: bool,
    timings: bool,
) -> Result<()> {
    let output = &resolve_output(output)?;
    // Taken once: a file keeps its identity when it is moved, so an input
    // moved onto the output name while encoding is still recognised.
    let identities: Vec<_> = shots.iter().map(|s| identity(s)).collect();
    // --force replaces only a file that was there at this check; a name that
    // appears later is never written over.
    let replace = check_output(output, shots, &identities, force)?;
    let text_target = text
        .map(|path| {
            let path = resolve_output(path)?;
            let mut sidecar = path.as_os_str().to_owned();
            sidecar.push(".boxes.json");
            let sidecar = PathBuf::from(sidecar);
            check_distinct_outputs(output, &path)?;
            check_distinct_outputs(output, &sidecar)?;
            check_distinct_outputs(&path, &sidecar)?;
            let replace = check_output(&path, shots, &identities, force)?;
            let replace_sidecar = check_output(&sidecar, shots, &identities, force)?;
            Ok::<_, anyhow::Error>([(path, replace), (sidecar, replace_sidecar)])
        })
        .transpose()?;
    let start = Instant::now();
    let inputs = shots
        .par_iter()
        .map(|p| png_io::read(p).with_context(|| format!("reading {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let (frames, metadata): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let decoded = Instant::now();
    let layout = plan(&frames).map_err(|err| {
        if let Some(&screenshot_stitch::NoOverlap(a, b)) = err.downcast_ref() {
            let names = format!(
                "cannot join {} and {}",
                shots[a].display(),
                shots[b].display()
            );
            err.context(names)
        } else {
            err
        }
    })?;
    let matched = Instant::now();
    let image = compose(&frames, &layout)?;
    let composed = Instant::now();
    let text = text_target
        .as_ref()
        .map(|_| ocr::extract(&image))
        .transpose()?;
    let extracted = if text.is_some() {
        Instant::now()
    } else {
        composed
    };
    // A forced replace rechecks the inputs once the image is staged, just
    // before the rename.
    png_io::publish(
        output,
        replace,
        |file| png_io::write_to(file, &image, &metadata[0]),
        || {
            if replace {
                check_output(output, shots, &identities, true)?;
            }
            Ok(())
        },
    )?;
    let end = Instant::now();
    if let (Some(targets), Some(transcript)) = (text_target, text) {
        publish_transcript(output, &targets, &transcript, shots, &identities)?;
    }
    if timings {
        if extracted != composed {
            eprintln!("ocr={:.3?}", extracted - composed);
        }
        eprintln!(
            "decode={:.3?} match={:.3?} compose={:.3?} encode={:.3?} total={:.3?}",
            decoded - start,
            matched - decoded,
            composed - matched,
            end - extracted,
            end - start
        );
    }
    Ok(())
}

fn publish_transcript(
    image: &Path,
    targets: &[(PathBuf, bool); 2],
    transcript: &ocr::Transcript,
    shots: &[PathBuf],
    identities: &[Option<Identity>],
) -> Result<()> {
    let payloads = [transcript.text.as_bytes(), transcript.boxes.as_slice()];
    for (index, ((path, replace), bytes)) in targets.iter().zip(payloads).enumerate() {
        png_io::publish(
            path,
            *replace,
            |mut file| Ok(file.write_all(bytes)?),
            || {
                check_distinct_outputs(image, path)?;
                check_distinct_outputs(&targets[1 - index].0, path)?;
                if *replace {
                    check_output(path, shots, identities, true)?;
                }
                Ok(())
            },
        )
        .with_context(|| {
            if index == 0 {
                format!(
                    "PNG written to {}. Could not publish {}",
                    image.display(),
                    path.display()
                )
            } else {
                format!(
                    "PNG written to {} and text to {}. Could not publish {}",
                    image.display(),
                    targets[0].0.display(),
                    path.display()
                )
            }
        })?;
    }
    Ok(())
}

fn check_distinct_outputs(image: &Path, text: &Path) -> Result<()> {
    let image_id = identity(image);
    ensure!(
        image != text && !(image_id.is_some() && image_id == identity(text)),
        "outputs must name different files: {} and {}",
        image.display(),
        text.display()
    );
    Ok(())
}

// Refuses before any decoding; `publish` refuses again if the name appears
// meanwhile. Inputs are compared by file identity, so a symlink, a hard link
// or another spelling on a case-insensitive file system is caught too.
// Returns whether the output exists, so may be replaced.
fn check_output(
    output: &Path,
    shots: &[PathBuf],
    inputs: &[Option<Identity>],
    force: bool,
) -> Result<bool> {
    let Ok(entry) = std::fs::symlink_metadata(output) else {
        return Ok(false);
    };
    // --force replaces a file or a symlink, never a pipe, device or folder.
    ensure!(
        entry.is_file() || entry.is_symlink(),
        "{} is not a regular file; not replacing it",
        output.display()
    );
    let target = identity(output);
    if let Some((shot, _)) = shots
        .iter()
        .zip(inputs)
        .find(|(_, id)| target.is_some() && **id == target)
    {
        bail!(
            "{} is the input {}; not overwriting it",
            output.display(),
            shot.display()
        );
    }
    ensure!(
        force,
        "{} exists; not overwriting (pass --force to replace it)",
        output.display()
    );
    Ok(true)
}

#[cfg(unix)]
type Identity = (u64, u64);
#[cfg(not(unix))]
type Identity = PathBuf;

#[cfg(unix)]
fn identity(path: &Path) -> Option<Identity> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn identity(path: &Path) -> Option<Identity> {
    std::fs::canonicalize(path).ok()
}

#[derive(Serialize)]
struct Scanned<'a> {
    dir: String,
    pngs: usize,
    not_png: usize,
    unreadable: &'a [(String, String)],
    #[serde(flatten)]
    report: &'a scan::Report,
}

fn run_parts(dir: &Path, mut paths: Vec<PathBuf>, timings: bool) -> Result<()> {
    let start = Instant::now();
    paths.sort();
    let shots = paths
        .par_iter()
        .map(|path| {
            let (frame, _) =
                png_io::read(path).with_context(|| format!("reading {}", path.display()))?;
            Ok(scan::Shot {
                name: path.display().to_string(),
                signature: screenshot_stitch::Signature::new(&frame)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let report = scan::parts(&shots, 3)?;
    std::fs::create_dir_all(dir)?;
    let mut used = vec![false; paths.len()];
    for (n, group) in report.groups.iter().enumerate() {
        let out = dir.join(format!("part-{:03}.png", n + 1));
        for &id in &group.ids {
            used[id] = true;
        }
        write_group(&out, group, &paths, &shots)?;
        println!("{}: {}", out.display(), group.shots.join(", "));
    }
    for (path, used) in paths.iter().zip(used) {
        if !used {
            println!("outside parts: {}", path.display());
        }
    }
    for ambiguous in &report.ambiguous {
        println!("ambiguous: {}", ambiguous.reason);
    }
    if timings {
        eprintln!("total={:.3?}", start.elapsed());
    }
    Ok(())
}

fn run_scan(
    dir: &Path,
    json: bool,
    stitch: Option<&Path>,
    into_scanned_dir: bool,
    timings: bool,
) -> Result<()> {
    if let Some(out) = stitch {
        let same = std::fs::canonicalize(out).ok() == Some(std::fs::canonicalize(dir)?);
        ensure!(
            into_scanned_dir || !same,
            "--stitch {} is the scanned folder; pass --into-scanned-dir to write there",
            out.display()
        );
    }
    let start = Instant::now();
    let folder = scan::load(dir).with_context(|| format!("reading {}", dir.display()))?;
    let loaded = Instant::now();
    let report = if stitch.is_some() {
        scan::parts(&folder.shots, scan::JOIN_FLOOR)?
    } else {
        scan::scan(&folder.shots)?
    };
    let matched = Instant::now();
    let scanned = Scanned {
        dir: dir.display().to_string(),
        pngs: folder.shots.len() + folder.unreadable.len(),
        not_png: folder.not_png,
        unreadable: &folder.unreadable,
        report: &report,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&scanned)?);
    } else {
        print!("{}", render(&scanned));
    }
    if timings {
        eprintln!(
            "files={} load={:.3?} match={:.3?} total={:.3?}",
            scanned.pngs,
            loaded - start,
            matched - loaded,
            matched - start
        );
    }
    if let Some(out) = stitch {
        std::fs::create_dir_all(out)?;
        for group in &report.groups {
            let stem = folder.paths[group.ids[0]]
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy();
            write_group(
                &out.join(format!("{stem}-stitched.png")),
                group,
                &folder.paths,
                &folder.shots,
            )?;
        }
    }
    Ok(())
}

// Decodes the group's files again for their pixels: the scan kept only
// signatures, and only a requested write needs pixels.
fn write_group(
    path: &Path,
    group: &scan::Group,
    paths: &[PathBuf],
    shots: &[scan::Shot],
) -> Result<()> {
    let inputs = group
        .ids
        .par_iter()
        .map(|&i| {
            let path = &paths[i];
            let (frame, meta) =
                png_io::read(path).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                shots[i].signature.matches_frame(&frame),
                "{} changed since matching",
                path.display()
            );
            Ok((frame, meta))
        })
        .collect::<Result<Vec<_>>>()?;
    let (frames, metadata): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let image = compose(&frames, &group.plan)?;
    // Never replaces: two scans never overwrite each other's output.
    png_io::publish(
        path,
        false,
        |file| png_io::write_to(file, &image, &metadata[0]),
        || Ok(()),
    )?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

/// The text report, one line per finding.
fn render(s: &Scanned) -> String {
    let r = s.report;
    let mut out: Vec<String> = Vec::new();
    out.push(format!(
        "{}: {} PNGs, {} groups (skipped {} non-PNG files, {} unreadable)",
        s.dir,
        s.pngs,
        r.groups.len(),
        s.not_png,
        s.unreadable.len()
    ));
    for (n, g) in r.groups.iter().enumerate() {
        out.push(format!("group {}: {} shots", n + 1, g.shots.len()));
        out.push(format!("  {}", g.shots[0]));
        for j in &g.joins {
            out.push(format!(
                "  {} (dy={} dx={}, {} of {} informative rows match)",
                j.to, j.dy, j.dx, j.matched, j.informative
            ));
        }
    }
    for d in &r.duplicates {
        let kind = if d.exact {
            "identical"
        } else {
            "near-identical"
        };
        out.push(format!(
            "duplicate ({kind}): {} = {}",
            d.kept,
            d.copies.join(", ")
        ));
    }
    for c in &r.contained {
        out.push(format!(
            "contained: {} inside {} at dy={} dx={} ({} of {} rows)",
            c.inner, c.outer, c.dy, c.dx, c.matched, c.informative
        ));
    }
    for a in &r.ambiguous {
        out.push(format!("ambiguous: {}", a.reason));
    }
    for a in &r.unjoinable {
        out.push(format!("unjoinable: {}: {}", a.shots.join(", "), a.reason));
    }
    for c in &r.possibly_contained {
        out.push(format!(
            "possibly contained, not acted on: {} inside {} at dy={} dx={} ({} of {} rows)",
            c.inner, c.outer, c.dy, c.dx, c.matched, c.informative
        ));
    }
    for (name, why) in s.unreadable {
        out.push(format!("unreadable: {name}: {why}"));
    }
    if !r.weak.is_empty() {
        out.push(format!(
            "{} weak matches below {} rows, not joined{}",
            r.weak.len(),
            scan::JOIN_FLOOR,
            if r.weak.len() <= 10 {
                ":"
            } else {
                " (see --json)"
            }
        ));
        if r.weak.len() <= 10 {
            for j in &r.weak {
                out.push(format!(
                    "  {} -> {} dy={} dx={} ({} of {})",
                    j.from, j.to, j.dy, j.dx, j.matched, j.informative
                ));
            }
        }
    }
    let mut text = out.join("\n");
    text.push('\n');
    text
}

// Unix only: elsewhere an identity is a path, which a move changes.
#[cfg(all(test, unix))]
mod tests {
    use super::{check_output, identity};

    #[test]
    fn an_input_moved_onto_the_output_is_refused() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let shot = dir.path().join("shot.png");
        std::fs::write(&shot, b"input")?;
        let out = dir.path().join("out.png");
        let shots = [shot.clone()];
        let inputs = [identity(&shot)];
        check_output(&out, &shots, &inputs, true)?;
        std::fs::rename(&shot, &out)?;
        let moved = check_output(&out, &shots, &inputs, true).map_err(|e| e.to_string());
        assert!(
            moved.as_ref().is_err_and(|e| e.contains("is the input")),
            "an input moved onto the output was not recognised: {moved:?}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod render_tests {
    use super::{Scanned, render};
    use screenshot_stitch::scan::{Ambiguous, Duplicate, Group, Join, Report};

    fn join(from: &str, to: &str, dy: usize, matched: usize) -> Join {
        Join {
            from: from.into(),
            to: to.into(),
            dy,
            dx: -13,
            matched,
            informative: matched + 2,
        }
    }

    #[test]
    fn text_report() -> anyhow::Result<()> {
        let report = Report {
            groups: vec![Group {
                shots: vec!["top.png".into(), "bottom.png".into()],
                ids: vec![0, 1],
                plan: screenshot_stitch::plan(&[screenshot_stitch::Frame::new(1, vec![[0; 4]])?])?,
                joins: vec![join("top.png", "bottom.png", 943, 539)],
            }],
            duplicates: vec![Duplicate {
                kept: "a.png".into(),
                copies: vec!["b.png".into()],
                exact: false,
            }],
            ambiguous: vec![Ambiguous {
                shots: vec!["c.png".into(), "d.png".into()],
                reason: "c.png and d.png disagree where they overlap".into(),
            }],
            weak: vec![join("a.png", "c.png", 40, 5)],
            ..Report::default()
        };
        let unreadable = [("e.png".to_string(), "not a PNG".to_string())];
        let scanned = Scanned {
            dir: "shots".into(),
            pngs: 6,
            not_png: 1,
            unreadable: &unreadable,
            report: &report,
        };
        assert_eq!(
            render(&scanned),
            "shots: 6 PNGs, 1 groups (skipped 1 non-PNG files, 1 unreadable)\n\
             group 1: 2 shots\n  top.png\n  bottom.png (dy=943 dx=-13, 539 of 541 informative rows match)\n\
             duplicate (near-identical): a.png = b.png\n\
             ambiguous: c.png and d.png disagree where they overlap\n\
             unreadable: e.png: not a PNG\n\
             1 weak matches below 12 rows, not joined:\n  a.png -> c.png dy=40 dx=-13 (5 of 7)\n"
        );
        Ok(())
    }
}
