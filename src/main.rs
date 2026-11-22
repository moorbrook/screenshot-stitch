use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use screenshot_stitch::{compose, plan, png_io, scan};
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(
    about = "Join overlapping screenshots in content order",
    args_conflicts_with_subcommands = true
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Output PNG for the joined image.
    #[arg(short, long)]
    output: Option<PathBuf>,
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
            let Some(output) = args.output else {
                bail!("give -o <output.png> and the screenshots, or `stitch scan <dir>`");
            };
            ensure!(!args.shots.is_empty(), "no screenshots given");
            run_stitch(&output, &args.shots, args.timings)
        }
    }
}

fn run_stitch(output: &Path, shots: &[PathBuf], timings: bool) -> Result<()> {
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
    png_io::write(output, &image, &metadata[0])
        .with_context(|| format!("writing {}", output.display()))?;
    let end = Instant::now();
    if timings {
        eprintln!(
            "decode={:.3?} match={:.3?} compose={:.3?} encode={:.3?} total={:.3?}",
            decoded - start,
            matched - decoded,
            composed - matched,
            end - composed,
            end - start
        );
    }
    Ok(())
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
    let report = scan::scan(&folder.shots)?;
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
        print_report(&scanned);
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
            let paths: Vec<&Path> = group
                .ids
                .iter()
                .map(|&i| folder.paths[i].as_path())
                .collect();
            write_group(out, &paths)?;
        }
    }
    Ok(())
}

// Decodes the group's files again for their pixels: the scan kept only
// signatures, and only a requested write needs pixels.
fn write_group(out: &Path, shots: &[&Path]) -> Result<()> {
    let inputs = shots
        .par_iter()
        .map(|path| png_io::read(path).with_context(|| format!("reading {}", path.display())))
        .collect::<Result<Vec<_>>>()?;
    let (frames, metadata): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let image = compose(&frames, &plan(&frames)?)?;
    let stem = shots[0]
        .file_stem()
        .map_or_else(|| "group".into(), |s| s.to_string_lossy().into_owned());
    let path = out.join(format!("{stem}-stitched.png"));
    // Encode into a temporary file, then link it to the final name: the link
    // fails if that name exists, so two scans never overwrite each other's
    // output, and a failed encode leaves no partial file under the name.
    // Short, so a long stem cannot push it past a 255-byte name limit.
    let temp = out.join(format!(".stitch-{}.tmp", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .with_context(|| format!("creating {}", temp.display()))?;
    let written = png_io::write_to(file, &image, &metadata[0])
        .with_context(|| format!("writing {}", temp.display()))
        .and_then(|()| {
            std::fs::hard_link(&temp, &path).with_context(|| {
                format!(
                    "{} exists or cannot be created; not overwriting",
                    path.display()
                )
            })
        });
    std::fs::remove_file(&temp).with_context(|| format!("removing {}", temp.display()))?;
    written?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

fn print_report(s: &Scanned) {
    let r = s.report;
    println!(
        "{}: {} PNGs, {} groups (skipped {} non-PNG files, {} unreadable)",
        s.dir,
        s.pngs,
        r.groups.len(),
        s.not_png,
        s.unreadable.len()
    );
    for (n, g) in r.groups.iter().enumerate() {
        println!("group {}: {} shots", n + 1, g.shots.len());
        println!("  {}", g.shots[0]);
        for j in &g.joins {
            println!(
                "  {} (dy={} dx={}, {} of {} informative rows match)",
                j.to, j.dy, j.dx, j.matched, j.informative
            );
        }
    }
    for d in &r.duplicates {
        let kind = if d.exact {
            "identical"
        } else {
            "near-identical"
        };
        println!("duplicate ({kind}): {} = {}", d.kept, d.copies.join(", "));
    }
    for c in &r.contained {
        println!(
            "contained: {} inside {} at dy={} dx={} ({} of {} rows)",
            c.inner, c.outer, c.dy, c.dx, c.matched, c.informative
        );
    }
    for a in &r.ambiguous {
        println!("ambiguous: {}", a.reason);
    }
    for a in &r.unjoinable {
        println!("unjoinable: {}: {}", a.shots.join(", "), a.reason);
    }
    for c in &r.possibly_contained {
        println!(
            "possibly contained, not acted on: {} inside {} at dy={} dx={} ({} of {} rows)",
            c.inner, c.outer, c.dy, c.dx, c.matched, c.informative
        );
    }
    for (name, why) in s.unreadable {
        println!("unreadable: {name}: {why}");
    }
    if !r.weak.is_empty() {
        println!(
            "{} weak matches below {} rows, not joined{}",
            r.weak.len(),
            scan::JOIN_FLOOR,
            if r.weak.len() <= 10 {
                ":"
            } else {
                " (see --json)"
            }
        );
        if r.weak.len() <= 10 {
            for j in &r.weak {
                println!(
                    "  {} -> {} dy={} dx={} ({} of {})",
                    j.from, j.to, j.dy, j.dx, j.matched, j.informative
                );
            }
        }
    }
}
