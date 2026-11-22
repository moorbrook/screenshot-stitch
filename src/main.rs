use anyhow::{Context, Result};
use clap::Parser;
use rayon::prelude::*;
use screenshot_stitch::{compose, plan, png_io};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(about = "Join overlapping screenshots in content order")]
struct Args {
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long)]
    timings: bool,
    #[arg(required = true)]
    shots: Vec<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let inputs = args
        .shots
        .par_iter()
        .map(|p| png_io::read(p).with_context(|| format!("reading {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let (frames, metadata): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let decoded = Instant::now();
    let layout = plan(&frames).map_err(|err| {
        if let Some(&screenshot_stitch::NoOverlap(a, b)) = err.downcast_ref() {
            let names = format!(
                "cannot join {} and {}",
                args.shots[a].display(),
                args.shots[b].display()
            );
            err.context(names)
        } else {
            err
        }
    })?;
    let matched = Instant::now();
    let image = compose(&frames, &layout)?;
    let composed = Instant::now();
    png_io::write(&args.output, &image, &metadata[0])
        .with_context(|| format!("writing {}", args.output.display()))?;
    let end = Instant::now();
    if args.timings {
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
