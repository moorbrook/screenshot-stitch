#![allow(clippy::too_many_lines)]

use anyhow::{Result, bail};
use rayon::prelude::*;
use screenshot_stitch::png_io;
use screenshot_stitch::v2::{
    ShotBundle, ShotV2, compose_blits, plan_v2, propose_folder_pairs, scan_v2, solve_pair,
};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!(
            "usage: v2_eval [--min-rows N] [--pairs-only] [--chain] [--scan] [--out path.png] <img1.png> ..."
        );
    }
    let mut min_rows = 3usize;
    let mut pairs_only = false;
    let mut do_chain = false;
    let mut do_scan = false;
    let mut use_compact = false;
    let mut out_path: Option<PathBuf> = None;
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--min-rows" => {
                i += 1;
                if let Some(val) = args.get(i) {
                    min_rows = val.parse()?;
                }
            }
            "--out" => {
                i += 1;
                if let Some(val) = args.get(i) {
                    out_path = Some(PathBuf::from(val));
                }
            }
            "--pairs-only" => pairs_only = true,
            "--chain" => do_chain = true,
            "--scan" => do_scan = true,
            "--compact" => use_compact = true,
            other => paths.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let loaded = paths
        .par_iter()
        .map(|p| png_io::read(p))
        .collect::<Result<Vec<_>>>()?;
    let (frames, metadata): (Vec<_>, Vec<_>) = loaded.into_iter().unzip();
    let t_decode = t0.elapsed();

    if let Some(out) = out_path {
        let match_start = Instant::now();
        let plan = plan_v2(&frames)?;
        let t_match = match_start.elapsed();
        let compose_start = Instant::now();
        let image = compose_blits(&frames, &plan.compose)?;
        let t_compose = compose_start.elapsed();
        let encode_start = Instant::now();
        png_io::publish(
            &out,
            true,
            |file| png_io::write_to(file, &image, &metadata[plan.order[0]]),
            || Ok(()),
        )?;
        let t_encode = encode_start.elapsed();
        let total = t_decode + t_match + t_compose + t_encode;
        println!(
            "OUT {} {}x{} decode={:.3?} match={:.3?} compose={:.3?} encode={:.3?} total={:.3?}",
            out.display(),
            image.width(),
            image.height(),
            t_decode,
            t_match,
            t_compose,
            t_encode,
            total
        );
        return Ok(());
    }

    if do_scan {
        let bundle_start = Instant::now();
        let bundles = frames
            .par_iter()
            .map(ShotBundle::from_frame)
            .collect::<Result<Vec<_>>>()?;
        let t_bundle = bundle_start.elapsed();
        drop(frames);
        let names: Vec<String> = paths
            .iter()
            .map(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string()
            })
            .collect();
        let (shots, planes): (Vec<_>, Vec<_>) =
            bundles.into_iter().map(|b| (b.shot, b.plane)).unzip();
        let scan_start = Instant::now();
        let report = scan_v2(&names, &shots, &planes, min_rows)?;
        let t_scan = scan_start.elapsed();
        println!(
            "SCAN groups={} duplicates={} contained={} ambiguous={} weak={} unjoinable={} decode={:.3?} bundle={:.3?} scan={:.3?}",
            report.groups.len(),
            report.duplicates.len(),
            report.contained.len(),
            report.ambiguous.len(),
            report.weak.len(),
            report.unjoinable.len(),
            t_decode,
            t_bundle,
            t_scan
        );
        for (gi, g) in report.groups.iter().enumerate() {
            println!(
                "  group[{gi}] ({}x{}): {}",
                g.plan.compose.width,
                g.plan.compose.height,
                g.shots.join(" -> ")
            );
        }
        for amb in &report.ambiguous {
            println!("  ambiguous ({}): {}", amb.reason, amb.shots.join(", "));
        }
        return Ok(());
    }

    let t1 = Instant::now();
    let sigs = frames
        .par_iter()
        .map(ShotV2::new)
        .collect::<Result<Vec<_>>>()?;
    let t_sig = t1.elapsed();

    if frames.len() == 2 && !pairs_only && !do_chain {
        let t2 = Instant::now();
        let sol = if use_compact {
            let ca = screenshot_stitch::v2::CompactPlane::from_frame(&frames[0])?;
            let cb = screenshot_stitch::v2::CompactPlane::from_frame(&frames[1])?;
            screenshot_stitch::v2::solve_pair_src(&sigs[0], &ca, &sigs[1], &cb, min_rows)
        } else {
            solve_pair(&sigs[0], &frames[0], &sigs[1], &frames[1], min_rows)
        };
        let t_match = t2.elapsed();
        let total_no_io = t_sig + t_match;
        println!(
            "timings decode={t_decode:.3?} sig={t_sig:.3?} match={t_match:.3?} sig+match={total_no_io:.3?}"
        );
        if let Some(s) = sol {
            println!(
                "JOIN forward={} dy={} dx={} win={:?} upper_insets={:?} lower_insets={:?} float={:?} mdl={:.1} match_cells={} rows={} transient={:?} sb_l={} sb_r={}",
                s.forward,
                s.dy,
                s.dx,
                s.win_shift,
                s.upper_insets,
                s.lower_insets,
                s.floating_boxes,
                s.verify.mdl_score,
                s.verify.match_info_cells,
                s.verify.match_pixel_rows,
                s.verify.transient_boxes,
                s.verify.scrollbar_left,
                s.verify.scrollbar_right
            );
        } else {
            println!("REFUSE min_rows={min_rows}");
            std::process::exit(3);
        }
        return Ok(());
    }

    if pairs_only {
        for idx in 0..frames.len().saturating_sub(1) {
            let t2 = Instant::now();
            let sol = solve_pair(
                &sigs[idx],
                &frames[idx],
                &sigs[idx + 1],
                &frames[idx + 1],
                min_rows,
            );
            let dt = t2.elapsed();
            match sol {
                Some(s) => println!(
                    "pair({}->{}) JOIN forward={} dy={} dx={} win={:?} u_insets={:?} l_insets={:?} mdl={:.1} rows={} transient={:?} sb=({},{}) dt={:.3?}",
                    idx,
                    idx + 1,
                    s.forward,
                    s.dy,
                    s.dx,
                    s.win_shift,
                    s.upper_insets,
                    s.lower_insets,
                    s.verify.mdl_score,
                    s.verify.match_pixel_rows,
                    s.verify.transient_boxes.len(),
                    s.verify.scrollbar_left,
                    s.verify.scrollbar_right,
                    dt
                ),
                None => println!("pair({}->{}) REFUSE dt={:.3?}", idx, idx + 1, dt),
            }
        }
    }

    if do_chain || (!pairs_only && frames.len() > 2) {
        let t2 = Instant::now();
        if frames.len() > 15 {
            let folder_cands = propose_folder_pairs(&sigs, 8);
            println!(
                "folder_cands={} in {:.3?}",
                folder_cands.len(),
                t2.elapsed()
            );
        }
        match plan_v2(&frames) {
            Ok(v2_plan) => {
                println!(
                    "CHAIN OK ({} links) decode={:.3?} sig={:.3?} solve={:.3?}",
                    v2_plan.joins.len(),
                    t_decode,
                    t_sig,
                    t2.elapsed()
                );
                for (w, j) in v2_plan.order.windows(2).zip(&v2_plan.joins) {
                    let (u, v) = (w[0], w[1]);
                    println!(
                        "  {} ({}) -> {} ({}): dy={} dx={} mdl={:.1} rows={} cells={}",
                        u,
                        paths[u].file_name().and_then(|n| n.to_str()).unwrap_or(""),
                        v,
                        paths[v].file_name().and_then(|n| n.to_str()).unwrap_or(""),
                        j.dy,
                        j.dx,
                        j.mdl_score,
                        j.match_pixel_rows,
                        j.matched_cells
                    );
                }
            }
            Err(err) => {
                println!(
                    "CHAIN REFUSE: {err} (sig={:.3?} solve={:.3?})",
                    t_sig,
                    t2.elapsed()
                );
                std::process::exit(3);
            }
        }
    }

    Ok(())
}
