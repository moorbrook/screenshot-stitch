#![cfg_attr(not(feature = "afl"), no_main)]
#![allow(clippy::all, clippy::pedantic)]
//! Tiny frames from a 4-colour palette: plan, compose and scan must not
//! panic, placements must lie inside the canvas, and reversing the input
//! order must not change the result.
use arbitrary::Arbitrary;
#[path = "engine.rs"]
#[macro_use]
mod engine;
#[cfg(not(feature = "afl"))]
use engine::fuzz_target;
use screenshot_stitch::scan::{Shot, scan};
use screenshot_stitch::{Frame, Signature, compose, plan};

#[derive(Arbitrary, Debug)]
struct Input {
    palette: [[u8; 4]; 4],
    frames: Vec<(u8, u8, Vec<u8>)>,
}

fn build(input: &Input) -> Vec<Frame> {
    input
        .frames
        .iter()
        .take(5)
        .filter_map(|(w, h, px)| {
            let (w, h) = (usize::from(w % 24) + 1, usize::from(h % 24) + 1);
            let pixels = (0..w * h)
                .map(|i| input.palette[usize::from(px.get(i % px.len().max(1)).copied().unwrap_or(0) % 4)])
                .collect();
            Frame::new(w, pixels).ok()
        })
        .collect()
}

fuzz_target!(|input: Input| {
    let frames = build(&input);
    if frames.is_empty() {
        return;
    }
    let forward = plan(&frames);
    if let Ok(p) = &forward {
        let mut seen = vec![0; frames.len()];
        let mut rows = 0;
        for pl in &p.placements {
            let f = &frames[pl.frame];
            seen[pl.frame] += 1;
            assert!(pl.rows.end <= f.height() && pl.rows.start <= pl.rows.end);
            assert!(pl.x + f.width() <= p.width, "placement past canvas width");
            assert!(pl.y + pl.rows.len() <= p.height, "placement past canvas height");
            rows += pl.rows.len();
        }
        assert!(seen.iter().all(|&n| n == 1), "every frame placed once");
        assert_eq!(rows, p.height);
        compose(&frames, p).expect("compose after plan");
    }
    let mut reversed: Vec<Frame> = build(&input);
    reversed.reverse();
    let backward = plan(&reversed);
    match (&forward, &backward) {
        (Ok(a), Ok(b)) => {
            let (x, y) = (compose(&frames, a).unwrap(), compose(&reversed, b).unwrap());
            assert_eq!((x.width(), x.height()), (y.width(), y.height()), "order changed canvas");
            for r in 0..x.height() {
                assert!(x.row(r) == y.row(r), "order changed row {r}");
            }
        }
        (Err(_), Err(_)) => {}
        _ => panic!("order changed success: {:?} vs {:?}", forward.is_ok(), backward.is_ok()),
    }
    let shots: Vec<Shot> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| Shot { name: format!("s{i}"), signature: Signature::new(f).expect("signature") })
        .collect();
    let _ = scan(&shots);
});
