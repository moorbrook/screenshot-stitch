#![cfg_attr(not(feature = "afl"), no_main)]
#![allow(clippy::all, clippy::pedantic)]
//! A random page cut into 2-5 shuffled overlapping shots must stitch back
//! to the page exactly, unless an overlap is below the documented minimum.
//! Metamorphic checks: another input order gives the same image, and an
//! exact duplicate shot leaves scan groups unchanged.
#[path = "engine.rs"]
#[macro_use]
mod engine;
#[cfg(not(feature = "afl"))]
use engine::fuzz_target;
use screenshot_stitch::scan::{Shot, scan};
use screenshot_stitch::{Frame, Signature, compose, plan};

#[path = "gen.rs"]
mod generator;
use generator::*;

fn image(frames: &[Frame]) -> Option<Frame> {
    plan(frames).ok().map(|p| compose(frames, &p).expect("compose"))
}

fn groups(shots: &[Shot], rename: &dyn Fn(&str) -> String) -> Vec<String> {
    let mut g: Vec<String> = scan(shots)
        .expect("scan")
        .groups
        .iter()
        .map(|g| {
            let joins: Vec<_> = g.joins.iter().map(|j| (rename(&j.from), rename(&j.to), j.dy, j.dx)).collect();
            format!("{:?} {:?}", g.shots.iter().map(|s| rename(s)).collect::<Vec<_>>(), joins)
        })
        .collect();
    g.sort();
    g
}

fuzz_target!(|data: &[u8]| {
    let c = case(data);
    let page = page_of(&c);
    let frames = frames(&c, &page);
    let got = image(&frames);
    if accidental_bar(&c, &page).is_none() {
        match &got {
            None if shortfall(&c, &page, 3).is_none() => {
                let bodies = shifted_bodies(&c, &frames);
                assert!(bodies.as_deref().and_then(|b| shifted_bar_shortfall(b, &page)).is_some(),
                    "refused a stitchable case: shifted bar leaves no documented shortfall; {c:?}, bodies {bodies:?}");
            }
            Some(img) => {
                let (width, rows) = expected(&c, &page);
                let exact = (img.width(), img.height()) == (width, rows.len())
                    && rows.iter().enumerate().all(|(y, row)| img.row(y) == row.as_slice());
                assert!(exact || shifted_bodies(&c, &frames).is_some(),
                    "canvas size or pixels differ without a fixed bar taking body rows: {c:?}");
            }
            None => {}
        }
    }
    // MR1: input order does not change the result.
    for turn in [0usize, 1] {
        let mut other = generator::frames(&c, &page);
        let len = other.len();
        if turn == 0 { other.reverse() } else { other.rotate_left(1 + usize::from(data.get(21).copied().unwrap_or(0)) % len) }
        let other = image(&other);
        match (&got, &other) {
            (Some(a), Some(b)) => {
                assert_eq!((a.width(), a.height()), (b.width(), b.height()), "order changed size");
                for y in 0..a.height() {
                    assert!(a.row(y) == b.row(y), "order changed row {y}");
                }
            }
            (None, None) => {}
            _ => panic!("order changed success"),
        }
    }
    // MR2: an exact duplicate does not change scan groups, whichever copy
    // sorts first (names compared after mapping the copy to the original).
    let n = frames.len();
    let pick = usize::from(data.get(20).copied().unwrap_or(0)) % n;
    let shots = |extra: Option<String>| -> Vec<Shot> {
        let mut s: Vec<Shot> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| Shot { name: format!("s{i}"), signature: Signature::new(f).expect("signature") })
            .collect();
        if let Some(name) = extra {
            s.push(Shot { name, signature: Signature::new(&frames[pick]).expect("signature") });
        }
        s.sort_by(|a, b| a.name.cmp(&b.name));
        s
    };
    let base = groups(&shots(None), &|s| s.to_string());
    let orig = format!("s{pick}");
    for dup in [format!("s{pick}~"), format!("r{pick}")] {
        let d = dup.clone();
        let o = orig.clone();
        let with = groups(&shots(Some(dup)), &move |s| if s == d { o.clone() } else { s.to_string() });
        assert_eq!(base, with, "duplicate changed groups");
    }
});
