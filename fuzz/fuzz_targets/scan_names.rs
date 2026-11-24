#![cfg_attr(not(feature = "afl"), no_main)]
#![allow(clippy::all, clippy::pedantic)]
//! A random page cut into 2-5 overlapping shots, scanned under two namings.
//! Properties: no shot is in two report lists, and renaming the shots
//! changes nothing but the names (the reports agree once names are mapped
//! back to shots). Those would have found kata 74p2 and 4vng.
#[path = "engine.rs"]
#[macro_use]
mod engine;
#[cfg(not(feature = "afl"))]
use engine::fuzz_target;
use screenshot_stitch::Signature;
use screenshot_stitch::scan::{Report, Shot, scan};

#[path = "gen.rs"]
mod generator;
use generator::*;

/// The report with every name replaced by its shot's index, lists sorted.
fn canonical(r: &Report, index: &dyn Fn(&str) -> usize) -> String {
    let ids = |names: &[String]| names.iter().map(|n| index(n)).collect::<Vec<_>>();
    let mut sets = |names: &[String]| {
        let mut v = ids(names);
        v.sort();
        v
    };
    let mut groups: Vec<String> = r
        .groups
        .iter()
        .map(|g| {
            let joins: Vec<_> = g.joins.iter().map(|j| (index(&j.from), index(&j.to), j.dy, j.dx, j.matched)).collect();
            format!("{:?} {:?}", ids(&g.shots), joins)
        })
        .collect();
    groups.sort();
    // Which of several equal copies is kept may follow the names.
    let mut duplicates: Vec<_> = r
        .duplicates
        .iter()
        .map(|d| sets(&[std::slice::from_ref(&d.kept), &d.copies[..]].concat()))
        .collect();
    duplicates.sort();
    let mut contained: Vec<_> = r.contained.iter().map(|c| (index(&c.inner), index(&c.outer), c.dy, c.dx)).collect();
    contained.sort();
    let mut ambiguous: Vec<_> = r.ambiguous.iter().map(|a| sets(&a.shots)).collect();
    ambiguous.sort();
    let mut unjoinable: Vec<_> = r.unjoinable.iter().map(|a| sets(&a.shots)).collect();
    unjoinable.sort();
    format!("groups {groups:?}\nduplicates {duplicates:?}\ncontained {contained:?}\nambiguous {ambiguous:?}\nunjoinable {unjoinable:?}")
}

fuzz_target!(|data: &[u8]| {
    let c = case(data);
    let page = page_of(&c);
    let frames = frames(&c, &page);
    let n = frames.len();
    // Two namings: shot i is "s{i}", or a permutation drawn from the bytes.
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        perm.swap(i, usize::from(data.get(24 + i).copied().unwrap_or(0)) % (i + 1));
    }
    let reports: Vec<(Vec<String>, Report)> = [(0..n).collect::<Vec<_>>(), perm]
        .into_iter()
        .map(|p| {
            let names: Vec<String> = p.iter().map(|k| format!("s{k}")).collect();
            let mut shots: Vec<Shot> = names
                .iter()
                .zip(&frames)
                .map(|(name, f)| Shot { name: name.clone(), signature: Signature::new(f).expect("signature") })
                .collect();
            shots.sort_by(|a, b| a.name.cmp(&b.name));
            (names, scan(&shots).expect("scan"))
        })
        .collect();
    let mut seen = Vec::new();
    for (names, report) in &reports {
        let index = |name: &str| names.iter().position(|n| n == name).expect("known name");
        // No shot in two lists.
        let mut listed: Vec<usize> = report.groups.iter().flat_map(|g| g.shots.iter().map(|s| index(s))).collect();
        listed.extend(report.ambiguous.iter().flat_map(|a| a.shots.iter().map(|s| index(s))));
        listed.extend(report.unjoinable.iter().flat_map(|a| a.shots.iter().map(|s| index(s))));
        listed.extend(report.contained.iter().map(|x| index(&x.inner)));
        listed.extend(report.duplicates.iter().flat_map(|d| d.copies.iter().map(|s| index(s))));
        let mut unique = listed.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), listed.len(), "a shot is in two lists: {}", canonical(report, &index));
        seen.push(canonical(report, &index));
    }
    assert_eq!(seen[0], seen[1], "renaming changed the report");
});
