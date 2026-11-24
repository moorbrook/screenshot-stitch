#![cfg_attr(not(feature = "afl"), no_main)]
#![allow(clippy::all, clippy::pedantic)]
//! A random page cut into 2-5 overlapping shots, in one case of two with a
//! passage repeated at the same screen rows of two shots, scanned under two
//! namings. Properties: no shot is in two report lists; when every
//! consecutive overlap meets scan's join floor, every shot is in one; and
//! renaming the shots changes nothing but the names (the reports, advisory
//! lists included, agree once names are mapped back to shots). Those would
//! have found kata 74p2 and 4vng.
#[path = "engine.rs"]
#[macro_use]
mod engine;
#[cfg(not(feature = "afl"))]
use engine::fuzz_target;
use screenshot_stitch::{Frame, Signature};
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
            let joins: Vec<_> =
                g.joins.iter().map(|j| (index(&j.from), index(&j.to), j.dy, j.dx, j.matched, j.informative)).collect();
            format!("{:?} {:?}", ids(&g.shots), joins)
        })
        .collect();
    groups.sort();
    // The kept shot is compared too: among near duplicates content picks it
    // (kata zeye), and identical copies share one index.
    let mut duplicates: Vec<_> = r
        .duplicates
        .iter()
        .map(|d| (index(&d.kept), sets(&[std::slice::from_ref(&d.kept), &d.copies[..]].concat()), d.exact))
        .collect();
    duplicates.sort();
    let mut contained: Vec<_> =
        r.contained.iter().map(|c| (index(&c.inner), index(&c.outer), c.dy, c.dx, c.matched, c.informative)).collect();
    contained.sort();
    let mut ambiguous: Vec<_> = r.ambiguous.iter().map(|a| sets(&a.shots)).collect();
    ambiguous.sort();
    let mut unjoinable: Vec<_> = r.unjoinable.iter().map(|a| sets(&a.shots)).collect();
    unjoinable.sort();
    let mut weak: Vec<_> =
        r.weak.iter().map(|j| (index(&j.from), index(&j.to), j.dy, j.dx, j.matched, j.informative)).collect();
    weak.sort();
    let mut possibly: Vec<_> = r
        .possibly_contained
        .iter()
        .map(|c| (index(&c.inner), index(&c.outer), c.dy, c.dx, c.matched, c.informative))
        .collect();
    possibly.sort();
    format!(
        "groups {groups:?}\nduplicates {duplicates:?}\ncontained {contained:?}\nambiguous {ambiguous:?}\nunjoinable {unjoinable:?}\nweak {weak:?}\npossibly contained {possibly:?}"
    )
}

fuzz_target!(|data: &[u8]| {
    let mut c = case(data);
    let repeated = repeats(&c);
    if repeated {
        make_room(&mut c);
    }
    let mut page = page_of(&c);
    if repeated {
        repeat_passage(&c, &mut page);
    }
    let mut frames = frames(&c, &page);
    // Without a repeated passage, in one case of two, a near duplicate of
    // one shot: the same frame with one pixel changed in its middle row, as
    // a moved cursor leaves it. Each of the two then matches the other, so
    // either could be kept. The last byte decides, so that the short inputs
    // libFuzzer starts from reach this case too; repeated-passage cases are
    // left as they were, at full speed.
    if let Some(&last) = data.last().filter(|&&b| !repeated && b % 2 == 0) {
        let source = &frames[usize::from(last / 2) % frames.len()];
        let (w, h) = (source.width(), source.height());
        let mut pixels: Vec<_> = (0..h).flat_map(|y| source.row(y).to_vec()).collect();
        let x = data.len() % w;
        let p = &mut pixels[h / 2 * w + x];
        *p = if *p == [1, 2, 3, 255] { [3, 2, 1, 255] } else { [1, 2, 3, 255] };
        frames.push(Frame::new(w, pixels).expect("near copy"));
    }
    let omit = scan_may_omit(&c, &page);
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
    // Identical frames stand for one another: either copy may be kept, so
    // the comparison names each by its first identical frame.
    let same = |f: &screenshot_stitch::Frame, g: &screenshot_stitch::Frame| {
        f.width() == g.width() && f.height() == g.height() && (0..f.height()).all(|y| f.row(y) == g.row(y))
    };
    let class: Vec<usize> =
        (0..n).map(|i| (0..n).find(|&j| same(&frames[j], &frames[i])).unwrap_or(i)).collect();
    let mut seen = Vec::new();
    for (names, report) in &reports {
        let index = |name: &str| names.iter().position(|n| n == name).expect("known name");
        let canon = |name: &str| class[index(name)];
        // No shot has two exclusive dispositions: in a group, an unjoinable
        // group, or a duplicate's copies. A contained shot may lie inside
        // several shots, and a containment conflict names shots that can
        // still be grouped, so containment only excludes groups and copies,
        // and ambiguities count only for coverage.
        let mut listed: Vec<usize> = report.groups.iter().flat_map(|g| g.shots.iter().map(|s| index(s))).collect();
        listed.extend(report.unjoinable.iter().flat_map(|a| a.shots.iter().map(|s| index(s))));
        listed.extend(report.duplicates.iter().flat_map(|d| d.copies.iter().map(|s| index(s))));
        let mut unique = listed.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), listed.len(), "a shot is in two lists: {}", canonical(report, &canon));
        let grouped: Vec<usize> = report
            .groups
            .iter()
            .flat_map(|g| g.shots.iter().map(|s| index(s)))
            .chain(report.duplicates.iter().flat_map(|d| d.copies.iter().map(|s| index(s))))
            .collect();
        for x in &report.contained {
            assert!(!grouped.contains(&index(&x.inner)), "a contained shot is grouped: {}", canonical(report, &canon));
        }
        // With contained, ambiguous and kept shots, every shot is accounted
        // for unless scan may omit one. Dropping a near duplicate can break
        // the chain the overlaps were measured on, so not then.
        let near = report.duplicates.iter().any(|d| !d.exact);
        if omit.is_none() && !near {
            unique.extend(report.ambiguous.iter().flat_map(|a| a.shots.iter().map(|s| index(s))));
            unique.extend(report.contained.iter().flat_map(|x| [index(&x.inner), index(&x.outer)]));
            unique.extend(report.duplicates.iter().map(|d| index(&d.kept)));
            unique.sort();
            unique.dedup();
            assert_eq!(unique.len(), n, "a shot is in no list: {c:?}\n{}", canonical(report, &canon));
        }
        seen.push(canonical(report, &canon));
    }
    // Which near duplicate is kept follows content (kata zeye), so
    // renaming changes nothing but the names.
    assert_eq!(seen[0], seen[1], "renaming changed the report");
});
