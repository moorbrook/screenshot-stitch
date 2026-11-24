//! Finding which shots of a folder belong together, from content alone.
//!
//! Names order the work and pick which copy of a duplicate is kept; they
//! never decide whether two shots belong together.
use crate::bars::fixed_header_footer;
use crate::matcher::{self, Placements};
use crate::{Edge, Signature, plan_refs};
use anyhow::Result;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};

/// Fewest matching rows for a scan to join a pair. `plan` accepts three,
/// which suits shots a person picked; across every pair of a folder that
/// admits joins on a repeated prompt or two, so the scan asks for more.
pub const JOIN_FLOOR: usize = 12;
/// Fewest matching rows, and least matched share (per cent), for a shot to
/// count as contained in another.
pub const CONTAIN_FLOOR: usize = 12;
pub const CONTAIN_PERCENT: usize = 95;
/// Share (per cent) of informative rows identical at the same position for
/// two same-size shots to count as near-duplicates (a cursor or hover apart).
pub const NEAR_PERCENT: usize = 90;

/// One input: its name, used only for reporting and tie-breaks, and its
/// signature.
pub struct Shot {
    pub name: String,
    pub signature: Signature,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Join {
    pub from: String,
    pub to: String,
    /// Rows from the top of `from` to the top of `to`.
    pub dy: usize,
    /// Columns from the left of `from` to the left of `to`.
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Group {
    /// Shots in scroll order.
    pub shots: Vec<String>,
    /// Their indices in the scanned shots, so a caller can reopen the files
    /// without going through display names.
    #[serde(skip)]
    pub ids: Vec<usize>,
    pub joins: Vec<Join>,
    /// Checked plan, indexed in the same scroll order as `ids`.
    #[serde(skip)]
    pub plan: crate::Plan,
}

#[derive(Debug, Serialize)]
pub struct Duplicate {
    pub kept: String,
    pub copies: Vec<String>,
    /// Pixel-identical, rather than a cursor or hover apart.
    pub exact: bool,
}

#[derive(Debug, Serialize)]
pub struct Contained {
    pub inner: String,
    pub outer: String,
    pub dy: usize,
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Debug, Serialize)]
pub struct Ambiguous {
    pub shots: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Serialize, Default)]
pub struct Report {
    pub groups: Vec<Group>,
    pub duplicates: Vec<Duplicate>,
    pub contained: Vec<Contained>,
    pub ambiguous: Vec<Ambiguous>,
    /// Joins and containments below the scan's floors: listed, not acted on.
    pub weak: Vec<Join>,
    /// Containments short of the floor, or with columns outside the outer
    /// shot: listed, not acted on.
    pub possibly_contained: Vec<Contained>,
    pub unjoinable: Vec<Ambiguous>,
}

/// Placements of one pair of kept shots. Joins come from bodies cut at the
/// pair's own fixed bars; containment from whole frames, because a shot
/// flush with the top or bottom of its container (a stitched output beside
/// its inputs) matches there so fully that the bars would swallow it.
struct Pair {
    a: usize,
    b: usize,
    found: Placements,
    whole: Placements,
}

/// The join of `top` to `below` it, in frame rows, keeping one shot's bar.
///
/// A passage repeated at the same screen rows of two shots looks like a
/// fixed bar and can be the pair's whole overlap (kata 74p2). Keeping the
/// footer of `top` while cutting both bars of `below`, or the header of
/// `below` while cutting both of `top`, lets that overlap match, while rows
/// that are bars in both shots stay cut, so shared chrome alone joins
/// nothing and the usual thresholds apply to the rows that remain.
fn uncut_join(
    top: &Signature,
    below: &Signature,
    header: usize,
    footer: usize,
    shifts: Option<&[i64]>,
) -> Result<Edge> {
    let (ht, hb) = (top.height(), below.height());
    // Each comparison, and what to add to its offset for frame rows. Only a
    // bar that was cut can be kept, so a pair with one bar retries once.
    let mut tries = Vec::new();
    if footer > 0 {
        tries.push((
            matcher::pair_at_shifts(
                &top.body(header..ht),
                &below.body(header..hb - footer),
                shifts,
            )?,
            0,
        ));
    }
    if header > 0 {
        tries.push((
            matcher::pair_at_shifts(
                &top.body(header..ht - footer),
                &below.body(0..hb - footer),
                shifts,
            )?,
            header,
        ));
    }
    let mut best = Edge::default();
    for (placements, shift) in tries {
        // [0] and [2] place `below` in `top`; [1] and [3] place `top` in
        // `below`, which a tall cropped bar can turn a real join into.
        for (slot, e) in placements.into_iter().enumerate() {
            let (dy, dx) = if slot % 2 == 0 {
                (i64::try_from(e.dy)?, e.dx)
            } else {
                (-i64::try_from(e.dy)?, -e.dx)
            };
            let Ok(dy) = usize::try_from(dy + i64::try_from(shift)?) else {
                continue;
            };
            let extends = dy > 0 && dy < ht && dy + hb > ht;
            if extends && e.score > best.score {
                best = Edge { dx, dy, ..e };
            }
        }
    }
    Ok(best)
}

/// Each kept shot's place in content order, found once with one sort. A
/// pair of one size is compared in that order, so that the matcher's
/// tie-breaks do not follow the names.
fn content_rank(shots: &[Shot], kept: &[usize]) -> Vec<usize> {
    let mut rank = vec![0; shots.len()];
    let mut by_content = kept.to_vec();
    // Size, then pixels, gives a total order independent of the input paths.
    let size = |i: usize| (shots[i].signature.width(), shots[i].signature.height());
    by_content.sort_unstable_by(|&i, &j| {
        size(i).cmp(&size(j)).then_with(|| {
            shots[i]
                .signature
                .content()
                .cmp(shots[j].signature.content())
        })
    });
    for (place, &i) in by_content.iter().enumerate() {
        rank[i] = place;
    }
    rank
}

/// Groups `shots`, which must be sorted by name.
/// # Errors
/// Only on arithmetic overflow in a placement.
pub fn scan(shots: &[Shot]) -> Result<Report> {
    discover(shots, JOIN_FLOOR, false)
}

/// Finds disjoint, individually stitchable parts of a selection.
/// # Errors
/// Reports arithmetic overflow in a placement.
pub fn parts(shots: &[Shot], floor: usize) -> Result<Report> {
    discover(shots, floor.max(3), true)
}

fn compare_pair(shots: &[Shot], rank: &[usize], a: usize, b: usize, floor: usize) -> Result<Pair> {
    let (a, b) = if rank[b] < rank[a] { (b, a) } else { (a, b) };
    let (sa, sb) = (&shots[a].signature, &shots[b].signature);
    let (header, footer) = fixed_header_footer(&[sa, sb]);
    let shifts = matcher::scan_shifts(sa, sb)?;
    let found = matcher::pair_at_shifts(
        &sa.body(header..sa.height() - footer),
        &sb.body(header..sb.height() - footer),
        shifts.as_deref(),
    )?;
    let whole = if header == 0 && footer == 0 {
        found
    } else {
        matcher::pair_at_shifts(
            &sa.body(0..sa.height()),
            &sb.body(0..sb.height()),
            shifts.as_deref(),
        )?
    };
    let mut found = found;
    // Only where the cut bodies do not join.
    if (header, footer) != (0, 0) {
        for (i, (top, bottom)) in [(sa, sb), (sb, sa)].into_iter().enumerate() {
            if found[i].score < floor {
                // A retry that does not join keeps the weak match.
                let reversed;
                let candidates = if i == 0 {
                    shifts.as_deref()
                } else {
                    reversed = shifts
                        .as_ref()
                        .map(|s| s.iter().map(|dx| -dx).collect::<Vec<_>>());
                    reversed.as_deref()
                };
                let retry = uncut_join(top, bottom, header, footer, candidates)?;
                if retry.score >= floor {
                    found[i] = retry;
                }
            }
        }
    }
    Ok(Pair { a, b, found, whole })
}

fn discover(shots: &[Shot], floor: usize, split: bool) -> Result<Report> {
    let mut report = Report::default();
    let kept = duplicates(shots, &mut report);
    let rank = content_rank(shots, &kept);
    let pairs: Vec<Pair> = kept
        .iter()
        .enumerate()
        .flat_map(|(i, &a)| kept[i + 1..].iter().map(move |&b| (a, b)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(a, b)| compare_pair(shots, &rank, a, b, floor))
        .collect::<Result<_>>()?;

    // Accepted joins as a directed edge list, plus weak ones for the report.
    let mut edges: FxHashMap<(usize, usize), Edge> = FxHashMap::default();
    let mut inside: Vec<(usize, usize, Edge)> = Vec::new();
    for p in &pairs {
        for (from, to, e) in [(p.a, p.b, p.found[0]), (p.b, p.a, p.found[1])] {
            if e.score >= floor {
                edges.insert((from, to), e);
            } else if e.score > 0 {
                report.weak.push(join(shots, from, to, &e));
            }
        }
        let (candidates, live) = containments(shots, p);
        for &(inner, outer, e) in &candidates[..live] {
            let columns_inside = e.width == shots[inner].signature.width();
            let strong = e.score >= CONTAIN_FLOOR && e.score * 100 >= e.evidence * CONTAIN_PERCENT;
            if strong && columns_inside {
                inside.push((inner, outer, e));
            } else if e.score > 0 {
                report
                    .possibly_contained
                    .push(contained(shots, inner, outer, &e));
            }
        }
    }

    // A contained shot leaves the graph. If it joins a shot its container
    // neither joins nor contains, which one belongs is not clear from content.
    let joined = |x: usize, y: usize| edges.contains_key(&(x, y)) || edges.contains_key(&(y, x));
    let related = |x: usize, y: usize| {
        joined(x, y)
            || inside
                .iter()
                .any(|&(i, o, _)| (i, o) == (y, x) || (i, o) == (x, y))
    };
    let mut removed = vec![false; shots.len()];
    for &(inner, outer, e) in &inside {
        report.contained.push(contained(shots, inner, outer, &e));
        removed[inner] = true;
        for &k in &kept {
            if k != outer && k != inner && joined(inner, k) && !related(outer, k) {
                report.ambiguous.push(Ambiguous {
                    shots: names(shots, &[inner, outer, k]),
                    reason: format!(
                        "{} lies inside {} but also joins {}, which {} does not",
                        shots[inner].name, shots[outer].name, shots[k].name, shots[outer].name
                    ),
                });
            }
        }
    }
    edges.retain(|&(a, b), _| !removed[a] && !removed[b]);

    for component in components(shots.len(), &kept, &removed, &edges) {
        if component.len() >= 2 {
            match group(shots, &rank, &component, &edges, floor)? {
                Checked::Joined(g) => {
                    report.groups.push(g);
                    continue;
                }
                Checked::Conflict(a) => report.ambiguous.push(a),
                Checked::Refused(a) => report.unjoinable.push(a),
            }
        }
        if split {
            let search = PartSearch {
                shots,
                rank: &rank,
                edges: &edges,
                floor,
                visits: 0,
                best: Vec::new(),
                covered: 0,
            };
            search.report_parts(component, &mut report)?;
        }
    }
    if split {
        report.groups.sort_by_key(|g| rank[g.ids[0]]);
    }
    Ok(report)
}

/// Enumerates disjoint paths, trying a source and its nearest successors
/// first. Every path through the chosen shot has a forward suffix and a
/// backward prefix. Skipping that shot also lets both branches of a fork
/// find their own partners. A full cover cannot be improved.
struct PartSearch<'a> {
    shots: &'a [Shot],
    rank: &'a [usize],
    edges: &'a FxHashMap<(usize, usize), Edge>,
    floor: usize,
    visits: usize,
    best: Vec<Group>,
    covered: usize,
}

impl PartSearch<'_> {
    fn report_parts(mut self, mut ids: Vec<usize>, report: &mut Report) -> Result<()> {
        ids.sort_unstable_by_key(|&i| self.rank[i]);
        self.cover(&ids, &mut Vec::new(), 0)?;
        self.merge_parts()?;
        for i in ids {
            if !self.best.iter().any(|g| g.ids.contains(&i)) {
                let reason = if self.visits >= matcher::SEARCH_LIMIT {
                    "outside the best part cover found before the search limit"
                } else {
                    "outside the selected parts"
                };
                report.unjoinable.push(Ambiguous {
                    shots: names(self.shots, &[i]),
                    reason: reason.into(),
                });
            }
        }
        report.groups.extend(self.best);
        Ok(())
    }

    // Several covers can place every shot. Combine any parts of the
    // chosen cover that also pass validation together.
    fn merge_parts(&mut self) -> Result<()> {
        let mut i = 0;
        while i < self.best.len() {
            let mut j = i + 1;
            while j < self.best.len() {
                let (a, b) = (&self.best[i].ids, &self.best[j].ids);
                if a.iter().any(|&x| {
                    b.iter().any(|&y| {
                        self.edges.contains_key(&(x, y)) || self.edges.contains_key(&(y, x))
                    })
                }) {
                    let ids = [a.as_slice(), b.as_slice()].concat();
                    if let Checked::Joined(g) =
                        group(self.shots, self.rank, &ids, self.edges, self.floor)?
                    {
                        self.best[i] = g;
                        self.best.remove(j);
                        i = 0;
                        j = 1;
                        continue;
                    }
                }
                j += 1;
            }
            i += 1;
        }
        Ok(())
    }

    fn cover(
        &mut self,
        remaining: &[usize],
        chosen: &mut Vec<Group>,
        covered: usize,
    ) -> Result<()> {
        if covered > self.covered {
            self.covered = covered;
            self.best.clone_from(chosen);
        }
        if remaining.len() < 2 || covered + remaining.len() <= self.covered {
            return Ok(());
        }
        let anchor = remaining.iter().copied().min_by_key(|&v| {
            (
                remaining
                    .iter()
                    .filter(|&&u| self.edges.contains_key(&(u, v)))
                    .count(),
                self.rank[v],
            )
        });
        if let Some(start) = anchor {
            self.extend(
                remaining,
                &mut VecDeque::from([start]),
                false,
                chosen,
                covered,
            )?;
            if covered + remaining.len() - 1 > self.covered && self.visits < matcher::SEARCH_LIMIT {
                let rest: Vec<_> = remaining.iter().copied().filter(|&i| i != start).collect();
                self.cover(&rest, chosen, covered)?;
            }
        }
        Ok(())
    }

    fn extend(
        &mut self,
        remaining: &[usize],
        path: &mut VecDeque<usize>,
        backwards: bool,
        chosen: &mut Vec<Group>,
        covered: usize,
    ) -> Result<()> {
        if self.visits >= matcher::SEARCH_LIMIT || covered + remaining.len() <= self.covered {
            return Ok(());
        }
        self.visits += 1;
        let end = if backwards {
            path[0]
        } else {
            path[path.len() - 1]
        };
        let mut next: Vec<_> = remaining
            .iter()
            .copied()
            .filter(|i| !path.contains(i))
            .filter_map(|i| {
                let edge = if backwards { (i, end) } else { (end, i) };
                self.edges
                    .get(&edge)
                    .map(|e| (e.dy, Reverse(e.score), self.rank[i], i))
            })
            .collect();
        next.sort_unstable();
        for (_, _, _, i) in next {
            if backwards {
                path.push_front(i);
            } else {
                path.push_back(i);
            }
            self.extend(remaining, path, backwards, chosen, covered)?;
            if backwards {
                path.pop_front();
            } else {
                path.pop_back();
            }
            if covered + remaining.len() <= self.covered {
                return Ok(());
            }
        }
        if !backwards {
            return self.extend(remaining, path, true, chosen, covered);
        }
        if path.len() >= 2 {
            let ids = path.make_contiguous();
            if let Checked::Joined(g) = group(self.shots, self.rank, ids, self.edges, self.floor)? {
                let rest: Vec<_> = remaining
                    .iter()
                    .copied()
                    .filter(|i| !ids.contains(i))
                    .collect();
                chosen.push(g);
                self.cover(&rest, chosen, covered + ids.len())?;
                chosen.pop();
            }
        }
        Ok(())
    }
}

enum Checked {
    Joined(Group),
    Conflict(Ambiguous),
    Refused(Ambiguous),
}

/// Lays out one component and, if it is one scroll, plans it as a group.
fn group(
    shots: &[Shot],
    rank: &[usize],
    component: &[usize],
    edges: &FxHashMap<(usize, usize), Edge>,
    floor: usize,
) -> Result<Checked> {
    let order = match layout(shots, rank, component, edges)? {
        Err(ambiguous) => {
            return Ok(Checked::Conflict(ambiguous));
        }
        Ok(layout) => layout,
    };
    let (order, positions) = order;
    let refs: Vec<&Signature> = order.iter().map(|&i| &shots[i].signature).collect();
    let plan = match plan_refs(&refs) {
        Ok(plan) => plan,
        Err(err) => {
            return Ok(Checked::Refused(Ambiguous {
                shots: names(shots, &order),
                reason: err.to_string(),
            }));
        }
    };
    let ids: Vec<usize> = plan.placements.iter().map(|p| order[p.frame]).collect();
    // The plan joins bodies, each cut at its own header; from the top of
    // one shot to the top of the next adds the difference of the headers.
    let frames: Vec<usize> = plan.placements.iter().map(|p| p.frame).collect();
    let tops = frames
        .windows(2)
        .zip(&plan.joins)
        .map(|(w, e)| {
            let (above, below) = (plan.headers[w[0]], plan.headers[w[1]]);
            Ok(i64::try_from(e.dy + above)? - i64::try_from(below)?)
        })
        .collect::<Result<Vec<i64>>>()?;
    // plan joins on three rows; the scan acts only on joins at its floor.
    if let Some((w, e)) = ids
        .windows(2)
        .zip(&plan.joins)
        .find(|(_, e)| e.score < floor)
    {
        return Ok(Checked::Refused(Ambiguous {
            shots: names(shots, &ids),
            reason: format!(
                "the join of {} to {} has {} matching rows, under {floor}",
                shots[w[0]].name, shots[w[1]].name, e.score
            ),
        }));
    }
    // plan derives its own fixed bars over the whole group, which can differ
    // from each pair's; act only on a plan that places every shot where the
    // validated layout does.
    let mut frame_joins = Vec::with_capacity(tops.len());
    for ((w, e), &dy) in ids.windows(2).zip(&plan.joins).zip(&tops) {
        let ((py, px), (qy, qx)) = (positions[&w[0]], positions[&w[1]]);
        match usize::try_from(dy) {
            Ok(top) if (qy - py, qx - px) == (dy, e.dx) => frame_joins.push(Edge { dy: top, ..*e }),
            _ => {
                return Ok(Checked::Refused(Ambiguous {
                    shots: names(shots, &ids),
                    reason: format!(
                        "the group plan places {} at dy={} dx={} after {}, but the pairwise joins place it at dy={} dx={}",
                        shots[w[1]].name,
                        dy,
                        e.dx,
                        shots[w[0]].name,
                        qy - py,
                        qx - px
                    ),
                }));
            }
        }
    }
    let joins = ids
        .windows(2)
        .zip(&frame_joins)
        .map(|(w, e)| join(shots, w[0], w[1], e))
        .collect();
    // Publish the plan in group order so writers can reopen exactly these
    // inputs and apply the placement that passed both sets of checks.
    let mut plan = plan;
    let mut index = vec![0; frames.len()];
    for (position, &frame) in frames.iter().enumerate() {
        index[frame] = position;
    }
    plan.headers = frames.iter().map(|&frame| plan.headers[frame]).collect();
    for p in plan.placements.iter_mut().chain(&mut plan.overlays) {
        p.frame = index[p.frame];
    }
    Ok(Checked::Joined(Group {
        shots: names(shots, &ids),
        ids,
        joins,
        plan,
    }))
}

fn names(shots: &[Shot], ids: &[usize]) -> Vec<String> {
    ids.iter().map(|&i| shots[i].name.clone()).collect()
}

/// The pair's containment placements as (inner, outer, edge), and how many
/// there are. Two shots of one size lie inside each other alike (B inside A
/// at dx is A inside B at -dx, with dy 0), so such a pair, which scan
/// compares in content order, is reported once with the first in content
/// order inside: its stronger placement, the matcher's own on a tie.
fn containments(shots: &[Shot], p: &Pair) -> ([(usize, usize, Edge); 2], usize) {
    let both = [(p.b, p.a, p.whole[2]), (p.a, p.b, p.whole[3])];
    let (sa, sb) = (&shots[p.a].signature, &shots[p.b].signature);
    if (sa.width(), sa.height()) != (sb.width(), sb.height()) {
        return (both, 2);
    }
    let (inside, around) = (p.whole[3], p.whole[2]);
    let best = if (around.score, around.evidence) > (inside.score, inside.evidence) {
        Edge {
            dx: -around.dx,
            ..around
        }
    } else {
        inside
    };
    ([(p.a, p.b, best), both[1]], 1)
}

fn contained(shots: &[Shot], inner: usize, outer: usize, e: &Edge) -> Contained {
    Contained {
        inner: shots[inner].name.clone(),
        outer: shots[outer].name.clone(),
        dy: e.dy,
        dx: e.dx,
        matched: e.score,
        informative: e.evidence,
    }
}

fn join(shots: &[Shot], from: usize, to: usize, e: &Edge) -> Join {
    Join {
        from: shots[from].name.clone(),
        to: shots[to].name.clone(),
        dy: e.dy,
        dx: e.dx,
        matched: e.score,
        informative: e.evidence,
    }
}

/// Collapses each cluster of exact and near duplicates onto its first member
/// in content order that matches every other member, reports a cluster
/// without one as ambiguous, and returns the shots left for joining. Names
/// choose only among identical copies (kata zeye).
fn duplicates(shots: &[Shot], report: &mut Report) -> Vec<usize> {
    let mut by_size: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
    for (i, s) in shots.iter().enumerate() {
        by_size
            .entry((s.signature.width(), s.signature.height()))
            .or_default()
            .push(i);
    }
    let mut sizes: Vec<_> = by_size.into_values().collect();
    sizes.sort_unstable();
    let mut dropped = vec![false; shots.len()];
    let mut sets = Vec::new();
    for mut ids in sizes {
        let classes = identical_classes(shots, &mut ids);
        // One class needs no near-duplicate rows, but may hold copies.
        let found = if classes.len() == 1 {
            vec![(vec![0], Some(0))]
        } else {
            let rows: Vec<NearRows> = classes
                .iter()
                .map(|c| NearRows::new(&shots[c[0]].signature))
                .collect();
            let possible = |i: usize, j: usize| could_be_near(&rows[i], &rows[j]);
            let near = |i: usize, j: usize| near_duplicate(&rows[i], &rows[j]);
            let blocks = |i: usize| rows[i].blocks.clone();
            let stripes = |i: usize| rows[i].stripes.clone();
            let relations = Relations {
                keyings: &[&blocks, &stripes],
                possible: &possible,
                near: &near,
            };
            near_clusters(&(0..classes.len()).collect::<Vec<_>>(), None, &relations)
        };
        for (cluster, center) in found {
            let members: Vec<usize> = cluster
                .iter()
                .flat_map(|&c| classes[c].iter().copied())
                .collect();
            if members.len() < 2 {
                continue;
            }
            for &m in &members {
                dropped[m] = true;
            }
            if let Some(c) = center {
                let kept = classes[c][0];
                dropped[kept] = false;
                let mut copies: Vec<usize> =
                    members.iter().copied().filter(|&m| m != kept).collect();
                copies.sort_unstable();
                sets.push(Duplicate {
                    kept: shots[kept].name.clone(),
                    copies: copies.iter().map(|&o| shots[o].name.clone()).collect(),
                    exact: cluster.len() == 1,
                });
            } else {
                let mut members = members;
                members.sort_unstable();
                report.ambiguous.push(Ambiguous {
                    shots: names(shots, &members),
                    reason: format!(
                        "{} are near duplicates in a chain, and none matches all the others",
                        names(shots, &members).join(", ")
                    ),
                });
            }
        }
    }
    sets.sort_unstable_by(|x, y| x.kept.cmp(&y.kept));
    report.duplicates = sets;
    (0..shots.len()).filter(|&i| !dropped[i]).collect()
}

/// Identical shots of `ids` as classes in content order, so the centre
/// kept does not follow the names (kata zeye); each class is in name order,
/// so its first shot names it. Keyed by a hash of each shot's full-width
/// row hashes and confirmed by one full comparison per member. Content
/// order compares that hash first: near copies share long runs of row
/// sums, so comparing those first costs a scan of most of both.
fn identical_classes(shots: &[Shot], ids: &mut [usize]) -> Vec<Vec<usize>> {
    let content = |i: usize| shots[i].signature.content();
    let mut classes: Vec<Vec<usize>> = Vec::new();
    let mut digests: Vec<u64> = Vec::new();
    let mut by_hash: FxHashMap<u64, Vec<usize>> = FxHashMap::default();
    ids.sort_unstable();
    for &i in ids.iter() {
        let mut hasher = rustc_hash::FxHasher::default();
        let s = &shots[i].signature;
        for y in 0..s.height() {
            s.prefix(y, s.width()).hash(&mut hasher);
        }
        let digest = hasher.finish();
        let candidates = by_hash.entry(digest).or_default();
        if let Some(&c) = candidates
            .iter()
            .find(|&&c| content(classes[c][0]) == content(i))
        {
            classes[c].push(i);
        } else {
            candidates.push(classes.len());
            classes.push(vec![i]);
            digests.push(digest);
        }
    }
    let mut keyed: Vec<(u64, Vec<usize>)> = digests.into_iter().zip(classes).collect();
    keyed.sort_unstable_by(|(dx, x), (dy, y)| {
        dx.cmp(dy).then_with(|| content(x[0]).cmp(content(y[0])))
    });
    keyed.into_iter().map(|(_, class)| class).collect()
}

/// The root of `x` in a union-find forest, halving paths on the way.
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Clusters of the classes `ids` (in content order) under the near-duplicate
/// relation `near`, each with its centre: the first class that matches every
/// other member. `known`, when given, is `near(ids[0], o)` for each later
/// `o`.
///
/// Near duplicates need not chain (A nearly B, B nearly C, A not nearly C),
/// so a cluster without a centre is ambiguous. Classes are peeled off in
/// order: one matching none of the rest stands alone, and one matching
/// all of them is the centre of the rest, so a bucket of copies or with
/// unrelated shots costs one comparison per class. A mixed remainder is
/// split into classes sharing a key, in each keying in turn. One that does
/// not split tries the classes linked to the first, in order, as its centre,
/// each by row hashes against every class before any pixels; failing that,
/// it splits into the components of `possible`. Each part is clustered alone
/// (the first class's part reusing its comparisons). Only a part that does
/// not split compares every pair, with storage linear in the classes.
fn near_clusters(
    ids: &[usize],
    mut known: Option<Vec<bool>>,
    relations: &Relations,
) -> Vec<(Vec<usize>, Option<usize>)> {
    let Relations {
        keyings,
        possible,
        near,
    } = *relations;
    let mut out = Vec::new();
    let mut rest: Vec<usize> = ids.to_vec();
    while let Some((&first, others)) = rest.split_first() {
        let matched: Vec<bool> = known
            .take()
            .unwrap_or_else(|| others.iter().map(|&o| near(first, o)).collect());
        if matched.iter().all(|&m| m) {
            out.push((rest.clone(), Some(first)));
            return out;
        }
        if !matched.iter().any(|&m| m) {
            out.push((vec![first], Some(first)));
            rest.remove(0);
            continue;
        }
        let mut parts = vec![(0..rest.len()).collect::<Vec<_>>()];
        for keys in keyings {
            if parts.len() == 1 {
                parts = sharing_a_key(&rest, *keys);
            }
        }
        if parts.len() == 1 {
            // A centre is near every class, so it shares a key with each and
            // a bucket with one never splits above. It is linked to `first`,
            // so the classes linked to `first` are the candidates, tried in
            // order: the first that is near every other class is the centre,
            // wherever it falls in the order. Each is compared first with the
            // classes not linked to `first`, which rule candidates out
            // fastest, and a class that fails a candidate is no centre
            // either. A candidate is checked by row hashes against every
            // class before any pixel comparison.
            let order: Vec<usize> = (0..others.len())
                .filter(|&k| !matched[k])
                .chain((0..others.len()).filter(|&k| matched[k]))
                .collect();
            let mut dead = vec![false; others.len()];
            for k in (0..others.len()).filter(|&k| matched[k]) {
                if dead[k] {
                    continue;
                }
                let c = others[k];
                let fails = order
                    .iter()
                    .find(|&&j| j != k && !possible(c, others[j]))
                    .or_else(|| order.iter().find(|&&j| j != k && !near(c, others[j])));
                let Some(&j) = fails else {
                    out.push((rest.clone(), Some(c)));
                    return out;
                };
                dead[k] = true;
                dead[j] = true;
            }
            parts = union_find(rest.len(), |i, j| possible(rest[i], rest[j]));
        }
        if parts.len() > 1 {
            for part in parts {
                // Parts come in order of their first member, so only the
                // first part holds `first`, at its head.
                let row =
                    (part[0] == 0).then(|| part[1..].iter().map(|&i| matched[i - 1]).collect());
                let part: Vec<usize> = part.iter().map(|&i| rest[i]).collect();
                out.extend(near_clusters(&part, row, relations));
            }
            return out;
        }
        // One part: components of `near` itself, and each class's number of
        // matches. A class matches every other member of its component when
        // that number is the component's size less one.
        let mut count = vec![0usize; rest.len()];
        let components = union_find(rest.len(), |i, j| {
            let linked = if i == 0 {
                matched[j - 1]
            } else {
                near(rest[i], rest[j])
            };
            if linked {
                count[i] += 1;
                count[j] += 1;
            }
            linked
        });
        for cluster in components {
            let center = cluster
                .iter()
                .copied()
                .find(|&c| count[c] + 1 == cluster.len());
            out.push((
                cluster.iter().map(|&i| rest[i]).collect(),
                center.map(|c| rest[c]),
            ));
        }
        return out;
    }
    out
}

/// The relations [`near_clusters`] works with, on class indices. Each is
/// implied by the next: two classes that are `near` are `possible`, and two
/// that are `possible` share a key in each of the `keyings`.
#[derive(Clone, Copy)]
struct Relations<'r> {
    keyings: &'r [&'r dyn Fn(usize) -> Vec<u64>],
    possible: &'r dyn Fn(usize, usize) -> bool,
    near: &'r dyn Fn(usize, usize) -> bool,
}

/// Positions in `ids` grouped by shared keys: components of "shares a key",
/// in the order [`union_find`] gives, found with one pass over the keys.
fn sharing_a_key(ids: &[usize], keys: &dyn Fn(usize) -> Vec<u64>) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    let mut holder: FxHashMap<u64, usize> = FxHashMap::default();
    for (i, &id) in ids.iter().enumerate() {
        for key in keys(id) {
            let other = *holder.entry(key).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, other));
            parent[a.max(b)] = a.min(b);
        }
    }
    groups(&mut parent)
}

/// The trees of a union-find forest whose roots are their smallest members:
/// each tree in order, the trees by their root.
fn groups(parent: &mut [usize]) -> Vec<Vec<usize>> {
    let n = parent.len();
    let mut parts: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let r = root(parent, i);
        parts[r].push(i);
    }
    parts.retain(|p| !p.is_empty());
    parts
}

/// Components of `0..n` under `linked`, which is asked once for each pair
/// `i < j`; each component in order, the components by their first member.
fn union_find(n: usize, mut linked: impl FnMut(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in i + 1..n {
            if linked(i, j) {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    groups(&mut parent)
}

/// A shot's rows as near-duplicate matching sees them: which rows are
/// telling, that is neither equal to a neighbour, repeated more than 32
/// times, nor one colour; and keys for two ways of splitting the rows into
/// `limit + 1` disjoint sets, where `limit` is the most unequal rows
/// [`near_rule`] allows ([`near_limit`]): contiguous blocks, and stripes of
/// every `limit + 1`-th row. A near pair has at most `limit` rows whose
/// hashes differ, which leave some set whole in either split, so near shots
/// share a key in both. Stripes separate views that share a fixed bar, which
/// can fill a whole block.
struct NearRows<'a> {
    sig: &'a Signature,
    /// Rows that are neither equal to a neighbour nor repeated more than 32
    /// times.
    candidate: Vec<bool>,
    /// Whether each row is one colour, once a pair has asked.
    uniform: Vec<Cell<Option<bool>>>,
    blocks: Vec<u64>,
    stripes: Vec<u64>,
}

/// The most rows of a `height`-row shot that can be unequal in a near pair:
/// with d unequal rows and P = [`NEAR_PERCENT`], a match needs
/// 100 same >= P (same + d) with same <= height - d, so
/// 100 d <= (100 - P) height.
fn near_limit(height: usize) -> usize {
    usize::try_from(wide(height) * wide(100 - NEAR_PERCENT) / 100).unwrap_or(height)
}

/// `x` as a u64, which holds any usize on supported targets.
fn wide(x: usize) -> u64 {
    u64::try_from(x).unwrap_or(u64::MAX)
}

impl<'a> NearRows<'a> {
    fn new(sig: &'a Signature) -> Self {
        let (width, height) = (sig.width(), sig.height());
        let mut counts: FxHashMap<u64, usize> = FxHashMap::default();
        for y in 0..height {
            *counts.entry(sig.prefix(y, width)).or_insert(0) += 1;
        }
        // The parts of "telling" that hashes decide; whether a row is one
        // colour is a scan of its pixels, left until a pair needs it.
        let candidate = (0..height)
            .map(|y| {
                let row = sig.prefix(y, width);
                let stationary = (y > 0 && sig.prefix(y - 1, width) == row)
                    || (y + 1 < height && sig.prefix(y + 1, width) == row);
                !stationary && counts[&row] <= 32
            })
            .collect();
        let uniform = vec![Cell::new(None); height];
        let count = near_limit(height) + 1;
        // Where block `b` starts, in u64 so that `b * height` cannot
        // overflow a 32-bit usize; the result is at most `height`.
        let start =
            |b: usize| usize::try_from(wide(b) * wide(height) / wide(count)).unwrap_or(height);
        let key = |b: usize, rows: &mut dyn Iterator<Item = usize>| {
            let mut hasher = rustc_hash::FxHasher::default();
            b.hash(&mut hasher);
            for y in rows {
                sig.prefix(y, width).hash(&mut hasher);
            }
            hasher.finish()
        };
        let blocks = (0..count)
            .map(|b| key(b, &mut (start(b)..start(b + 1))))
            .collect();
        let stripes = (0..count)
            .map(|b| key(b, &mut (b..height).step_by(count)))
            .collect();
        Self {
            sig,
            candidate,
            uniform,
            blocks,
            stripes,
        }
    }

    /// Whether row `y` is telling.
    fn telling(&self, y: usize) -> bool {
        if !self.candidate[y] {
            return false;
        }
        let uniform = self.uniform[y].get().unwrap_or_else(|| {
            let uniform = self.sig.uniform_prefix(y, self.sig.width());
            self.uniform[y].set(Some(uniform));
            uniform
        });
        !uniform
    }
}

/// The near-duplicate rule for two same-size shots, given which rows are
/// equal. A row that differs always counts against; an equal row counts for
/// only if it is telling in either shot. Past [`near_limit`] unequal rows
/// there is no match.
fn near_rule(a: &NearRows, b: &NearRows, equal: impl Fn(usize) -> bool) -> bool {
    let height = a.candidate.len();
    let limit = near_limit(height);
    let (mut same, mut informative, mut differ) = (0, 0, 0);
    for y in 0..height {
        let equal = equal(y);
        if !equal {
            differ += 1;
            if differ > limit {
                return false;
            }
        }
        if !equal || a.telling(y) || b.telling(y) {
            informative += 1;
            same += usize::from(equal);
        }
    }
    same >= 3 && wide(same) * 100 >= wide(informative) * wide(NEAR_PERCENT)
}

/// The rule with rows compared by hash. Equal pixels give equal hashes, so
/// it finds at least as many equal rows as the pixels do, which can only
/// add matched rows and remove informative ones: it holds wherever
/// [`near_duplicate`] does.
fn could_be_near(a: &NearRows, b: &NearRows) -> bool {
    let width = a.sig.width();
    near_rule(a, b, |y| a.sig.prefix(y, width) == b.sig.prefix(y, width))
}

/// The rule with rows compared pixel by pixel ([`Signature::same_prefix`]
/// compares hashes first).
fn near_duplicate(a: &NearRows, b: &NearRows) -> bool {
    let width = a.sig.width();
    near_rule(a, b, |y| a.sig.same_prefix(y, b.sig, y, width))
}

fn components(
    n: usize,
    kept: &[usize],
    removed: &[bool],
    edges: &FxHashMap<(usize, usize), Edge>,
) -> Vec<Vec<usize>> {
    let mut neighbours = vec![Vec::new(); n];
    for &(a, b) in edges.keys() {
        neighbours[a].push(b);
        neighbours[b].push(a);
    }
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for &start in kept {
        if seen[start] || removed[start] {
            continue;
        }
        seen[start] = true;
        let mut component = vec![start];
        let mut queue = VecDeque::from([start]);
        while let Some(u) = queue.pop_front() {
            for &v in &neighbours[u] {
                if !seen[v] {
                    seen[v] = true;
                    component.push(v);
                    queue.push_back(v);
                }
            }
        }
        component.sort_unstable();
        out.push(component);
    }
    out
}

/// Shots in scroll order, and each shot's (row, column) in the layout.
type Layout = (Vec<usize>, FxHashMap<usize, (i64, i64)>);

/// Each shot's position, tree parent, and the score of the join that placed
/// it (none for the root).
type Tree = (
    FxHashMap<usize, (i64, i64, Option<usize>)>,
    FxHashMap<usize, usize>,
);

fn spanning_tree(
    rank: &[usize],
    component: &[usize],
    edges: &FxHashMap<(usize, usize), Edge>,
) -> Result<Tree> {
    // A maximum spanning tree of the joins (Prim): each step places the
    // shot with the strongest join to a placed one. Unlike a walk from the
    // first name, the tree does not depend on which shot it starts from when
    // scores differ, so a weaker repeat cannot outrank a real join.
    let mut at: FxHashMap<usize, (i64, i64, Option<usize>)> = FxHashMap::default();
    // The score of the join that placed each shot; the root has none.
    let mut placed_by: FxHashMap<usize, usize> = FxHashMap::default();
    let root = component
        .iter()
        .copied()
        .min_by_key(|&i| rank[i])
        .unwrap_or(component[0]);
    at.insert(root, (0, 0, None));
    placed_by.insert(root, usize::MAX);
    while at.len() < component.len() {
        let mut best: Option<(usize, usize, usize, i64, i64)> = None;
        for (&u, &(uy, ux, _)) in &at {
            for &v in component {
                if at.contains_key(&v) {
                    continue;
                }
                // The stronger of the two directions places v.
                let down = match edges.get(&(u, v)) {
                    Some(e) => Some((e.score, uy + i64::try_from(e.dy)?, ux + e.dx)),
                    None => None,
                };
                let up = match edges.get(&(v, u)) {
                    Some(e) => Some((e.score, uy - i64::try_from(e.dy)?, ux - e.dx)),
                    None => None,
                };
                let place = match (down, up) {
                    (Some(d), Some(p)) => Some(if p.0 > d.0 { p } else { d }),
                    (d, p) => d.or(p),
                };
                if let Some((score, y, x)) = place
                    && best.is_none_or(|(s, bu, bv, ..)| {
                        (score, Reverse(rank[u]), Reverse(rank[v]))
                            > (s, Reverse(rank[bu]), Reverse(rank[bv]))
                    })
                {
                    best = Some((score, u, v, y, x));
                }
            }
        }
        let Some((score, u, v, y, x)) = best else {
            break;
        };
        at.insert(v, (y, x, Some(u)));
        placed_by.insert(v, score);
    }
    Ok((at, placed_by))
}

/// Places a component by a spanning tree of its joins, then checks each shot
/// against the one before it in scroll order at the placed offset: the join
/// that stitching uses, since the later shot wins over the earlier. (Checking
/// shots further apart would fail on a badge at the bottom of the first that
/// the middle shot covers.) Returns the shots in scroll order, or why they
/// cannot be one scroll.
fn layout(
    shots: &[Shot],
    rank: &[usize],
    component: &[usize],
    edges: &FxHashMap<(usize, usize), Edge>,
) -> Result<std::result::Result<Layout, Ambiguous>> {
    let (at, placed_by) = spanning_tree(rank, component, edges)?;
    // Every shot of a group that is not joined is named, so none drops out
    // of the report: the shots in conflict first, then the rest by name.
    let involving = |first: &[usize]| {
        let mut rest: Vec<usize> = component
            .iter()
            .copied()
            .filter(|i| !first.contains(i))
            .collect();
        rest.sort_unstable_by(|&i, &j| shots[i].name.cmp(&shots[j].name));
        names(shots, &[first, &rest[..]].concat())
    };
    if let Some((u, v, e)) = tie(edges, &at, &placed_by)? {
        let mut pair = [u, v];
        pair.sort_unstable_by(|&i, &j| shots[i].name.cmp(&shots[j].name));
        return Ok(Err(Ambiguous {
            shots: involving(&pair),
            reason: format!(
                "the join of {} to {} at dy={} dx={} has {} matching rows, as many as the joins that place them otherwise",
                shots[u].name, shots[v].name, e.dy, e.dx, e.score
            ),
        }));
    }
    let mut order = component.to_vec();
    // Shots that start at one height are taken in content order, so the
    // neighbours compared below do not follow the names.
    order.sort_by_key(|&i| (at[&i].0, rank[i]));
    for pair in order.windows(2) {
        let (p, q) = (pair[0], pair[1]);
        let ((py, px, _), (qy, qx, _)) = (at[&p], at[&q]);
        let (sp, sq) = (&shots[p].signature, &shots[q].signature);
        let (dy, dx) = (qy - py, qx - px);
        let overlap =
            (py + i64::try_from(sp.height())?).min(qy + i64::try_from(sq.height())?) - py.max(qy);
        if overlap <= 0 {
            continue;
        }
        let agrees = match (edges.get(&(p, q)), edges.get(&(q, p))) {
            (Some(e), _) if i64::try_from(e.dy)? == dy && e.dx == dx => true,
            (_, Some(e)) if i64::try_from(e.dy)? == -dy && e.dx == -dx => true,
            _ => {
                let (header, footer) = fixed_header_footer(&[sp, sq]);
                let check = matcher::placement(
                    &sp.body(header..sp.height() - footer),
                    &sq.body(header..sq.height() - footer),
                    dy,
                    dx,
                )?;
                check.is_none_or(|(score, evidence)| evidence < 3 || score * 5 >= evidence * 4)
            }
        };
        if !agrees {
            let common = shared_ancestor(&at, p, q);
            // Named in name order, like the pair of a tie: shots at one
            // height reach here in content order.
            let [p, q] = if shots[q].name < shots[p].name {
                [q, p]
            } else {
                [p, q]
            };
            let mut ids = vec![p, q];
            ids.extend(common);
            return Ok(Err(Ambiguous {
                shots: involving(&ids),
                reason: match common {
                    Some(c) => format!(
                        "{} and {} both continue from {} but disagree where they overlap",
                        shots[p].name, shots[q].name, shots[c].name
                    ),
                    None => format!(
                        "{} and {} disagree where they overlap",
                        shots[p].name, shots[q].name
                    ),
                },
            }));
        }
    }
    let positions = at.into_iter().map(|(i, (y, x, _))| (i, (y, x))).collect();
    Ok(Ok((order, positions)))
}

// A join outside the tree that disagrees with the layout and scores at least
// as much as the weakest tree join on the path between its shots makes a
// different tree just as strong; the tree chose between them by index, so
// by name. Returns the two shots and the join.
fn tie(
    edges: &FxHashMap<(usize, usize), Edge>,
    at: &FxHashMap<usize, (i64, i64, Option<usize>)>,
    placed_by: &FxHashMap<usize, usize>,
) -> Result<Option<(usize, usize, Edge)>> {
    // The shots from x up to the root, and the score of each tree join.
    let up = |mut x: usize| {
        let (mut nodes, mut scores) = (vec![x], vec![]);
        while let Some(parent) = at[&x].2 {
            scores.push(placed_by[&x]);
            nodes.push(parent);
            x = parent;
        }
        (nodes, scores)
    };
    // The weakest tree join between u and v, which meet at the first shot
    // on v's way up that is also on u's.
    let weakest = |u: usize, v: usize| {
        let ((nu, su), (nv, sv)) = (up(u), up(v));
        let iv = nv.iter().position(|x| nu.contains(x)).unwrap_or(0);
        let iu = nu.iter().position(|&x| x == nv[iv]).unwrap_or(0);
        su[..iu]
            .iter()
            .chain(&sv[..iv])
            .copied()
            .min()
            .unwrap_or(usize::MAX)
    };
    let mut disagreeing: Vec<(usize, usize, Edge)> = edges
        .iter()
        .filter(|((u, v), _)| at.contains_key(u) && at.contains_key(v))
        .map(|(&(u, v), &e)| (u, v, e))
        .collect();
    disagreeing.sort_unstable_by_key(|&(u, v, _)| (u, v));
    for (u, v, e) in disagreeing {
        let ((uy, ux, _), (vy, vx, _)) = (at[&u], at[&v]);
        if (vy - uy, vx - ux) != (i64::try_from(e.dy)?, e.dx) && e.score >= weakest(u, v) {
            return Ok(Some((u, v, e)));
        }
    }
    Ok(None)
}

/// The nearest shot on both tree paths to the root.
fn shared_ancestor(
    at: &FxHashMap<usize, (i64, i64, Option<usize>)>,
    p: usize,
    q: usize,
) -> Option<usize> {
    let path = |mut x: usize| {
        let mut out = vec![];
        while let Some(parent) = at[&x].2 {
            out.push(parent);
            x = parent;
        }
        out
    };
    let ancestors = path(p);
    path(q).into_iter().find(|x| ancestors.contains(x))
}

/// A folder's PNGs as signatures, and what was skipped.
pub struct Folder {
    pub shots: Vec<Shot>,
    /// The path of each shot, in the same order.
    pub paths: Vec<std::path::PathBuf>,
    /// Files without a `.png` extension.
    pub not_png: usize,
    /// PNGs that could not be read, with the reason.
    pub unreadable: Vec<(String, String)>,
}

/// Reads every PNG directly in `dir` (not subfolders), decoding each once
/// and keeping only its signature.
/// # Errors
/// Reports a folder that cannot be listed.
pub fn load(dir: &std::path::Path) -> Result<Folder> {
    let mut not_png = 0;
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        let png = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        if png {
            paths.push(path);
        } else {
            not_png += 1;
        }
    }
    paths.sort();
    let read: Vec<_> = paths
        .par_iter()
        .map(|path| {
            let name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let signature = crate::png_io::read(path).and_then(|(frame, _)| Signature::new(&frame));
            (path, name, signature)
        })
        .collect();
    let mut shots = Vec::new();
    let mut kept = Vec::new();
    let mut unreadable = Vec::new();
    for (path, name, signature) in read {
        match signature {
            Ok(signature) => {
                shots.push(Shot { name, signature });
                kept.push(path.clone());
            }
            Err(err) => unreadable.push((name, format!("{err:#}"))),
        }
    }
    Ok(Folder {
        shots,
        paths: kept,
        not_png,
        unreadable,
    })
}

#[cfg(test)]
mod tests {
    use super::{NEAR_PERCENT, NearRows, Relations, near_clusters, near_duplicate};
    use crate::{Frame, Signature};

    /// Components of `near` over `0..n`, each with its first member linked
    /// to every other, straight from the definition.
    fn reference(
        n: usize,
        near: &dyn Fn(usize, usize) -> bool,
    ) -> Vec<(Vec<usize>, Option<usize>)> {
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        for start in 0..n {
            if seen[start] {
                continue;
            }
            let mut cluster = vec![start];
            seen[start] = true;
            let mut next = 0;
            while let Some(&i) = cluster.get(next) {
                next += 1;
                let found: Vec<usize> = (0..n).filter(|&j| !seen[j] && near(i, j)).collect();
                for j in found {
                    seen[j] = true;
                    cluster.push(j);
                }
            }
            cluster.sort_unstable();
            let center = cluster
                .iter()
                .copied()
                .find(|&c| cluster.iter().all(|&o| o == c || near(c, o)));
            out.push((cluster, center));
        }
        out.sort();
        out
    }

    /// Every symmetric relation on up to six classes, with `possible` equal
    /// to `near`, always true, and a strict superset; with no keys, a key per
    /// edge of `near`, and one key for all before those; with and without the
    /// first class's row given: the same clusters and centres as the
    /// definition.
    #[test]
    fn near_clusters_matches_the_definition() {
        for n in 1..=6 {
            let pairs: Vec<(usize, usize)> = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .collect();
            for bits in 0u32..1 << pairs.len() {
                let mut adjacent = vec![false; n * n];
                for (k, &(i, j)) in pairs.iter().enumerate() {
                    let linked = bits >> k & 1 == 1;
                    (adjacent[i * n + j], adjacent[j * n + i]) = (linked, linked);
                }
                let near = |i: usize, j: usize| adjacent[i * n + j];
                let expected = reference(n, &near);
                let superset = |i: usize, j: usize| near(i, j) || (i + j).is_multiple_of(3);
                let possibles: [&dyn Fn(usize, usize) -> bool; 3] =
                    [&near, &|_, _| true, &superset];
                let ids: Vec<usize> = (0..n).collect();
                // One key per edge of `near`, and one key for all.
                let mut edge_keys: Vec<Vec<u64>> = vec![Vec::new(); n];
                for (k, &(i, j)) in (0u64..).zip(&pairs) {
                    if near(i, j) {
                        edge_keys[i].push(k);
                        edge_keys[j].push(k);
                    }
                }
                let edges = |c: usize| edge_keys[c].clone();
                let shared = |_: usize| vec![0];
                let keyings: [&[&dyn Fn(usize) -> Vec<u64>]; 3] =
                    [&[], &[&edges], &[&shared, &edges]];
                for possible in possibles {
                    for keyings in keyings {
                        for known in [false, true] {
                            let row = known.then(|| (1..n).map(|o| near(0, o)).collect());
                            let relations = Relations {
                                keyings,
                                possible,
                                near: &near,
                            };
                            let mut got = near_clusters(&ids, row, &relations);
                            got.sort();
                            assert_eq!(got, expected, "n={n} relation={bits:#b} known={known}");
                        }
                    }
                }
            }
        }
    }

    /// Two shots that differ in exactly as many rows as the near rule
    /// allows, spread to break every set if the rows were split one set fewer
    /// ways, are
    /// near duplicates and share a block key.
    #[test]
    fn near_shots_at_the_limit_share_a_block() -> anyhow::Result<()> {
        let (width, height) = (16, 100);
        let pixel = |x: usize, y: usize, salt: usize| {
            let v = u8::try_from((x * 31 + y * 17 + salt * 101) % 251).unwrap_or(0);
            [v, v.wrapping_mul(3), v.wrapping_add(7), 255]
        };
        let limit = height * (100 - NEAR_PERCENT) / 100;
        let differs = |y: usize| y.is_multiple_of(height / limit + 1);
        let frame = |changed: bool| {
            let pixels = (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| pixel(x, y, usize::from(changed && differs(y))))
                .collect();
            Frame::new(width, pixels)
        };
        let (a, b) = (
            Signature::new(&frame(false)?)?,
            Signature::new(&frame(true)?)?,
        );
        let (ra, rb) = (NearRows::new(&a), NearRows::new(&b));
        assert_eq!((0..height).filter(|&y| differs(y)).count(), limit);
        assert!(near_duplicate(&ra, &rb));
        assert!(ra.blocks.iter().any(|k| rb.blocks.contains(k)));
        assert!(ra.stripes.iter().any(|k| rb.stripes.contains(k)));
        Ok(())
    }

    /// Rows of one colour are not evidence even when each has its own
    /// colour, so neither the neighbour nor the repeat rule removes them:
    /// shots that share 90 such rows and 3 of 10 text rows are not near,
    /// while sharing 9 of the 10 is.
    #[test]
    fn distinct_solid_rows_do_not_make_near_duplicates() -> anyhow::Result<()> {
        let (width, height): (usize, usize) = (16, 100);
        // Text rows from `changed` on differ from the original.
        let frame = |changed: usize| {
            let pixels = (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let shade = u8::try_from(y * 2).unwrap_or(0);
                    if !y.is_multiple_of(10) {
                        return [shade, 0, 255 - shade, 255];
                    }
                    let salt = usize::from(y >= changed);
                    let v = u8::try_from((x * 31 + y * 17 + salt * 101) % 251).unwrap_or(0);
                    [v, v.wrapping_mul(3), v.wrapping_add(7), 255]
                })
                .collect();
            Frame::new(width, pixels)
        };
        let original = Signature::new(&frame(height)?)?;
        let seven = Signature::new(&frame(30)?)?;
        let one = Signature::new(&frame(90)?)?;
        let rows = NearRows::new(&original);
        assert!(!near_duplicate(&rows, &NearRows::new(&seven)));
        // One differing text row of ten is within the rule, so the refusal
        // above comes from the text rows.
        assert!(near_duplicate(&rows, &NearRows::new(&one)));
        Ok(())
    }
}
