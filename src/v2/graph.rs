//! N-shot planning, chrome consensus refinement, repair donor selection,
//! low-RAM `scan_v2` / `parts_v2` graph solver, and fork/layout conflict validation.
#![allow(clippy::similar_names)]

use crate::v2::chrome::{
    ChromeAnalysis, ChromeInsets, PairSolution, detect_edge_chrome_src, solve_pair_src,
    solve_pair_with_peaks_src,
};
use crate::v2::compose_plan::{
    ChainLink, ComposePlan, RepairSpec, background_for_body, build_compose_plan,
    check_canvas_budget,
};
use crate::v2::hough::{propose_folder_pairs, propose_folder_pairs_with_hits};
use crate::v2::sig::{CompactPlane, PixelSource, ShotV2};
use crate::v2::verify::{
    BodyRegion, CellBox, check_containment_pct_src, check_containment_src, choose_clean_donor_src,
    grid_dims_for_body, is_near_duplicate_src, verify_overlap_src,
};
use crate::{Frame, NoOverlap, Pixel};
use anyhow::{Result, bail};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

pub const SEARCH_LIMIT: usize = 1 << 20;
pub const DEFAULT_SCAN_FLOOR: usize = 12;
pub const CONTAIN_FLOOR: usize = 12;

#[derive(Clone, Debug)]
pub struct V2Join {
    pub dy: usize,
    pub dx: i64,
    pub matched_cells: usize,
    pub match_pixel_rows: usize,
    pub mdl_score: f64,
}

#[derive(Clone, Debug)]
pub struct V2Plan {
    pub order: Vec<usize>,
    pub insets: Vec<ChromeInsets>,
    pub joins: Vec<V2Join>,
    pub compose: ComposePlan,
}

#[derive(Clone, Debug)]
pub struct ScanV2Join {
    pub from: String,
    pub to: String,
    pub dy: usize,
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Clone, Debug)]
pub struct ScanV2Group {
    pub shots: Vec<String>,
    pub ids: Vec<usize>,
    pub joins: Vec<ScanV2Join>,
    pub plan: V2Plan,
}

#[derive(Clone, Debug)]
pub struct ScanV2Duplicate {
    pub kept: String,
    pub copies: Vec<String>,
    pub exact: bool,
}

#[derive(Clone, Debug)]
pub struct ScanV2Contained {
    pub inner: String,
    pub outer: String,
    pub dy: usize,
    pub dx: i64,
    pub matched: usize,
    pub informative: usize,
}

#[derive(Clone, Debug)]
pub struct ScanV2Ambiguous {
    pub shots: Vec<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct ScanV2Report {
    pub groups: Vec<ScanV2Group>,
    pub duplicates: Vec<ScanV2Duplicate>,
    pub contained: Vec<ScanV2Contained>,
    pub ambiguous: Vec<ScanV2Ambiguous>,
    pub weak: Vec<ScanV2Join>,
    pub possibly_contained: Vec<ScanV2Contained>,
    pub unjoinable: Vec<ScanV2Ambiguous>,
}

/// Content-derived total order independent of input order and file names.
fn content_rank<P: PixelSource>(shots: &[ShotV2], sources: &[P], indices: &[usize]) -> Vec<usize> {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable_by(|&a, &b| {
        let sa = &shots[a];
        let sb = &shots[b];
        let dims = (sa.width, sa.height).cmp(&(sb.width, sb.height));
        if dims != std::cmp::Ordering::Equal {
            return dims;
        }
        let h = sources[a].src_height().min(sources[b].src_height());
        for y in 0..h {
            let ord = sources[a].row_lex_cmp(y, &sources[b], y);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        (sa.content_hash, sa.anchors.len())
            .cmp(&(sb.content_hash, sb.anchors.len()))
            .then_with(|| a.cmp(&b))
    });
    let mut rank = vec![0usize; shots.len()];
    for (r, &id) in sorted.iter().enumerate() {
        rank[id] = r;
    }
    rank
}

fn background_for_src<P: PixelSource>(src: &P, top: usize, bot: usize) -> Pixel {
    let w = src.src_width();
    let h = src.src_height();
    let r_start = top.min(h.saturating_sub(1));
    let r_end = h.saturating_sub(bot).max(r_start + 1).min(h);
    let mut counts = FxHashMap::<u32, usize>::default();
    let mut best_px = u32::from_le_bytes(src.px_approx(r_start, 0));
    let mut most = 0usize;
    for y in r_start..r_end {
        for px in [src.px_approx(y, 0), src.px_approx(y, w.saturating_sub(1))] {
            let key = u32::from_le_bytes(px);
            let c = counts.entry(key).or_insert(0);
            *c += 1;
            if *c > most {
                most = *c;
                best_px = key;
            }
        }
    }
    best_px.to_le_bytes()
}

/// Plans an ordered or unordered set of frames via V2 matching, N-shot chrome consensus,
/// donor repair selection, and Kani-checked 3-phase `ComposePlan`.
///
/// # Errors
/// Returns [`NoOverlap`] if inputs are disconnected, or an error on size/limit violations.
pub fn plan_v2(frames: &[Frame]) -> Result<V2Plan> {
    if frames.is_empty() {
        bail!("no input frames");
    }
    if let [f] = frames {
        let placed = f.width().saturating_mul(f.height());
        check_canvas_budget(f.width(), f.height(), placed)?;
        let sizes = [(f.width(), f.height())];
        let insets = [ChromeInsets::default()];
        let (cw, ch, blits, phase1_blits) =
            build_compose_plan(&sizes, &[0], &insets, &[]).map_err(anyhow::Error::msg)?;
        let bg = background_for_body(f, 0..f.height());
        return Ok(V2Plan {
            order: vec![0],
            insets: insets.to_vec(),
            joins: Vec::new(),
            compose: ComposePlan {
                width: cw,
                height: ch,
                background: bg,
                blits,
                phase1_blits,
            },
        });
    }

    let shots = frames
        .par_iter()
        .map(ShotV2::new)
        .collect::<Result<Vec<_>>>()?;
    plan_v2_src(&shots, frames, 3)
}

/// Plans over precomputed [`ShotV2`] signatures and any [`PixelSource`].
///
/// # Errors
/// Returns [`NoOverlap`] on disconnected inputs or an error on canvas limit violations.
#[allow(clippy::too_many_lines)]
pub fn plan_v2_src<P: PixelSource>(
    shots: &[ShotV2],
    sources: &[P],
    min_rows: usize,
) -> Result<V2Plan> {
    let n = sources.len();
    if n == 0 || shots.len() != n {
        bail!("mismatched shots and sources");
    }
    if n == 1 {
        let s = &sources[0];
        let (w, h) = (s.src_width(), s.src_height());
        check_canvas_budget(w, h, w.saturating_mul(h))?;
        let sizes = [(w, h)];
        let insets = [ChromeInsets::default()];
        let (cw, ch, blits, phase1_blits) =
            build_compose_plan(&sizes, &[0], &insets, &[]).map_err(anyhow::Error::msg)?;
        return Ok(V2Plan {
            order: vec![0],
            insets: insets.to_vec(),
            joins: Vec::new(),
            compose: ComposePlan {
                width: cw,
                height: ch,
                background: background_for_src(s, 0, 0),
                blits,
                phase1_blits,
            },
        });
    }

    let all_idx: Vec<usize> = (0..n).collect();
    let rank = content_rank(shots, sources, &all_idx);

    let mut ordered: Vec<usize> = (0..n).collect();
    ordered.sort_unstable_by_key(|&id| rank[id]);

    let solved_pairs: Vec<(usize, usize, PairSolution)> = if n > 12 {
        let ordered_shots: Vec<ShotV2> = ordered
            .iter()
            .map(|&id| ShotV2 {
                width: shots[id].width,
                height: shots[id].height,
                anchor_scale: shots[id].anchor_scale,
                anchors: shots[id].anchors.clone(),
                top_steps: shots[id].top_steps.clone(),
                bot_steps: shots[id].bot_steps.clone(),
                content_hash: shots[id].content_hash,
                cell_freq: Vec::new(),
                cell_cols: 0,
            })
            .collect();
        let mut cands = propose_folder_pairs(&ordered_shots, 3);
        let mut seen: FxHashSet<(usize, usize)> = cands.iter().map(|&(a, b, _)| (a, b)).collect();
        for oi in 0..n {
            for oj in (oi + 1)..n {
                let (i, j) = (ordered[oi], ordered[oj]);
                if shots[i].width.min(shots[j].width) < 96 && seen.insert((oi, oj)) {
                    let ps = crate::v2::hough::propose_pair_src(
                        &shots[i],
                        &shots[j],
                        &sources[i],
                        &sources[j],
                    );
                    cands.push((oi, oj, ps));
                }
            }
        }
        cands
            .into_par_iter()
            .filter_map(|(oi, oj, ps)| {
                let (i, j) = (ordered[oi], ordered[oj]);
                solve_pair_with_peaks_src(
                    &shots[i],
                    &sources[i],
                    &shots[j],
                    &sources[j],
                    &ps,
                    min_rows,
                )
                .map(|sol| (i, j, sol))
            })
            .collect()
    } else {
        let ord = &ordered;
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|oi| ((oi + 1)..n).map(move |oj| (ord[oi], ord[oj])))
            .collect();
        pairs
            .into_par_iter()
            .filter_map(|(i, j)| {
                solve_pair_src(&shots[i], &sources[i], &shots[j], &sources[j], min_rows)
                    .map(|sol| (i, j, sol))
            })
            .collect()
    };

    plan_v2_from_edges(shots, sources, &rank, &solved_pairs, min_rows)
}

#[allow(clippy::too_many_lines)]
fn plan_v2_from_edges<P: PixelSource>(
    shots: &[ShotV2],
    sources: &[P],
    rank: &[usize],
    solved_pairs: &[(usize, usize, PairSolution)],
    min_rows: usize,
) -> Result<V2Plan> {
    let n = sources.len();
    let mut adj: Vec<Vec<(usize, PairSolution)>> = vec![Vec::new(); n];
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut undir: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, j, sol) in solved_pairs {
        undir[*i].push(*j);
        undir[*j].push(*i);
        if sol.forward {
            adj[*i].push((*j, sol.clone()));
            rev_adj[*j].push(*i);
        } else {
            adj[*j].push((*i, sol.clone()));
            rev_adj[*i].push(*j);
        }
    }

    // Verify graph connectivity first so disconnected cuts report `NoOverlap(a, b)`.
    let mut vis = vec![false; n];
    let mut q = std::collections::VecDeque::new();
    vis[0] = true;
    q.push_back(0);
    while let Some(u) = q.pop_front() {
        for &v in &undir[u] {
            if !vis[v] {
                vis[v] = true;
                q.push_back(v);
            }
        }
    }
    if let Some(other) = vis.iter().position(|&v| !v) {
        return Err(NoOverlap(0, other).into());
    }

    let validate_selected = |chain: &[(usize, usize, PairSolution)]| -> bool {
        if chain.len() + 1 != n {
            return false;
        }
        let mut order = Vec::with_capacity(n);
        let mut py = Vec::with_capacity(n);
        let mut px = Vec::with_capacity(n);
        order.push(chain[0].0);
        py.push(0i64);
        px.push(0i64);
        let mut cy = 0i64;
        let mut cx = 0i64;
        for &(_, v, ref sol) in chain {
            cy += i64::try_from(sol.dy).unwrap_or(0);
            cx += i64::from(sol.dx);
            order.push(v);
            py.push(cy);
            px.push(cx);
        }
        let edge_refs: Vec<(usize, usize, PairSolution)> = chain.to_vec();
        validate_scroll_neighbors(shots, sources, &order, &py, &px, &edge_refs).is_none()
    };

    // Fast O(E log E) geometric Kruskal spanning-tree layout: handles arbitrary N-shot chains
    // without exponential DFS, and guarantees strict scroll-order placement.
    if let Some(st_chain) =
        try_kruskal_chain_layout(shots, sources, rank, solved_pairs, &adj, min_rows)
        && validate_selected(&st_chain)
    {
        return assemble_v2_plan(shots, sources, &st_chain);
    }

    // Admissible branch-and-bound directed Hamiltonian chain fallback for arbitrary N.
    for list in &mut adj {
        list.sort_by(|a, b| {
            a.1.dy
                .cmp(&b.1.dy)
                .then_with(|| b.1.verify.mdl_score.total_cmp(&a.1.verify.mdl_score))
                .then_with(|| rank[a.0].cmp(&rank[b.0]))
        });
    }
    let mut max_in = vec![0.0f64; n];
    for list in &adj {
        for &(v, ref sol) in list {
            max_in[v] = max_in[v].max(sol.verify.mdl_score.max(0.0));
        }
    }
    let mut starts: Vec<usize> = (0..n).collect();
    starts.sort_unstable_by_key(|&s| (rev_adj[s].len(), rank[s]));

    let step_limit = if n <= 14 { SEARCH_LIMIT } else { 32_768 };
    let mut used = vec![false; n];
    let mut cur: Vec<(usize, usize, PairSolution)> = Vec::with_capacity(n - 1);
    let mut best_score = f64::NEG_INFINITY;
    let mut best_chain: Option<Vec<(usize, usize, PairSolution)>> = None;
    let mut steps = 0usize;

    for start in starts {
        if steps >= step_limit {
            break;
        }
        used[start] = true;
        dfs_plan_chain(
            start,
            n,
            &adj,
            &rev_adj,
            &max_in,
            step_limit,
            &mut used,
            0.0,
            &mut cur,
            &mut best_score,
            &mut best_chain,
            &mut steps,
        );
        used[start] = false;
    }

    let Some(chain) = best_chain else {
        let mut pair = (0, 1);
        for i in 0..n {
            if adj[i].is_empty() && rev_adj[i].is_empty() {
                pair = (0, i);
                break;
            }
        }
        if pair.0 == pair.1 {
            pair = (0, n - 1);
        }
        return Err(NoOverlap(pair.0, pair.1).into());
    };
    if !validate_selected(&chain) {
        return Err(NoOverlap(0, n - 1).into());
    }

    assemble_v2_plan(shots, sources, &chain)
}

#[allow(clippy::too_many_lines)]
fn try_kruskal_chain_layout<P: PixelSource>(
    shots: &[ShotV2],
    sources: &[P],
    rank: &[usize],
    solved_pairs: &[(usize, usize, PairSolution)],
    adj: &[Vec<(usize, PairSolution)>],
    min_rows: usize,
) -> Option<Vec<(usize, usize, PairSolution)>> {
    let n = sources.len();
    let mut edges_sorted: Vec<(usize, usize, &PairSolution)> = solved_pairs
        .iter()
        .map(|(a, b, sol)| {
            let (u, v) = if sol.forward { (*a, *b) } else { (*b, *a) };
            (u, v, sol)
        })
        .collect();
    edges_sorted.sort_by(|a, b| {
        b.2.verify
            .mdl_score
            .total_cmp(&a.2.verify.mdl_score)
            .then_with(|| rank[a.0].cmp(&rank[b.0]))
            .then_with(|| rank[a.1].cmp(&rank[b.1]))
    });

    let mut parent: Vec<usize> = (0..n).collect();
    let mut tree_adj = vec![Vec::<(usize, i64, i64, f64)>::new(); n];
    let mut non_tree = Vec::new();
    for (u, v, sol) in edges_sorted {
        let mut ru = u;
        while parent[ru] != ru {
            ru = parent[ru];
        }
        let mut rv = v;
        while parent[rv] != rv {
            rv = parent[rv];
        }
        let dy = i64::try_from(sol.dy).ok()?;
        let dx = i64::from(sol.dx);
        let sc = sol.verify.mdl_score;
        if ru == rv {
            non_tree.push((u, v, dy, dx, sc));
        } else {
            parent[rv] = ru;
            tree_adj[u].push((v, dy, dx, sc));
            tree_adj[v].push((u, -dy, -dx, sc));
        }
    }

    let mut py = vec![0i64; n];
    let mut px = vec![0i64; n];
    let mut vis = vec![false; n];
    vis[0] = true;
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        for &(v, dy, dx, _) in &tree_adj[u] {
            if !vis[v] {
                vis[v] = true;
                py[v] = py[u] + dy;
                px[v] = px[u] + dx;
                stack.push(v);
            }
        }
    }
    if vis.iter().any(|&v| !v) {
        return None;
    }

    for (u, v, dy, dx, sc) in non_tree {
        let implied_dy = py[v] - py[u];
        let implied_dx = px[v] - px[u];
        if (implied_dy - dy).abs() > 2 || (implied_dx - dx).abs() > 2 {
            let min_path = min_edge_on_path(&tree_adj, u, v);
            if sc + 1.5 >= min_path {
                return None;
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| (py[i], rank[i]));

    let mut chain = Vec::with_capacity(n - 1);
    for w in order.windows(2) {
        let (u, v) = (w[0], w[1]);
        if py[v] <= py[u] {
            return None;
        }
        let exp_dy = usize::try_from(py[v] - py[u]).ok()?;
        let exp_dx = i32::try_from(px[v] - px[u]).ok()?;
        let existing = adj[u]
            .iter()
            .filter(|&&(dst, ref sol)| {
                dst == v && sol.dy.abs_diff(exp_dy) <= 2 && (sol.dx - exp_dx).abs() <= 2
            })
            .max_by(|a, b| a.1.verify.mdl_score.total_cmp(&b.1.verify.mdl_score))
            .map(|(_, sol)| sol.clone());
        let sol = if let Some(s) = existing {
            s
        } else {
            let s = solve_pair_src(&shots[u], &sources[u], &shots[v], &sources[v], min_rows)?;
            if !s.forward || s.dy.abs_diff(exp_dy) > 2 || (s.dx - exp_dx).abs() > 2 {
                return None;
            }
            s
        };
        chain.push((u, v, sol));
    }
    Some(chain)
}

#[allow(clippy::too_many_arguments)]
fn dfs_plan_chain(
    u: usize,
    n: usize,
    adj: &[Vec<(usize, PairSolution)>],
    rev_adj: &[Vec<usize>],
    max_in: &[f64],
    step_limit: usize,
    used: &mut [bool],
    score: f64,
    cur: &mut Vec<(usize, usize, PairSolution)>,
    best_score: &mut f64,
    best_chain: &mut Option<Vec<(usize, usize, PairSolution)>>,
    steps: &mut usize,
) {
    if cur.len() + 1 == n {
        if score > *best_score {
            *best_score = score;
            *best_chain = Some(cur.clone());
        }
        return;
    }
    *steps += 1;
    if *steps > step_limit {
        return;
    }

    let remaining = n - 1 - cur.len();
    let mut out_cnt = 0usize;
    let mut rem_ub = 0.0f64;
    for w in 0..n {
        if used[w] {
            continue;
        }
        rem_ub += max_in[w];
        if !rev_adj[w].iter().any(|&p| p == u || !used[p]) {
            return;
        }
        if adj[w].iter().any(|(nxt, _)| !used[*nxt]) {
            out_cnt += 1;
        }
    }
    if out_cnt + 1 < remaining || score + rem_ub <= *best_score {
        return;
    }

    for &(v, ref sol) in &adj[u] {
        if used[v] {
            continue;
        }
        used[v] = true;
        cur.push((u, v, sol.clone()));
        dfs_plan_chain(
            v,
            n,
            adj,
            rev_adj,
            max_in,
            step_limit,
            used,
            score + sol.verify.mdl_score,
            cur,
            best_score,
            best_chain,
            steps,
        );
        cur.pop();
        used[v] = false;
        if *steps > step_limit {
            break;
        }
    }
}

/// Harmonizes per-frame chrome insets across adjacent chain links without breaking
/// any link's extension or bounds, then builds donor repairs and [`ComposePlan`].
#[allow(clippy::too_many_lines)]
fn assemble_v2_plan<P: PixelSource>(
    _shots: &[ShotV2],
    sources: &[P],
    chain: &[(usize, usize, PairSolution)],
) -> Result<V2Plan> {
    let n = sources.len();
    let sizes: Vec<(usize, usize)> = sources
        .iter()
        .map(|s| (s.src_width(), s.src_height()))
        .collect();
    let mut order = Vec::with_capacity(chain.len() + 1);
    order.push(chain[0].0);
    for &(_, v, _) in chain {
        order.push(v);
    }

    // Refine per-frame chrome insets by pairwise max + adjacent `(wy, wx)` consensus.
    let mut insets = vec![ChromeInsets::default(); n];
    for &(u, v, ref sol) in chain {
        let take_max = |cur: &mut ChromeInsets, new: ChromeInsets, (w, h): (usize, usize)| {
            let cand = ChromeInsets {
                top: cur.top.max(new.top),
                bottom: cur.bottom.max(new.bottom),
                left: cur.left.max(new.left),
                right: cur.right.max(new.right),
            };
            if cand.top + cand.bottom < h && cand.left + cand.right < w {
                *cur = cand;
            }
        };
        take_max(&mut insets[u], sol.upper_insets, sizes[u]);
        take_max(&mut insets[v], sol.lower_insets, sizes[v]);
    }

    // Verify per-link extension invariants under refined insets without breaking prior links.
    let link_ok = |iu: ChromeInsets,
                   iv: ChromeInsets,
                   (wu, hu): (usize, usize),
                   (wv, hv): (usize, usize),
                   sol: &PairSolution| {
        let _ = (wu, wv);
        sol.dy + iv.top > iu.top
            && sol.dy + iv.top <= hu
            && sol.dy + hv - iv.bottom > hu - iu.bottom
            && iu.top + iu.bottom < hu
            && iv.top + iv.bottom < hv
    };
    for (k, &(u, v, ref sol)) in chain.iter().enumerate() {
        if link_ok(insets[u], insets[v], sizes[u], sizes[v], sol) {
            continue;
        }
        let only_v = sol.lower_insets;
        if link_ok(insets[u], only_v, sizes[u], sizes[v], sol) {
            insets[v] = only_v;
            continue;
        }
        let prev_ok = k == 0 || {
            let (pu, _, ref psol) = chain[k - 1];
            link_ok(insets[pu], sol.upper_insets, sizes[pu], sizes[u], psol)
        };
        if prev_ok {
            insets[u] = sol.upper_insets;
            insets[v] = sol.lower_insets;
        } else {
            insets[v] = sol.lower_insets;
            let cur_top = insets[u].top.min(sol.dy + insets[v].top - 1);
            insets[u].top = cur_top;
        }
    }

    let overlap_geom = |u: usize, v: usize, sol: &PairSolution| {
        let ax0 = usize::try_from(sol.dx.max(0)).unwrap_or(0);
        let bx0 = usize::try_from((-sol.dx).max(0)).unwrap_or(0);
        let ov_h = (sizes[u].1 - sol.dy).min(sizes[v].1);
        let ov_w = (sizes[u].0 - ax0).min(sizes[v].0 - bx0);
        let u_trail = sizes[u].0.saturating_sub(ax0 + ov_w);
        let l_trail = sizes[v].0.saturating_sub(bx0 + ov_w);
        let top_y = sol.lower_insets.top.min(ov_h);
        let bot_y = if sol.upper_insets.bottom > 0 {
            sizes[u]
                .1
                .saturating_sub(sol.upper_insets.bottom)
                .saturating_sub(sol.dy)
                .min(ov_h)
        } else {
            ov_h
        }
        .max(top_y);
        let left_x = sol
            .lower_insets
            .left
            .saturating_sub(bx0)
            .max(sol.upper_insets.left.saturating_sub(ax0))
            .min(ov_w);
        let right_x = ov_w
            .saturating_sub(
                sol.upper_insets
                    .right
                    .saturating_sub(u_trail)
                    .max(sol.lower_insets.right.saturating_sub(l_trail)),
            )
            .max(left_x);
        let body = BodyRegion {
            y0: top_y,
            y1: bot_y,
            x0: left_x,
            x1: right_x,
        };
        (ax0, bx0, ov_h, ov_w, body)
    };

    // Build global canvas-relative positions to identify third-party donor shots if needed.
    let mut fy_of = vec![0usize; n];
    let mut fx_of = vec![0i64; n];
    for (k, &(u, v, ref sol)) in chain.iter().enumerate() {
        let _ = k;
        fy_of[v] = fy_of[u] + sol.dy;
        fx_of[v] = fx_of[u] + i64::from(sol.dx);
    }

    let mut links = Vec::with_capacity(chain.len());
    let mut joins = Vec::with_capacity(chain.len());
    for &(u, v, ref sol) in chain {
        let mut repairs = Vec::new();
        let (ax0, bx0, ov_h, ov_w, body) = overlap_geom(u, v, sol);
        let cell_h = sol.verify.cell_h;
        let cell_w = sol.verify.cell_w;
        let grid_cols = body.x1.saturating_sub(body.x0).div_ceil(cell_w);

        let box_to_px = |b: CellBox| -> (usize, usize, usize, usize) {
            let y0 = (body.y0 + b.r0 * cell_h).min(ov_h);
            let y1 = (body.y0 + (b.r1 + 1) * cell_h).min(body.y1).min(ov_h);
            let x0 = (body.x0 + b.c0 * cell_w).min(ov_w);
            let x1 = (body.x0 + (b.c1 + 1) * cell_w).min(body.x1).min(ov_w);
            (y0, x0, y1, x1)
        };

        // 1) Floating chrome boxes inside lower's overlap: repair from upper.
        for &b in &sol.floating_boxes {
            let (y0, x0, y1, x1) = box_to_px(b);
            if y1 > y0 && x1 > x0 {
                repairs.push(RepairSpec {
                    src_x: ax0 + x0,
                    src_y: sol.dy + y0,
                    dst_x_rel: ax0 + x0,
                    dst_y_rel: sol.dy + y0,
                    width: x1 - x0,
                    height: y1 - y0,
                });
            }
        }

        // 2) Full-width top horizontal chrome band (translucent/shadowed header): repair from upper.
        if let Some(b) = sol.verify.top_band_box {
            let (y0, _, y1, _) = box_to_px(b);
            if y1 > y0 && ov_w > 0 {
                repairs.push(RepairSpec {
                    src_x: ax0,
                    src_y: sol.dy + y0,
                    dst_x_rel: ax0,
                    dst_y_rel: sol.dy + y0,
                    width: ov_w,
                    height: y1 - y0,
                });
            }
        }

        // 3) Transient disagreement boxes: top-of-overlap edge chrome -> upper;
        //    interior box -> 4x4 3-shot majority, or clean-donor tiebreaker in upper half only;
        //    bottom-of-overlap edge badge -> covered naturally by Phase 1 lower frame.
        let grid_rows = body.y1.saturating_sub(body.y0).div_ceil(cell_h);
        for &b in &sol.verify.transient_boxes {
            let (y0, x0, y1, x1) = box_to_px(b);
            if y1 <= y0 || x1 <= x0 {
                continue;
            }
            let at_top = b.r0 == 0 || y0 <= body.y0 + 8;
            let at_bot = b.r1 + 1 == grid_rows || y1 + 8 >= body.y1 || y1 + 16 >= ov_h;
            let interior = !at_top && !at_bot && b.c0 > 1 && b.c1 + 2 < grid_cols;
            let wide_top = at_top && (b.c1 - b.c0 + 1) * 100 >= grid_cols * 35;
            let in_upper_half = y0 + y1 <= body.y0 + body.y1;
            let take_upper = if at_top {
                true
            } else if at_bot {
                false
            } else if interior {
                // Check if another shot in the chain covers this canvas rectangle & votes on 4x4 grid.
                let cy0 = fy_of[u] + sol.dy + y0;
                let cy1 = fy_of[u] + sol.dy + y1;
                let cx0 = fx_of[u] + i64::try_from(ax0 + x0).unwrap_or(0);
                let cx1 = fx_of[u] + i64::try_from(ax0 + x1).unwrap_or(0);
                let mut u_votes = 0i32;
                let bh_px = y1 - y0;
                let bw_px = x1 - x0;
                let sy_step = (bh_px / 4).max(1);
                let sx_step = (bw_px / 4).max(1);
                for &w in &order {
                    if w == u || w == v {
                        continue;
                    }
                    let wy0 = fy_of[w] + insets[w].top;
                    let wy1 = fy_of[w] + sizes[w].1 - insets[w].bottom;
                    let wx0 = fx_of[w] + i64::try_from(insets[w].left).unwrap_or(0);
                    let wx1 = fx_of[w] + i64::try_from(sizes[w].0 - insets[w].right).unwrap_or(0);
                    if wy0 <= cy0 && wy1 >= cy1 && wx0 <= cx0 && wx1 >= cx1 {
                        let sy = cy0 - fy_of[w];
                        let Ok(sx) = usize::try_from(cx0 - fx_of[w]) else {
                            continue;
                        };
                        let mut wu_win = 0i32;
                        for dy_p in (sy_step / 2..bh_px).step_by(sy_step) {
                            for dx_p in (sx_step / 2..bw_px).step_by(sx_step) {
                                if sources[u].px_max_diff(
                                    sol.dy + y0 + dy_p,
                                    ax0 + x0 + dx_p,
                                    &sources[v],
                                    y0 + dy_p,
                                    bx0 + x0 + dx_p,
                                ) <= 2
                                {
                                    continue;
                                }
                                let du = sources[w].px_max_diff(
                                    sy + dy_p,
                                    sx + dx_p,
                                    &sources[u],
                                    sol.dy + y0 + dy_p,
                                    ax0 + x0 + dx_p,
                                );
                                let dl = sources[w].px_max_diff(
                                    sy + dy_p,
                                    sx + dx_p,
                                    &sources[v],
                                    y0 + dy_p,
                                    bx0 + x0 + dx_p,
                                );
                                if du < dl {
                                    wu_win += 1;
                                } else if dl < du {
                                    wu_win -= 1;
                                }
                            }
                        }
                        if wu_win > 0 {
                            u_votes += 1;
                        } else if wu_win < 0 {
                            u_votes -= 1;
                        }
                    }
                }
                match u_votes.cmp(&0) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => {
                        if !in_upper_half && y1 - y0 <= 16 {
                            false
                        } else {
                            choose_clean_donor_src(
                                &sources[u],
                                &sources[v],
                                sol.dy,
                                sol.dx,
                                (y0, x0, y1, x1),
                            )
                        }
                    }
                }
            } else {
                false
            };

            if take_upper {
                let (rx0, rw) = if wide_top { (0, ov_w) } else { (x0, x1 - x0) };
                repairs.push(RepairSpec {
                    src_x: ax0 + rx0,
                    src_y: sol.dy + y0,
                    dst_x_rel: ax0 + rx0,
                    dst_y_rel: sol.dy + y0,
                    width: rw,
                    height: y1 - y0,
                });
            }
        }

        links.push(ChainLink {
            dy: sol.dy,
            dx: i64::from(sol.dx),
            repairs,
        });
        joins.push(V2Join {
            dy: sol.dy,
            dx: i64::from(sol.dx),
            matched_cells: sol.verify.match_info_cells,
            match_pixel_rows: sol.verify.match_pixel_rows,
            mdl_score: sol.verify.mdl_score,
        });
    }

    let (cw, ch, blits, phase1_blits) =
        build_compose_plan(&sizes, &order, &insets, &links).map_err(anyhow::Error::msg)?;
    let placed: usize = sizes
        .iter()
        .map(|&(w, h)| w.saturating_mul(h))
        .fold(0usize, usize::saturating_add);
    check_canvas_budget(cw, ch, placed)?;

    let first = order[0];
    let bg = background_for_src(&sources[first], insets[first].top, insets[first].bottom);

    Ok(V2Plan {
        order,
        insets,
        joins,
        compose: ComposePlan {
            width: cw,
            height: ch,
            background: bg,
            blits,
            phase1_blits,
        },
    })
}

/// Groups a folder of shots into validated scrolling chains, duplicate clusters,
/// containments, ambiguities, and unjoinable singletons using low-RAM [`PixelSource`].
///
/// # Errors
/// Returns an error on arithmetic conversion failures.
#[allow(clippy::too_many_lines)]
pub fn scan_v2<P: PixelSource>(
    names: &[String],
    shots: &[ShotV2],
    sources: &[P],
    min_rows: usize,
) -> Result<ScanV2Report> {
    Ok(scan_v2_inner(names, shots, sources, min_rows, false))
}

/// Variant of [`scan_v2`] that extracts disjoint validated sub-chains from ambiguous components (`--parts`).
///
/// # Errors
/// Returns an error on arithmetic conversion failures.
pub fn parts_v2<P: PixelSource>(
    names: &[String],
    shots: &[ShotV2],
    sources: &[P],
    min_rows: usize,
) -> Result<ScanV2Report> {
    Ok(scan_v2_inner(names, shots, sources, min_rows, true))
}

#[allow(clippy::too_many_lines)]
fn scan_v2_inner<P: PixelSource>(
    names: &[String],
    shots: &[ShotV2],
    sources: &[P],
    min_rows: usize,
    extract_parts: bool,
) -> ScanV2Report {
    let n = shots.len();
    let mut report = ScanV2Report::default();
    if n == 0 {
        return report;
    }
    let all_idx: Vec<usize> = (0..n).collect();
    let rank = content_rank(shots, sources, &all_idx);

    // 1) Duplicate clustering (exact + near duplicates on same dimensions).
    let mut by_size: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
    for (i, shot) in shots.iter().enumerate() {
        by_size
            .entry((shot.width, shot.height))
            .or_default()
            .push(i);
    }

    let mut dup_adj = vec![Vec::<usize>::new(); n];
    let mut is_exact_pair = FxHashSet::<(usize, usize)>::default();
    for group in by_size.values() {
        if group.len() < 2 {
            continue;
        }
        let exact_matches = |a: usize, b: usize| -> bool {
            shots[a].content_hash == shots[b].content_hash
                && (0..shots[a].height).all(|y| sources[a].row_exact_eq(y, &sources[b], y))
        };
        let mut pair_list = Vec::new();
        for ii in 0..group.len() {
            for jj in (ii + 1)..group.len() {
                pair_list.push((group[ii], group[jj]));
            }
        }
        let matches: Vec<(usize, usize, bool)> = pair_list
            .into_par_iter()
            .filter_map(|(a, b)| {
                if exact_matches(a, b) {
                    Some((a, b, true))
                } else if is_near_duplicate_src(&sources[a], &sources[b]) {
                    Some((a, b, false))
                } else {
                    None
                }
            })
            .collect();
        for (a, b, exact) in matches {
            dup_adj[a].push(b);
            dup_adj[b].push(a);
            if exact {
                is_exact_pair.insert((a.min(b), a.max(b)));
            }
        }
    }

    let mut dup_visited = vec![false; n];
    let mut dropped = vec![false; n];
    for start in 0..n {
        if dup_visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = vec![start];
        dup_visited[start] = true;
        while let Some(u) = q.pop() {
            comp.push(u);
            for &v in &dup_adj[u] {
                if !dup_visited[v] {
                    dup_visited[v] = true;
                    q.push(v);
                }
            }
        }
        if comp.len() == 1 {
            continue;
        }
        // Hub member must connect directly to every other cluster member.
        comp.sort_unstable_by_key(|&id| rank[id]);
        let hubs: Vec<usize> = comp
            .iter()
            .copied()
            .filter(|&id| dup_adj[id].len() + 1 == comp.len())
            .collect();
        if hubs.is_empty() {
            let mut s_names: Vec<String> = comp.iter().map(|&id| names[id].clone()).collect();
            s_names.sort();
            report.ambiguous.push(ScanV2Ambiguous {
                shots: s_names,
                reason: "near-duplicate cluster has no single representative matching all copies"
                    .into(),
            });
            for id in comp {
                dropped[id] = true;
            }
        } else {
            let hub = hubs[0];
            // If exact copies of `hub` exist, name picks which identical copy is `kept` (`kata zeye`).
            let mut exact_clique: Vec<usize> = comp
                .iter()
                .copied()
                .filter(|&id| id == hub || is_exact_pair.contains(&(hub.min(id), hub.max(id))))
                .collect();
            exact_clique.sort_unstable_by(|&a, &b| names[a].cmp(&names[b]));
            let kept = exact_clique[0];
            let all_exact = comp
                .iter()
                .all(|&id| id == kept || is_exact_pair.contains(&(kept.min(id), kept.max(id))));
            let mut copy_names: Vec<String> = comp
                .iter()
                .copied()
                .filter(|&id| id != kept)
                .map(|id| names[id].clone())
                .collect();
            copy_names.sort();
            report.duplicates.push(ScanV2Duplicate {
                kept: names[kept].clone(),
                copies: copy_names,
                exact: all_exact,
            });
            for id in comp {
                if id != kept {
                    dropped[id] = true;
                }
            }
        }
    }

    let mut kept: Vec<usize> = (0..n).filter(|&i| !dropped[i]).collect();
    kept.sort_unstable_by_key(|&id| rank[id]);
    if kept.len() < 2 {
        return report;
    }

    // 2) Candidate pair discovery via global inverted index (plus narrow frames).
    let kept_shots: Vec<ShotV2> = kept
        .iter()
        .map(|&id| ShotV2 {
            width: shots[id].width,
            height: shots[id].height,
            anchor_scale: shots[id].anchor_scale,
            anchors: shots[id].anchors.clone(),
            top_steps: shots[id].top_steps.clone(),
            bot_steps: shots[id].bot_steps.clone(),
            content_hash: shots[id].content_hash,
            cell_freq: Vec::new(),
            cell_cols: 0,
        })
        .collect();

    let (cand_pairs, folder_any_hits) = if kept.len() > 12 {
        let (mut fp, any_hits) = propose_folder_pairs_with_hits(&kept_shots, 6);
        let mut seen: FxHashSet<(usize, usize)> = fp.iter().map(|&(a, b, _)| (a, b)).collect();
        for ii in 0..kept.len() {
            for jj in (ii + 1)..kept.len() {
                if kept_shots[ii].width.min(kept_shots[jj].width) < 96 && seen.insert((ii, jj)) {
                    fp.push((
                        ii,
                        jj,
                        crate::v2::hough::propose_pair_src(
                            &kept_shots[ii],
                            &kept_shots[jj],
                            &sources[kept[ii]],
                            &sources[kept[jj]],
                        ),
                    ));
                }
            }
        }
        (
            fp.into_iter()
                .map(|(a, b, ps)| (a, b, Some(ps)))
                .collect::<Vec<_>>(),
            Some(any_hits),
        )
    } else {
        (
            (0..kept.len())
                .flat_map(|i| ((i + 1)..kept.len()).map(move |j| (i, j, None)))
                .collect::<Vec<_>>(),
            None,
        )
    };

    // Solve pairs down to floor 3 so weak edges are visible, filtering accepted edges at `min_rows`.
    let pair_results: Vec<(usize, usize, Option<PairSolution>)> = cand_pairs
        .into_par_iter()
        .map(|(ki, kj, ps_opt)| {
            let i = kept[ki];
            let j = kept[kj];
            let sol = match ps_opt {
                Some(ref ps) => {
                    solve_pair_with_peaks_src(&shots[i], &sources[i], &shots[j], &sources[j], ps, 3)
                }
                None => solve_pair_src(&shots[i], &sources[i], &shots[j], &sources[j], 3),
            };
            (i, j, sol)
        })
        .collect();

    // 3) Containment check (columns strictly inside outer, >= 95% informative rows matched)
    //    plus `possibly_contained` (partial/shifted matches short of strict containment).
    let mut contained_by: FxHashMap<usize, Vec<StrictContainHit>> = FxHashMap::default();
    let check_strict_and_possible = |outer: usize, inner: usize| -> ContainEval {
        let (ow, oh) = (shots[outer].width, shots[outer].height);
        let (iw, ih) = (shots[inner].width, shots[inner].height);
        if iw > ow || ih > oh {
            return (None, None);
        }
        if ow == iw && oh == ih {
            if let Some((matched, info)) =
                check_containment_src(&sources[outer], &sources[inner], 0, 0, CONTAIN_FLOOR)
            {
                return (Some((0, 0, matched, info)), None);
            }
            for dx in [0i32, -1, 1] {
                if let Some((matched, info)) =
                    check_containment_pct_src(&sources[outer], &sources[inner], 0, dx, 3, 80)
                {
                    return (None, Some((0, dx, matched, info)));
                }
            }
            return (None, None);
        }
        let ps = crate::v2::hough::propose_pair_src(
            &shots[outer],
            &shots[inner],
            &sources[outer],
            &sources[inner],
        );
        let mut try_signed = vec![(0usize, 0i32)];
        for p in ps.body_peaks.iter().chain(&ps.window_peaks) {
            if let Ok(dy) = usize::try_from(p.dy) {
                try_signed.push((dy, p.dx));
            }
        }
        for &(dy, dx_i32) in &try_signed {
            if let Ok(dx) = usize::try_from(dx_i32)
                && let Some((matched, info)) =
                    check_containment_src(&sources[outer], &sources[inner], dy, dx, CONTAIN_FLOOR)
            {
                return (Some((dy, dx, matched, info)), None);
            }
        }
        for &(dy, dx) in &try_signed {
            if let Some((matched, info)) =
                check_containment_pct_src(&sources[outer], &sources[inner], dy, dx, 3, 80)
            {
                return (None, Some((dy, dx, matched, info)));
            }
        }
        (None, None)
    };

    let mut cand_contain = Vec::new();
    for ii in 0..kept.len() {
        for jj in (ii + 1)..kept.len() {
            let a = kept[ii];
            let b = kept[jj];
            let same_size = shots[a].width == shots[b].width && shots[a].height == shots[b].height;
            if let Some(ref any_hits) = folder_any_hits
                && !same_size
                && shots[a].width.min(shots[b].width) >= 96
                && !any_hits.contains(&(ii, jj))
            {
                continue;
            }
            let (outer, inner) = if same_size {
                // Content order decides same-size containment direction (`AGENTS.md`).
                if rank[a] < rank[b] { (b, a) } else { (a, b) }
            } else if shots[a].width >= shots[b].width && shots[a].height >= shots[b].height {
                (a, b)
            } else if shots[b].width >= shots[a].width && shots[b].height >= shots[a].height {
                (b, a)
            } else {
                continue;
            };
            cand_contain.push((outer, inner));
        }
    }
    let contain_results: Vec<_> = cand_contain
        .into_par_iter()
        .filter_map(|(outer, inner)| {
            let (strict, possible) = check_strict_and_possible(outer, inner);
            if strict.is_some() || possible.is_some() {
                Some((outer, inner, strict, possible))
            } else {
                None
            }
        })
        .collect();
    for (outer, inner, strict, possible) in contain_results {
        if let Some((dy, dx, matched, info)) = strict {
            contained_by
                .entry(inner)
                .or_default()
                .push((outer, dy, dx, matched, info));
        } else if let Some((dy, dx, matched, info)) = possible {
            report.possibly_contained.push(ScanV2Contained {
                inner: names[inner].clone(),
                outer: names[outer].clone(),
                dy,
                dx: i64::from(dx),
                matched,
                informative: info,
            });
        }
    }

    // Separate strong joins from weak joins; exclude cleanly contained shots from graph.
    let mut strong_edges: Vec<(usize, usize, PairSolution)> = Vec::new();
    for (i, j, sol_opt) in pair_results {
        let Some(sol) = sol_opt else {
            continue;
        };
        let (u, v) = if sol.forward { (i, j) } else { (j, i) };
        if sol.verify.match_pixel_rows >= min_rows {
            strong_edges.push((i, j, sol));
        } else {
            report.weak.push(ScanV2Join {
                from: names[u].clone(),
                to: names[v].clone(),
                dy: sol.dy,
                dx: i64::from(sol.dx),
                matched: sol.verify.match_pixel_rows,
                informative: sol.verify.match_info_cells + sol.verify.diff_info_cells,
            });
        }
    }

    // Contained conflict check (`AGENTS.md`: if inner joins z that outer neither joins nor contains -> Ambiguous).
    let strong_adj_set: FxHashSet<(usize, usize)> = strong_edges
        .iter()
        .flat_map(|(a, b, _)| [(*a, *b), (*b, *a)])
        .collect();
    let mut contained_removed = FxHashSet::<usize>::default();
    let mut conflict_ambig = FxHashSet::<usize>::default();
    for (&inner, outers) in &contained_by {
        let has_conflict = outers.iter().any(|&(outer, ..)| {
            strong_edges.iter().any(|(a, b, _)| {
                let z = if *a == inner {
                    *b
                } else if *b == inner {
                    *a
                } else {
                    return false;
                };
                z != outer
                    && !strong_adj_set.contains(&(outer, z))
                    && contained_by
                        .get(&z)
                        .is_none_or(|ozs| !ozs.iter().any(|&(oz, ..)| oz == outer))
            })
        });
        if has_conflict {
            conflict_ambig.insert(inner);
            for &(outer, ..) in outers {
                conflict_ambig.insert(outer);
            }
        } else {
            contained_removed.insert(inner);
            for &(outer, dy, dx, matched, info) in outers {
                report.contained.push(ScanV2Contained {
                    inner: names[inner].clone(),
                    outer: names[outer].clone(),
                    dy,
                    dx: i64::try_from(dx).unwrap_or(0),
                    matched,
                    informative: info,
                });
            }
        }
    }

    // Build connected components over non-contained kept shots.
    let active_edges: Vec<(usize, usize, PairSolution)> = strong_edges
        .into_iter()
        .filter(|(a, b, _)| !contained_removed.contains(a) && !contained_removed.contains(b))
        .collect();

    let mut comp_adj = vec![Vec::<usize>::new(); n];
    for (a, b, _) in &active_edges {
        comp_adj[*a].push(*b);
        comp_adj[*b].push(*a);
    }

    let mut comp_vis = vec![false; n];
    for &id in &kept {
        if contained_removed.contains(&id) || comp_vis[id] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = vec![id];
        comp_vis[id] = true;
        while let Some(u) = q.pop() {
            comp.push(u);
            for &v in &comp_adj[u] {
                if !comp_vis[v] {
                    comp_vis[v] = true;
                    q.push(v);
                }
            }
        }
        comp.sort_unstable_by_key(|&x| rank[x]);
        if comp.len() == 1 {
            let s_id = comp[0];
            if conflict_ambig.contains(&s_id) {
                report.ambiguous.push(ScanV2Ambiguous {
                    shots: vec![names[s_id].clone()],
                    reason: "contained shot joins outside container".into(),
                });
            }
            continue;
        }

        let comp_set: FxHashSet<usize> = comp.iter().copied().collect();
        let comp_edges: Vec<(usize, usize, PairSolution)> = active_edges
            .iter()
            .filter(|(a, b, _)| comp_set.contains(a) && comp_set.contains(b))
            .cloned()
            .collect();

        if let Some(reason) = validate_component_layout(shots, sources, &rank, &comp, &comp_edges) {
            if extract_parts {
                extract_parts_from_component(
                    names,
                    shots,
                    sources,
                    &rank,
                    &comp,
                    &comp_edges,
                    &reason,
                    min_rows,
                    &mut report,
                );
            } else {
                let s_names: Vec<String> = comp.iter().map(|&c| names[c].clone()).collect();
                report.ambiguous.push(ScanV2Ambiguous {
                    shots: s_names,
                    reason,
                });
            }
            continue;
        }

        // Validated component: run local plan_v2_from_edges mapped to 0..comp.len().
        match plan_component_group(names, shots, sources, &comp, &comp_edges, min_rows) {
            Ok(group) => report.groups.push(group),
            Err(err) => {
                let s_names: Vec<String> = comp.iter().map(|&c| names[c].clone()).collect();
                report.unjoinable.push(ScanV2Ambiguous {
                    shots: s_names,
                    reason: err.to_string(),
                });
            }
        }
    }

    report
        .groups
        .sort_by(|a, b| rank[a.ids[0]].cmp(&rank[b.ids[0]]));
    report
}

/// Validates component spanning tree, non-tree edge conflicts, and adjacent
/// scroll-order overlaps (`refuse-chat-branches`, `refuse-test-reruns`, `refuse-dashboard-refresh`).
#[allow(clippy::too_many_lines)]
fn validate_component_layout<P: PixelSource>(
    shots: &[ShotV2],
    sources: &[P],
    rank: &[usize],
    comp: &[usize],
    comp_edges: &[(usize, usize, PairSolution)],
) -> Option<String> {
    let m = comp.len();
    let idx_of: FxHashMap<usize, usize> = comp.iter().enumerate().map(|(i, &id)| (id, i)).collect();

    let mut edges_sorted: Vec<(usize, usize, &PairSolution)> = comp_edges
        .iter()
        .map(|(a, b, sol)| {
            let (u, v) = if sol.forward { (*a, *b) } else { (*b, *a) };
            (idx_of[&u], idx_of[&v], sol)
        })
        .collect();
    edges_sorted.sort_by(|a, b| {
        b.2.verify
            .mdl_score
            .total_cmp(&a.2.verify.mdl_score)
            .then_with(|| rank[comp[a.0]].cmp(&rank[comp[b.0]]))
            .then_with(|| rank[comp[a.1]].cmp(&rank[comp[b.1]]))
    });

    // Kruskal spanning tree.
    let mut parent: Vec<usize> = (0..m).collect();
    let mut tree_adj = vec![Vec::<(usize, i64, i64, f64)>::new(); m];
    let mut non_tree = Vec::new();
    for (u, v, sol) in edges_sorted {
        let mut ru = u;
        while parent[ru] != ru {
            ru = parent[ru];
        }
        let mut rv = v;
        while parent[rv] != rv {
            rv = parent[rv];
        }
        let dy = i64::try_from(sol.dy).unwrap_or(0);
        let dx = i64::from(sol.dx);
        let sc = sol.verify.mdl_score;
        if ru == rv {
            non_tree.push((u, v, dy, dx, sc));
        } else {
            parent[rv] = ru;
            tree_adj[u].push((v, dy, dx, sc));
            tree_adj[v].push((u, -dy, -dx, sc));
        }
    }

    // Compute implied positions relative to root 0.
    let mut py = vec![0i64; m];
    let mut px = vec![0i64; m];
    let mut vis = vec![false; m];
    vis[0] = true;
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        for &(v, dy, dx, _) in &tree_adj[u] {
            if !vis[v] {
                vis[v] = true;
                py[v] = py[u] + dy;
                px[v] = px[u] + dx;
                stack.push(v);
            }
        }
    }
    if vis.iter().any(|&v| !v) {
        return Some("disconnected component".into());
    }

    // 1) Non-tree conflicting edge check: equally strong edge disagrees with spanning tree layout.
    for (u, v, dy, dx, sc) in non_tree {
        let implied_dy = py[v] - py[u];
        let implied_dx = px[v] - px[u];
        if (implied_dy - dy).abs() > 2 || (implied_dx - dx).abs() > 2 {
            // Find minimum edge score on unique path u -> v.
            let min_path = min_edge_on_path(&tree_adj, u, v);
            if sc + 1.5 >= min_path {
                return Some("conflicting overlap cycle in group".into());
            }
        }
    }

    // 2) Scroll-order neighbor verification at implied `(dy, dx)`.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by_key(|&i| (py[i], rank[comp[i]]));
    let global_order: Vec<usize> = order.iter().map(|&li| comp[li]).collect();
    let global_py: Vec<i64> = order.iter().map(|&li| py[li]).collect();
    let global_px: Vec<i64> = order.iter().map(|&li| px[li]).collect();

    validate_scroll_neighbors(
        shots,
        sources,
        &global_order,
        &global_py,
        &global_px,
        comp_edges,
    )
}

#[allow(clippy::too_many_lines)]
fn validate_scroll_neighbors<P: PixelSource>(
    shots: &[ShotV2],
    sources: &[P],
    order: &[usize],
    py: &[i64],
    px: &[i64],
    edges: &[(usize, usize, PairSolution)],
) -> Option<String> {
    for k in 0..order.len().saturating_sub(1) {
        let u = order[k];
        let v = order[k + 1];
        let Ok(dy) = usize::try_from(py[k + 1] - py[k]) else {
            return Some("negative scroll step in neighbor check".into());
        };
        let Ok(dx) = i32::try_from(px[k + 1] - px[k]) else {
            return Some("dx overflow in neighbor check".into());
        };
        if dy >= shots[u].height {
            continue;
        }
        let Ok(ax0) = usize::try_from(dx.max(0)) else {
            continue;
        };
        let Ok(bx0) = usize::try_from((-dx).max(0)) else {
            continue;
        };
        if ax0 >= shots[u].width || bx0 >= shots[v].width {
            continue;
        }
        let ov_h = (shots[u].height - dy).min(shots[v].height);
        let ov_w = (shots[u].width - ax0).min(shots[v].width - bx0);
        let min_w = shots[u].width.min(shots[v].width).div_ceil(2).max(2);
        if ov_h < 3 || ov_w < min_w {
            continue;
        }
        if dy == 0 {
            return Some(
                "two frames occupy the same scroll position (fork or refresh conflict)".into(),
            );
        }

        // Reuse already-solved directed edge between `u` and `v` if it agrees with implied `(dy, dx)`.
        let already_verified = edges.iter().any(|(a, b, sol)| {
            let (eu, ev) = if sol.forward { (*a, *b) } else { (*b, *a) };
            eu == u && ev == v && sol.dy.abs_diff(dy) <= 2 && (sol.dx - dx).abs() <= 2
        });
        if already_verified {
            continue;
        }

        // Try direct body verification, aligned chrome edges, or shifted-chrome pair solver.
        let direct_ok = verify_overlap_src(
            &sources[u],
            &sources[v],
            dy,
            dx,
            BodyRegion {
                y0: 0,
                y1: ov_h,
                x0: 0,
                x1: ov_w,
            },
            &vec![false; ov_h.div_ceil(8) * ov_w.div_ceil(16)],
            3,
        )
        .is_some();

        let edge_ok = if direct_ok {
            true
        } else {
            let ca: ChromeAnalysis =
                detect_edge_chrome_src(&sources[u], &sources[v], dy, dx, 0, dx, ov_h, ov_w);
            let aligned_ok = if let Some(body) = ca.body {
                let crisp = shots[u].width.min(shots[v].width) < 32;
                let (gr, gc, _, _) = grid_dims_for_body(body, crisp);
                verify_overlap_src(
                    &sources[u],
                    &sources[v],
                    dy,
                    dx,
                    body,
                    &vec![false; gr * gc],
                    3,
                )
                .is_some()
            } else {
                false
            };
            if aligned_ok {
                true
            } else {
                solve_pair_src(&shots[u], &sources[u], &shots[v], &sources[v], 3).is_some_and(
                    |sol| sol.forward && sol.dy.abs_diff(dy) <= 2 && (sol.dx - dx).abs() <= 2,
                )
            }
        };

        // If fewer than 3 informative overlap rows exist (all flat margin), allow; otherwise reject mismatch!
        if !edge_ok
            && has_informative_overlap_rows(&sources[u], &sources[v], dy, ax0, bx0, ov_h, ov_w)
        {
            return Some("adjacent scroll-order frames disagree (fork or refresh conflict)".into());
        }
    }

    None
}

fn has_informative_overlap_rows<P: PixelSource>(
    upper: &P,
    lower: &P,
    dy: usize,
    ax0: usize,
    bx0: usize,
    ov_h: usize,
    ov_w: usize,
) -> bool {
    let crisp = upper.src_width().min(lower.src_width()) < 32;
    let lag = if crisp { 1 } else { 4 };
    let mut info_rows = 0usize;
    for y in 0..ov_h {
        let has_u = (lag..ov_w)
            .step_by(4)
            .any(|x| upper.px_edge_code(dy + y, ax0 + x, lag, crisp) != 0);
        let has_l = (lag..ov_w)
            .step_by(4)
            .any(|x| lower.px_edge_code(y, bx0 + x, lag, crisp) != 0);
        if has_u || has_l {
            info_rows += 1;
            if info_rows >= 3 {
                return true;
            }
        }
    }
    false
}

fn min_edge_on_path(tree_adj: &[Vec<(usize, i64, i64, f64)>], src: usize, dst: usize) -> f64 {
    let mut vis = vec![false; tree_adj.len()];
    let mut q = std::collections::VecDeque::new();
    vis[src] = true;
    q.push_back((src, f64::INFINITY));
    while let Some((u, min_w)) = q.pop_front() {
        if u == dst {
            return min_w;
        }
        for &(v, _, _, sc) in &tree_adj[u] {
            if !vis[v] {
                vis[v] = true;
                q.push_back((v, min_w.min(sc)));
            }
        }
    }
    0.0
}

fn plan_component_group<P: PixelSource>(
    names: &[String],
    shots: &[ShotV2],
    sources: &[P],
    comp: &[usize],
    comp_edges: &[(usize, usize, PairSolution)],
    min_rows: usize,
) -> Result<ScanV2Group> {
    struct IndexedProxy<'a, P: PixelSource>(&'a P);
    impl<P: PixelSource> PixelSource for IndexedProxy<'_, P> {
        fn src_width(&self) -> usize {
            self.0.src_width()
        }
        fn src_height(&self) -> usize {
            self.0.src_height()
        }
        fn px_approx(&self, y: usize, x: usize) -> Pixel {
            self.0.px_approx(y, x)
        }
        fn px_max_diff(&self, ay: usize, ax: usize, other: &Self, by: usize, bx: usize) -> i32 {
            self.0.px_max_diff(ay, ax, other.0, by, bx)
        }
        fn px_luma(&self, y: usize, x: usize) -> i32 {
            self.0.px_luma(y, x)
        }
        fn px_edge_code(&self, y: usize, x: usize, lag: usize, crisp: bool) -> u8 {
            self.0.px_edge_code(y, x, lag, crisp)
        }
        fn row_exact_eq(&self, y: usize, other: &Self, oy: usize) -> bool {
            self.0.row_exact_eq(y, other.0, oy)
        }
        fn row_lex_cmp(&self, y: usize, other: &Self, oy: usize) -> std::cmp::Ordering {
            self.0.row_lex_cmp(y, other.0, oy)
        }
        fn raw_row(&self, y: usize) -> Option<&[Pixel]> {
            self.0.raw_row(y)
        }
        fn compact_plane(&self) -> Option<&CompactPlane> {
            self.0.compact_plane()
        }
    }

    let local_idx: FxHashMap<usize, usize> =
        comp.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let local_shots: Vec<ShotV2> = comp
        .iter()
        .map(|&id| ShotV2 {
            width: shots[id].width,
            height: shots[id].height,
            anchor_scale: shots[id].anchor_scale,
            anchors: shots[id].anchors.clone(),
            top_steps: shots[id].top_steps.clone(),
            bot_steps: shots[id].bot_steps.clone(),
            content_hash: shots[id].content_hash,
            cell_freq: shots[id].cell_freq.clone(),
            cell_cols: shots[id].cell_cols,
        })
        .collect();
    let proxies: Vec<IndexedProxy<'_, P>> =
        comp.iter().map(|&id| IndexedProxy(&sources[id])).collect();
    let local_rank = content_rank(&local_shots, &proxies, &(0..comp.len()).collect::<Vec<_>>());
    let local_edges: Vec<(usize, usize, PairSolution)> = comp_edges
        .iter()
        .map(|(a, b, sol)| (local_idx[a], local_idx[b], sol.clone()))
        .collect();

    let plan_res = plan_v2_from_edges(&local_shots, &proxies, &local_rank, &local_edges, min_rows)?;

    let global_order: Vec<usize> = plan_res.order.iter().map(|&li| comp[li]).collect();
    let shot_names: Vec<String> = global_order.iter().map(|&id| names[id].clone()).collect();
    let joins: Vec<ScanV2Join> = global_order
        .windows(2)
        .zip(&plan_res.joins)
        .map(|(w, j)| ScanV2Join {
            from: names[w[0]].clone(),
            to: names[w[1]].clone(),
            dy: j.dy,
            dx: j.dx,
            matched: j.match_pixel_rows,
            informative: j.matched_cells,
        })
        .collect();

    let mut pos_of_local = vec![0usize; plan_res.order.len()];
    for (pos, &li) in plan_res.order.iter().enumerate() {
        pos_of_local[li] = pos;
    }

    let mut global_plan = plan_res;
    for blit in &mut global_plan.compose.blits {
        blit.frame = pos_of_local[blit.frame];
    }
    let remapped_insets: Vec<ChromeInsets> = global_plan
        .order
        .iter()
        .map(|&li| global_plan.insets[li])
        .collect();
    global_plan.insets = remapped_insets;
    global_plan.order = global_order;

    Ok(ScanV2Group {
        shots: shot_names,
        ids: global_plan.order.clone(),
        joins,
        plan: global_plan,
    })
}

type StrictContainHit = (usize, usize, usize, usize, usize);
type ContainEval = (
    Option<(usize, usize, usize, usize)>,
    Option<(usize, i32, usize, usize)>,
);

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn extract_parts_from_component<P: PixelSource>(
    names: &[String],
    shots: &[ShotV2],
    sources: &[P],
    rank: &[usize],
    comp: &[usize],
    comp_edges: &[(usize, usize, PairSolution)],
    orig_reason: &str,
    min_rows: usize,
    report: &mut ScanV2Report,
) {
    struct PartSearchCtx<'a, P: PixelSource> {
        names: &'a [String],
        shots: &'a [ShotV2],
        sources: &'a [P],
        rank: &'a [usize],
        comp: &'a [usize],
        adj: &'a [Vec<(usize, &'a PairSolution)>],
        starts: &'a [usize],
        min_rows: usize,
        max_validations: usize,
        validations: usize,
        prefixes: usize,
        hit_limit: bool,
        cache: FxHashMap<Vec<usize>, Option<ScanV2Group>>,
        best_covered: usize,
        best_score: f64,
        best_cover: Vec<ScanV2Group>,
    }

    fn validate_path<P: PixelSource>(
        ctx: &mut PartSearchCtx<'_, P>,
        path: &[usize],
        edges: &[(usize, usize, PairSolution)],
    ) -> Option<ScanV2Group> {
        if let Some(cached) = ctx.cache.get(path) {
            return cached.clone();
        }
        if ctx.validations >= ctx.max_validations {
            ctx.hit_limit = true;
            return None;
        }
        ctx.validations += 1;
        let global_path: Vec<usize> = path.iter().map(|&li| ctx.comp[li]).collect();
        let res =
            if validate_component_layout(ctx.shots, ctx.sources, ctx.rank, &global_path, edges)
                .is_none()
            {
                plan_component_group(
                    ctx.names,
                    ctx.shots,
                    ctx.sources,
                    &global_path,
                    edges,
                    ctx.min_rows,
                )
                .ok()
            } else {
                None
            };
        ctx.cache.insert(path.to_vec(), res.clone());
        res
    }

    fn extend_from<P: PixelSource>(
        ctx: &mut PartSearchCtx<'_, P>,
        cur_groups: &[ScanV2Group],
        cur_covered: usize,
        cur_score: f64,
        cur_path: &mut Vec<usize>,
        cur_edges: &mut Vec<(usize, usize, PairSolution)>,
        used: &mut [bool],
        paths_out: &mut Vec<(Vec<usize>, ScanV2Group, f64)>,
    ) {
        if ctx.hit_limit {
            return;
        }
        ctx.prefixes += 1;
        if ctx.prefixes > SEARCH_LIMIT {
            ctx.hit_limit = true;
            return;
        }
        let u = *cur_path.last().unwrap_or(&0);
        for &(v, sol) in &ctx.adj[u] {
            if used[v] {
                continue;
            }
            cur_path.push(v);
            let gu = ctx.comp[u];
            let gv = ctx.comp[v];
            let mut dir_sol = sol.clone();
            dir_sol.forward = true;
            cur_edges.push((gu, gv, dir_sol));
            if let Some(group) = validate_path(ctx, cur_path, cur_edges) {
                let score: f64 = cur_edges.iter().map(|e| e.2.verify.mdl_score).sum();
                let tot_cov = cur_covered + cur_path.len();
                let tot_sc = cur_score + score;
                if tot_cov > ctx.best_covered
                    || (tot_cov == ctx.best_covered && tot_sc > ctx.best_score)
                {
                    ctx.best_covered = tot_cov;
                    ctx.best_score = tot_sc;
                    let mut cover = cur_groups.to_vec();
                    cover.push(group.clone());
                    ctx.best_cover = cover;
                }
                paths_out.push((cur_path.clone(), group, score));
                used[v] = true;
                extend_from(
                    ctx,
                    cur_groups,
                    cur_covered,
                    cur_score,
                    cur_path,
                    cur_edges,
                    used,
                    paths_out,
                );
                used[v] = false;
            }
            cur_edges.pop();
            cur_path.pop();
            if ctx.hit_limit {
                return;
            }
        }
    }

    fn search_cover<P: PixelSource>(
        ctx: &mut PartSearchCtx<'_, P>,
        s_idx: usize,
        used: &mut [bool],
        cur_groups: &mut Vec<ScanV2Group>,
        cur_covered: usize,
        cur_score: f64,
    ) {
        let unused_cnt = used.iter().filter(|&&u| !u).count();
        if cur_covered + unused_cnt <= ctx.best_covered && cur_score <= ctx.best_score {
            return;
        }
        if cur_covered > ctx.best_covered
            || (cur_covered == ctx.best_covered && cur_score > ctx.best_score)
        {
            ctx.best_covered = cur_covered;
            ctx.best_score = cur_score;
            ctx.best_cover = cur_groups.clone();
        }
        if unused_cnt < 2 || ctx.hit_limit || ctx.best_covered == ctx.comp.len() {
            return;
        }
        let Some(&next_start) = ctx.starts[s_idx..].iter().find(|&&s| !used[s]) else {
            return;
        };
        let next_pos = ctx.starts[s_idx..]
            .iter()
            .position(|&x| x == next_start)
            .map_or(ctx.starts.len(), |p| s_idx + p + 1);

        let mut cand_paths = Vec::new();
        used[next_start] = true;
        let mut p = vec![next_start];
        let mut e = Vec::new();
        extend_from(
            ctx,
            cur_groups,
            cur_covered,
            cur_score,
            &mut p,
            &mut e,
            used,
            &mut cand_paths,
        );
        used[next_start] = false;

        for (path, group, score) in cand_paths {
            for &li in &path {
                used[li] = true;
            }
            cur_groups.push(group);
            search_cover(
                ctx,
                next_pos,
                used,
                cur_groups,
                cur_covered + path.len(),
                cur_score + score,
            );
            cur_groups.pop();
            for &li in &path {
                used[li] = false;
            }
            if ctx.hit_limit || ctx.best_covered == ctx.comp.len() {
                return;
            }
        }

        // Option to leave `next_start` unstarted (it may still be reached as a path suffix).
        if !ctx.hit_limit && cur_covered + unused_cnt >= ctx.best_covered {
            search_cover(ctx, next_pos, used, cur_groups, cur_covered, cur_score);
        }
    }

    let m = comp.len();
    let idx_of: FxHashMap<usize, usize> = comp.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut adj: Vec<Vec<(usize, &PairSolution)>> = vec![Vec::new(); m];
    let mut in_deg = vec![0usize; m];
    for (a, b, sol) in comp_edges {
        let (u, v) = if sol.forward { (*a, *b) } else { (*b, *a) };
        let lu = idx_of[&u];
        let lv = idx_of[&v];
        adj[lu].push((lv, sol));
        in_deg[lv] += 1;
    }
    for nbrs in &mut adj {
        nbrs.sort_by(|a, b| {
            a.1.dy
                .cmp(&b.1.dy)
                .then_with(|| rank[comp[a.0]].cmp(&rank[comp[b.0]]))
                .then_with(|| b.1.verify.mdl_score.total_cmp(&a.1.verify.mdl_score))
        });
    }

    // Prefer source nodes (in_degree == 0), ordered by content rank.
    let mut starts: Vec<usize> = (0..m).collect();
    starts.sort_unstable_by_key(|&i| (in_deg[i] > 0, rank[comp[i]]));

    let mut ctx = PartSearchCtx {
        names,
        shots,
        sources,
        rank,
        comp,
        adj: &adj,
        starts: &starts,
        min_rows,
        max_validations: m.saturating_mul(2).max(2),
        validations: 0,
        prefixes: 0,
        hit_limit: false,
        cache: FxHashMap::default(),
        best_covered: 0,
        best_score: f64::NEG_INFINITY,
        best_cover: Vec::new(),
    };
    let mut used = vec![false; m];
    let mut cur_groups = Vec::new();
    search_cover(&mut ctx, 0, &mut used, &mut cur_groups, 0, 0.0);

    let reason = if ctx.hit_limit {
        "part search reached its limit".to_string()
    } else {
        orig_reason.to_string()
    };
    let s_names: Vec<String> = comp.iter().map(|&c| names[c].clone()).collect();
    report.ambiguous.push(ScanV2Ambiguous {
        shots: s_names,
        reason,
    });
    report.groups.extend(ctx.best_cover);
}
