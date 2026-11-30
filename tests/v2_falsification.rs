#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::similar_names,
    clippy::too_many_lines
)]

use anyhow::Result;
use screenshot_stitch::v2::{
    ShotBundle, ShotV2, compose_blits, plan_v2, propose_pair, scan_v2, solve_pair, verify_overlap,
};
use screenshot_stitch::{Frame, Pixel, png_io};
use std::path::Path;

const WHITE: Pixel = [250, 250, 250, 255];
const DARK: Pixel = [30, 35, 45, 255];
const BAR_GREY: Pixel = [90, 90, 90, 255];

fn glyph_pixel(y: usize, x: usize, salt: usize) -> Pixel {
    // Rich non-periodic synthetic text lines with varying horizontal/vertical density.
    if x < 12 || x.is_multiple_of(9) {
        return WHITE;
    }
    let mix = x.wrapping_mul(2_654_435_761)
        ^ y.wrapping_mul(2_246_822_519)
        ^ salt.wrapping_mul(3_266_489_917);
    let v = (mix >> 16) & 0xff;
    if mix % 7 < 3 {
        [
            ((v + 20) % 180) as u8,
            ((v * 3 + 50) % 180) as u8,
            ((v * 7 + 80) % 200) as u8,
            255,
        ]
    } else {
        WHITE
    }
}

fn make_scroll_pair(w: usize, h: usize, dy: usize, dx: i32, total_h: usize) -> (Frame, Frame) {
    let mut canvas = vec![WHITE; (w + 128) * total_h];
    for y in 0..total_h {
        for x in 0..(w + 128) {
            if !y.is_multiple_of(18) && (y % 18 != 17) {
                canvas[y * (w + 128) + x] = glyph_pixel(y, x, 1);
            }
        }
    }
    let ax0 = 32usize;
    let bx0 = usize::try_from(32 + dx).unwrap_or(32);
    let mut pa = Vec::with_capacity(w * h);
    let mut pb = Vec::with_capacity(w * h);
    for y in 0..h {
        pa.extend_from_slice(&canvas[y * (w + 128) + ax0..y * (w + 128) + ax0 + w]);
        pb.extend_from_slice(&canvas[(dy + y) * (w + 128) + bx0..(dy + y) * (w + 128) + bx0 + w]);
    }
    (
        Frame::new(w, pa).expect("fa"),
        Frame::new(w, pb).expect("fb"),
    )
}

fn row_pixels_mut(frame: &Frame, mut edit: impl FnMut(usize, usize, Pixel) -> Pixel) -> Frame {
    let w = frame.width();
    let h = frame.height();
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            px.push(edit(y, x, frame.row(y)[x]));
        }
    }
    Frame::new(w, px).expect("edited frame")
}

#[test]
fn reference_pair_exact_join_v2() -> Result<()> {
    let top_p = Path::new("tests/fixtures/reference/top.png");
    let bot_p = Path::new("tests/fixtures/reference/bottom.png");
    let (fa, _) = png_io::read(top_p)?;
    let (fb, _) = png_io::read(bot_p)?;
    let sa = ShotV2::new(&fa)?;
    let sb = ShotV2::new(&fb)?;
    let sol = solve_pair(&sa, &fa, &sb, &fb, 3).expect("reference pair must solve");
    assert!(sol.forward);
    assert_eq!((sol.dy, sol.dx), (943, -13));
    assert!(sol.verify.match_pixel_rows >= 530);
    Ok(())
}

#[test]
fn v2_054q_gradient_dithering_tolerated_without_losing_text_sensitivity() -> Result<()> {
    let (fa, fb) = make_scroll_pair(480, 420, 200, 0, 700);
    // Inject +/-1 and checkerboard +/-2 gradient dithering across 50% of overlap rows.
    let fb_dither = row_pixels_mut(&fb, |y, x, p| {
        if y < 220 {
            let delta: i16 = if (x + y).is_multiple_of(2) { 2 } else { -1 };
            [
                (i16::from(p[0]) + delta).clamp(0, 255) as u8,
                (i16::from(p[1]) + delta).clamp(0, 255) as u8,
                (i16::from(p[2]) - delta).clamp(0, 255) as u8,
                255,
            ]
        } else {
            p
        }
    });
    let sa = ShotV2::new(&fa)?;
    let sb = ShotV2::new(&fb_dither)?;
    let sol = solve_pair(&sa, &fa, &sb, &fb_dither, 3).expect("054q dither pair should join");
    assert!(sol.forward && sol.dy == 200 && sol.dx == 0);
    Ok(())
}

#[test]
fn v2_5w25_fixed_left_sidebar_and_moving_right_scrollbar() -> Result<()> {
    let (fa0, fb0) = make_scroll_pair(800, 500, 240, 0, 800);
    // Draw identical 180px left sidebar in both shots, plus 8px moving scrollbar thumb on right.
    let add_chrome = |f: &Frame, thumb_y: usize| {
        row_pixels_mut(f, |y, x, p| {
            if x < 180 {
                if y % 28 < 12 && (16..=140).contains(&x) {
                    glyph_pixel(y, x, 99)
                } else {
                    [235, 240, 248, 255]
                }
            } else if x >= 790 && y >= thumb_y && y < thumb_y + 110 {
                [140, 140, 150, 255]
            } else {
                p
            }
        })
    };
    let fa = add_chrome(&fa0, 80);
    let fb = add_chrome(&fb0, 260);
    let sa = ShotV2::new(&fa)?;
    let sb = ShotV2::new(&fb)?;
    let sol = solve_pair(&sa, &fa, &sb, &fb, 12).expect("5w25 sidebar+scrollbar must join");
    assert!(sol.forward && sol.dy == 240 && sol.dx == 0);
    assert!(sol.lower_insets.left >= 160);
    Ok(())
}

#[test]
fn v2_b0a4_floating_cookie_banner_both_and_subset() -> Result<()> {
    let (fa0, fb0) = make_scroll_pair(800, 520, 220, 0, 800);
    // Persistent floating bottom-right cookie banner in BOTH frames at screen (360..490, 500..770).
    let draw_banner = |f: &Frame| {
        row_pixels_mut(f, |y, x, p| {
            if (360..490).contains(&y) && (500..770).contains(&x) {
                if (380..410).contains(&y) && (520..740).contains(&x) {
                    glyph_pixel(y, x, 555)
                } else {
                    [245, 230, 180, 255]
                }
            } else {
                p
            }
        })
    };
    let fa_both = draw_banner(&fa0);
    let fb_both = draw_banner(&fb0);
    let sa = ShotV2::new(&fa_both)?;
    let sb = ShotV2::new(&fb_both)?;
    let sol_both =
        solve_pair(&sa, &fa_both, &sb, &fb_both, 12).expect("persistent cookie banner must join");
    assert!(sol_both.forward && sol_both.dy == 220);

    // Subset cookie banner in fb only (dismissed later, stays inside transient box tau).
    let sa0 = ShotV2::new(&fa0)?;
    let sol_sub =
        solve_pair(&sa0, &fa0, &sb, &fb_both, 12).expect("subset cookie banner must join");
    assert!(sol_sub.forward && sol_sub.dy == 220);
    Ok(())
}

#[test]
fn v2_z1bd_card_grid_hover_filled_and_hollow_plus_animated_header() -> Result<()> {
    let w = 960usize;
    let h = 640usize;
    let dy = 260usize;
    let (fa0, fb0) = make_scroll_pair(w, h, dy, 0, 1000);
    // Sticky top header: 0..40 shared, 40..56 changing placeholder, 56..120 shared toolbar.
    let add_sticky_hdr = |f: &Frame, salt: usize| {
        row_pixels_mut(f, |y, x, p| {
            if y < 120 {
                if (40..56).contains(&y) && (60..240).contains(&x) {
                    glyph_pixel(y, x, salt)
                } else if !(38..58).contains(&y) {
                    glyph_pixel(y, x, 777)
                } else {
                    [242, 244, 248, 255]
                }
            } else {
                p
            }
        })
    };
    let fa = add_sticky_hdr(&fa0, 11);
    let fb_base = add_sticky_hdr(&fb0, 22);

    // 1) Filled hover card (1 of 4 columns: x=260..480, y=130..370).
    let fb_filled = row_pixels_mut(&fb_base, |y, x, p| {
        if (130..370).contains(&y) && (260..480).contains(&x) {
            [
                p[0].saturating_sub(20),
                p[1].saturating_sub(15),
                p[2].saturating_sub(5),
                255,
            ]
        } else {
            p
        }
    });
    let sa = ShotV2::new(&fa)?;
    let sb1 = ShotV2::new(&fb_filled)?;
    let sol1 = solve_pair(&sa, &fa, &sb1, &fb_filled, 12)
        .expect("z1bd filled hover card + animated header must join");
    assert!(sol1.forward && sol1.dy == dy && sol1.lower_insets.top >= 110);

    // 2) Hollow 2px hover outline card (x=500..720, y=130..370): interior unchanged, only 2px border + top-right icon.
    let fb_hollow = row_pixels_mut(&fb_base, |y, x, p| {
        let on_top_bot = (130..370).contains(&y)
            && (500..720).contains(&x)
            && (!(133..367).contains(&y) || !(503..717).contains(&x));
        let on_icon = (140..172).contains(&y) && (675..710).contains(&x);
        if on_top_bot || on_icon { DARK } else { p }
    });
    let sb2 = ShotV2::new(&fb_hollow)?;
    let sol2 = solve_pair(&sa, &fa, &sb2, &fb_hollow, 12)
        .expect("z1bd hollow outline hover card must join");
    assert!(sol2.forward && sol2.dy == dy);
    Ok(())
}

#[test]
fn v2_3zbf_solid_bar_then_padding_unequal_widths() -> Result<()> {
    let page_row =
        |y: usize, w: usize| -> Vec<Pixel> { (0..w).map(|x| glyph_pixel(y, x, 313)).collect() };
    let mk = |x: usize, w: usize, rows: std::ops::Range<usize>, bar: usize, pad: usize| {
        let mut px = Vec::new();
        for _ in 0..bar {
            px.extend(vec![BAR_GREY; w]);
        }
        for _ in 0..pad {
            px.extend(vec![WHITE; w]);
        }
        for y in rows {
            px.extend_from_slice(&page_row(y, 320)[x..x + w]);
        }
        Frame::new(w, px).expect("3zbf frame")
    };

    // 1) Pure solid uniform bar (`bar=8, pad=0`) on unequal widths.
    let fa0 = mk(0, 300, 0..140, 8, 0);
    let fb0 = mk(10, 280, 60..220, 8, 0);
    let sa0 = ShotV2::new(&fa0)?;
    let sb0 = ShotV2::new(&fb0)?;
    let sol0 =
        solve_pair(&sa0, &fa0, &sb0, &fb0, 3).expect("3zbf solid bar unequal widths must join");
    assert!(sol0.forward && sol0.dy == 60 && sol0.dx == 10);
    assert_eq!(sol0.upper_insets.top, 8);
    assert_eq!(sol0.lower_insets.top, 8);

    // 2) Solid bar + 4px fixed padding (`bar=8, pad=4`) on unequal widths.
    let fa1 = mk(0, 300, 0..140, 8, 4);
    let fb1 = mk(10, 280, 60..220, 8, 4);
    let sa1 = ShotV2::new(&fa1)?;
    let sb1 = ShotV2::new(&fb1)?;
    let sol1 = solve_pair(&sa1, &fa1, &sb1, &fb1, 3)
        .expect("3zbf solid bar + padding unequal widths must join");
    assert!(sol1.forward && sol1.dy == 60 && sol1.dx == 10);
    assert_eq!(sol1.upper_insets.top, 12);
    assert_eq!(sol1.lower_insets.top, 12);
    Ok(())
}

#[test]
fn v2_8xna_run_cut_by_frame_edge_exact_join() -> Result<()> {
    let lines = |ids: &[u8]| -> Frame {
        let bg = [0, 0, 0, 255];
        let mut pixels = Vec::new();
        for &id in ids {
            pixels.extend([bg, if id == 0 { bg } else { [id, 3, 1, 255] }, bg, bg]);
        }
        Frame::new(4, pixels).expect("lines frame")
    };
    let f0 = lines(&[9, 2, 3, 4, 0, 5, 6]);
    let f1 = lines(&[9, 1, 1, 2, 3, 4, 0]);
    let f2 = lines(&[9, 1, 2, 3, 4, 0, 5]);
    let s0 = ShotV2::new(&f0)?;
    let s1 = ShotV2::new(&f1)?;
    let s2 = ShotV2::new(&f2)?;
    let sol12 = solve_pair(&s1, &f1, &s2, &f2, 3).expect("f1->f2 must join");
    assert!(sol12.forward);
    let sol20 = solve_pair(&s2, &f2, &s0, &f0, 3).expect("f2->f0 must join");
    assert!(sol20.forward);
    Ok(())
}

#[test]
fn v2_d0fv_order_history_true_offset_beats_card_shift_and_different_runs_refuse() -> Result<()> {
    // 4 repeated cards per frame (height 120px each). Labels match in all cards;
    // dates/order#/totals differ at 3 distinct positions per card.
    let render_cards = |card_ids: &[usize], salt_offset: usize| -> Frame {
        let w = 640usize;
        let ch = 120usize;
        let h = card_ids.len() * ch;
        let mut px = vec![WHITE; w * h];
        for (idx, &cid) in card_ids.iter().enumerate() {
            let y0 = idx * ch;
            for y in y0..y0 + ch {
                for x in 0..w {
                    if y == y0 + 4 || y == y0 + ch - 4 {
                        px[y * w + x] = BAR_GREY; // repeated card border
                    } else if (y0 + 16..y0 + 36).contains(&y) && (24..220).contains(&x) {
                        px[y * w + x] = glyph_pixel(y - y0, x, 100); // fixed "Order Placed" header
                    } else if (y0 + 16..y0 + 36).contains(&y) && (440..600).contains(&x) {
                        px[y * w + x] = glyph_pixel(y - y0, x, cid * 19 + salt_offset); // Order #
                    } else if (y0 + 50..y0 + 70).contains(&y) && (24..200).contains(&x) {
                        px[y * w + x] = glyph_pixel(y - y0, x, cid * 37 + salt_offset); // Date
                    } else if (y0 + 82..y0 + 102).contains(&y) && (440..600).contains(&x) {
                        px[y * w + x] = glyph_pixel(y - y0, x, cid * 53 + salt_offset); // Total
                    } else if (y0 + 82..y0 + 102).contains(&y) && (24..200).contains(&x) {
                        px[y * w + x] = glyph_pixel(y - y0, x, 200); // fixed "View Invoice"
                    }
                }
            }
        }
        Frame::new(w, px).expect("cards frame")
    };

    // Case A: Cards [1,2,3,4] vs [3,4,5,6] -> true overlap dy=240 (2 cards) beats any shifted offset.
    let fa = render_cards(&[1, 2, 3, 4], 0);
    let fb = render_cards(&[3, 4, 5, 6], 0);
    let sa = ShotV2::new(&fa)?;
    let sb = ShotV2::new(&fb)?;
    let sol = solve_pair(&sa, &fa, &sb, &fb, 12).expect("true order-history join must succeed");
    assert!(sol.forward && sol.dy == 240 && sol.dx == 0);

    // Explicitly verify card-shifted dy=120 is REJECTED by verify_overlap!
    let ov_h = 360usize;
    let body = screenshot_stitch::v2::BodyRegion {
        y0: 0,
        y1: ov_h,
        x0: 0,
        x1: fa.width(),
    };
    let mask = vec![false; ov_h.div_ceil(8) * fa.width().div_ceil(16)];
    assert!(
        verify_overlap(&fa, &fb, 120, 0, body, &mask, 12).is_none(),
        "card-shifted dy=120 MUST be rejected"
    );

    // Case B: Cards [1,2,3,4] vs different run [11,12,13,14] shifted by 1 card -> REFUSE!
    let fb_diff = render_cards(&[2, 3, 4, 5], 999);
    let sb_diff = ShotV2::new(&fb_diff)?;
    assert!(
        solve_pair(&sa, &fa, &sb_diff, &fb_diff, 3).is_none(),
        "different cards sharing template skeleton must refuse"
    );
    Ok(())
}

#[test]
fn v2_refuse_test_reruns_docs_pages_and_dimmed_modal() -> Result<()> {
    // 1) refuse-test-reruns: 90% identical lines, 1 line in 9 differs in duration column.
    let mk_log = |salt: usize| {
        let w = 640usize;
        let h = 540usize;
        let mut px = vec![WHITE; w * h];
        for line in 0..27 {
            let y0 = line * 20 + 2;
            for y in y0..y0 + 14 {
                for x in 20..360 {
                    px[y * w + x] = glyph_pixel(y, x, 300); // fixed "test ... ok" text
                }
                if line % 5 == 2 {
                    for x in 420..520 {
                        px[y * w + x] = glyph_pixel(y, x, line * 7 + salt); // duration
                    }
                }
            }
        }
        Frame::new(w, px).expect("log frame")
    };
    let la = mk_log(1);
    let lb = mk_log(500);
    let sla = ShotV2::new(&la)?;
    let slb = ShotV2::new(&lb)?;
    assert!(
        solve_pair(&sla, &la, &slb, &lb, 3).is_none(),
        "refuse-test-reruns must refuse even with dy>0!"
    );
    // Also test scrolled version of test-run-b (dy=180):
    let lb_scrolled = {
        let mut px = vec![WHITE; 640 * 540];
        for y in 0..360 {
            px[y * 640..(y + 1) * 640].copy_from_slice(lb.row(y + 180));
        }
        for y in 360..540 {
            for x in 20..360 {
                px[y * 640 + x] = glyph_pixel(y + 540, x, 404);
            }
        }
        Frame::new(640, px).expect("scrolled")
    };
    let slbs = ShotV2::new(&lb_scrolled)?;
    let _peaks = propose_pair(&sla, &slbs, &la, &lb_scrolled);
    assert!(
        solve_pair(&sla, &la, &slbs, &lb_scrolled, 3).is_none(),
        "scrolled test-rerun must strictly refuse"
    );

    // 2) refuse-docs-pages: identical header (0..64), left sidebar (0..180), footer (580..640), different body!
    let mk_doc = |salt: usize| -> Frame {
        let w = 800usize;
        let h = 640usize;
        let mut px = vec![WHITE; w * h];
        for y in 0..h {
            for x in 0..w {
                if !(64..580).contains(&y) || x < 180 {
                    px[y * w + x] = glyph_pixel(y, x, 42);
                } else {
                    px[y * w + x] = glyph_pixel(y, x, salt);
                }
            }
        }
        Frame::new(w, px).expect("doc frame")
    };
    let da = mk_doc(10);
    let db = mk_doc(900);
    let sda = ShotV2::new(&da)?;
    let sdb = ShotV2::new(&db)?;
    assert!(
        solve_pair(&sda, &da, &sdb, &db, 3).is_none(),
        "different docs pages sharing header+sidebar+footer must refuse"
    );

    // 3) modal-midway: dimmed second shot must refuse.
    let (ma, mb0) = make_scroll_pair(640, 500, 200, 0, 800);
    let mb_dim = row_pixels_mut(&mb0, |_y, _x, p| [p[0] / 2, p[1] / 2, p[2] / 2, 255]);
    let sma = ShotV2::new(&ma)?;
    let smb = ShotV2::new(&mb_dim)?;
    assert!(
        solve_pair(&sma, &ma, &smb, &mb_dim, 3).is_none(),
        "dimmed modal shot must refuse"
    );
    Ok(())
}

#[test]
fn v2_plan_and_compose_reference_pair() -> Result<()> {
    let (top, _) = png_io::read(Path::new("tests/fixtures/reference/top.png"))?;
    let (bot, _) = png_io::read(Path::new("tests/fixtures/reference/bottom.png"))?;
    // Pass reversed order to prove order invariance too.
    let frames = [bot, top];
    let plan = plan_v2(&frames)?;
    assert_eq!(plan.order, vec![1, 0]);
    assert_eq!(plan.joins.len(), 1);
    assert_eq!((plan.joins[0].dy, plan.joins[0].dx), (943, -13));
    let out = compose_blits(&frames, &plan.compose)?;
    assert_eq!((out.width(), out.height()), (1988, 2500));
    Ok(())
}

#[test]
fn v2_scan_dedup_containment_and_branch_conflict() -> Result<()> {
    let w = 400usize;
    let h = 360usize;
    let total_h = 900usize;
    let mut canvas = vec![WHITE; w * total_h];
    for y in 0..total_h {
        for x in 0..w {
            if !y.is_multiple_of(18) {
                canvas[y * w + x] = glyph_pixel(y, x, 1);
            }
        }
    }
    let crop = |y0: usize, ch: usize, cx: usize, cw: usize| -> Frame {
        let mut px = Vec::with_capacity(cw * ch);
        for y in y0..y0 + ch {
            px.extend_from_slice(&canvas[y * w + cx..y * w + cx + cw]);
        }
        Frame::new(cw, px).expect("crop frame")
    };

    let f0 = crop(0, h, 0, w);
    let f1 = crop(180, h, 0, w);
    let f0_dup = crop(0, h, 0, w);
    let f_inner = crop(200, 140, 20, w - 40);

    // 1) Normal group + exact dup + containment (tested with swapped names for invariance).
    let frames = [f0, f_inner, f0_dup, f1];
    let bundles: Vec<ShotBundle> = frames
        .iter()
        .map(ShotBundle::from_frame)
        .collect::<Result<Vec<_>>>()?;
    let (shots, planes): (Vec<_>, Vec<_>) = bundles.into_iter().map(|b| (b.shot, b.plane)).unzip();
    let names1: Vec<String> = ["a.png", "inner.png", "z_dup.png", "b.png"]
        .into_iter()
        .map(String::from)
        .collect();
    let rep1 = scan_v2(&names1, &shots, &planes, 12)?;
    assert_eq!(rep1.groups.len(), 1);
    assert_eq!(rep1.duplicates.len(), 1);
    assert!(rep1.duplicates[0].exact);
    assert_eq!(rep1.duplicates[0].kept, "a.png");
    assert_eq!(rep1.contained.len(), 2);
    assert!(rep1.contained.iter().all(|c| c.inner == "inner.png"));
    assert!(rep1.ambiguous.is_empty());

    let names2: Vec<String> = ["m_first.png", "q_sub.png", "b_dup.png", "y_tail.png"]
        .into_iter()
        .map(String::from)
        .collect();
    let rep2 = scan_v2(&names2, &shots, &planes, 12)?;
    assert_eq!(rep2.groups.len(), 1);
    assert_eq!(rep2.duplicates[0].kept, "b_dup.png");
    assert_eq!(rep2.groups[0].ids.len(), 2);

    // 2) Forked chat branch (`refuse-chat-branches` shape): share top half, diverge in bottom half!
    let mut b1_px = vec![WHITE; w * h];
    let mut b2_px = vec![WHITE; w * h];
    for y in 0..h {
        for x in 0..w {
            let gy = 180 + y;
            if y < 180 {
                b1_px[y * w + x] = canvas[gy * w + x];
                b2_px[y * w + x] = canvas[gy * w + x];
            } else {
                b1_px[y * w + x] = glyph_pixel(gy, x, 1);
                b2_px[y * w + x] = glyph_pixel(gy, x, 777);
            }
        }
    }
    let f_root = crop(0, h, 0, w);
    let fb1 = Frame::new(w, b1_px)?;
    let fb2 = Frame::new(w, b2_px)?;
    let branch_frames = [f_root, fb1, fb2];
    let b_bundles: Vec<ShotBundle> = branch_frames
        .iter()
        .map(ShotBundle::from_frame)
        .collect::<Result<Vec<_>>>()?;
    let (bs, bp): (Vec<_>, Vec<_>) = b_bundles.into_iter().map(|b| (b.shot, b.plane)).unzip();
    let b_names = vec!["root.png".into(), "br1.png".into(), "br2.png".into()];
    let rep_branch = scan_v2(&b_names, &bs, &bp, 12)?;
    assert!(
        rep_branch.groups.is_empty() && !rep_branch.ambiguous.is_empty(),
        "forked branches sharing root must be rejected as ambiguous: {rep_branch:?}"
    );
    Ok(())
}

#[test]
fn v2_compose_plan_bounds_and_chrome_dedup() -> Result<()> {
    let w = 640usize;
    let h = 420usize;
    let total_h = 1000usize;
    let hdr_h = 48usize;
    let ftr_h = 36usize;
    let (fa0, fb0) = make_scroll_pair(w, h, 180, 0, total_h);
    let (_, fc0) = make_scroll_pair(w, h, 360, 0, total_h);

    let add_chrome = |f: &Frame, hover_card: bool| {
        row_pixels_mut(f, |y, x, p| {
            if y < hdr_h {
                glyph_pixel(y, x, 808)
            } else if y + ftr_h >= h {
                glyph_pixel(y - (h - ftr_h), x, 909)
            } else if hover_card && (120..190).contains(&y) && (200..420).contains(&x) {
                DARK
            } else {
                p
            }
        })
    };

    let fa = add_chrome(&fa0, false);
    let fa_check = add_chrome(&fa0, false);
    let fb = add_chrome(&fb0, true);
    let fc = add_chrome(&fc0, false);

    let frames = [fa, fb, fc];
    let plan = plan_v2(&frames)?;
    assert_eq!(plan.order, vec![0, 1, 2]);
    let stitched = compose_blits(&frames, &plan.compose)?;
    assert!(stitched.height() >= 700);
    for y in 0..hdr_h {
        assert_eq!(
            stitched.row(y),
            fa_check.row(y),
            "header row {y} must match"
        );
    }
    let clean_px = stitched.row(330)[300];
    assert_ne!(
        clean_px, DARK,
        "hovered dark box should be repaired by donor"
    );
    Ok(())
}

#[test]
fn v2_refuses_bar_on_bar_across_different_heights() -> Result<()> {
    let build = |w: usize, h: usize, body_salt: usize| -> Result<Frame> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            if y < 3 {
                let k = y as u8;
                for c in 0..w {
                    px.push([201, k.wrapping_mul(17), ((c * 7) % 251) as u8, 255]);
                }
            } else if y + 3 >= h {
                let k = (y - (h - 3)) as u8;
                for c in 0..w {
                    px.push([202, k.wrapping_mul(17), ((c * 7) % 251) as u8, 255]);
                }
            } else {
                for c in 0..w {
                    px.push(glyph_pixel(y, c, body_salt));
                }
            }
        }
        Frame::new(w, px)
    };

    let fa = build(155, 84, 101)?;
    let fb = build(184, 126, 709)?;
    let sa = ShotV2::new(&fa)?;
    let sb = ShotV2::new(&fb)?;
    assert!(
        solve_pair(&sa, &fa, &sb, &fb, 3).is_none(),
        "bar-on-bar overlap across different frame heights must not join"
    );
    assert!(
        plan_v2(&[fa, fb]).is_err(),
        "disjoint different-height frames sharing only 3-row chrome bars must refuse"
    );
    Ok(())
}

#[test]
fn v2_wide_chrome_bar_does_not_poison_narrow_body_cell_freq() -> Result<()> {
    let make_bar = |kind: u8, k: usize, w: usize| -> Vec<Pixel> {
        (0..w)
            .map(|c| [kind, (k * 17) as u8, ((c * 7) % 251) as u8, 255])
            .collect()
    };
    let make_cut = |page: &[Vec<Pixel>], y0: usize, h: usize, w: usize| -> Result<Frame> {
        let mut px = Vec::with_capacity(w * (h + 6));
        for k in 0..3 {
            px.extend(make_bar(201, k, w));
        }
        for row in &page[y0..y0 + h] {
            px.extend_from_slice(&row[..w]);
        }
        for k in 0..3 {
            px.extend(make_bar(202, k, w));
        }
        Frame::new(w, px)
    };

    // Exact crash-fedf7e geometry: 898x12 wide shot + four 40x12 narrow shots, 3px bars.
    let page_w = 898usize;
    let body_rows = 10usize;
    let page: Vec<Vec<Pixel>> = (0..body_rows + 6)
        .map(|y| (0..page_w).map(|x| glyph_pixel(y, x, 313)).collect())
        .collect();

    let cuts_spec = [(0usize, 898usize), (1, 40), (2, 40), (3, 40), (4, 40)];
    let order = [1usize, 2, 3, 4, 0];
    let mut frames_ordered: Vec<Option<Frame>> = (0..5).map(|_| None).collect();
    for (&(y0, w), &slot) in cuts_spec.iter().zip(&order) {
        frames_ordered[slot] = Some(make_cut(&page, y0, 6, w)?);
    }
    let frames: Vec<Frame> = frames_ordered.into_iter().map(Option::unwrap).collect();
    let plan = plan_v2(&frames)?;
    let stitched = compose_blits(&frames, &plan.compose)?;
    assert_eq!((stitched.width(), stitched.height()), (898, 16));
    for k in 0..3 {
        assert_eq!(stitched.row(k), make_bar(201, k, 898).as_slice());
        assert_eq!(&stitched.row(13 + k)[..40], make_bar(202, k, 40).as_slice());
        assert!(stitched.row(13 + k)[40..].iter().all(|&p| p == WHITE));
    }
    assert_eq!(stitched.row(3), page[0].as_slice());
    for (y, row) in page.iter().enumerate().take(body_rows).skip(1) {
        assert_eq!(&stitched.row(3 + y)[..40], &row[..40]);
        assert!(stitched.row(3 + y)[40..].iter().all(|&p| p == WHITE));
    }

    // Non-crisp analog: 898x16 vs 96x16 (body_h = 10, header = 3, footer = 3), dy = 1, dx = 0.
    let fa_wide = make_cut(&page, 0, 10, 898)?;
    let fb_mid = make_cut(&page, 1, 10, 96)?;
    let sa = ShotV2::new(&fa_wide)?;
    let sb = ShotV2::new(&fb_mid)?;
    let sol = solve_pair(&sa, &fa_wide, &sb, &fb_mid, 3)
        .expect("non-crisp wide-vs-narrow with periodic chrome bars must solve");
    assert!(sol.forward);
    assert_eq!((sol.dy, sol.dx), (1, 0));
    Ok(())
}

#[test]
fn v2_crisp_blank_rows_do_not_inflate_single_row_diff_match() -> Result<()> {
    // Exact crash-a099acb3 layout: five 40x6 cuts at y = 0..=4 on a 10-row page
    // where overlap only has 1 matched ink row + 1 diff row + blank rows.
    let mut page = vec![vec![WHITE; 40]; 10];
    let dark0 = [0, 7, 30, 255];
    let dark1 = [60, 7, 30, 255];
    page[0][21..28].fill(dark0);
    page[4][34..40].fill(dark0);
    page[5][31..37].fill(dark0);
    page[8][31..35].fill(dark1);
    page[9][20..26].fill(dark1);

    let cut = |y0: usize| -> Result<Frame> {
        let mut px = Vec::with_capacity(40 * 6);
        for row in &page[y0..y0 + 6] {
            px.extend_from_slice(row);
        }
        Frame::new(40, px)
    };
    // Input order [1, 2, 3, 4, 0] matching crash-a099acb3.
    let c0 = cut(0)?;
    let c1 = cut(1)?;
    let c2 = cut(2)?;
    let s0 = ShotV2::new(&c0)?;
    let s1 = ShotV2::new(&c1)?;
    let s2 = ShotV2::new(&c2)?;
    assert!(
        solve_pair(&s1, &c1, &s0, &c0, 3).is_none(),
        "blank row beside diff row must not turn 1-row match into 3-row match"
    );
    assert!(
        solve_pair(&s2, &c2, &s0, &c0, 3).is_none(),
        "blank row beside diff row must not join cut_2 -> cut_0"
    );
    let frames = [cut(1)?, cut(2)?, cut(3)?, cut(4)?, cut(0)?];
    assert!(
        plan_v2(&frames).is_err(),
        "under-evidenced crisp overlap must be refused instead of producing phantom 53x13 stitch"
    );
    Ok(())
}
