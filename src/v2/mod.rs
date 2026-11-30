//! V2 scrolling screenshot stitcher: 2D generative decomposition,
//! direct 2D Hough proposal, 2D disagreement topology, and unified chrome discovery.

pub mod chrome;
pub mod compose_plan;
pub mod graph;
pub mod hough;
pub mod sig;
pub mod verify;

pub use chrome::{ChromeInsets, PairSolution, solve_pair, solve_pair_src};
pub use compose_plan::{
    BlitRect, ChainLink, ComposePlan, RepairSpec, background_for_body, build_compose_plan,
    compose_blits,
};
pub use graph::{
    ScanV2Group, ScanV2Report, V2Join, V2Plan, parts_v2, plan_v2, plan_v2_src, scan_v2,
};
pub use hough::{Peak, PeakSet, propose_folder_pairs, propose_pair};
pub use sig::{Anchor64, CompactPlane, PixelRef, PixelSource, ShotBundle, ShotV2, StepRow};
pub use verify::{
    BodyRegion, CellBox, VerifyResult, choose_clean_donor, verify_overlap, verify_overlap_src,
};
