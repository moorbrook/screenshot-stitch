use std::path::Path;

#[test]
fn reference_pair_is_present() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference");
    assert!(dir.join("top.png").is_file());
    assert!(dir.join("bottom.png").is_file());
}
