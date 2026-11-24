//! One target body, two engines: libFuzzer (cargo fuzz) by default, AFL++
//! (cargo afl) with `--features afl`.
#[cfg(not(feature = "afl"))]
pub use libfuzzer_sys::fuzz_target;

#[cfg(feature = "afl")]
#[macro_export]
macro_rules! fuzz_target {
    (|$data:ident: &[u8]| $body:block) => {
        fn main() {
            afl::fuzz!(|$data: &[u8]| $body);
        }
    };
    (|$input:ident: $ty:ty| $body:block) => {
        fn main() {
            afl::fuzz!(|data: &[u8]| {
                let u = arbitrary::Unstructured::new(data);
                if let Ok($input) = <$ty as arbitrary::Arbitrary>::arbitrary_take_rest(u) $body
            });
        }
    };
}
