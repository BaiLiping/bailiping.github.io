//! Generate a Q14, 96-phase low-pass filter for 10 -> 7.68 MS/s.
//! Floating point is only used on the build machine.
use std::f64::consts::PI;
use std::{env, fs, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    const L: usize = 16;
    let mut table = [[0i16; L]; 96];
    for (phase, row) in table.iter_mut().enumerate() {
        let terms: [f64; L] = std::array::from_fn(|i| {
            let at = i as f64 - 7.0 - phase as f64 / 96.0;
            let response = if at.abs() < 1e-8 {
                0.58
            } else {
                (PI * 0.58 * at).sin() / (PI * at)
            };
            response * (0.54 + 0.46 * (PI * at / 8.0).cos())
        });
        let dc: f64 = terms.iter().sum();
        *row = terms.map(|x| (x * 16384.0 / dc).round() as i16);
        assert!(row.iter().map(|&x| i32::from(x).abs()).sum::<i32>() < 32768);
    }
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("filter.rs"),
        format!("{table:?}"),
    )
    .unwrap();
}
