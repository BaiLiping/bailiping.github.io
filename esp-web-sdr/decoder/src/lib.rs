//! One receive-only NR synchronization and broadcast search per C5 snapshot.
//! The caller owns all scratch storage and the modem has released the IQ bank.
#![cfg_attr(target_os = "none", no_std)]
use core::{mem, slice};
use nrwave::phy::{
    fft::root,
    math::{clamp16, rotate},
    pbch::{DmrsPosition, Spacing},
    search::Search,
};
use nrwave::radio::Sample;

#[cfg(target_os = "none")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" {
        fn abort() -> !;
    }
    // SAFETY: ESP-IDF provides abort() for fatal errors.
    unsafe { abort() }
}

const INPUT: usize = 16_380;
const L: usize = 16;
const OUTPUT: usize = (INPUT - L) * 96 / 125 + 1;
static TAPS: [[i16; L]; 96] = include!(concat!(env!("OUT_DIR"), "/filter.rs"));
const _: () = assert!(size_of::<Sample>() == 4 && cfg!(target_endian = "little"));

#[repr(C, align(16))]
pub struct Work {
    search: Search,
}

#[no_mangle]
pub extern "C" fn nr_work_size() -> usize {
    mem::size_of::<Work>()
}

/// Interpret the C5's two signed 10-bit fields. Its Q convention is reversed.
fn fields(word: u32) -> (i32, i32) {
    let signed = |x: u32| (((x & 1023) ^ 512) as i32) - 512;
    (signed(word), -signed(word >> 10))
}

/// Remove DC, mix at the requested offset and reuse the raw snapshot as IQ16.
fn translate(words: &mut [u32], hz: i32) {
    let (mut i_sum, mut q_sum) = (0, 0);
    for &w in words.iter() {
        let (i, q) = fields(w);
        i_sum += i;
        q_sum += q;
    }
    let i_dc = i_sum * 16 / INPUT as i32;
    let q_dc = q_sum * 16 / INPUT as i32;
    let step = (-(i64::from(hz) << 32) / 10_000_000) as u32;
    let mut phase = 0_u32;
    for w in words {
        let (i, q) = fields(*w);
        let x = Sample::new((i * 16 - i_dc) as i16, (q * 16 - q_dc) as i16);
        let y = rotate(x, root((phase >> 23) as i32));
        phase = phase.wrapping_add(step);
        *w = u32::from(y.re as u16) | (u32::from(y.im as u16) << 16);
    }
}

// The input window for output j starts at floor(j * 125 / 96) >= j.
// The reduction can therefore reuse the released snapshot bank safely.
fn resample(input: &mut [Sample]) {
    let (mut start, mut phase) = (0, 0);
    for j in 0..OUTPUT {
        let mut i = 8192i32;
        let mut q = 8192i32;
        for (x, &tap) in input[start..start + L].iter().zip(TAPS[phase].iter()) {
            i += i32::from(x.re) * i32::from(tap);
            q += i32::from(x.im) * i32::from(tap);
        }
        input[j] = Sample::new(clamp16(i >> 14), clamp16(q >> 14));
        phase += 125;
        start += phase / 96;
        phase %= 96;
    }
}

/// # Safety
/// Caller provides an exclusive 16-byte aligned, initially zeroed workspace of
/// nr_work_size bytes. Work contains only integers and integer arrays. The 16,380
/// writable u32 IQ words and 12 result words must be separate, aligned regions.
#[no_mangle]
pub unsafe extern "C" fn nr_decode(
    work: *mut Work,
    iq: *mut u32,
    len: usize,
    hz: i32,
    result: *mut i32,
) -> i32 {
    if work.is_null()
        || iq.is_null()
        || result.is_null()
        || !work.is_aligned()
        || !iq.is_aligned()
        || !result.is_aligned()
        || len != INPUT
        || !(-3_000_000..=3_000_000).contains(&hz)
    {
        return -1;
    }
    // SAFETY: bounded by the fixed buffer sizes above and exclusive per call.
    let ws = unsafe { &mut *work };
    translate(unsafe { slice::from_raw_parts_mut(iq, len) }, hz);
    // SAFETY: translate has replaced all IQ words with little-endian i16 pairs.
    let recording = unsafe { slice::from_raw_parts_mut(iq.cast::<Sample>(), len) };
    resample(recording);
    ws.search.prepare(0);
    for phase in 0..4 {
        if let Some(cell) = ws.search.in_recording(&recording[phase..OUTPUT]) {
            let b = cell.broadcast;
            let m = b.mib;
            let fields = [
                i32::from(cell.pci.get()),
                i32::from(b.frame),
                i32::from(cell.ssb_index),
                i32::from(cell.quality),
                cell.frequency_offset_hz,
                if m.common_spacing == Spacing::Khz15 {
                    15
                } else {
                    30
                },
                i32::from(m.ssb_subcarrier_offset),
                i32::from(m.sib1_config >> 4),
                i32::from(m.sib1_config & 15),
                if m.dmrs_position == DmrsPosition::Symbol2 {
                    2
                } else {
                    3
                },
                i32::from(m.barred),
                i32::from(m.reselection_allowed),
            ];
            unsafe { core::ptr::copy_nonoverlapping(fields.as_ptr(), result, fields.len()) };
            return 1;
        }
    }
    0
}

include!("pilots.rs");
