// Browser-only extension of the local C5 adapter. Called only after nr_decode
// passes the PBCH CRC, before its in-place 7.68 MS/s scratch buffer is wiped.
// It leaves the board firmware and the original decoder ABI unchanged.
mod web_pilots {
    use super::{Sample, Work, OUTPUT};
    use nrwave::phy::{fft, ssb, CP, CP_LONG, EARLY, FFT_SIZE, FRAME, SAMPLE_RATE_HZ};
    use std::{f64::consts::TAU, slice};

    /// # Safety
    /// The caller supplies the same workspace and recording as nr_decode,
    /// followed by a separate writable buffer for 144 groups of four floats.
    #[no_mangle]
    pub unsafe extern "C" fn nr_pilots(
        work: *mut Work,
        data: *const Sample,
        out: *mut f32,
    ) -> usize {
        if work.is_null()
            || data.is_null()
            || out.is_null()
            || !work.is_aligned()
            || !data.is_aligned()
            || !out.is_aligned()
        {
            return 0;
        }
        let work = unsafe { &mut *work };
        let recording = unsafe { slice::from_raw_parts(data, OUTPUT) };
        let out = unsafe { slice::from_raw_parts_mut(out, 4 * ssb::PILOTS) };

        // Recover timing with the same four sample phases as the paired C5
        // decoder. A snapshot is shorter than a half frame, so only one of
        // the two candidate symbol starts can be inside it.
        let Some((phase, cell)) = (0..4).find_map(|p| {
            work.search
                .in_recording(&recording[p..])
                .map(|cell| (p, cell))
        }) else {
            return 0;
        };
        let sym = ssb::STARTS[cell.ssb_index as usize];
        let first = sym * FFT_SIZE + (sym + 1) * CP + (sym / 7 + 1) * (CP_LONG - CP);
        let mut start = cell.frame_start + first as i32;
        let pos = ssb::Position {
            index: cell.ssb_index,
            second_half: start < 0,
        };
        if pos.second_half {
            start += (FRAME / 2) as i32;
        }
        if start < EARLY as i32 {
            return 0;
        }
        let base = phase + start as usize - EARLY;
        let step = FFT_SIZE + CP;
        if base + 3 * step + FFT_SIZE > recording.len() {
            return 0;
        }

        let mut reference = ssb::pilots(cell.pci, pos);
        let mut n = 0;
        for l in 1..=3 {
            let mut symbol = fft::Symbol::ZERO;
            for j in 0..FFT_SIZE {
                let t = l * step + j;
                let x = recording[base + t];
                let a = -TAU * f64::from(cell.frequency_offset_hz) * t as f64
                    / f64::from(SAMPLE_RATE_HZ);
                let (s, c) = a.sin_cos();
                let (i, q) = (f64::from(x.re), f64::from(x.im));
                symbol.0[j] = Sample::new(
                    (i * c - q * s).round() as i16,
                    (i * s + q * c).round() as i16,
                );
            }
            let scale = (1_u32 << fft::forward(&mut symbol, FFT_SIZE)) as f64;
            for k in ssb::broadcast_runs(l).into_iter().flatten() {
                if k % 4 != cell.pci.get() as usize % 4 {
                    continue;
                }
                let Some((pr, pi)) = reference.next() else {
                    return 0;
                };
                let bin = k as i32 - 120;
                let y = symbol.0[bin.rem_euclid(FFT_SIZE as i32) as usize];
                // H = Y / X on measured pilot tones only. Undo the known
                // early FFT timing shift and use a unit-magnitude reference.
                let a = TAU * f64::from(bin) * EARLY as f64 / FFT_SIZE as f64;
                let (s, c) = a.sin_cos();
                let (re, im) = (f64::from(y.re), f64::from(y.im));
                let gain = scale * std::f64::consts::FRAC_1_SQRT_2;
                let i = gain * (re * f64::from(pr) + im * f64::from(pi));
                let q = gain * (im * f64::from(pr) - re * f64::from(pi));
                out[4 * n..4 * n + 4].copy_from_slice(&[
                    l as f32,
                    k as f32,
                    (i * c - q * s) as f32,
                    (i * s + q * c) as f32,
                ]);
                n += 1;
            }
        }
        n
    }
}
