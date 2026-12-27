//! IEEE half-precision floats, kept as their bits because Rust's `f16` is not stable yet.
#[cfg(feature = "chatterbox")]
use crate::simd::F32x4;

/// Rounds to the nearest half, ties to even; overflows to infinity.
pub(crate) fn from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let mantissa = bits & 0x7f_ffff;
    let exponent = (bits >> 23 & 0xff) as i32 - 127 + 15;
    let round = |value: u32, shift: u32| {
        let (kept, rest, tie) = (value >> shift, value & ((1 << shift) - 1), 1 << (shift - 1));
        // A carry out of the mantissa moves into the exponent, which is exactly right.
        (kept + u32::from(rest > tie || (rest == tie && kept & 1 == 1))) as u16
    };
    let magnitude = match exponent {
        143 => 0x7c00 | if mantissa != 0 { 0x200 } else { 0 },
        31.. => 0x7c00,
        1.. => round((exponent as u32) << 23 | mantissa, 13),
        -10..=0 => round(mantissa | 0x80_0000, (14 - exponent) as u32),
        _ => 0,
    };
    sign | magnitude
}

/// Rounds a row.
#[cfg(feature = "chatterbox")]
pub(crate) fn from_singles(x: &[f32], out: &mut [u16]) {
    assert_eq!(x.len(), out.len());
    let ((x, x_rest), (out, out_rest)) = (x.as_chunks::<4>(), out.as_chunks_mut::<4>());
    x.iter().zip(out).for_each(|(x, out)| *out = F32x4::load(x).to_half());
    x_rest.iter().zip(out_rest).for_each(|(x, out)| *out = from_f32(*x));
}

/// The exact values of a row.
#[cfg(feature = "chatterbox")]
pub(crate) fn to_singles(x: &[u16], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    let ((x, x_rest), (out, out_rest)) = (x.as_chunks::<4>(), out.as_chunks_mut::<4>());
    x.iter().zip(out).for_each(|(x, out)| F32x4::from_half(x).store(out));
    let (mut last, mut singles) = ([0; 4], [0.0; 4]);
    last[..x_rest.len()].copy_from_slice(x_rest);
    F32x4::from_half(&last).store(&mut singles);
    out_rest.copy_from_slice(&singles[..x_rest.len()]);
}

/// The exact value of a half.
#[cfg(test)]
pub(crate) fn to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from(half >> 10 & 0x1f), f32::from(half & 0x3ff) / 1024.0);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-14),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mantissa) * 2f32.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::F32x4;

    #[cfg(feature = "chatterbox")]
    #[test]
    fn rows_of_any_length_are_converted() {
        for len in 0..10 {
            let x: Vec<f32> = (0..len).map(|i| i as f32 * 0.5 - 1.0).collect();
            let (mut halves, mut singles) = (vec![0; len], vec![9.0; len]);
            from_singles(&x, &mut halves);
            to_singles(&halves, &mut singles);
            assert_eq!(singles, x);
        }
    }

    #[test]
    fn every_half_survives_a_round_trip() {
        for half in 0..=u16::MAX {
            let value = to_f32(half);
            if !value.is_nan() {
                assert_eq!(from_f32(value), half, "{half:#06x}");
            }
        }
    }

    #[test]
    fn rounds_like_the_hardware() {
        for i in 0..2_000_000u32 {
            let x = f32::from_bits(i.wrapping_mul(2_654_435_761));
            if !x.is_nan() {
                assert_eq!(F32x4::splat(x).to_half(), [from_f32(x); 4], "{x:e}");
            }
        }
    }
}
