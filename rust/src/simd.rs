//! Two small vector types, [`F32x4`] and [`F64x2`]: NEON on aarch64, plain arrays elsewhere.
//!
//! They let vectorised maths read like maths, without `unsafe`. The array version fuses multiply-adds like the
//! NEON one, so both give nearly the same results; without hardware support for that it is slow, which is fine
//! for emulators and tests.

pub(crate) use lanes::{F32x4, F64x2};

/// Replaces each element of `row` by a function of it: `wide` on groups of four, `single` on the remainder.
#[inline(always)]
pub(crate) fn map_in_place(row: &mut [f32], wide: impl Fn(F32x4) -> F32x4, single: impl Fn(f32) -> f32) {
    let (groups, rest) = row.as_chunks_mut::<4>();
    for group in groups {
        wide(F32x4::load(group)).store(group);
    }
    for x in rest {
        *x = single(*x);
    }
}

/// Like [`map_in_place`], from one row to another of the same length.
#[inline(always)]
pub(crate) fn map(input: &[f32], output: &mut [f32], wide: impl Fn(F32x4) -> F32x4, single: impl Fn(f32) -> f32) {
    assert_eq!(input.len(), output.len());
    let ((inputs, in_rest), (outputs, out_rest)) = (input.as_chunks::<4>(), output.as_chunks_mut::<4>());
    for (x, y) in inputs.iter().zip(outputs) {
        wide(F32x4::load(x)).store(y);
    }
    for (x, y) in in_rest.iter().zip(out_rest) {
        *y = single(*x);
    }
}

#[cfg(target_arch = "aarch64")]
mod lanes {
    use std::arch::aarch64::*;
    use std::ops::{Add, Div, Mul, Sub};

    /// Runs NEON register operations, which `std` marks unsafe because a CPU might lack them.
    macro_rules! neon {
        ($($body:tt)+) => {
            // SAFETY: NEON is part of the aarch64 baseline, and these operations touch no memory.
            unsafe { $($body)+ }
        };
    }

    #[derive(Clone, Copy)]
    pub(crate) struct F32x4(float32x4_t);
    #[derive(Clone, Copy)]
    pub(crate) struct F64x2(float64x2_t);
    #[derive(Clone, Copy)]
    pub(crate) struct Mask32(uint32x4_t);
    #[derive(Clone, Copy)]
    pub(crate) struct Mask64(uint64x2_t);

    macro_rules! operators {
        ($($vector:ident: $trait:ident::$method:ident = $intrinsic:ident;)+) => {$(
            impl $trait for $vector {
                type Output = Self;
                #[inline(always)]
                fn $method(self, rhs: Self) -> Self {
                    Self(neon!($intrinsic(self.0, rhs.0)))
                }
            }
        )+};
    }
    operators! {
        F32x4: Add::add = vaddq_f32;
        F32x4: Sub::sub = vsubq_f32;
        F32x4: Mul::mul = vmulq_f32;
        F32x4: Div::div = vdivq_f32;
        F64x2: Add::add = vaddq_f64;
        F64x2: Mul::mul = vmulq_f64;
    }

    impl F32x4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            Self(neon!(vdupq_n_f32(x)))
        }

        #[inline(always)]
        pub fn load(x: &[f32; 4]) -> Self {
            // SAFETY: reads the four floats behind the reference.
            Self(unsafe { vld1q_f32(x.as_ptr()) })
        }

        #[inline(always)]
        pub fn store(self, out: &mut [f32; 4]) {
            // SAFETY: writes the four floats behind the reference.
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
        }

        /// The lanes as IEEE half-precision bits, rounded to nearest even.
        #[inline(always)]
        pub fn to_half(self) -> [u16; 4] {
            let half: uint16x4_t;
            // The intrinsic needs the unstable `f16` type; the instruction is baseline ARMv8.
            // SAFETY: a register-to-register conversion without side effects.
            unsafe {
                std::arch::asm!("fcvtn {h:v}.4h, {s:v}.4s", h = lateout(vreg) half, s = in(vreg) self.0,
                                options(pure, nomem, nostack));
            }
            let mut bits = [0; 4];
            // SAFETY: writes the four halves of `bits`.
            unsafe { vst1_u16(bits.as_mut_ptr(), half) };
            bits
        }

        /// `self + a * b`, rounded once.
        #[inline(always)]
        pub fn add_mul(self, a: Self, b: Self) -> Self {
            Self(neon!(vfmaq_f32(self.0, a.0, b.0)))
        }

        /// `self - a * b`, rounded once.
        #[inline(always)]
        pub fn sub_mul(self, a: Self, b: Self) -> Self {
            Self(neon!(vfmsq_f32(self.0, a.0, b.0)))
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self(neon!(vabsq_f32(self.0)))
        }

        /// To the nearest integer, ties to even.
        #[inline(always)]
        pub fn round(self) -> Self {
            Self(neon!(vrndnq_f32(self.0)))
        }

        #[inline(always)]
        pub fn clamp(self, lo: f32, hi: f32) -> Self {
            Self(neon!(vminq_f32(vmaxq_f32(self.0, vdupq_n_f32(lo)), vdupq_n_f32(hi))))
        }

        #[inline(always)]
        pub fn less_than(self, b: Self) -> Mask32 {
            Mask32(neon!(vcltq_f32(self.0, b.0)))
        }

        /// Whether bit `bit` of each lane, an integer, is set.
        #[inline(always)]
        pub fn has_bit(self, bit: u32) -> Mask32 {
            Mask32(neon!(vtstq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(self.0)), vdupq_n_u32(1 << bit))))
        }

        /// 2 to the power of each lane, an integer.
        #[inline(always)]
        pub fn exp2_of_integer(self) -> Self {
            neon! {
                let exponent = vaddq_s32(vcvtq_s32_f32(self.0), vdupq_n_s32(127));
                Self(vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent)))
            }
        }

        #[inline(always)]
        pub fn negate_where(self, mask: Mask32) -> Self {
            neon! {
                let sign = vandq_u32(mask.0, vdupq_n_u32(1 << 31));
                Self(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(self.0), sign)))
            }
        }

        /// The magnitude of `self` with the sign of `sign`.
        #[inline(always)]
        pub fn copysign(self, sign: Self) -> Self {
            Self(neon!(vbslq_f32(vdupq_n_u32(1 << 31), sign.0, self.0)))
        }

        #[inline(always)]
        pub fn sum(self) -> f32 {
            neon!(vaddvq_f32(self.0))
        }

        #[inline(always)]
        pub fn widen(self) -> [F64x2; 2] {
            neon!([F64x2(vcvt_f64_f32(vget_low_f32(self.0))), F64x2(vcvt_high_f64_f32(self.0))])
        }

        #[inline(always)]
        pub fn narrow([lo, hi]: [F64x2; 2]) -> Self {
            Self(neon!(vcombine_f32(vcvt_f32_f64(lo.0), vcvt_f32_f64(hi.0))))
        }
    }

    impl Mask32 {
        #[inline(always)]
        pub fn select(self, yes: F32x4, no: F32x4) -> F32x4 {
            F32x4(neon!(vbslq_f32(self.0, yes.0, no.0)))
        }
    }

    impl F64x2 {
        #[inline(always)]
        pub fn splat(x: f64) -> Self {
            Self(neon!(vdupq_n_f64(x)))
        }

        #[inline(always)]
        pub fn add_mul(self, a: Self, b: Self) -> Self {
            Self(neon!(vfmaq_f64(self.0, a.0, b.0)))
        }

        #[inline(always)]
        pub fn sub_mul(self, a: Self, b: Self) -> Self {
            Self(neon!(vfmsq_f64(self.0, a.0, b.0)))
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            Self(neon!(vrndnq_f64(self.0)))
        }

        #[inline(always)]
        pub fn has_bit(self, bit: u32) -> Mask64 {
            Mask64(neon!(vtstq_u64(vreinterpretq_u64_s64(vcvtq_s64_f64(self.0)), vdupq_n_u64(1 << bit))))
        }

        #[inline(always)]
        pub fn negate_where(self, mask: Mask64) -> Self {
            neon! {
                let sign = vandq_u64(mask.0, vdupq_n_u64(1 << 63));
                Self(vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(self.0), sign)))
            }
        }

        #[inline(always)]
        pub fn sum(self) -> f64 {
            neon!(vaddvq_f64(self.0))
        }
    }

    impl Mask64 {
        #[inline(always)]
        pub fn select(self, yes: F64x2, no: F64x2) -> F64x2 {
            F64x2(neon!(vbslq_f64(self.0, yes.0, no.0)))
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod lanes {
    use std::array::from_fn;
    use std::ops::{Add, Div, Mul, Sub};

    #[derive(Clone, Copy)]
    pub(crate) struct F32x4([f32; 4]);
    #[derive(Clone, Copy)]
    pub(crate) struct F64x2([f64; 2]);
    #[derive(Clone, Copy)]
    pub(crate) struct Mask32([bool; 4]);
    #[derive(Clone, Copy)]
    pub(crate) struct Mask64([bool; 2]);

    macro_rules! operators {
        ($($vector:ident: $trait:ident::$method:ident;)+) => {$(
            impl $trait for $vector {
                type Output = Self;
                #[inline(always)]
                fn $method(self, rhs: Self) -> Self {
                    Self(from_fn(|i| self.0[i].$method(rhs.0[i])))
                }
            }
        )+};
    }
    operators! {
        F32x4: Add::add;
        F32x4: Sub::sub;
        F32x4: Mul::mul;
        F32x4: Div::div;
        F64x2: Add::add;
        F64x2: Mul::mul;
    }

    impl F32x4 {
        pub fn splat(x: f32) -> Self {
            Self([x; 4])
        }
        pub fn load(x: &[f32; 4]) -> Self {
            Self(*x)
        }
        pub fn store(self, out: &mut [f32; 4]) {
            *out = self.0;
        }
        pub fn to_half(self) -> [u16; 4] {
            self.0.map(crate::kernels::half::from_f32)
        }
        pub fn add_mul(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| a.0[i].mul_add(b.0[i], self.0[i])))
        }
        pub fn sub_mul(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| (-a.0[i]).mul_add(b.0[i], self.0[i])))
        }
        pub fn abs(self) -> Self {
            Self(self.0.map(f32::abs))
        }
        pub fn round(self) -> Self {
            Self(self.0.map(f32::round_ties_even))
        }
        pub fn clamp(self, lo: f32, hi: f32) -> Self {
            Self(self.0.map(|x| x.clamp(lo, hi)))
        }
        pub fn less_than(self, b: Self) -> Mask32 {
            Mask32(from_fn(|i| self.0[i] < b.0[i]))
        }
        pub fn has_bit(self, bit: u32) -> Mask32 {
            Mask32(self.0.map(|x| (x as i32) & (1 << bit) != 0))
        }
        pub fn exp2_of_integer(self) -> Self {
            Self(self.0.map(|x| f32::from_bits(((x as i32 + 127) << 23) as u32)))
        }
        pub fn negate_where(self, mask: Mask32) -> Self {
            Self(from_fn(|i| if mask.0[i] { -self.0[i] } else { self.0[i] }))
        }
        pub fn copysign(self, sign: Self) -> Self {
            Self(from_fn(|i| self.0[i].copysign(sign.0[i])))
        }
        pub fn sum(self) -> f32 {
            (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
        }
        pub fn widen(self) -> [F64x2; 2] {
            let [a, b, c, d] = self.0.map(f64::from);
            [F64x2([a, b]), F64x2([c, d])]
        }
        pub fn narrow([lo, hi]: [F64x2; 2]) -> Self {
            Self([lo.0[0], lo.0[1], hi.0[0], hi.0[1]].map(|x| x as f32))
        }
    }

    impl Mask32 {
        pub fn select(self, yes: F32x4, no: F32x4) -> F32x4 {
            F32x4(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
        }
    }

    impl F64x2 {
        pub fn splat(x: f64) -> Self {
            Self([x; 2])
        }
        pub fn add_mul(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| a.0[i].mul_add(b.0[i], self.0[i])))
        }
        pub fn sub_mul(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| (-a.0[i]).mul_add(b.0[i], self.0[i])))
        }
        pub fn round(self) -> Self {
            Self(self.0.map(f64::round_ties_even))
        }
        pub fn has_bit(self, bit: u32) -> Mask64 {
            Mask64(self.0.map(|x| (x as i64) & (1 << bit) != 0))
        }
        pub fn negate_where(self, mask: Mask64) -> Self {
            Self(from_fn(|i| if mask.0[i] { -self.0[i] } else { self.0[i] }))
        }
        pub fn sum(self) -> f64 {
            self.0[0] + self.0[1]
        }
    }

    impl Mask64 {
        pub fn select(self, yes: F64x2, no: F64x2) -> F64x2 {
            F64x2(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
        }
    }
}
