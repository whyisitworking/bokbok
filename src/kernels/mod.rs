//! The numeric building blocks of the model, each with the exact arithmetic the reference needs.
//!
//! Convolutions and linear layers (convolutions with one tap) do nearly all the work. They come in four
//! flavours behind one interface, [`Conv`]:
//!
//! | Weights | Runs on | Used for |
//! |---|---|---|
//! | [`ConvWeights`] | any CPU (NEON micro-kernel) | everything by default |
//! | [`ConvWeights`] | Apple's matrix unit, through Accelerate | everything on Apple devices |
//! | [`HalfWeights`] | ARMv8.2 half precision | the vocoder, in the faster modes |
//! | [`Int8Weights`] | ARMv8.6 int8 matrix multiply | the text model, in the fastest mode |

#[cfg(target_vendor = "apple")]
mod accelerate;
#[cfg_attr(feature = "chatterbox", allow(dead_code))] // until Chatterbox Nano is complete
mod activation;
mod attention;
#[cfg(feature = "chatterbox")]
#[allow(dead_code)] // until Chatterbox Nano is complete
mod columns;
mod conv;
mod conv_f32;
mod conv_half;
#[cfg(feature = "chatterbox")]
#[allow(dead_code)] // until Chatterbox Nano is complete
mod fourier;
pub(crate) mod half;
#[cfg(feature = "chatterbox")]
#[allow(dead_code)] // until Chatterbox Nano is complete
mod int8;
mod linear_i8;
mod lstm;
#[cfg(feature = "chatterbox")]
#[allow(dead_code)] // until Chatterbox Nano is complete
mod matmul_half;
mod moments;
mod norm;
#[cfg(feature = "chatterbox")]
mod softmax_half;

pub(crate) use activation::{activate, activate_to_half, gelu, leaky_relu, Activation, Affine};
#[cfg(feature = "chatterbox")]
#[allow(unused_imports)]
pub(crate) use activation::{elu, gelu_exact, mish, silu};
pub(crate) use attention::attend;
#[cfg(feature = "chatterbox")]
pub(crate) use columns::{Cell, COLUMN};
pub(crate) use conv::{Conv, Residual, Scale};
pub(crate) use conv_f32::ConvWeights;
pub(crate) use conv_half::HalfWeights;
pub(crate) use linear_i8::{Int8Linear, Int8Weights};
pub(crate) use lstm::{sigmoid, BiLstm};
pub(crate) use moments::Moments;
pub(crate) use norm::layer_norm;
#[cfg(feature = "chatterbox")]
#[allow(unused_imports)]
pub(crate) use {
    fourier::FourierConv,
    int8::{Int8Matrix, OwnInt8Matrix},
    matmul_half::{multiply_halves, HalfMatrix},
    softmax_half::softmax_to_halves,
};

/// Whether convolutions run on Apple's matrix unit. `BB_ACCELERATE=0` turns it off, to test the NEON path.
pub(crate) fn uses_accelerate() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    cfg!(target_vendor = "apple") && *ENABLED.get_or_init(|| std::env::var("BB_ACCELERATE").as_deref() != Ok("0"))
}

/// `matrix * vector + bias`, with one row of `matrix` per output.
pub(crate) fn matvec(matrix: &[f32], bias: &[f32], vector: &[f32]) -> Vec<f32> {
    assert_eq!(matrix.len(), bias.len() * vector.len());
    let rows = matrix.chunks_exact(vector.len());
    rows.zip(bias).map(|(row, b)| row.iter().zip(vector).fold(0.0, |sum, (w, x)| sum + w * x) + b).collect()
}
