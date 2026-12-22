//! Matrix products on Apple's matrix unit, through Accelerate's BLAS.
//!
//! One core multiplies several times faster there than NEON can (575-840 against about 63 billion
//! multiply-adds per second on an M5, for the text model's layers), so on Apple devices every convolution and
//! the attention go this way. A convolution is one matrix product per tap over a shifted input; the zero halos
//! make the shifted rows readable as they are.
use super::conv::{Conv, Residual};
use super::conv_f32::ConvWeights;
use crate::tensor::{Tensor, PAD};

/// A row-major matrix inside a larger buffer: rows start `stride` apart.
#[derive(Clone, Copy)]
pub(super) struct Matrix<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub columns: usize,
    pub stride: usize,
    pub transposed: bool,
}

impl<'a> Matrix<'a> {
    pub fn new(data: &'a [f32], rows: usize, columns: usize, stride: usize) -> Self {
        assert_fits(data.len(), rows, columns, stride);
        Self { data, rows, columns, stride, transposed: false }
    }

    pub fn transposed(self) -> Self {
        Self { transposed: !self.transposed, ..self }
    }

    /// Rows and columns after transposition.
    fn shape(&self) -> (usize, usize) {
        if self.transposed {
            (self.columns, self.rows)
        } else {
            (self.rows, self.columns)
        }
    }
}

fn assert_fits(data: usize, rows: usize, columns: usize, stride: usize) {
    assert!(rows > 0 && columns > 0 && columns <= stride && (rows - 1) * stride + columns <= data, "matrix bounds");
}

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    // The interface Apple has maintained since macOS 13.3 and iOS 16.4.
    #[link_name = "cblas_sgemm$NEWLAPACK"]
    fn cblas_sgemm(
        order: i32,
        transpose_a: i32,
        transpose_b: i32,
        rows: i32,
        columns: i32,
        inner: i32,
        alpha: f32,
        a: *const f32,
        stride_a: i32,
        b: *const f32,
        stride_b: i32,
        beta: f32,
        c: *mut f32,
        stride_c: i32,
    );
}

/// `out = a * b + keep * out`, where `out`'s rows start `stride` apart.
pub(super) fn multiply(a: Matrix, b: Matrix, keep: f32, out: &mut [f32], stride: usize) {
    const ROW_MAJOR: i32 = 101;
    let transpose = |m: &Matrix| if m.transposed { 112 } else { 111 };
    let int = |n: usize| i32::try_from(n).expect("matrix dimension");
    let ((rows, inner), (inner_b, columns)) = (a.shape(), b.shape());
    assert_eq!(inner, inner_b, "matrix shapes");
    assert_fits(out.len(), rows, columns, stride);
    // SAFETY: all three matrices were checked to lie inside their slices, and `out` is exclusive.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            transpose(&a),
            transpose(&b),
            int(rows),
            int(columns),
            int(inner),
            1.0,
            a.data.as_ptr(),
            int(a.stride),
            b.data.as_ptr(),
            int(b.stride),
            keep,
            out.as_mut_ptr(),
            int(stride),
        );
    }
}

/// Runs `conv` with its weights given as `[tap][out][in]`.
pub(super) fn convolve(conv: &Conv<ConvWeights>, row_major: &[f32], x: &Tensor, y: &mut Tensor) {
    let w = &conv.weights;
    let (len, stride) = (y.len(), y.stride());
    if len == 0 {
        return;
    }
    assert!(
        conv.pad <= PAD && len + (w.taps - 1) * conv.dilation <= x.len() + PAD + conv.pad,
        "convolution leaves the halo"
    );
    for (o, row) in y.rows_mut().enumerate() {
        let bias = w.bias.map_or(0.0, |bias| bias[o]);
        match conv.epilogue.residual {
            Residual::None => row.fill(bias),
            Residual::InPlace => row.iter_mut().for_each(|y| *y += bias),
            Residual::Add(residual) => row.iter_mut().zip(residual.row(o)).for_each(|(y, r)| *y = r + bias),
        }
    }
    for (tap, weights) in row_major.chunks_exact(w.out_channels * w.in_channels).enumerate() {
        let input = &x.storage()[PAD + tap * conv.dilation - conv.pad..];
        multiply(
            Matrix::new(weights, w.out_channels, w.in_channels, w.in_channels),
            Matrix::new(input, w.in_channels, len, x.stride()),
            1.0,
            &mut y.storage_mut()[PAD..],
            stride,
        );
    }
    y.rows_mut().for_each(|row| conv.epilogue.scale.apply(row));
}
