//! The crate's one error type. Every failure is something to report rather than handle, so it is a message.
use std::fmt;

/// What went wrong, for a developer to read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

/// A result with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// An error with this message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kitten: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// Returns an [`Error`] with a formatted message from the current function unless the condition holds.
macro_rules! check {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {
            return Err($crate::error::Error::new(format!($($message)+)));
        }
    };
}
pub(crate) use check;
