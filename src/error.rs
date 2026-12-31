//! What can go wrong.
use std::fmt;
use std::path::{Path, PathBuf};

/// Why something failed.
///
/// An app can act on the named cases, such as a voice that does not exist. The rest is for a developer to read.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be read or written.
    #[non_exhaustive]
    File {
        /// The file.
        path: PathBuf,
        /// What the system said.
        source: std::io::Error,
    },
    /// A file is not what it should be: damaged, or of another kind.
    #[non_exhaustive]
    InvalidFile {
        /// The file.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
    /// The model has no voice of this name, or a mix is wrong, see [`Voices::voice`](crate::Voices::voice).
    UnknownVoice(String),
    /// A speed outside the range that was allowed.
    InvalidSpeed(f32),
    /// Speech longer than one synthesis can make, see [`MAX_FRAMES`](crate::MAX_FRAMES). Only for those who
    /// cut text into chunks themselves; a [`BokbokTts`](crate::BokbokTts) splits it further.
    TooLong,
    /// A recording from which no voice can be made. Here is why, such as that it is too short.
    UnusableRecording(String),
    /// The accelerator that was asked for cannot do the work, and the CPU was not allowed to take over. Here is why.
    Accelerator(String),
    /// This CPU lacks something that the model needs. Here is what, such as half-precision arithmetic.
    UnsupportedCpu(&'static str),
    /// Anything else, as a message.
    Other(String),
}

/// A result with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// An error with this message.
    pub fn new(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }

    /// The kind of error, as a `BB_ERROR_*` of `bokbok.h`.
    pub(crate) fn kind(&self) -> i32 {
        match self {
            Self::Other(_) | Self::UnsupportedCpu(_) => 1,
            Self::File { .. } => 2,
            Self::InvalidFile { .. } => 3,
            Self::UnknownVoice(_) => 4,
            Self::InvalidSpeed(_) => 5,
            Self::TooLong => 6,
            Self::UnusableRecording(_) => 7,
            Self::Accelerator(_) => 8,
        }
    }

    /// Blames a file for an error found while reading its contents.
    pub(crate) fn in_file(self, path: &Path) -> Self {
        match self {
            Self::Other(reason) => Self::InvalidFile { path: path.to_owned(), reason },
            named => named,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File { path, source } => write!(f, "{}: {source}", path.display()),
            Self::InvalidFile { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::UnknownVoice(mix) if mix.contains([':', '+']) => {
                write!(f, "{mix:?} should look like \"a+b\", or like \"a:70+b:30\" with numbers from 0.001 to 1000")
            }
            Self::UnknownVoice(name) => write!(f, "no voice {name:?}"),
            Self::InvalidSpeed(speed) => write!(f, "speed {speed} is out of range"),
            Self::TooLong => f.write_str("speech too long for one call: split the text into shorter chunks"),
            Self::UnsupportedCpu(what) => write!(f, "this CPU has no {what}, which the model needs"),
            Self::Accelerator(message) | Self::UnusableRecording(message) | Self::Other(message) => {
                f.write_str(message)
            }
        }
    }
}

// Without a `source`, since the message already includes it.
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
