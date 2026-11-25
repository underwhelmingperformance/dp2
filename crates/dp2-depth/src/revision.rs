// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// The SHA-256 digest of a file. It is written as 64 lowercase hexadecimal
/// digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256Digest([u8; 32]);

/// Text that is not 64 hexadecimal digits.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("'{0}' is not a SHA-256 digest of 64 hexadecimal digits")]
pub struct InvalidDigest(pub String);

impl Sha256Digest {
    /// Wraps the 32 bytes of a digest.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::Sha256Digest;
    ///
    /// assert_eq!(Sha256Digest::new([0xab; 32]).to_string(), "ab".repeat(32));
    /// ```
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl From<[u8; 32]> for Sha256Digest {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

/// Parses 64 hexadecimal digits in either case.
///
/// # Errors
///
/// Returns [`InvalidDigest`] for anything else.
///
/// # Examples
///
/// ```
/// use dp2_depth::{InvalidDigest, Sha256Digest};
///
/// assert_eq!("AB".repeat(32).parse(), Ok(Sha256Digest::new([0xab; 32])));
/// assert_eq!(
///     "ab".parse::<Sha256Digest>(),
///     Err(InvalidDigest("ab".into()))
/// );
/// ```
impl FromStr for Sha256Digest {
    type Err = InvalidDigest;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidDigest(raw.into());
        if raw.len() != 64 || !raw.is_ascii() {
            return Err(invalid());
        }
        let (pairs, _) = raw.as_bytes().as_chunks::<2>();
        let mut bytes = [0_u8; 32];
        for (byte, pair) in bytes.iter_mut().zip(pairs) {
            let pair = std::str::from_utf8(pair).map_err(|_| invalid())?;
            *byte = u8::from_str_radix(pair, 16).map_err(|_| invalid())?;
        }
        Ok(Self(bytes))
    }
}

impl TryFrom<String> for Sha256Digest {
    type Error = InvalidDigest;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        raw.parse()
    }
}

impl From<Sha256Digest> for String {
    fn from(digest: Sha256Digest) -> Self {
        digest.to_string()
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256Digest({self})")
    }
}

/// A git commit, written as hexadecimal digits.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Commit(String);

/// Text that is not a commit of hexadecimal digits.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("'{0}' is not a commit of hexadecimal digits")]
pub struct InvalidCommit(pub String);

impl Commit {
    /// Returns the commit as text.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::Commit;
    ///
    /// let commit: Commit = "c0ffee".parse()?;
    /// assert_eq!(commit.as_str(), "c0ffee");
    /// # Ok::<(), dp2_depth::InvalidCommit>(())
    /// ```
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Parses a non-empty run of hexadecimal digits.
///
/// # Errors
///
/// Returns [`InvalidCommit`] for anything else.
///
/// # Examples
///
/// ```
/// use dp2_depth::{Commit, InvalidCommit};
///
/// assert!("feb41e6".parse::<Commit>().is_ok());
/// assert_eq!("main".parse::<Commit>(), Err(InvalidCommit("main".into())));
/// ```
impl FromStr for Commit {
    type Err = InvalidCommit;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(InvalidCommit(raw.into()));
        }
        Ok(Self(raw.to_owned()))
    }
}

impl TryFrom<String> for Commit {
    type Error = InvalidCommit;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        raw.parse()
    }
}

impl From<Commit> for String {
    fn from(commit: Commit) -> Self {
        commit.0
    }
}

impl fmt::Display for Commit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
