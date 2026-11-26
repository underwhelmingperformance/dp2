// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, str::FromStr};

/// A PCI device's address: domain, bus, device and function. Linux writes
/// it as `dddd:bb:dd.f` in hexadecimal, for example `0000:c3:00.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciAddress {
    /// The PCI domain, also called the segment.
    pub domain: u32,
    /// The bus number.
    pub bus: u8,
    /// The device number, below 32.
    pub device: u8,
    /// The function number, below 8.
    pub function: u8,
}

/// A string that is not a PCI address in the form `dddd:bb:dd.f`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0:?} is not a PCI address in the form dddd:bb:dd.f")]
pub struct InvalidPciAddress(pub String);

impl FromStr for PciAddress {
    type Err = InvalidPciAddress;

    /// Parses `dddd:bb:dd.f`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::PciAddress;
    ///
    /// let address: PciAddress = "0000:c3:00.1".parse()?;
    /// assert_eq!(address.function, 1);
    /// # Ok::<(), dp2_core::InvalidPciAddress>(())
    /// ```
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidPciAddress(text.to_owned());
        let (domain, rest) = text.split_once(':').ok_or_else(invalid)?;
        let (bus, rest) = rest.split_once(':').ok_or_else(invalid)?;
        let (device, function) = rest.split_once('.').ok_or_else(invalid)?;
        let field = |digits: &str, width: usize| {
            (digits.len() == width && digits.bytes().all(|byte| byte.is_ascii_hexdigit()))
                .then(|| u32::from_str_radix(digits, 16).ok())
                .flatten()
        };
        let domain = field(domain, 4).ok_or_else(invalid)?;
        let bus = field(bus, 2).and_then(|bus| u8::try_from(bus).ok());
        let device = field(device, 2)
            .filter(|&device| device < 32)
            .and_then(|device| u8::try_from(device).ok());
        let function = field(function, 1)
            .filter(|&function| function < 8)
            .and_then(|function| u8::try_from(function).ok());
        match (bus, device, function) {
            (Some(bus), Some(device), Some(function)) => Ok(Self {
                domain,
                bus,
                device,
                function,
            }),
            _ => Err(invalid()),
        }
    }
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{InvalidPciAddress, PciAddress};

    #[rstest]
    #[case::amd_gpu("0000:c3:00.0", PciAddress { domain: 0, bus: 0xc3, device: 0, function: 0 })]
    #[case::second_function("0000:c2:00.1", PciAddress { domain: 0, bus: 0xc2, device: 0, function: 1 })]
    #[case::other_domain("10de:01:1f.7", PciAddress { domain: 0x10de, bus: 1, device: 0x1f, function: 7 })]
    #[case::upper_case("0000:C3:00.0", PciAddress { domain: 0, bus: 0xc3, device: 0, function: 0 })]
    fn parses_linux_addresses(#[case] text: &str, #[case] expected: PciAddress) {
        assert_eq!(text.parse::<PciAddress>(), Ok(expected));
    }

    #[rstest]
    #[case::empty("")]
    #[case::no_domain("c3:00.0")]
    #[case::no_function("0000:c3:00")]
    #[case::device_too_large("0000:c3:20.0")]
    #[case::function_too_large("0000:c3:00.8")]
    #[case::not_hexadecimal("0000:zz:00.0")]
    #[case::trailing_text("0000:c3:00.0 ")]
    fn rejects_other_text(#[case] text: &str) {
        assert_eq!(
            text.parse::<PciAddress>(),
            Err(InvalidPciAddress(text.to_owned()))
        );
    }

    #[test]
    fn prints_in_the_linux_form() {
        let address = PciAddress {
            domain: 0,
            bus: 0xc3,
            device: 0,
            function: 1,
        };

        assert_eq!(address.to_string(), "0000:c3:00.1");
    }
}
