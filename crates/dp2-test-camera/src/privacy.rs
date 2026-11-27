// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! A privacy shutter like the Framework Laptop Webcam Module (2nd Gen)'s.
//! When the shutter closes, the camera stops sending frames for about a
//! second, then its controller sends a placeholder image at about 9.6 frames
//! per second until the shutter opens again.

use std::num::NonZeroU32;

/// How long a closing shutter stops the frames, in seconds.
const STALL_SECONDS: u32 = 1;

/// How many placeholder frames the camera sends each second.
const PLACEHOLDER_FPS: f64 = 9.6;

/// Decides on each tick of the camera's frame timer whether the camera sends
/// a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shutter {
    ticks_per_second: NonZeroU32,
    state: State,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Open,
    /// Closed, and sending nothing for this many more ticks.
    Stalled(u32),
    /// Closed, and sending a placeholder. Each tick adds to the credit, and
    /// a tick sends a frame once the credit reaches one frame.
    Placeholder {
        credit: f64,
    },
}

impl Shutter {
    /// An open shutter on a camera whose timer ticks `ticks_per_second` times
    /// a second.
    pub(crate) const fn new(ticks_per_second: NonZeroU32) -> Self {
        Self {
            ticks_per_second,
            state: State::Open,
        }
    }

    /// Closes the shutter if it is open, and opens it otherwise.
    pub(crate) const fn toggle(&mut self) {
        self.state = match self.state {
            State::Open => State::Stalled(self.ticks_per_second.get() * STALL_SECONDS),
            State::Stalled(_) | State::Placeholder { .. } => State::Open,
        };
    }

    /// Whether the shutter is closed.
    pub(crate) const fn is_closed(&self) -> bool {
        !matches!(self.state, State::Open)
    }

    /// Advances by one timer tick and returns whether the camera sends a
    /// frame on it.
    pub(crate) fn tick(&mut self) -> bool {
        match &mut self.state {
            State::Open => true,
            State::Stalled(remaining) if *remaining > 1 => {
                *remaining -= 1;
                false
            }
            State::Stalled(_) => {
                self.state = State::Placeholder { credit: 0.0 };
                false
            }
            State::Placeholder { credit } => {
                *credit += PLACEHOLDER_FPS / f64::from(self.ticks_per_second.get());
                if *credit < 1.0 {
                    return false;
                }
                *credit -= 1.0;
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// The frames that `shutter` sends on each of `ticks` timer ticks,
    /// counted in groups of `group` ticks.
    fn frames_per_group(shutter: &mut Shutter, ticks: usize, group: usize) -> Vec<usize> {
        (0..ticks / group)
            .map(|_| (0..group).filter(|_| shutter.tick()).count())
            .collect()
    }

    #[test]
    fn a_closed_shutter_stalls_for_a_second_then_sends_a_slower_placeholder() {
        let fps = NonZeroU32::new(30).expect("30 is not zero");
        let mut shutter = Shutter::new(fps);

        let open = (shutter.is_closed(), frames_per_group(&mut shutter, 30, 30));
        shutter.toggle();
        let is_closed = shutter.is_closed();
        let closed = frames_per_group(&mut shutter, 330, 30);
        shutter.toggle();
        let reopened = (shutter.is_closed(), frames_per_group(&mut shutter, 30, 30));

        // 9.6 frames per second: 96 frames in the ten seconds after the stall.
        let placeholder: usize = closed[1..].iter().sum();
        assert_eq!(
            (open, is_closed, closed[0], placeholder, reopened),
            ((false, vec![30]), true, 0, 96, (false, vec![30]))
        );
    }
}
