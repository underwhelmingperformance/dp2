// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use adw::prelude::*;
use gtk::gio;

use super::i18n::gettext;

/// A question that the user confirms or cancels.
pub(crate) struct Confirmation {
    pub(crate) heading: String,
    pub(crate) body: String,
    pub(crate) accept: String,
    pub(crate) appearance: adw::ResponseAppearance,
    pub(crate) cancel: String,
}

impl Confirmation {
    /// Asks the question over `parent`, then calls `answered` with whether
    /// the user accepted.
    pub(crate) fn ask(self, parent: &impl IsA<gtk::Widget>, answered: impl FnOnce(bool) + 'static) {
        let dialog = adw::AlertDialog::new(Some(&self.heading), Some(&self.body));
        dialog.add_responses(&[("cancel", &self.cancel), ("accept", &self.accept)]);
        dialog.set_response_appearance("accept", self.appearance);
        dialog.set_default_response(Some("accept"));
        dialog.set_close_response("cancel");
        dialog.choose(Some(parent), None::<&gio::Cancellable>, move |response| {
            answered(response == "accept");
        });
    }
}

/// The label of the button that cancels a confirmation.
pub(crate) fn cancel_label() -> String {
    gettext("Cancel")
}
