// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

pub(crate) use gettextrs::gettext;
use gettextrs::{bind_textdomain_codeset, bindtextdomain, textdomain};
use tracing::warn;

/// The gettext domain of the app's translations.
const DOMAIN: &str = "dp2-settings";

/// The directory with the compiled translations. The package build sets it;
/// a build without it uses the system's directory.
const LOCALE_DIR: &str = match option_env!("DP2_SETTINGS_LOCALE_DIR") {
    Some(dir) => dir,
    None => "/usr/share/locale",
};

/// Selects the app's translations. GTK selects the user's locale when it
/// initialises.
pub(crate) fn init() {
    if let Err(err) = bindtextdomain(DOMAIN, LOCALE_DIR) {
        warn!(error = %err, dir = LOCALE_DIR, "could not find the translations");
    }
    if let Err(err) = bind_textdomain_codeset(DOMAIN, "UTF-8") {
        warn!(error = %err, "could not select UTF-8 for the translations");
    }
    if let Err(err) = textdomain(DOMAIN) {
        warn!(error = %err, "could not select the translations");
    }
}
