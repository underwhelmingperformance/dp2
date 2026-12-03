// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use adw::prelude::*;
use dp2_varlink::{DownloadPolicyInfo, JobStageInfo};

use crate::{
    linux::i18n::gettext,
    models::{ModelSize, ModelsView, SizeRow, SizeState},
    state::SettingsState,
};

/// The name of `size`.
pub(crate) fn model_size_label(size: ModelSize) -> String {
    match size {
        ModelSize::Small => gettext("Small"),
        ModelSize::Base => gettext("Base"),
    }
}

/// The name of the size that model `id` belongs to.
pub(crate) fn size_label_for(state: &SettingsState, id: &str) -> Option<String> {
    let models = state.models()?;
    models
        .sizes
        .iter()
        .find(|row| row.files.iter().any(|file| file.id == id))
        .map(|row| model_size_label(row.size))
}

/// What distinguishes `size`.
pub(crate) fn model_size_detail(size: ModelSize) -> String {
    match size {
        ModelSize::Small => gettext("Fastest"),
        ModelSize::Base => gettext("More detail, slower"),
    }
}

/// The size's name as an action target.
pub(crate) const fn size_target(size: ModelSize) -> &'static str {
    match size {
        ModelSize::Small => "small",
        ModelSize::Base => "base",
    }
}

/// The widgets at the end of a size's row: what the user can do with the
/// size now, or how its job is getting on.
pub(crate) fn size_row_suffix(row: &SizeRow, models: &ModelsView) -> Vec<gtk::Widget> {
    let downloads_allowed = models.downloads == DownloadPolicyInfo::Allowed;
    let mut widgets: Vec<gtk::Widget> = Vec::new();
    match &row.state {
        SizeState::Remote | SizeState::Failed { .. } => {
            if let SizeState::Failed { message } = &row.state {
                let label = gtk::Label::builder()
                    .label(gettext("Download failed"))
                    .css_classes(["error"])
                    .build();
                if let Some(message) = message {
                    label.set_tooltip_text(Some(message));
                }
                widgets.push(label.upcast());
            }
            let label = match row.state {
                SizeState::Failed { .. } => gettext("Resume"),
                _ => gettext("Download"),
            };
            let button = gtk::Button::builder()
                .label(label)
                .valign(gtk::Align::Center)
                .css_classes(["suggested-action"])
                .build();
            // GTK sets an actionable widget's sensitivity from its action's
            // enabled state when the widget joins a window, so `sensitive`
            // cannot turn the button off while it has the action.
            if downloads_allowed {
                button.set_action_name(Some("app.download-model"));
                button.set_action_target_value(Some(&row.wanted.to_variant()));
            } else {
                button.set_sensitive(false);
            }
            widgets.push(button.upcast());
        }
        SizeState::Busy {
            job,
            stage,
            received,
            total,
        } => {
            if *stage == Some(JobStageInfo::Downloading) {
                let progress = gtk::ProgressBar::builder()
                    .valign(gtk::Align::Center)
                    .width_request(120)
                    .build();
                match (received, total) {
                    (Some(received), Some(total)) if *total > 0 => {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "a progress bar shows a fraction, and the loss is far below a pixel"
                        )]
                        progress.set_fraction(*received as f64 / *total as f64);
                    }
                    _ => progress.pulse(),
                }
                progress.set_tooltip_text(Some(&gettext("Downloading")));
                widgets.push(progress.upcast());
            } else {
                let label = match stage {
                    Some(JobStageInfo::Preparing) => gettext("Preparing depth model"),
                    Some(JobStageInfo::Optimising) => gettext("Optimising depth model"),
                    Some(JobStageInfo::Downloading) | None => gettext("Queued"),
                };
                if stage.is_some() {
                    let spinner = adw::Spinner::builder().valign(gtk::Align::Center).build();
                    spinner.set_tooltip_text(Some(&label));
                    widgets.push(spinner.upcast());
                }
                widgets.push(gtk::Label::new(Some(&label)).upcast());
            }
            let cancel_label = if *stage == Some(JobStageInfo::Downloading) {
                gettext("Cancel download")
            } else {
                gettext("Cancel")
            };
            let cancel = gtk::Button::builder()
                .icon_name("process-stop-symbolic")
                .tooltip_text(cancel_label)
                .valign(gtk::Align::Center)
                .action_name("app.cancel-job")
                .action_target(&job.to_variant())
                .css_classes(["flat"])
                .build();
            widgets.push(cancel.upcast());
        }
        SizeState::Local => {
            let button = gtk::Button::builder()
                .label(gettext("Use"))
                .valign(gtk::Align::Center)
                .action_name("app.use-size")
                .action_target(&size_target(row.size).to_variant())
                .build();
            widgets.push(button.upcast());
        }
        SizeState::InUse => {
            let label = gtk::Label::builder()
                .label(gettext("In Use"))
                .css_classes(["dim-label"])
                .build();
            widgets.push(label.upcast());
        }
    }
    widgets
}
