// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use adw::prelude::*;
use dp2_varlink::DownloadPolicyInfo;
use gtk::glib;

use super::{model_size_detail, model_size_label, size_row::size_target, size_row_suffix};
use crate::{Change, ModelSize, SettingsState, SizeState, linux::i18n::gettext};

/// The Models page: the model sizes, Steady Depth and the download settings.
pub(crate) struct ModelsPage {
    pub(crate) root: gtk::Box,
    banner: adw::Banner,
    sizes: Vec<SizeRowView>,
    steady: gtk::Switch,
    steady_row: adw::ActionRow,
    downloads: adw::SwitchRow,
    updates: adw::ActionRow,
    check: gtk::Button,
    /// Set while the page copies the daemon's values into its widgets, so
    /// the widgets' signals do not send them back.
    updating: Cell<bool>,
}

/// The row of one size, with the widgets that its state adds.
struct SizeRowView {
    size: ModelSize,
    row: adw::ActionRow,
    suffix: RefCell<Vec<gtk::Widget>>,
}

impl ModelsPage {
    pub(crate) fn new(app: &adw::Application) -> Rc<Self> {
        let banner = adw::Banner::builder()
            .title(gettext("Model downloads are off"))
            .button_label(gettext("Turn On"))
            .build();
        let app_for_banner = app.clone();
        banner.connect_button_clicked(move |_| {
            app_for_banner.activate_action("allow-downloads", Some(&true.to_variant()));
        });

        let page = adw::PreferencesPage::new();
        let models = adw::PreferencesGroup::builder()
            .title(gettext("Depth Models"))
            .description(gettext(
                "Larger models show more detail but process fewer frames per second.",
            ))
            .build();
        let sizes = ModelSize::ALL
            .into_iter()
            .map(|size| {
                let row = adw::ActionRow::builder()
                    .title(model_size_label(size))
                    .subtitle(model_size_detail(size))
                    .build();
                models.add(&row);
                SizeRowView {
                    size,
                    row,
                    suffix: RefCell::new(Vec::new()),
                }
            })
            .collect();
        let steady = gtk::Switch::builder().valign(gtk::Align::Center).build();
        let steady_row = adw::ActionRow::builder()
            .title(gettext("Steady Depth"))
            .subtitle(gettext(
                "Smoother on video. About a third slower and uses twice the graphics memory.",
            ))
            .activatable_widget(&steady)
            .build();
        steady_row.add_suffix(&steady);
        models.add(&steady_row);
        page.add(&models);

        let downloads_group = adw::PreferencesGroup::builder()
            .title(gettext("Downloads"))
            .build();
        let downloads = adw::SwitchRow::builder()
            .title(gettext("Allow Model Downloads"))
            .subtitle(gettext("Download depth models from Hugging Face"))
            .build();
        let check = gtk::Button::builder()
            .label(gettext("Check Now"))
            .valign(gtk::Align::Center)
            .action_name("app.check-for-updates")
            .build();
        let updates = adw::ActionRow::builder()
            .title(gettext("Model Updates"))
            .build();
        updates.add_suffix(&check);
        downloads_group.add(&downloads);
        downloads_group.add(&updates);
        page.add(&downloads_group);

        let root = gtk::Box::builder()
            .orientation(gtk::Orientation::Vertical)
            .build();
        root.append(&banner);
        root.append(&page);

        let view = Rc::new(Self {
            root,
            banner,
            sizes,
            steady,
            steady_row,
            downloads,
            updates,
            check,
            updating: Cell::new(false),
        });

        let page = Rc::downgrade(&view);
        let app_for_steady = app.clone();
        view.steady.connect_state_set(move |_, requested| {
            if page.upgrade().is_some_and(|page| !page.updating.get()) {
                app_for_steady.activate_action("set-steady-depth", Some(&requested.to_variant()));
            }
            // The track follows the running model, which the daemon reports.
            glib::Propagation::Stop
        });
        let page = Rc::downgrade(&view);
        let app_for_downloads = app.clone();
        view.downloads.connect_active_notify(move |row| {
            if page.upgrade().is_some_and(|page| !page.updating.get()) {
                app_for_downloads
                    .activate_action("allow-downloads", Some(&row.is_active().to_variant()));
            }
        });
        view
    }

    pub(crate) fn render(&self, state: &SettingsState, change: &Change) {
        match change {
            Change::Connection | Change::Status | Change::Models => self.render_models(state),
            Change::Sources | Change::Preview(_) | Change::Failed(_) => {}
        }
    }

    /// Copies the daemon's models into the page. Calling it again after the
    /// user declines a Steady Depth change turns the knob back.
    pub(crate) fn render_models(&self, state: &SettingsState) {
        let Some(models) = state.models() else {
            return;
        };
        self.updating.set(true);

        self.banner
            .set_revealed(models.downloads != DownloadPolicyInfo::Allowed);
        match models.downloads {
            DownloadPolicyInfo::Locked => {
                self.banner
                    .set_title(&gettext("An administrator has turned off model downloads"));
                self.banner.set_button_label(None);
            }
            DownloadPolicyInfo::Off | DownloadPolicyInfo::Allowed => {
                self.banner.set_title(&gettext("Model downloads are off"));
                self.banner.set_button_label(Some(&gettext("Turn On")));
            }
        }

        for view in &self.sizes {
            for widget in view.suffix.take() {
                view.row.remove(&widget);
            }
            let Some(row) = models.size(view.size) else {
                view.row.set_visible(false);
                continue;
            };
            view.row.set_visible(true);
            let mut widgets = size_row_suffix(row, &models);
            let busy = matches!(row.state, SizeState::Busy { .. });
            if !row.removable.is_empty() && row.state != SizeState::InUse && !busy {
                let remove = gtk::Button::builder()
                    .icon_name("user-trash-symbolic")
                    .tooltip_text(gettext("Remove"))
                    .valign(gtk::Align::Center)
                    .action_name("app.remove-size")
                    .action_target(&size_target(view.size).to_variant())
                    .css_classes(["flat"])
                    .build();
                widgets.push(remove.upcast());
            }
            for widget in &widgets {
                view.row.add_suffix(widget);
            }
            view.suffix.replace(widgets);
        }

        self.steady.set_active(models.steady.requested);
        self.steady.set_state(models.steady.running);
        self.steady_row.set_sensitive(models.active.is_some());

        self.downloads
            .set_active(models.downloads == DownloadPolicyInfo::Allowed);
        self.downloads
            .set_sensitive(models.downloads != DownloadPolicyInfo::Locked);

        let allowed = models.downloads == DownloadPolicyInfo::Allowed;
        self.updates.set_subtitle(&if models.refreshing {
            gettext("Checking…")
        } else if allowed {
            gettext("Checks the downloaded models for newer versions.")
        } else {
            gettext("Model downloads are off")
        });
        self.check.set_sensitive(allowed && !models.refreshing);

        self.updating.set(false);
    }
}
