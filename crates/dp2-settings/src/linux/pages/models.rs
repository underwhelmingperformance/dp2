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
use crate::{
    linux::i18n::gettext,
    models::{ModelSize, SizeState},
    state::{Change, SettingsState},
};

/// The Models page: the model sizes, Steady Depth and the download settings.
pub(crate) struct ModelsPage {
    pub(crate) root: gtk::Box,
    banner: adw::Banner,
    sizes: Vec<SizeRowView>,
    steady: gtk::Switch,
    steady_row: adw::ActionRow,
    motion: adw::SwitchRow,
    downloads: adw::SwitchRow,
    updates: adw::ActionRow,
    /// Set while the page copies the daemon's values into its widgets, so
    /// the widgets' signals do not send them back.
    updating: Cell<bool>,
}

/// The Steady Depth row, with `switch` at its end.
fn steady_row(switch: &gtk::Switch) -> adw::ActionRow {
    let row = adw::ActionRow::builder()
        .title(gettext("Steady Depth"))
        .subtitle(gettext(
            "Smoother on video. About a quarter slower and uses twice the graphics memory.",
        ))
        .activatable_widget(switch)
        .build();
    row.add_suffix(switch);
    row
}

/// The switch for motion compensation.
fn motion_row() -> adw::SwitchRow {
    adw::SwitchRow::builder()
        .title(gettext("Follow Movement"))
        .subtitle(gettext(
            "Moves depth along with the picture between two depth estimates. Needs a graphics card.",
        ))
        .build()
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
        let steady_row = steady_row(&steady);
        models.add(&steady_row);
        let motion = motion_row();
        models.add(&motion);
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
            motion,
            downloads,
            updates,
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
        let app_for_motion = app.clone();
        view.motion.connect_active_notify(move |row| {
            if page.upgrade().is_some_and(|page| !page.updating.get()) {
                app_for_motion.activate_action(
                    "set-motion-compensation",
                    Some(&row.is_active().to_variant()),
                );
            }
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
        self.updating.set(true);
        let motion = state.motion_compensation();
        self.motion.set_active(motion.unwrap_or_default());
        self.motion.set_sensitive(motion.is_some());
        self.updating.set(false);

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

        self.updating.set(false);
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use adw::{gio, prelude::*};
    use dp2_varlink::{DownloadPolicyInfo, JobKindInfo};
    use gtk::glib;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::ModelsPage;
    use crate::{
        linux::actions::Actions,
        state::{Change, Event, SettingsState},
        testing::{catalogue, job, status},
    };

    /// What the page shows, as text that a failed assertion prints in full.
    #[derive(Debug, PartialEq)]
    struct Shown {
        banner: Option<String>,
        banner_button: Option<String>,
        sizes: Vec<(String, Vec<String>)>,
        steady: Steady,
        downloads: Downloads,
    }

    /// The Steady Depth switch. The knob shows the request and the track
    /// shows the running model.
    #[derive(Debug, PartialEq)]
    struct Steady {
        requested: bool,
        running: bool,
        sensitive: bool,
    }

    #[derive(Debug, PartialEq)]
    struct Downloads {
        allowed: bool,
        switch_sensitive: bool,
        can_check: bool,
    }

    fn describe(widget: &gtk::Widget) -> String {
        let disabled = if widget.is_sensitive() {
            ""
        } else {
            " (disabled)"
        };
        if let Some(button) = widget.downcast_ref::<gtk::Button>() {
            let face = button
                .label()
                .or_else(|| button.icon_name())
                .unwrap_or_default();
            let target = button
                .action_target_value()
                .map_or_default(|value| value.print(false).to_string());
            let action = button.action_name().unwrap_or_default();
            return format!("button {face} {action}({target}){disabled}");
        }
        if let Some(label) = widget.downcast_ref::<gtk::Label>() {
            return format!("label {}{disabled}", label.label());
        }
        format!("{}{disabled}", widget.type_().name())
    }

    #[gtk::test]
    #[ignore = "needs a display; `nix flake check` runs it under Xvfb"]
    fn the_first_model_shows_preparation_after_download() {
        let (page, _, _window, _actions) = page();
        let mut state = SettingsState::default();
        let mut models = catalogue(&["s-stream4"]);
        models
            .jobs
            .push(job(1, JobKindInfo::DownloadModel, "s-stream4", None));
        state.apply(Event::Models(models));

        page.render_models(&state);

        let tooltips: Vec<_> = page.sizes[0]
            .suffix
            .borrow()
            .iter()
            .filter_map(gtk::Widget::tooltip_text)
            .map(|text| text.to_string())
            .collect();
        assert_eq!(tooltips, ["Preparing depth model", "Cancel"]);
    }

    fn shown(page: &ModelsPage, window: &adw::ApplicationWindow) -> Shown {
        let revealed = page.banner.is_revealed();
        Shown {
            banner: revealed.then(|| page.banner.title().to_string()),
            // libadwaita hides the button when its label is empty.
            banner_button: page
                .banner
                .button_label()
                .filter(|label| revealed && !label.is_empty())
                .map(|label| label.to_string()),
            sizes: page
                .sizes
                .iter()
                .map(|view| {
                    (
                        view.row.title().to_string(),
                        view.suffix.borrow().iter().map(describe).collect(),
                    )
                })
                .collect(),
            steady: Steady {
                requested: page.steady.is_active(),
                running: page.steady.state(),
                sensitive: page.steady_row.is_sensitive(),
            },
            downloads: Downloads {
                allowed: page.downloads.is_active(),
                switch_sensitive: page.downloads.is_sensitive(),
                can_check: window
                    .application()
                    .expect("the window has an application")
                    .is_action_enabled("check-for-updates"),
            },
        }
    }

    /// A page in a window of an application that has the page's actions,
    /// as in the settings application, and that records the parameters of
    /// `set-steady-depth`.
    fn page() -> (
        Rc<ModelsPage>,
        Rc<RefCell<Vec<bool>>>,
        adw::ApplicationWindow,
        Actions,
    ) {
        adw::init().expect("libadwaita initialises");
        let app = adw::Application::builder()
            .application_id("uk.org.orangesquash.dp2.Settings.Test")
            .flags(gio::ApplicationFlags::NON_UNIQUE)
            .build();
        app.register(None::<&gio::Cancellable>)
            .expect("a non-unique application registers without a bus");
        for (name, parameter) in [
            ("download-model", Some(glib::VariantTy::STRING)),
            ("cancel-job", Some(glib::VariantTy::UINT64)),
            ("use-size", Some(glib::VariantTy::STRING)),
            ("remove-size", Some(glib::VariantTy::STRING)),
            ("allow-downloads", Some(glib::VariantTy::BOOLEAN)),
            ("set-motion-compensation", Some(glib::VariantTy::BOOLEAN)),
        ] {
            app.add_action(&gio::SimpleAction::new(name, parameter));
        }
        let requests = Rc::new(RefCell::new(Vec::new()));
        let action = gio::SimpleAction::new("set-steady-depth", Some(glib::VariantTy::BOOLEAN));
        let recorded = Rc::clone(&requests);
        action.connect_activate(move |_, parameter| {
            recorded
                .borrow_mut()
                .extend(parameter.and_then(glib::Variant::get::<bool>));
        });
        app.add_action(&action);
        let actions = Actions::install(&app);
        let page = ModelsPage::new(&app);
        let window = adw::ApplicationWindow::builder()
            .application(&app)
            .content(&page.root)
            .build();
        (page, requests, window, actions)
    }

    /// The daemon runs `active`, only `local` models are downloaded, and
    /// downloads follow `downloads`.
    fn state(active: &str, local: &[&str], downloads: DownloadPolicyInfo) -> SettingsState {
        let mut state = SettingsState::default();
        let mut snapshot = status();
        snapshot.active_model = Some(active.into());
        state.apply(Event::Status(Box::new(snapshot)));
        let mut models = catalogue(local);
        models.downloads = downloads;
        state.apply(Event::Models(models));
        state
    }

    #[rstest]
    #[case::allowed(DownloadPolicyInfo::Allowed, None, None)]
    #[case::off(
        DownloadPolicyInfo::Off,
        Some("Model downloads are off"),
        Some("Turn On")
    )]
    #[case::locked(
        DownloadPolicyInfo::Locked,
        Some("An administrator has turned off model downloads"),
        None
    )]
    #[gtk::test]
    #[ignore = "needs a display; `nix flake check` runs it under Xvfb"]
    fn the_page_shows_the_models_and_the_download_policy(
        #[case] downloads: DownloadPolicyInfo,
        #[case] banner: Option<&str>,
        #[case] banner_button: Option<&str>,
    ) {
        let (page, requests, window, actions) = page();
        let allowed = downloads == DownloadPolicyInfo::Allowed;

        let state = state("s-stream4", &["s-stream4"], downloads);
        actions.update(&state, &Change::Models);
        page.render_models(&state);

        assert_eq!(
            (shown(&page, &window), requests.borrow().clone()),
            (
                Shown {
                    banner: banner.map(str::to_owned),
                    banner_button: banner_button.map(str::to_owned),
                    sizes: vec![
                        ("Small".into(), vec!["label In Use".into()]),
                        (
                            "Base".into(),
                            vec![if allowed {
                                "button Download app.download-model('b-stream4')".to_owned()
                            } else {
                                "button Download () (disabled)".to_owned()
                            }]
                        ),
                    ],
                    steady: Steady {
                        requested: true,
                        running: true,
                        sensitive: true,
                    },
                    downloads: Downloads {
                        allowed,
                        switch_sensitive: downloads != DownloadPolicyInfo::Locked,
                        can_check: allowed,
                    },
                },
                Vec::new()
            )
        );
    }

    #[gtk::test]
    #[ignore = "needs a display; `nix flake check` runs it under Xvfb"]
    fn flipping_steady_depth_asks_for_it_and_the_track_follows_the_daemon() {
        let (page, requests, _window, _actions) = page();
        page.render_models(&state(
            "s",
            &["s", "s-stream4"],
            DownloadPolicyInfo::Allowed,
        ));

        page.steady.set_active(true);
        let flipped = (page.steady.is_active(), page.steady.state());
        let mut switching = state("s", &["s", "s-stream4"], DownloadPolicyInfo::Allowed);
        let mut models = catalogue(&["s", "s-stream4"]);
        models
            .jobs
            .push(job(4, JobKindInfo::SelectModel, "s-stream4", None));
        switching.apply(Event::Models(models));
        page.render_models(&switching);
        let while_switching = (page.steady.is_active(), page.steady.state());

        assert_eq!(
            (flipped, while_switching, requests.borrow().clone()),
            ((true, false), (true, false), vec![true])
        );
    }
}
