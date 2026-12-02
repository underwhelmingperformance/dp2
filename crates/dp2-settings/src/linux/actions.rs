// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The application's actions. Every user request goes through one of them,
//! and `GApplication` exports them on D-Bus, so a test can make the same
//! requests as the window.

use std::rc::{Rc, Weak};

use adw::prelude::*;
use dp2_varlink::{DownloadPolicyInfo, EffectSettings};
use gtk::{gio, glib};

use super::{
    app::Controller,
    dialogs::{Confirmation, cancel_label},
    i18n::gettext,
    pages::{model_size_label, size_label_for},
    window::Page,
};
use crate::{
    command::Command,
    effects::with_parameter,
    models::ModelSize,
    state::{Change, SettingsState},
};

/// Actions whose state or availability follows the daemon.
pub(crate) struct Actions {
    select_effect: gio::SimpleAction,
    select_depth_effect: gio::SimpleAction,
    select_source: gio::SimpleAction,
    check_for_updates: gio::SimpleAction,
}

impl Actions {
    pub(crate) fn install(app: &adw::Application) -> Self {
        let selection = |name| {
            gio::SimpleAction::new_stateful(name, Some(glib::VariantTy::STRING), &"".to_variant())
        };
        let actions = Self {
            select_effect: selection("select-effect"),
            select_depth_effect: selection("select-depth-effect"),
            select_source: selection("select-source"),
            check_for_updates: gio::SimpleAction::new("check-for-updates", None),
        };
        actions.select_depth_effect.set_enabled(false);
        actions.check_for_updates.set_enabled(false);
        for action in [
            &actions.select_effect,
            &actions.select_depth_effect,
            &actions.select_source,
            &actions.check_for_updates,
        ] {
            app.add_action(action);
        }
        actions
    }

    pub(crate) fn update(&self, state: &SettingsState, change: &Change) {
        if *change == Change::Status
            && let Some(status) = state.status()
        {
            let effect = status.active_effect.id.to_variant();
            self.select_effect.set_state(&effect);
            self.select_depth_effect.set_state(&effect);
            self.select_depth_effect
                .set_enabled(status.active_model.is_some());
            self.select_source
                .set_state(&status.source_name.clone().unwrap_or_default().to_variant());
        }
        if *change == Change::Models {
            self.check_for_updates
                .set_enabled(state.models().is_some_and(|models| {
                    models.downloads == DownloadPolicyInfo::Allowed && !models.refreshing
                }));
        }
    }
}

/// Adds a parameterless action that calls `run`.
fn plain(
    app: &adw::Application,
    controller: &Rc<Controller>,
    name: &str,
    run: fn(&Rc<Controller>),
) {
    let action = gio::SimpleAction::new(name, None);
    connect_plain(&action, controller, run);
    app.add_action(&action);
}

fn connect_plain(
    action: &gio::SimpleAction,
    controller: &Rc<Controller>,
    run: fn(&Rc<Controller>),
) {
    let weak = Rc::downgrade(controller);
    action.connect_activate(move |_, _| {
        if let Some(controller) = weak.upgrade() {
            run(&controller);
        }
    });
}

/// Adds an action with a parameter of type `T` that calls `run`.
fn with<T: glib::variant::FromVariant + glib::variant::StaticVariantType + 'static>(
    action: &gio::SimpleAction,
    controller: &Rc<Controller>,
    run: fn(&Rc<Controller>, T),
) {
    let weak = Rc::downgrade(controller);
    action.connect_activate(move |_, parameter| {
        let (Some(controller), Some(value)) = (weak.upgrade(), parameter.and_then(T::from_variant))
        else {
            return;
        };
        run(&controller, value);
    });
}

fn add<T: glib::variant::FromVariant + glib::variant::StaticVariantType + 'static>(
    app: &adw::Application,
    controller: &Rc<Controller>,
    name: &str,
    run: fn(&Rc<Controller>, T),
) {
    let action = gio::SimpleAction::new(name, Some(&T::static_variant_type()));
    with(&action, controller, run);
    app.add_action(&action);
}

/// Connects every action to `controller`.
pub(crate) fn connect(app: &adw::Application, controller: &Rc<Controller>) {
    for action in [
        &controller.actions.select_effect,
        &controller.actions.select_depth_effect,
    ] {
        with(action, controller, |controller, id: String| {
            controller.send(Command::SetEffect(EffectSettings {
                id,
                depth_map: None,
                parameters: None,
            }));
        });
    }
    with(
        &controller.actions.select_source,
        controller,
        |controller, name: String| {
            controller.send(Command::SetSource(name));
        },
    );
    add(
        app,
        controller,
        "set-effect-parameter",
        set_effect_parameter,
    );
    add(
        app,
        controller,
        "import-video",
        |controller, path: String| {
            controller.send(Command::ImportVideo(path.into()));
        },
    );
    add(app, controller, "download-model", download_model);
    add(
        app,
        controller,
        "use-size",
        |controller, size: ModelSize| {
            let wanted = controller
                .state
                .borrow()
                .models()
                .and_then(|models| models.size(size).map(|row| row.wanted.clone()));
            if let Some(id) = wanted {
                controller.send(Command::SetModel(id));
            }
        },
    );
    add(app, controller, "cancel-job", |controller, job: u64| {
        controller.send(Command::CancelJob(job));
    });
    add(app, controller, "remove-size", remove_size);
    add(app, controller, "remove-model", |controller, id: String| {
        controller.send(Command::RemoveModel(id));
    });
    add(app, controller, "set-steady-depth", set_steady_depth);
    add(
        app,
        controller,
        "allow-downloads",
        |controller, allowed: bool| {
            controller.send(Command::SetDownloadsAllowed(allowed));
        },
    );
    add(
        app,
        controller,
        "set-motion-compensation",
        |controller, on: bool| {
            controller.send(Command::SetMotionCompensation(on));
        },
    );
    // The Shell extension opens a page through this action. D-Bus activation
    // starts the app without activating it, so the action presents the window.
    add(app, controller, "show-page", |controller, name: String| {
        if let Some(page) = Page::from_name(&name) {
            controller.window.show_page(page);
        }
        controller.window.toplevel.present();
    });
    plain(app, controller, "choose-video", choose_video);
    connect_plain(
        &controller.actions.check_for_updates,
        controller,
        |controller| controller.send(Command::RefreshModels),
    );
    plain(app, controller, "reset-depth", |controller| {
        controller.send(Command::ResetDepth);
    });
    plain(app, controller, "reconnect", |controller| {
        controller.send(Command::Reconnect);
    });
}

/// Actions receive a size as its name, `small` or `base`.
impl glib::variant::StaticVariantType for ModelSize {
    fn static_variant_type() -> std::borrow::Cow<'static, glib::VariantTy> {
        String::static_variant_type()
    }
}

impl glib::variant::FromVariant for ModelSize {
    fn from_variant(variant: &glib::Variant) -> Option<Self> {
        match variant.str()? {
            "small" => Some(Self::Small),
            "base" => Some(Self::Base),
            _ => None,
        }
    }
}

fn set_effect_parameter(controller: &Rc<Controller>, (key, value): (String, String)) {
    let changed = {
        let state = controller.state.borrow();
        let Some(status) = state.status() else {
            return;
        };
        let settings = &status.active_effect;
        state
            .effects()
            .iter()
            .find(|effect| effect.id == settings.id)
            .and_then(|effect| {
                effect
                    .parameters
                    .iter()
                    .find(|parameter| parameter.key == key)
            })
            .and_then(|parameter| with_parameter(settings, parameter, &value))
    };
    if let Some(settings) = changed {
        controller.send(Command::SetEffect(settings));
    }
}

/// Downloads `id`, asking first on a metered connection.
fn download_model(controller: &Rc<Controller>, id: String) {
    if !Controller::metered() {
        controller.send(Command::DownloadModel(id));
        return;
    }
    let size = size_label_for(&controller.state.borrow(), &id).unwrap_or_else(|| id.clone());
    let weak = Rc::downgrade(controller);
    Confirmation {
        heading: gettext("Download on a Metered Connection?"),
        body: gettext("Downloading {model} may use a lot of data.").replace("{model}", &size),
        accept: gettext("Download"),
        appearance: adw::ResponseAppearance::Suggested,
        cancel: cancel_label(),
    }
    .ask(&controller.window.toplevel, move |accepted| {
        if let (true, Some(controller)) = (accepted, weak.upgrade()) {
            controller.send(Command::DownloadModel(id));
        }
    });
}

fn remove_size(controller: &Rc<Controller>, size: ModelSize) {
    let removable = controller
        .state
        .borrow()
        .models()
        .and_then(|models| models.size(size).map(|row| row.removable.clone()))
        .unwrap_or_default();
    if removable.is_empty() {
        return;
    }
    let weak = Rc::downgrade(controller);
    Confirmation {
        heading: gettext("Remove {model}?").replace("{model}", &model_size_label(size)),
        body: gettext("Its downloaded files will be deleted. You can download them again later."),
        accept: gettext("Remove"),
        appearance: adw::ResponseAppearance::Destructive,
        cancel: cancel_label(),
    }
    .ask(&controller.window.toplevel, move |accepted| {
        let (true, Some(controller)) = (accepted, weak.upgrade()) else {
            return;
        };
        for id in removable {
            controller.send(Command::RemoveModel(id));
        }
    });
}

/// Turns Steady Depth on or off for the active size. Turning it back while a
/// switch runs cancels the switch. A switch that needs a download asks first.
fn set_steady_depth(controller: &Rc<Controller>, requested: bool) {
    let Some(models) = controller.state.borrow().models() else {
        return;
    };
    if requested == models.steady.running {
        if let Some(job) = models.steady.job {
            controller.send(Command::CancelJob(job));
        }
        return;
    }
    let Some(target) = models
        .active
        .and_then(|size| models.size(size))
        .and_then(|row| row.file(requested))
        .cloned()
    else {
        return;
    };
    if target.local {
        controller.send(Command::SetModel(target.id));
        return;
    }

    let size = models.active.map_or_default(model_size_label);
    let downloads_off = models.downloads != DownloadPolicyInfo::Allowed;
    let mut body = if requested {
        gettext("This needs the steady version of {model}.")
    } else {
        gettext("This needs the faster version of {model}.")
    }
    .replace("{model}", &size);
    body.push(' ');
    body.push_str(&gettext(
        "The current model keeps running until it has downloaded.",
    ));
    if Controller::metered() {
        body.push(' ');
        body.push_str(&gettext("You are on a metered connection."));
    }
    if downloads_off {
        body.push(' ');
        body.push_str(&gettext("Model downloads are off."));
    }
    let weak: Weak<Controller> = Rc::downgrade(controller);
    Confirmation {
        heading: if requested {
            gettext("Turn On Steady Depth?")
        } else {
            gettext("Turn Off Steady Depth?")
        },
        body,
        accept: if downloads_off {
            gettext("Turn On Downloads")
        } else {
            gettext("Download")
        },
        appearance: adw::ResponseAppearance::Suggested,
        cancel: gettext("Not Now"),
    }
    .ask(&controller.window.toplevel, move |accepted| {
        let Some(controller) = weak.upgrade() else {
            return;
        };
        match (accepted, downloads_off) {
            (true, true) => controller.send(Command::SetDownloadsAllowed(true)),
            (true, false) => controller.send(Command::SetModel(target.id)),
            (false, _) => controller
                .window
                .models
                .render_models(&controller.state.borrow()),
        }
    });
}

fn choose_video(controller: &Rc<Controller>) {
    let filter = gtk::FileFilter::new();
    filter.set_name(Some(&gettext("Videos")));
    filter.add_mime_type("video/*");
    let filters = gio::ListStore::new::<gtk::FileFilter>();
    filters.append(&filter);
    let dialog = gtk::FileDialog::builder()
        .title(gettext("Open Video"))
        .accept_label(gettext("Open"))
        .filters(&filters)
        .default_filter(&filter)
        .modal(true)
        .build();
    let weak = Rc::downgrade(controller);
    dialog.open(
        Some(&controller.window.toplevel),
        None::<&gio::Cancellable>,
        move |result| {
            let (Ok(file), Some(controller)) = (result, weak.upgrade()) else {
                return;
            };
            if let Some(path) = file.path() {
                controller.send(Command::ImportVideo(path));
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use dp2_varlink::JobKindInfo;
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        state::Event,
        testing::{catalogue, job, status},
    };

    #[gtk::test]
    #[ignore = "needs a display; `nix flake check` runs it under Xvfb"]
    fn widgets_follow_action_state_when_attached_and_when_the_daemon_changes() {
        adw::init().expect("libadwaita initialises");
        let app = adw::Application::builder()
            .application_id("uk.org.orangesquash.dp2.Settings.Test")
            .flags(gio::ApplicationFlags::NON_UNIQUE)
            .build();
        app.register(None::<&gio::Cancellable>)
            .expect("a non-unique application registers without a bus");
        let actions = Actions::install(&app);
        let mut state = SettingsState::default();
        let mut active = status();
        active.active_model = Some("s".into());
        actions.update(&state, &Change::Status);
        let change = state.apply(Event::Status(Box::new(active)));
        actions.update(&state, &change);
        let change = state.apply(Event::Models(catalogue(&["s"])));
        actions.update(&state, &change);

        let contents = gtk::Box::new(gtk::Orientation::Vertical, 0);
        let passthrough = gtk::CheckButton::builder()
            .action_name("app.select-effect")
            .action_target(&"passthrough".to_variant())
            .build();
        let depth = gtk::CheckButton::builder()
            .action_name("app.select-depth-effect")
            .action_target(&"depth-map".to_variant())
            .build();
        let check = gtk::Button::builder()
            .action_name("app.check-for-updates")
            .build();
        contents.append(&passthrough);
        contents.append(&depth);
        contents.append(&check);
        let _window = adw::ApplicationWindow::builder()
            .application(&app)
            .content(&contents)
            .build();
        let sensitivity = || {
            (
                passthrough.is_sensitive(),
                depth.is_sensitive(),
                check.is_sensitive(),
            )
        };
        let initial = sensitivity();

        let change = state.apply(Event::Status(Box::new(status())));
        actions.update(&state, &change);
        let mut models = catalogue(&["s"]);
        models
            .jobs
            .push(job(4, JobKindInfo::RefreshModels, "s", None));
        let change = state.apply(Event::Models(models));
        actions.update(&state, &change);

        assert_eq!(
            (initial, sensitivity()),
            ((true, true, true), (true, false, false))
        );
    }
}
