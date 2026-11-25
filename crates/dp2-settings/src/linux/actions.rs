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
use crate::{Command, ModelSize, with_parameter};

/// The actions whose state follows the daemon: the selected effect and the
/// selected source. The radio buttons bound to them show their state.
pub(crate) struct StatefulActions {
    pub(crate) select_effect: gio::SimpleAction,
    pub(crate) select_source: gio::SimpleAction,
}

/// Creates the stateful actions, which the controller updates.
pub(crate) fn install(app: &adw::Application) -> StatefulActions {
    let select_effect = gio::SimpleAction::new_stateful(
        "select-effect",
        Some(glib::VariantTy::STRING),
        &"".to_variant(),
    );
    let select_source = gio::SimpleAction::new_stateful(
        "select-source",
        Some(glib::VariantTy::STRING),
        &"".to_variant(),
    );
    app.add_action(&select_effect);
    app.add_action(&select_source);
    StatefulActions {
        select_effect,
        select_source,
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
    let weak = Rc::downgrade(controller);
    action.connect_activate(move |_, _| {
        if let Some(controller) = weak.upgrade() {
            run(&controller);
        }
    });
    app.add_action(&action);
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
    with(
        &controller.actions.select_effect,
        controller,
        |controller, id: String| {
            controller.send(Command::SetEffect(EffectSettings {
                id,
                depth_map: None,
                parameters: None,
            }));
        },
    );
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
    // The Shell extension opens a page through this action. D-Bus activation
    // starts the app without activating it, so the action presents the window.
    add(app, controller, "show-page", |controller, name: String| {
        if let Some(page) = Page::from_name(&name) {
            controller.window.show_page(page);
        }
        controller.window.toplevel.present();
    });
    plain(app, controller, "choose-video", choose_video);
    plain(app, controller, "check-for-updates", |controller| {
        controller.send(Command::RefreshModels);
    });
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
