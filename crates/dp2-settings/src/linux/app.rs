// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{cell::RefCell, rc::Rc};

use adw::prelude::*;
use dp2_core::PreviewStage;
use dp2_varlink::INTERFACE_NAME;
use gtk::{gio, glib};
use tracing::{error, warn};
use tracing_subscriber::EnvFilter;

use super::{actions, bridge::Bridge, i18n, window::SettingsWindow};
use crate::{
    command::Command,
    state::{Event, SettingsState},
};

/// The application's id, which is also its D-Bus name.
const APP_ID: &str = "uk.org.orangesquash.dp2.Settings";

/// Runs the settings application until its window closes.
///
/// # Examples
///
/// ```no_run
/// let _status = dp2_settings::run();
/// ```
#[must_use]
pub fn run() -> glib::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();
    i18n::init();
    let app = adw::Application::builder().application_id(APP_ID).build();
    let controller: Rc<RefCell<Option<Rc<Controller>>>> = Rc::default();
    let started = Rc::clone(&controller);
    app.connect_startup(move |app| {
        started.replace(Controller::start(app));
    });
    app.connect_activate(move |_| {
        if let Some(controller) = controller.borrow().as_ref() {
            controller.window.toplevel.present();
        }
    });
    app.run()
}

/// Connects the window, the actions and the bridge to the daemon.
pub(crate) struct Controller {
    pub(crate) bridge: Bridge,
    pub(crate) state: RefCell<SettingsState>,
    pub(crate) window: SettingsWindow,
    pub(crate) actions: actions::Actions,
    /// The previews that the bridge was last asked to follow.
    watched: RefCell<(bool, bool)>,
}

impl Controller {
    fn start(app: &adw::Application) -> Option<Rc<Self>> {
        let socket = glib::user_runtime_dir().join(INTERFACE_NAME);
        let (events, receiver) = async_channel::unbounded();
        let bridge = match Bridge::start(socket, events) {
            Ok(bridge) => bridge,
            Err(err) => {
                error!(error = %err, "could not start the connection to the daemon");
                app.quit();
                return None;
            }
        };
        let window = SettingsWindow::new(app);
        let actions = actions::Actions::install(app);
        let controller = Rc::new(Self {
            bridge,
            state: RefCell::new(SettingsState::default()),
            window,
            actions,
            watched: RefCell::new((false, false)),
        });
        actions::connect(app, &controller);

        let weak = Rc::downgrade(&controller);
        controller
            .window
            .views
            .connect_visible_child_name_notify(move |_| {
                if let Some(controller) = weak.upgrade() {
                    controller.follow_previews();
                }
            });
        let weak = Rc::downgrade(&controller);
        controller.window.toplevel.connect_visible_notify(move |_| {
            if let Some(controller) = weak.upgrade() {
                controller.follow_previews();
            }
        });

        let weak = Rc::downgrade(&controller);
        glib::spawn_future_local(async move {
            while let Ok(event) = receiver.recv().await {
                let Some(controller) = weak.upgrade() else {
                    break;
                };
                controller.handle(event);
            }
        });
        Some(controller)
    }

    fn handle(&self, event: Event) {
        match &event {
            Event::PreviewStream { stage, stream } => {
                if self.window.page().and_then(super::window::Page::preview) != Some(*stage)
                    || !self.window.toplevel.is_visible()
                {
                    return;
                }
                let stage = *stage;
                let view = self.window.preview(stage);
                view.stop_stream();
                if let Some(stream) = stream {
                    let bridge = self.bridge.clone();
                    let on_failure = move || bridge.send(Command::PreviewStreamFailed { stage });
                    if let Err(error) = view.show_stream(*stream, on_failure) {
                        warn!(%error, ?stage, "opening the preview stream failed, using bytes");
                        self.bridge.send(Command::PreviewStreamFailed { stage });
                    }
                }
            }
            Event::Lost => {
                self.window.preview(PreviewStage::Input).stop_stream();
                self.window.preview(PreviewStage::Output).stop_stream();
            }
            _ => {}
        }
        let change = self.state.borrow_mut().apply(event);
        let state = self.state.borrow();
        self.actions.update(&state, &change);
        self.window.render(&state, &change);
    }

    /// Follows the preview of the visible page while the window is visible,
    /// and no other preview, so the input stays open only while the user
    /// looks at it.
    fn follow_previews(&self) {
        let shown = self
            .window
            .toplevel
            .is_visible()
            .then(|| self.window.page().and_then(super::window::Page::preview))
            .flatten();
        let wanted = (
            shown == Some(PreviewStage::Input),
            shown == Some(PreviewStage::Output),
        );
        let previous = self.watched.replace(wanted);
        if previous.0 != wanted.0 {
            if !wanted.0 {
                self.window.preview(PreviewStage::Input).stop_stream();
            }
            self.bridge.send(Command::WatchPreview {
                stage: PreviewStage::Input,
                watching: wanted.0,
            });
        }
        if previous.1 != wanted.1 {
            if !wanted.1 {
                self.window.preview(PreviewStage::Output).stop_stream();
            }
            self.bridge.send(Command::WatchPreview {
                stage: PreviewStage::Output,
                watching: wanted.1,
            });
        }
    }

    pub(crate) fn send(&self, command: Command) {
        self.bridge.send(command);
    }

    pub(crate) fn metered() -> bool {
        gio::NetworkMonitor::default().is_network_metered()
    }
}
