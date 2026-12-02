// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::rc::Rc;

use dp2_core::PreviewStage;

use super::{
    i18n::gettext,
    pages::{EffectsPage, InputPage, ModelsPage},
};
use crate::state::{Change, Connection, SettingsState};

/// The name of a page in the window's view stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Page {
    Effects,
    Input,
    Models,
}

impl Page {
    const ALL: [Self; 3] = [Self::Effects, Self::Input, Self::Models];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Effects => "effects",
            Self::Input => "input",
            Self::Models => "models",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|page| page.name() == name)
    }

    /// The preview that the page shows, if it shows one.
    pub(crate) const fn preview(self) -> Option<PreviewStage> {
        match self {
            Self::Effects => Some(PreviewStage::Output),
            Self::Input => Some(PreviewStage::Input),
            Self::Models => None,
        }
    }
}

/// The settings window.
pub(crate) struct SettingsWindow {
    pub(crate) toplevel: adw::ApplicationWindow,
    toasts: adw::ToastOverlay,
    stack: gtk::Stack,
    pub(crate) views: adw::ViewStack,
    effects: Rc<EffectsPage>,
    input: InputPage,
    pub(crate) models: Rc<ModelsPage>,
}

impl SettingsWindow {
    pub(crate) fn new(app: &adw::Application) -> Self {
        let effects = EffectsPage::new(app);
        let input = InputPage::new();
        let models = ModelsPage::new(app);

        let views = adw::ViewStack::new();
        views.add_titled_with_icon(
            &effects.root,
            Some(Page::Effects.name()),
            &gettext("Effects"),
            "applications-graphics-symbolic",
        );
        views.add_titled_with_icon(
            &input.root,
            Some(Page::Input.name()),
            &gettext("Input"),
            "camera-web-symbolic",
        );
        views.add_titled_with_icon(
            &models.root,
            Some(Page::Models.name()),
            &gettext("Models"),
            "folder-download-symbolic",
        );
        let switcher = adw::ViewSwitcher::builder()
            .stack(&views)
            .policy(adw::ViewSwitcherPolicy::Wide)
            .build();
        let header = adw::HeaderBar::builder().title_widget(&switcher).build();
        let main = adw::ToolbarView::new();
        main.add_top_bar(&header);
        main.set_content(Some(&views));

        let spinner = adw::Spinner::builder()
            .width_request(32)
            .height_request(32)
            .halign(gtk::Align::Center)
            .valign(gtk::Align::Center)
            .build();
        let connecting = adw::ToolbarView::new();
        connecting.add_top_bar(&adw::HeaderBar::new());
        connecting.set_content(Some(&spinner));

        let start = gtk::Button::builder()
            .label(gettext("Start"))
            .halign(gtk::Align::Center)
            .action_name("app.reconnect")
            .css_classes(["pill", "suggested-action"])
            .build();
        let stopped = adw::StatusPage::builder()
            .icon_name("camera-web-symbolic")
            .title(gettext("Depth Camera Is Not Running"))
            .description(gettext("Start it to change its settings."))
            .child(&start)
            .build();
        let lost = adw::ToolbarView::new();
        lost.add_top_bar(&adw::HeaderBar::new());
        lost.set_content(Some(&stopped));

        let stack = gtk::Stack::new();
        stack.add_named(&connecting, Some("connecting"));
        stack.add_named(&lost, Some("lost"));
        stack.add_named(&main, Some("main"));
        stack.set_visible_child_name("connecting");

        let toasts = adw::ToastOverlay::new();
        toasts.set_child(Some(&stack));

        let toplevel = adw::ApplicationWindow::builder()
            .application(app)
            .title(gettext("Depth Camera Settings"))
            .default_width(720)
            .default_height(760)
            .content(&toasts)
            .build();

        Self {
            toplevel,
            toasts,
            stack,
            views,
            effects,
            input,
            models,
        }
    }

    pub(crate) fn preview(&self, stage: PreviewStage) -> &super::preview::PreviewView {
        match stage {
            PreviewStage::Input => &self.input.preview,
            PreviewStage::Output => &self.effects.preview,
        }
    }

    pub(crate) fn render(&self, state: &SettingsState, change: &Change) {
        if *change == Change::Connection {
            self.stack.set_visible_child_name(match state.connection() {
                Connection::Connecting => "connecting",
                Connection::Lost => "lost",
                Connection::Connected => "main",
            });
        }
        if let Change::Failed(message) = change {
            self.toasts.add_toast(adw::Toast::new(message));
            return;
        }
        self.effects.render(state, change);
        self.input.render(state, change);
        self.models.render(state, change);
    }

    /// Returns the page that the window shows.
    pub(crate) fn page(&self) -> Option<Page> {
        self.views
            .visible_child_name()
            .and_then(|name| Page::from_name(&name))
    }

    pub(crate) fn show_page(&self, page: Page) {
        self.views.set_visible_child_name(page.name());
    }
}
