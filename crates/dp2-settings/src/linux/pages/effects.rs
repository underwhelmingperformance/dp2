// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::{Cell, RefCell};

use adw::prelude::*;
use dp2_core::PreviewStage;
use dp2_varlink::{CameraStateInfo, EffectGroupInfo, EffectInfo, ParameterKindInfo};

use super::{model_size_label, size_row_suffix};
use crate::{
    effects::{effect_groups, parameter_value},
    linux::{i18n::gettext, preview::PreviewView},
    models::ModelSize,
    performance::{PerformanceAction, PerformanceHint, PerformanceProblem, PerformanceWarning},
    state::{Change, SettingsState},
};

/// The Effects page: the output preview, the effect list and the active
/// effect's options.
pub(crate) struct EffectsPage {
    pub(crate) root: adw::PreferencesPage,
    app: adw::Application,
    pub(crate) preview: PreviewView,
    warning: WarningView,
    setup: adw::PreferencesGroup,
    setup_rows: Vec<(ModelSize, adw::ActionRow, RefCell<Vec<gtk::Widget>>)>,
    effect_groups: RefCell<Vec<adw::PreferencesGroup>>,
    options: adw::PreferencesGroup,
    option_rows: RefCell<Vec<OptionRow>>,
    options_effect: RefCell<Option<String>>,
    /// Set while the page copies the daemon's values into its widgets, so
    /// the widgets' signals do not send them back.
    updating: Cell<bool>,
}

/// A row for one parameter of the active effect.
enum OptionRow {
    Choice {
        row: adw::ComboRow,
        key: String,
        values: Vec<String>,
    },
    Toggle {
        row: adw::SwitchRow,
        key: String,
    },
    Placeholder(adw::ActionRow),
}

impl OptionRow {
    fn widget(&self) -> gtk::Widget {
        match self {
            Self::Choice { row, .. } => row.clone().upcast(),
            Self::Toggle { row, .. } => row.clone().upcast(),
            Self::Placeholder(row) => row.clone().upcast(),
        }
    }
}

impl EffectsPage {
    pub(crate) fn new(app: &adw::Application) -> std::rc::Rc<Self> {
        let root = adw::PreferencesPage::new();

        let preview = PreviewView::new();
        let warning = WarningView::new();
        let preview_group = adw::PreferencesGroup::new();
        preview_group.add(&preview.root);
        preview_group.add(&warning.root);
        root.add(&preview_group);

        let setup = adw::PreferencesGroup::builder()
            .title(gettext("Set Up Depth Effects"))
            .description(gettext(
                "Effects such as Background Blur estimate depth with a model that runs on this computer. Choose one to download.",
            ))
            .visible(false)
            .build();
        let setup_rows = ModelSize::ALL
            .into_iter()
            .map(|size| {
                let row = adw::ActionRow::builder()
                    .title(model_size_label(size))
                    .subtitle(super::model_size_detail(size))
                    .build();
                setup.add(&row);
                (size, row, RefCell::new(Vec::new()))
            })
            .collect();
        root.add(&setup);

        let options = adw::PreferencesGroup::builder()
            .title(gettext("Options"))
            .build();
        root.add(&options);

        std::rc::Rc::new(Self {
            root,
            app: app.clone(),
            preview,
            warning,
            setup,
            setup_rows,
            effect_groups: RefCell::new(Vec::new()),
            options,
            option_rows: RefCell::new(Vec::new()),
            options_effect: RefCell::new(None),
            updating: Cell::new(false),
        })
    }

    pub(crate) fn render(self: &std::rc::Rc<Self>, state: &SettingsState, change: &Change) {
        self.updating.set(true);
        match change {
            Change::Connection => {
                self.build_effects(state.effects());
                self.render_status(state);
                self.render_models(state);
            }
            Change::Status => {
                self.render_status(state);
                self.render_models(state);
            }
            Change::Models => self.render_models(state),
            Change::Preview(PreviewStage::Output) => self.render_preview(state),
            Change::Sources | Change::Preview(PreviewStage::Input) | Change::Failed(_) => {}
        }
        self.updating.set(false);
    }

    fn build_effects(&self, effects: &[EffectInfo]) {
        for group in self.effect_groups.take() {
            self.root.remove(&group);
        }
        self.root.remove(&self.options);
        let mut groups = Vec::new();
        for view in effect_groups(effects) {
            let group = adw::PreferencesGroup::builder()
                .title(view.group.map_or_default(group_label))
                .build();
            for effect in view.effects {
                let check = gtk::CheckButton::builder()
                    .action_name(if effect.requires_depth {
                        "app.select-depth-effect"
                    } else {
                        "app.select-effect"
                    })
                    .action_target(&effect.id.to_variant())
                    .valign(gtk::Align::Center)
                    .build();
                let row = adw::ActionRow::builder()
                    .title(gettext(&effect.name))
                    .subtitle(gettext(&effect.description))
                    .activatable_widget(&check)
                    .build();
                row.add_prefix(&check);
                group.add(&row);
            }
            self.root.add(&group);
            groups.push(group);
        }
        self.root.add(&self.options);
        self.effect_groups.replace(groups);
        self.options_effect.replace(None);
    }

    fn render_status(self: &std::rc::Rc<Self>, state: &SettingsState) {
        self.render_preview(state);
        self.render_options(state);
        self.render_depth_state(state);
    }

    /// Shows what the status and the model jobs say about depth: a spinner
    /// over the preview while the model loads, or else the warning when
    /// depth is slow.
    fn render_depth_state(&self, state: &SettingsState) {
        self.preview.set_loading(state.loading_model());
        self.warning.show(state.performance_warning().as_ref());
    }

    fn render_preview(&self, state: &SettingsState) {
        let camera = state.status().map(|status| status.state);
        match (state.preview(PreviewStage::Output), camera) {
            // While the effect waits for a model, the camera publishes
            // frames in which the effect has no depth.
            (Some(frame), Some(CameraStateInfo::Streaming | CameraStateInfo::WaitingForModel)) => {
                self.preview.show_frame(frame);
            }
            (_, Some(CameraStateInfo::Stopped | CameraStateInfo::Exited) | None) => {
                self.preview.show_placeholder(
                    &gettext("Camera Is Off"),
                    &gettext("Turn on Depth Camera to send video to apps."),
                );
            }
            (_, Some(CameraStateInfo::WaitingForSource)) => self.preview.show_placeholder(
                &gettext("No Input Selected"),
                &gettext("Choose a camera or a video file."),
            ),
            (None, Some(CameraStateInfo::WaitingForModel)) => self.preview.show_placeholder(
                &gettext("Waiting for a Model"),
                &gettext("The effect starts when its depth model is ready."),
            ),
            // A camera on standby starts when this preview opens.
            (None, Some(CameraStateInfo::Streaming)) | (_, Some(CameraStateInfo::Standby)) => {
                self.preview.show_placeholder(
                    &gettext("Starting"),
                    &gettext("The first frame is on its way."),
                );
            }
        }
    }

    fn render_models(&self, state: &SettingsState) {
        let Some(models) = state.models() else {
            return;
        };
        self.setup.set_visible(!models.any_local);
        for (size, row, suffix) in &self.setup_rows {
            for widget in suffix.take() {
                row.remove(&widget);
            }
            if let Some(size_row) = models.size(*size) {
                let widgets = size_row_suffix(size_row, &models);
                for widget in &widgets {
                    row.add_suffix(widget);
                }
                suffix.replace(widgets);
            }
        }
        self.render_depth_state(state);
    }

    fn render_options(self: &std::rc::Rc<Self>, state: &SettingsState) {
        let Some(status) = state.status() else {
            return;
        };
        let settings = &status.active_effect;
        let effect = state
            .effects()
            .iter()
            .find(|effect| effect.id == settings.id);
        if self.options_effect.borrow().as_deref() != Some(settings.id.as_str()) {
            self.build_options(effect);
            self.options_effect.replace(Some(settings.id.clone()));
        }
        let Some(effect) = effect else {
            return;
        };
        let value = |key: &str| {
            effect
                .parameters
                .iter()
                .find(|parameter| parameter.key == key)
                .map(|parameter| parameter_value(settings, parameter))
        };
        for row in self.option_rows.borrow().iter() {
            match row {
                OptionRow::Choice { row, key, values } => {
                    let position = value(key)
                        .and_then(|value| values.iter().position(|choice| *choice == value))
                        .and_then(|position| u32::try_from(position).ok());
                    if let Some(position) = position {
                        row.set_selected(position);
                    }
                }
                OptionRow::Toggle { row, key } => {
                    row.set_active(value(key).as_deref() == Some("true"));
                }
                OptionRow::Placeholder(_) => {}
            }
        }
    }

    fn build_options(self: &std::rc::Rc<Self>, effect: Option<&EffectInfo>) {
        for row in self.option_rows.take() {
            self.options.remove(&row.widget());
        }
        let parameters = effect.map_or_default(|effect| effect.parameters.as_slice());
        let mut rows = Vec::new();
        for parameter in parameters {
            let row = match parameter.kind {
                ParameterKindInfo::Choice => {
                    let labels: Vec<String> = parameter
                        .choices
                        .iter()
                        .map(|choice| gettext(&choice.label))
                        .collect();
                    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                    let row = adw::ComboRow::builder()
                        .title(gettext(&parameter.label))
                        .model(&gtk::StringList::new(&labels))
                        .build();
                    let values: Vec<String> = parameter
                        .choices
                        .iter()
                        .map(|choice| choice.value.clone())
                        .collect();
                    let page = std::rc::Rc::downgrade(self);
                    let key = parameter.key.clone();
                    let choice_values = values.clone();
                    row.connect_selected_notify(move |row| {
                        let Some(page) = page.upgrade() else {
                            return;
                        };
                        let value = usize::try_from(row.selected())
                            .ok()
                            .and_then(|position| choice_values.get(position));
                        if let Some(value) = value {
                            page.set_parameter(&key, value);
                        }
                    });
                    OptionRow::Choice {
                        row,
                        key: parameter.key.clone(),
                        values,
                    }
                }
                ParameterKindInfo::Toggle => {
                    let row = adw::SwitchRow::builder()
                        .title(gettext(&parameter.label))
                        .build();
                    let page = std::rc::Rc::downgrade(self);
                    let key = parameter.key.clone();
                    row.connect_active_notify(move |row| {
                        if let Some(page) = page.upgrade() {
                            page.set_parameter(
                                &key,
                                if row.is_active() { "true" } else { "false" },
                            );
                        }
                    });
                    OptionRow::Toggle {
                        row,
                        key: parameter.key.clone(),
                    }
                }
            };
            self.options.add(&row.widget());
            rows.push(row);
        }
        if rows.is_empty() {
            let row = adw::ActionRow::builder()
                .title(gettext("This effect has no options."))
                .css_classes(["dim-label"])
                .build();
            self.options.add(&row);
            rows.push(OptionRow::Placeholder(row));
        }
        self.option_rows.replace(rows);
    }

    fn set_parameter(&self, key: &str, value: &str) {
        if self.updating.get() {
            return;
        }
        self.app
            .activate_action("set-effect-parameter", Some(&(key, value).to_variant()));
    }
}

fn group_label(group: EffectGroupInfo) -> String {
    match group {
        EffectGroupInfo::Background => gettext("Background"),
        EffectGroupInfo::Scene => gettext("Scene"),
        EffectGroupInfo::DepthView => gettext("Depth View"),
    }
}

/// The warning under the previews when depth estimation is slow.
pub(crate) struct WarningView {
    pub(crate) root: gtk::Box,
    title: gtk::Label,
    body: gtk::Label,
    actions: gtk::Box,
}

impl WarningView {
    pub(crate) fn new() -> Self {
        let title = gtk::Label::builder()
            .xalign(0.0)
            .wrap(true)
            .css_classes(["heading"])
            .build();
        let body = gtk::Label::builder().xalign(0.0).wrap(true).build();
        let actions = gtk::Box::builder()
            .orientation(gtk::Orientation::Horizontal)
            .spacing(6)
            .build();
        let text = gtk::Box::builder()
            .orientation(gtk::Orientation::Vertical)
            .spacing(6)
            .hexpand(true)
            .build();
        text.append(&title);
        text.append(&body);
        text.append(&actions);
        let icon = gtk::Image::builder()
            .icon_name("dialog-warning-symbolic")
            .valign(gtk::Align::Start)
            .css_classes(["warning"])
            .build();
        let root = gtk::Box::builder()
            .orientation(gtk::Orientation::Horizontal)
            .spacing(12)
            .margin_top(12)
            .css_classes(["card"])
            .visible(false)
            .build();
        root.append(&icon);
        root.append(&text);
        for widget in [
            &icon.clone().upcast::<gtk::Widget>(),
            &text.clone().upcast(),
        ] {
            widget.set_margin_top(12);
            widget.set_margin_bottom(12);
        }
        icon.set_margin_start(12);
        text.set_margin_end(12);
        Self {
            root,
            title,
            body,
            actions,
        }
    }

    pub(crate) fn show(&self, warning: Option<&PerformanceWarning>) {
        let Some(warning) = warning else {
            self.root.set_visible(false);
            return;
        };
        self.title.set_label(&match warning.problem {
            PerformanceProblem::OnCpu => gettext("Depth Is Running on the CPU"),
            PerformanceProblem::CannotKeepUp => gettext("Depth Cannot Keep Up"),
        });
        self.body.set_label(&warning_body(warning));
        while let Some(child) = self.actions.first_child() {
            self.actions.remove(&child);
        }
        for action in &warning.actions {
            let button = gtk::Button::builder()
                .label(match action {
                    PerformanceAction::UseSmall => gettext("Use Small"),
                    PerformanceAction::GetSmall => gettext("Get Small"),
                    PerformanceAction::TurnOffSteadyDepth => gettext("Turn Off Steady Depth"),
                })
                .build();
            let (name, target) = match action {
                PerformanceAction::UseSmall => ("app.use-size", "small".to_variant()),
                PerformanceAction::GetSmall => ("app.show-page", "models".to_variant()),
                PerformanceAction::TurnOffSteadyDepth => {
                    ("app.set-steady-depth", false.to_variant())
                }
            };
            button.set_action_name(Some(name));
            button.set_action_target_value(Some(&target));
            self.actions.append(&button);
        }
        self.actions.set_visible(!warning.actions.is_empty());
        self.root.set_visible(true);
    }
}

fn warning_body(warning: &PerformanceWarning) -> String {
    let processing = format!("{:.0}", warning.processing_fps);
    let input = format!("{:.0}", warning.input_fps);
    let rate = if warning.source_is_video {
        gettext("Depth estimation processes {processing} of the video’s {input} frames per second.")
    } else {
        gettext(
            "Depth estimation processes {processing} of the camera’s {input} frames per second.",
        )
    }
    .replace("{processing}", &processing)
    .replace("{input}", &input);
    let hint = match warning.hint {
        PerformanceHint::GraphicsCard => gettext("A supported graphics card would be much faster."),
        PerformanceHint::SmallerModelOrSteadyDepth => {
            gettext("A smaller model or turning off Steady Depth would help.")
        }
        PerformanceHint::SmallerModel => gettext("A smaller model would help."),
        PerformanceHint::SteadyDepth => gettext("Turning off Steady Depth would help."),
        PerformanceHint::FasterGraphicsCard => gettext("A faster graphics card would help."),
    };
    format!("{rate} {hint}")
}
