// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_varlink::{
    DownloadPolicyInfo, JobKindInfo, JobResultInfo, JobStateInfo, ModelInfo, ModelJobInfo,
    ModelStateInfo, ModelTierInfo, ModelsStateReply,
};

/// A model size that the settings offer. Each size has a steady file, which
/// smooths depth over several frames, and a faster single-frame file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSize {
    /// The fastest size.
    Small,
    /// More detail, slower.
    Base,
}

impl ModelSize {
    /// Every size, in the order that the settings list them.
    pub const ALL: [Self; 2] = [Self::Small, Self::Base];

    const fn tier(self) -> ModelTierInfo {
        match self {
            Self::Small => ModelTierInfo::Small,
            Self::Base => ModelTierInfo::Base,
        }
    }

    fn of(model: &ModelInfo) -> Option<Self> {
        Self::ALL.into_iter().find(|size| size.tier() == model.tier)
    }
}

/// What a size's row offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SizeState {
    /// The wanted file is not downloaded.
    Remote,
    /// A job downloads or loads one of the size's files.
    Busy {
        /// The job.
        job: u64,
        /// Whether the job downloads the file, as opposed to loading a file
        /// that is on disk.
        downloading: bool,
        /// Bytes received so far.
        received: Option<u64>,
        /// The size of the download.
        total: Option<u64>,
    },
    /// The last job for the wanted file failed.
    Failed {
        /// Why the job failed.
        message: Option<String>,
    },
    /// The wanted file is downloaded and not in use.
    Local,
    /// One of the size's files is the active model.
    InUse,
}

/// One size's row on the Models page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizeRow {
    /// The size.
    pub size: ModelSize,
    /// The file to download or use for the Steady Depth setting.
    pub wanted: String,
    /// What the row offers.
    pub state: SizeState,
    /// The size's files that can be removed now.
    pub removable: Vec<String>,
    /// The size's files.
    pub files: Vec<ModelFile>,
}

/// One file of a size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    /// The model's id.
    pub id: String,
    /// Whether the file is the steady one.
    pub steady: bool,
    /// Whether the file is downloaded.
    pub local: bool,
}

impl SizeRow {
    /// Returns the file of this size for the Steady Depth setting `steady`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::{ModelFile, ModelSize, SizeRow, SizeState};
    ///
    /// let file = ModelFile {
    ///     id: "s-stream4".into(),
    ///     steady: true,
    ///     local: false,
    /// };
    /// let row = SizeRow {
    ///     size: ModelSize::Small,
    ///     wanted: file.id.clone(),
    ///     state: SizeState::Remote,
    ///     removable: Vec::new(),
    ///     files: vec![file.clone()],
    /// };
    /// assert_eq!(row.file(true), Some(&file));
    /// ```
    #[must_use]
    pub fn file(&self, steady: bool) -> Option<&ModelFile> {
        self.files.iter().find(|file| file.steady == steady)
    }
}

/// The Steady Depth switch. Its knob shows the requested setting, and its
/// track shows the setting of the running model, so the two differ while the
/// other file of the active size downloads or loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SteadySwitch {
    /// The requested setting.
    pub requested: bool,
    /// The setting of the active model.
    pub running: bool,
    /// The job that switches to the requested setting, if one is
    /// unfinished. Cancelling it turns the knob back.
    pub job: Option<u64>,
}

/// Steady Depth is on until the user turns it off.
const DEFAULT_STEADY: bool = true;

/// What the Models page and the guided setup show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsView {
    /// One row per size.
    pub sizes: Vec<SizeRow>,
    /// The Steady Depth switch.
    pub steady: SteadySwitch,
    /// The size of the active model, if a model is active.
    pub active: Option<ModelSize>,
    /// Whether any size has a downloaded file. Without one, effects that need
    /// depth offer the guided setup.
    pub any_local: bool,
    /// Whether the daemon may download models.
    pub downloads: DownloadPolicyInfo,
    /// Whether a job checks the downloaded models for newer versions.
    pub refreshing: bool,
}

impl ModelsView {
    /// Derives the view from the daemon's models and jobs and the id of the
    /// active model.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::ModelsView;
    /// use dp2_varlink::{DownloadPolicyInfo, ModelsStateReply};
    ///
    /// let view = ModelsView::new(
    ///     &ModelsStateReply {
    ///         models: Vec::new(),
    ///         jobs: Vec::new(),
    ///         downloads: DownloadPolicyInfo::Allowed,
    ///     },
    ///     None,
    /// );
    /// assert!(!view.any_local);
    /// ```
    #[must_use]
    pub fn new(models: &ModelsStateReply, active: Option<&str>) -> Self {
        let active_model = models
            .models
            .iter()
            .find(|model| Some(model.id.as_str()) == active);
        let running = active_model.map_or(DEFAULT_STEADY, |model| model.streaming);
        let switching = active_model.and_then(|active| switching_job(models, active));
        let steady = SteadySwitch {
            requested: switching.map_or(running, |(_, model)| model.streaming),
            running,
            job: switching.map(|(job, _)| job.id),
        };

        let sizes = ModelSize::ALL
            .into_iter()
            .filter_map(|size| size_row(models, size, active_model, steady.requested))
            .collect();
        Self {
            sizes,
            steady,
            active: active_model.and_then(ModelSize::of),
            any_local: models.models.iter().any(|model| {
                ModelSize::of(model).is_some() && model.state == ModelStateInfo::Local
            }),
            downloads: models.downloads,
            refreshing: models
                .jobs
                .iter()
                .any(|job| job.kind == JobKindInfo::RefreshModels),
        }
    }

    /// Returns the row of `size`, if the daemon offers it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::{ModelSize, ModelsView};
    /// use dp2_varlink::{DownloadPolicyInfo, ModelsStateReply};
    ///
    /// let view = ModelsView::new(
    ///     &ModelsStateReply {
    ///         models: Vec::new(),
    ///         jobs: Vec::new(),
    ///         downloads: DownloadPolicyInfo::Allowed,
    ///     },
    ///     None,
    /// );
    /// assert_eq!(view.size(ModelSize::Small), None);
    /// ```
    #[must_use]
    pub fn size(&self, size: ModelSize) -> Option<&SizeRow> {
        self.sizes.iter().find(|row| row.size == size)
    }
}

/// Returns an unfinished job that switches the active size to its other file,
/// with that file.
fn switching_job<'a>(
    models: &'a ModelsStateReply,
    active: &ModelInfo,
) -> Option<(&'a ModelJobInfo, &'a ModelInfo)> {
    models.jobs.iter().find_map(|job| {
        if job.kind != JobKindInfo::SelectModel {
            return None;
        }
        let target = file(models, job.model.as_deref()?)?;
        (target.tier == active.tier && target.streaming != active.streaming)
            .then_some((job, target))
    })
}

fn file<'a>(models: &'a ModelsStateReply, id: &str) -> Option<&'a ModelInfo> {
    models.models.iter().find(|model| model.id == id)
}

fn size_row(
    models: &ModelsStateReply,
    size: ModelSize,
    active: Option<&ModelInfo>,
    steady: bool,
) -> Option<SizeRow> {
    let files: Vec<&ModelInfo> = models
        .models
        .iter()
        .filter(|model| ModelSize::of(model) == Some(size))
        .collect();
    let wanted = files
        .iter()
        .find(|model| model.streaming == steady)
        .or_else(|| files.first())?;
    let removable = files
        .iter()
        .filter(|model| model.removable)
        .map(|model| model.id.clone())
        .collect();

    Some(SizeRow {
        size,
        wanted: wanted.id.clone(),
        state: size_state(models, &files, wanted, active),
        removable,
        files: files
            .iter()
            .map(|model| ModelFile {
                id: model.id.clone(),
                steady: model.streaming,
                local: model.state == ModelStateInfo::Local,
            })
            .collect(),
    })
}

fn size_state(
    models: &ModelsStateReply,
    files: &[&ModelInfo],
    wanted: &ModelInfo,
    active: Option<&ModelInfo>,
) -> SizeState {
    let busy = models.jobs.iter().find_map(|job| {
        let target = files
            .iter()
            .find(|model| job.model.as_deref() == Some(model.id.as_str()))?;
        (job.state != JobStateInfo::Finished).then_some((job, target))
    });
    if let Some((job, target)) = busy {
        return SizeState::Busy {
            job: job.id,
            downloading: target.state == ModelStateInfo::Remote,
            received: job.received_bytes,
            total: job.total_bytes,
        };
    }
    if active.is_some_and(|active| files.iter().any(|model| model.id == active.id)) {
        return SizeState::InUse;
    }
    if wanted.state == ModelStateInfo::Local {
        return SizeState::Local;
    }
    match &wanted.last_job {
        Some(outcome) if outcome.result == JobResultInfo::Failed => SizeState::Failed {
            message: outcome.message.clone(),
        },
        Some(_) | None => SizeState::Remote,
    }
}

#[cfg(test)]
mod tests {
    use dp2_varlink::{JobKindInfo, ModelJobOutcomeInfo};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::{catalogue, job};

    /// The two files of a size, neither downloaded.
    fn remote_files(size: &str) -> Vec<ModelFile> {
        vec![
            ModelFile {
                id: size.into(),
                steady: false,
                local: false,
            },
            ModelFile {
                id: format!("{size}-stream4"),
                steady: true,
                local: false,
            },
        ]
    }

    #[test]
    fn without_a_model_the_rows_offer_the_steady_files() {
        let models = catalogue(&[]);

        let view = ModelsView::new(&models, None);

        assert_eq!(
            view,
            ModelsView {
                sizes: vec![
                    SizeRow {
                        size: ModelSize::Small,
                        wanted: "s-stream4".into(),
                        state: SizeState::Remote,
                        removable: Vec::new(),
                        files: remote_files("s"),
                    },
                    SizeRow {
                        size: ModelSize::Base,
                        wanted: "b-stream4".into(),
                        state: SizeState::Remote,
                        removable: Vec::new(),
                        files: remote_files("b"),
                    },
                ],
                steady: SteadySwitch {
                    requested: true,
                    running: true,
                    job: None,
                },
                active: None,
                any_local: false,
                downloads: DownloadPolicyInfo::Allowed,
                refreshing: false,
            }
        );
    }

    #[test]
    fn switching_the_active_size_to_its_other_file_moves_only_the_knob() {
        let mut models = catalogue(&["s", "b-stream4"]);
        models.jobs.push(job(
            7,
            JobKindInfo::SelectModel,
            "s-stream4",
            Some((10, 100)),
        ));

        let view = ModelsView::new(&models, Some("s"));

        assert_eq!(
            (
                view.steady,
                view.size(ModelSize::Small).map(|row| &row.state),
                view.active
            ),
            (
                SteadySwitch {
                    requested: true,
                    running: false,
                    job: Some(7),
                },
                Some(&SizeState::Busy {
                    job: 7,
                    downloading: true,
                    received: Some(10),
                    total: Some(100),
                }),
                Some(ModelSize::Small)
            )
        );
    }

    #[rstest]
    #[case::in_use(&["s-stream4"], Some("s-stream4"), None, SizeState::InUse)]
    #[case::downloaded(&["s-stream4"], None, None, SizeState::Local)]
    #[case::only_the_other_file(&["s"], None, None, SizeState::Remote)]
    #[case::failed(
        &[],
        None,
        Some("offline"),
        SizeState::Failed { message: Some("offline".into()) }
    )]
    fn the_small_row_follows_its_wanted_file(
        #[case] local: &[&str],
        #[case] active: Option<&str>,
        #[case] failure: Option<&str>,
        #[case] expected: SizeState,
    ) {
        let mut models = catalogue(local);
        if let Some(message) = failure {
            for model in &mut models.models {
                if model.id == "s-stream4" {
                    model.last_job = Some(ModelJobOutcomeInfo {
                        job_id: 3,
                        kind: JobKindInfo::DownloadModel,
                        result: JobResultInfo::Failed,
                        refresh_status: None,
                        message: Some(message.into()),
                    });
                }
            }
        }

        let view = ModelsView::new(&models, active);

        assert_eq!(
            view.size(ModelSize::Small).map(|row| row.state.clone()),
            Some(expected)
        );
    }
}
