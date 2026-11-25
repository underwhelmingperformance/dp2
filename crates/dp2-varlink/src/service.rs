// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    future::Future,
    os::unix::{fs::FileTypeExt, net::UnixListener as StdUnixListener},
    path::Path,
    pin::Pin,
};

use dp2_core::{
    EffectConfig, EffectError, JobHandle, JobId, ModelControlError, ModelId, ModelJob,
    PipelineController,
};
use futures_util::{Stream, StreamExt, future, stream};
use tracing::{debug, info};
use zlink::{
    Reply, Server, Service, interface,
    tokio::unix::{Listener, bind},
};

use crate::{
    AckReply, CameraStateInfo, DimensionsInfo, DownloadPolicyInfo, Dp2ServiceError, EffectInfo,
    EffectReply, EffectSettings, EffectsReply, JobKindInfo, JobReply, JobResultInfo, JobStateInfo,
    JobsReply, ModelInfo, ModelJobInfo, ModelJobOutcomeInfo, ModelRefreshInfo, ModelStateInfo,
    ModelTierInfo, ModelsReply, ModelsStateReply, PreviewFrameInfo, PreviewReply,
    RefreshStatusInfo, SourceDeviceInfo, SourceReply, SourcesReply, StatusReply, StatusSnapshot,
    VarlinkError,
};

/// Reverse-DNS Varlink interface name exposed by `dp2`.
pub const INTERFACE_NAME: &str = "uk.org.orangesquash.dp2";

type JobItem = Result<Reply<JobReply>, Dp2ServiceError>;

/// Builds the reply stream for a model request. Without `follow` it sends the
/// job's current state and ends. With `follow` it then sends each later state
/// of the job and ends after the reply that reports the job as finished.
fn job_stream(
    handle: Result<JobHandle, ModelControlError>,
    follow: bool,
) -> Pin<Box<dyn Stream<Item = JobItem> + Send>> {
    let JobHandle { job, updates } = match handle {
        Ok(queued) => queued,
        Err(err) => return Box::pin(stream::once(future::ready(Err(map_model_error(err))))),
    };
    let follow = follow && !job.is_finished();
    let first = stream::once(future::ready(Ok(job_reply(&job, follow))));
    if !follow {
        return Box::pin(first);
    }

    let changes = stream::unfold(updates, |mut updates| async move {
        let job = updates.next().await?;
        let reply = job_reply(&job, !job.is_finished());
        Some((Ok(reply), updates))
    });
    Box::pin(first.chain(changes))
}

/// Builds the reply stream for `WatchStatus`. It sends the current status, and
/// with `more` it sends it again after every change. While frames are
/// processed, the metrics change at most once a second.
fn status_stream(
    controller: PipelineController,
    more: bool,
) -> Pin<Box<dyn Stream<Item = Reply<StatusReply>> + Send>> {
    let changes = controller.subscribe_status();
    let reply = move |controller: &PipelineController| {
        Reply::new(Some(StatusReply {
            status: StatusSnapshot::from(&controller.status()),
        }))
        .set_continues(Some(more))
    };
    let first = stream::once(future::ready(reply(&controller)));
    if !more {
        return Box::pin(first);
    }
    let later = stream::unfold(
        (controller, changes),
        move |(controller, mut changes)| async move {
            changes.changed().await;
            Some((reply(&controller), (controller, changes)))
        },
    );
    Box::pin(first.chain(later))
}

/// Builds the reply stream for `WatchModels`. It sends the current models and
/// jobs, and with `more` it sends them again after every change. Changes that
/// arrive while a reply is being sent are combined into the next reply.
fn models_stream(
    controller: PipelineController,
    more: bool,
) -> Pin<Box<dyn Stream<Item = Reply<ModelsStateReply>> + Send>> {
    let changes = controller.subscribe_models();
    let reply = move |controller: &PipelineController| {
        Reply::new(Some(ModelsStateReply::from(controller.models_snapshot())))
            .set_continues(Some(more))
    };
    let first = stream::once(future::ready(reply(&controller)));
    if !more {
        return Box::pin(first);
    }
    let later = stream::unfold(
        (controller, changes),
        move |(controller, mut changes)| async move {
            changes.changed().await;
            Some((reply(&controller), (controller, changes)))
        },
    );
    Box::pin(first.chain(later))
}

/// Lists the sources for `ListSources` and `WatchSources`.
fn sources_reply(controller: &PipelineController) -> Result<SourcesReply, Dp2ServiceError> {
    let sources = controller
        .list_sources()
        .map_err(|e| Dp2ServiceError::SourceFailed {
            message: e.to_string(),
        })?
        .into_iter()
        .map(SourceDeviceInfo::from)
        .collect();
    Ok(SourcesReply { sources })
}

/// Builds the reply stream for `WatchSources`. It sends the current sources,
/// and with `more` it sends them again whenever a source appears or
/// disappears.
fn sources_stream(
    controller: PipelineController,
    more: bool,
) -> Pin<Box<dyn Stream<Item = Result<Reply<SourcesReply>, Dp2ServiceError>> + Send>> {
    let changes = controller.subscribe_sources();
    let reply = move |controller: &PipelineController| {
        sources_reply(controller).map(|sources| Reply::new(Some(sources)).set_continues(Some(more)))
    };
    let first = stream::once(future::ready(reply(&controller)));
    if !more {
        return Box::pin(first);
    }
    let later = stream::unfold(
        (controller, changes),
        move |(controller, mut changes)| async move {
            changes.changed().await;
            Some((reply(&controller), (controller, changes)))
        },
    );
    Box::pin(first.chain(later))
}

fn job_reply(job: &ModelJob, continues: bool) -> Reply<JobReply> {
    Reply::new(Some(JobReply {
        job: job.clone().into(),
    }))
    .set_continues(Some(continues))
}

fn map_model_error(err: ModelControlError) -> Dp2ServiceError {
    match err {
        ModelControlError::UnknownModel(id) => Dp2ServiceError::ModelNotFound { id: id.into() },
        ModelControlError::NoSuchJob(id) => Dp2ServiceError::NoSuchJob { id: id.into() },
        ModelControlError::DownloadDisabled(id) => {
            Dp2ServiceError::DownloadDisabled { id: id.into() }
        }
        ModelControlError::RefreshDisabled => Dp2ServiceError::RefreshDisabled,
        ModelControlError::DownloadsLocked => Dp2ServiceError::DownloadsLocked,
        ModelControlError::SettingsNotSaved(message) => {
            Dp2ServiceError::SettingsNotSaved { message }
        }
        ModelControlError::NotRemovable(id) => Dp2ServiceError::NotRemovable { id: id.into() },
        ModelControlError::ModelInUse(id) => Dp2ServiceError::ModelInUse { id: id.into() },
        ModelControlError::RemoveFailed { id, message } => Dp2ServiceError::RemoveFailed {
            id: id.into(),
            message,
        },
        other => Dp2ServiceError::ModelFailed {
            message: other.to_string(),
        },
    }
}

struct Dp2Interface {
    controller: PipelineController,
}

#[expect(
    clippy::unused_async,
    clippy::unused_async_trait_impl,
    reason = "zlink::interface awaits every generated method handler"
)]
#[interface(
    interface = "uk.org.orangesquash.dp2",
    types = [
        DimensionsInfo,
        DownloadPolicyInfo,
        EffectInfo,
        EffectSettings,
        JobKindInfo,
        JobResultInfo,
        JobStateInfo,
        ModelInfo,
        ModelJobInfo,
        ModelJobOutcomeInfo,
        ModelRefreshInfo,
        ModelStateInfo,
        ModelTierInfo,
        CameraStateInfo,
        PreviewFrameInfo,
        RefreshStatusInfo,
        SourceDeviceInfo,
        StatusSnapshot
    ]
)]
impl Dp2Interface {
    async fn get_status(&self) -> StatusReply {
        StatusReply {
            status: StatusSnapshot::from(&self.controller.status()),
        }
    }

    async fn list_effects(&self) -> EffectsReply {
        EffectsReply {
            effects: self
                .controller
                .list_effects()
                .into_iter()
                .map(EffectInfo::from)
                .collect(),
        }
    }

    async fn get_effect(&self) -> EffectReply {
        EffectReply {
            effect: EffectSettings::from(&self.controller.active_effect()),
        }
    }

    async fn set_effect(&mut self, effect: EffectSettings) -> Result<EffectReply, Dp2ServiceError> {
        let config = EffectConfig::try_from(effect).map_err(map_effect_error)?;
        let applied = self
            .controller
            .set_effect(config)
            .map_err(map_effect_error)?;
        Ok(EffectReply {
            effect: EffectSettings::from(&applied),
        })
    }

    async fn list_sources(&self) -> Result<SourcesReply, Dp2ServiceError> {
        sources_reply(&self.controller)
    }

    async fn set_source(&mut self, name: Option<String>) -> Result<SourceReply, Dp2ServiceError> {
        let info = self
            .controller
            .switch_source(name.as_deref())
            .map_err(|e| Dp2ServiceError::SourceFailed {
                message: e.to_string(),
            })?;
        Ok(SourceReply {
            name: info.name,
            description: info.description,
        })
    }

    async fn import_video(
        &mut self,
        path: String,
        select: Option<bool>,
    ) -> Result<SourceReply, Dp2ServiceError> {
        let device = self
            .controller
            .import_video(Path::new(&path), select.unwrap_or(true))
            .map_err(|e| Dp2ServiceError::SourceFailed {
                message: e.to_string(),
            })?;
        Ok(SourceReply {
            name: device.name,
            description: device.description,
        })
    }

    async fn remove_video(&mut self, name: String) -> Result<AckReply, Dp2ServiceError> {
        self.controller
            .remove_video(&name)
            .map_err(|e| Dp2ServiceError::SourceFailed {
                message: e.to_string(),
            })?;
        Ok(AckReply { ok: true })
    }

    async fn list_models(&self, id: Option<String>) -> Result<ModelsReply, Dp2ServiceError> {
        let snapshot = self.controller.models_snapshot();
        let mut models = snapshot.models;
        if let Some(id) = id {
            models.retain(|model| model.id.as_str() == id);
            if models.is_empty() {
                return Err(Dp2ServiceError::ModelNotFound { id });
            }
        }
        Ok(ModelsReply {
            models: models.into_iter().map(ModelInfo::from).collect(),
            downloads: snapshot.downloads.into(),
        })
    }

    #[zlink(more)]
    async fn set_model(
        &mut self,
        more: bool,
        id: String,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let queued = self.controller.select_model(&ModelId::new(id));
        job_stream(queued, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn refresh_models(
        &mut self,
        more: bool,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let queued = self.controller.refresh_models();
        job_stream(queued, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn get_job(
        &mut self,
        more: bool,
        id: u64,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let watched = self.controller.watch_model_job(JobId::from(id));
        job_stream(watched, more && notify_job_changes.unwrap_or(false))
    }

    async fn list_jobs(&self, id: Option<u64>, model: Option<String>) -> JobsReply {
        let jobs = self
            .controller
            .models_snapshot()
            .jobs
            .into_iter()
            .filter(|job| id.is_none_or(|id| u64::from(job.id) == id))
            .filter(|job| {
                model
                    .as_deref()
                    .is_none_or(|model| job.target.model().is_some_and(|m| m.as_str() == model))
            })
            .map(ModelJobInfo::from)
            .collect();
        JobsReply { jobs }
    }

    async fn set_downloads_allowed(&mut self, allowed: bool) -> Result<AckReply, Dp2ServiceError> {
        self.controller
            .set_downloads_allowed(allowed)
            .map_err(map_model_error)?;
        Ok(AckReply { ok: true })
    }

    async fn remove_model(&mut self, id: String) -> Result<AckReply, Dp2ServiceError> {
        self.controller
            .remove_model(&ModelId::new(id))
            .map_err(map_model_error)?;
        Ok(AckReply { ok: true })
    }

    async fn cancel_job(&mut self, id: u64) -> Result<AckReply, Dp2ServiceError> {
        self.controller
            .cancel_model_job(JobId::from(id))
            .map_err(map_model_error)?;
        Ok(AckReply { ok: true })
    }

    async fn get_preview(&self, max_width: Option<u32>) -> Result<PreviewReply, Dp2ServiceError> {
        let width = max_width.unwrap_or(240).clamp(16, 1280);
        let frame = self
            .controller
            .preview_frame(width)
            .map_err(|e| Dp2ServiceError::PreviewFailed {
                message: e.to_string(),
            })?
            .map(PreviewFrameInfo::from);
        Ok(PreviewReply { frame })
    }

    async fn reset_depth_state(&mut self) -> AckReply {
        self.controller.request_depth_reset();
        AckReply { ok: true }
    }

    async fn stop(&mut self) -> AckReply {
        self.controller.stop();
        AckReply { ok: true }
    }

    async fn start(&mut self) -> Result<AckReply, Dp2ServiceError> {
        self.controller
            .start()
            .map_err(|e| Dp2ServiceError::SourceFailed {
                message: e.to_string(),
            })?;
        Ok(AckReply { ok: true })
    }

    async fn shutdown(&mut self) -> AckReply {
        info!("shutdown requested over Varlink");
        self.controller.request_shutdown();
        AckReply { ok: true }
    }

    #[zlink(more)]
    async fn watch_models(
        &self,
        more: bool,
    ) -> impl Stream<Item = Reply<ModelsStateReply>> + Unpin {
        models_stream(self.controller.clone(), more)
    }

    #[zlink(more)]
    async fn watch_status(&self, more: bool) -> impl Stream<Item = Reply<StatusReply>> + Unpin {
        status_stream(self.controller.clone(), more)
    }

    #[zlink(more)]
    async fn watch_sources(
        &self,
        more: bool,
    ) -> impl Stream<Item = Result<Reply<SourcesReply>, Dp2ServiceError>> + Unpin {
        sources_stream(self.controller.clone(), more)
    }
}

#[derive(Service)]
#[zlink(
    vendor = "dp2",
    product = "dp2 PipeWire Depth Pro 2 Camera",
    version = "0.1.0",
    url = "https://github.com/underwhelmingperformance/dp2"
)]
struct Dp2Service(Dp2Interface);

fn map_effect_error(err: EffectError) -> Dp2ServiceError {
    match err {
        EffectError::UnknownEffect(id) => Dp2ServiceError::UnknownEffect { id },
        EffectError::ModelRequired(id) => Dp2ServiceError::ModelRequired { effect: id.into() },
        other => Dp2ServiceError::InvalidParameter {
            message: other.to_string(),
        },
    }
}

/// Serves `uk.org.orangesquash.dp2` on an already-bound Unix listener (for
/// example one passed by systemd socket activation) until `shutdown` resolves.
///
/// The caller or systemd retains ownership of the socket path, so this function
/// does not remove any file on exit.
///
/// # Errors
///
/// Returns [`VarlinkError`] if adopting the listener or serving connections
/// fails.
///
/// # Examples
///
/// ```no_run
/// use std::os::unix::net::UnixListener;
///
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
/// use dp2_varlink::serve_on_listener;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let listener = UnixListener::bind("/tmp/dp2-systemd.sock")?;
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
///     SourceInfo {
///         name: "in".into(),
///         description: "In".into(),
///     },
///     SinkInfo {
///         name: "out".into(),
///         description: "Out".into(),
///     },
/// )?;
/// serve_on_listener(listener, controller, std::future::pending()).await?;
/// # Ok(())
/// # }
/// ```
pub async fn serve_on_listener<F>(
    std_listener: StdUnixListener,
    controller: PipelineController,
    shutdown: F,
) -> Result<(), VarlinkError>
where
    F: Future<Output = ()>,
{
    std_listener.set_nonblocking(true)?;
    let tokio_listener = tokio::net::UnixListener::from_std(std_listener)?;
    let listener = Listener::from(tokio_listener);
    run_server(listener, controller, shutdown).await
}

/// Serves `uk.org.orangesquash.dp2` using a systemd-inherited Unix socket
/// (`LISTEN_FDS`) when available, or otherwise binds `fallback_socket_path`.
///
/// # Errors
///
/// Returns [`VarlinkError`] if neither an inherited socket nor a fallback
/// socket path is available, or if serving fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
/// use dp2_varlink::serve_from_systemd_or_socket;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
///     SourceInfo {
///         name: "in".into(),
///         description: "In".into(),
///     },
///     SinkInfo {
///         name: "out".into(),
///         description: "Out".into(),
///     },
/// )?;
/// serve_from_systemd_or_socket(
///     Some(Path::new("/tmp/dp2.sock")),
///     controller,
///     std::future::pending(),
/// )
/// .await?;
/// # Ok(())
/// # }
/// ```
pub async fn serve_from_systemd_or_socket<F>(
    fallback_socket_path: Option<&Path>,
    controller: PipelineController,
    shutdown: F,
) -> Result<(), VarlinkError>
where
    F: Future<Output = ()>,
{
    if let Some(std_listener) = listenfd::ListenFd::from_env().take_unix_listener(0)? {
        info!(
            interface = INTERFACE_NAME,
            "adopted systemd socket-activated Varlink listener"
        );
        return serve_on_listener(std_listener, controller, shutdown).await;
    }

    let Some(path) = fallback_socket_path else {
        return Err(VarlinkError::Io(std::io::Error::new(
            std::io::ErrorKind::AddrNotAvailable,
            "no systemd LISTEN_FDS socket inherited and no fallback socket path provided",
        )));
    };

    serve_on_socket(path, controller, shutdown).await
}

/// Binds a Unix domain socket at `socket_path` and serves the
/// `uk.org.orangesquash.dp2` Varlink interface until `shutdown` resolves.
///
/// Any existing stale Unix socket file at `socket_path` is removed before
/// binding, and the socket file is removed on clean exit.
///
/// # Errors
///
/// Returns [`VarlinkError`] if binding the socket or serving connections fails.
///
/// # Examples
///
/// ```no_run
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
/// use dp2_varlink::serve_on_socket;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
///     SourceInfo {
///         name: "in".into(),
///         description: "In".into(),
///     },
///     SinkInfo {
///         name: "out".into(),
///         description: "Out".into(),
///     },
/// )?;
/// serve_on_socket("/tmp/dp2-example.sock", controller, std::future::pending()).await?;
/// # Ok(())
/// # }
/// ```
pub async fn serve_on_socket<P, F>(
    socket_path: P,
    controller: PipelineController,
    shutdown: F,
) -> Result<(), VarlinkError>
where
    P: AsRef<Path>,
    F: Future<Output = ()>,
{
    let socket_path = socket_path.as_ref();
    prepare_socket_path(socket_path)?;

    let listener = bind(socket_path)?;
    info!(
        socket = %socket_path.display(),
        interface = INTERFACE_NAME,
        "listening on Varlink socket"
    );

    let result = run_server(listener, controller, shutdown).await;
    let _ = std::fs::remove_file(socket_path);
    result
}

async fn run_server<F>(
    listener: Listener,
    controller: PipelineController,
    shutdown: F,
) -> Result<(), VarlinkError>
where
    F: Future<Output = ()>,
{
    let service = Dp2Service(Dp2Interface { controller });
    let server = Server::new(listener, service);

    tokio::select! {
        res = server.run() => res.map_err(VarlinkError::from),
        () = shutdown => {
            debug!("stopping Varlink server");
            Ok(())
        }
    }
}

fn prepare_socket_path(socket_path: &Path) -> Result<(), std::io::Error> {
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    match std::fs::symlink_metadata(socket_path) {
        Ok(meta) if meta.file_type().is_socket() => {
            std::fs::remove_file(socket_path)?;
        }
        Ok(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "refusing to remove non-socket path '{}'",
                    socket_path.display()
                ),
            ));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dp2_core::{
        EffectRegistry, SinkInfo, SourceInfo,
        testing::{FakeModelControl, FakeSourceFactory},
    };
    use futures_util::FutureExt;
    use pretty_assertions::assert_eq;

    use super::*;

    #[tokio::test]
    async fn watch_status_sends_the_current_status_and_then_each_change_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "none".into(),
                description: "Idle".into(),
            },
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        // A change before the stream starts must not reach it twice.
        controller.stop();
        controller.start()?;
        let mut replies = status_stream(controller.clone(), true);
        let effect_of = |reply: Option<Reply<StatusReply>>| {
            reply
                .and_then(Reply::into_parameters)
                .map(|reply| reply.status.active_effect.id)
        };

        let first = effect_of(replies.next().await);
        let pending = replies.next().now_or_never().is_some();
        controller.set_effect(EffectConfig::DepthMap(dp2_core::DepthMapConfig::default()))?;
        let second = effect_of(replies.next().await);

        assert_eq!(
            (first, pending, second),
            (
                Some("passthrough".to_owned()),
                false,
                Some("depth-map".to_owned())
            )
        );
        Ok(())
    }

    #[tokio::test]
    async fn watch_sources_sends_the_sources_and_then_each_change()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "none".into(),
                description: "Idle".into(),
            },
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_empty("cam0", "Front Camera");
        controller.set_source_factory(factory.clone());
        let mut replies = sources_stream(controller.clone(), true);

        let names = |reply: Option<Result<Reply<SourcesReply>, Dp2ServiceError>>| {
            reply
                .and_then(Result::ok)
                .and_then(Reply::into_parameters)
                .map(|sources| {
                    sources
                        .sources
                        .into_iter()
                        .map(|source| source.name)
                        .collect::<Vec<_>>()
                })
        };
        let initial = names(replies.next().await);
        factory.register_empty("cam1", "Back Camera");
        let after_plug = names(replies.next().await);

        assert_eq!(
            (initial, after_plug),
            (
                Some(vec!["cam0".to_owned()]),
                Some(vec!["cam0".to_owned(), "cam1".to_owned()])
            )
        );
        Ok(())
    }

    #[tokio::test]
    async fn watch_models_sends_the_state_and_then_each_change()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "none".into(),
                description: "Idle".into(),
            },
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        let control = Arc::new(FakeModelControl::new());
        control.set_manual(true);
        controller.set_model_control(control);
        let mut replies = models_stream(controller.clone(), true);

        let state = |reply: Option<Reply<ModelsStateReply>>| reply.and_then(Reply::into_parameters);
        let initial = state(replies.next().await);
        let queued = controller.refresh_models()?.job.id;
        let after_queue = state(replies.next().await);
        controller.cancel_model_job(queued)?;
        let after_cancel = state(replies.next().await);

        let idle = ModelsStateReply {
            models: Vec::new(),
            jobs: Vec::new(),
            downloads: DownloadPolicyInfo::Allowed,
        };
        let refreshing = ModelsStateReply {
            jobs: vec![ModelJobInfo {
                id: queued.into(),
                kind: JobKindInfo::RefreshModels,
                model: None,
                state: JobStateInfo::Waiting,
                result: None,
                received_bytes: None,
                total_bytes: None,
                message: None,
                refresh_results: Vec::new(),
            }],
            ..idle.clone()
        };
        assert_eq!(
            (initial, after_queue, after_cancel),
            (Some(idle.clone()), Some(refreshing), Some(idle))
        );
        Ok(())
    }
}
