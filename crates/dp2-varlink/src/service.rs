// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    future::Future,
    os::{
        fd::{AsFd, OwnedFd},
        unix::{fs::FileTypeExt, net::UnixListener as StdUnixListener},
    },
    path::Path,
    pin::Pin,
    sync::Arc,
};

use dp2_core::{
    EffectConfig, IdleDelay, JobHandle, JobId, ModelId, ModelJob, PipelineController, PreviewStage,
    PreviewWidth, SourceName, SourceStop, SourceTarget,
};
use futures_util::{
    Stream, StreamExt, future,
    stream::{self, FuturesUnordered},
};
use tokio::{io::Interest, net::UnixStream as TokioUnixStream};
use tokio_util::task::TaskTracker;
use tracing::{debug, info};
use zlink::{
    Call, Connection, Listener as _, Reply, Server, Service, interface,
    service::{HandleResult, MethodReply},
    tokio::unix::{Listener, Stream as UnixStream, bind},
};

use crate::{
    AckReply, CameraDiscoveryIssueInfo, CameraStateInfo, ColormapInfo, ComputeDeviceInfo,
    DepthMapSettings, DepthRangeInfo, DimensionsInfo, DownloadPolicyInfo, Dp2ServiceError,
    EffectGroupInfo, EffectInfo, EffectParameterInfo, EffectReply, EffectSettings, EffectsReply,
    ExecutionProviderInfo, InputFormatInfo, JobKindInfo, JobReply, JobResultInfo, JobStateInfo,
    JobsReply, ModelInfo, ModelJobInfo, ModelJobOutcomeInfo, ModelRefreshInfo, ModelStateInfo,
    ModelTierInfo, ModelsReply, ModelsStateReply, ParameterChoiceInfo, ParameterKindInfo,
    PreviewFrameInfo, PreviewReply, PreviewStageInfo, PreviewStreamInfo, RefreshStatusInfo,
    SourceDeviceInfo, SourceReply, SourcesReply, StatusReply, StatusSnapshot, VarlinkError,
    preview_output::{PreviewOutputs, no_preview_output},
    transport::{ClientSocket, ShutdownAck},
    work::{self, DeferredDrop, WorkLifetime, WorkQueue},
};

const MAX_CONNECTIONS: usize = 64;

/// Reverse-DNS Varlink interface name exposed by `dp2`.
pub const INTERFACE_NAME: &str = "uk.org.orangesquash.dp2";

/// Returns the description of the `uk.org.orangesquash.dp2` interface: its
/// types, methods and errors, as `GetInterfaceDescription` reports them.
///
/// # Examples
///
/// ```
/// let description = dp2_varlink::interface_description();
/// assert!(
///     description
///         .methods()
///         .any(|method| method.name().as_str() == "WatchStatus")
/// );
/// ```
#[must_use]
pub fn interface_description() -> &'static zlink::idl::Interface<'static> {
    <Dp2Interface as zlink::service::Interface<zlink::tokio::unix::Stream>>::DESCRIPTION
}

type ReplyItem<T> = Result<Reply<T>, Dp2ServiceError>;
type Replies<T> = Pin<Box<dyn Stream<Item = ReplyItem<T>> + Send>>;

fn deferred_reply<T: Send + 'static>(
    result: impl Future<Output = Result<T, Dp2ServiceError>> + Send + 'static,
) -> Replies<T> {
    Box::pin(stream::once(async move {
        result
            .await
            .map(|value| Reply::new(Some(value)).set_continues(Some(false)))
    }))
}

/// Builds the reply stream for a model request. Without `follow` it sends the
/// job's current state and ends. With `follow` it then sends each later state
/// of the job and ends after the reply that reports the job as finished.
fn job_stream(
    handle: impl Future<Output = Result<JobHandle, Dp2ServiceError>> + Send + 'static,
    follow: bool,
) -> Replies<JobReply> {
    Box::pin(
        stream::once(async move {
            match handle.await {
                Ok(handle) => job_updates(handle, follow),
                Err(err) => Box::pin(stream::once(future::ready(Err(err)))),
            }
        })
        .flatten(),
    )
}

fn job_updates(JobHandle { job, updates }: JobHandle, follow: bool) -> Replies<JobReply> {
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
    background: TaskTracker,
) -> Replies<ModelsStateReply> {
    let changes = controller.subscribe_models();
    snapshots(changes, more, background, move || {
        Ok(ModelsStateReply::from(controller.models_snapshot()))
    })
}

fn snapshots<T: Send + 'static>(
    changes: dp2_core::ChangeSubscription,
    more: bool,
    background: TaskTracker,
    read: impl Fn() -> Result<T, Dp2ServiceError> + Clone + Send + 'static,
) -> Replies<T> {
    Box::pin(stream::unfold(
        Some((changes, read, background, false)),
        move |state| async move {
            let (mut changes, read, background, wait) = state?;
            if wait {
                changes.changed().await;
            }
            let reply = work::read(background.clone(), read.clone())
                .await
                .map(|snapshot| Reply::new(Some(snapshot)).set_continues(Some(more)));
            let next = (more && reply.is_ok()).then_some((changes, read, background, true));
            Some((reply, next))
        },
    ))
}

/// Lists the sources for `ListSources` and `WatchSources`.
fn sources_reply(controller: &PipelineController) -> Result<SourcesReply, Dp2ServiceError> {
    let sources = controller
        .list_sources()
        .map_err(Dp2ServiceError::from)?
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
    background: TaskTracker,
) -> Replies<SourcesReply> {
    let changes = controller.subscribe_sources();
    snapshots(changes, more, background, move || {
        sources_reply(&controller)
    })
}

/// Which preview a client asked for, and how wide.
#[derive(Debug, Clone, Copy)]
struct PreviewRequest {
    stage: PreviewStage,
    width: PreviewWidth,
}

/// Reads the optional arguments of `GetPreview` and `WatchPreview`. The
/// stage defaults to the output.
fn preview_request(stage: Option<PreviewStageInfo>, max_width: Option<u32>) -> PreviewRequest {
    PreviewRequest {
        stage: stage.map_or(PreviewStage::Output, PreviewStage::from),
        width: max_width.map_or(PreviewWidth::DEFAULT, PreviewWidth::clamped),
    }
}

fn preview_reply(
    controller: &PipelineController,
    request: PreviewRequest,
) -> Result<PreviewReply, Dp2ServiceError> {
    let frame = controller
        .preview_frame(request.stage, request.width)
        .map_err(|e| Dp2ServiceError::PreviewFailed {
            message: e.to_string(),
        })?
        .map(PreviewFrameInfo::from);
    Ok(PreviewReply {
        frame,
        stream: None,
    })
}

/// Builds the reply stream for `WatchPreview`. It sends the newest frame of
/// the stage, and with `more` it sends the frame again after every change.
/// While a stream of the input stage is open, its lease keeps the input open
/// with the camera off. While a stream of the output stage is open, its watch
/// makes the effects render preview thumbnails. Changes that arrive while a
/// reply is being sent are
/// combined into the next reply, so a slow client receives fewer frames.
fn preview_stream(
    controller: PipelineController,
    request: PreviewRequest,
    more: bool,
    sources: &WorkQueue,
    background: TaskTracker,
) -> Replies<PreviewReply> {
    preview_replies(
        controller,
        request.stage,
        more,
        sources,
        background,
        move |controller| preview_reply(controller, request),
    )
}

fn preview_replies(
    controller: PipelineController,
    stage: PreviewStage,
    more: bool,
    sources: &WorkQueue,
    background: TaskTracker,
    read: impl Fn(&PipelineController) -> Result<PreviewReply, Dp2ServiceError> + Clone + Send + 'static,
) -> Replies<PreviewReply> {
    let changes = controller.subscribe_preview(stage);
    let output_watch =
        (more && stage == PreviewStage::Output).then(|| controller.watch_output_preview());
    let lease = (more && stage == PreviewStage::Input).then(|| {
        let controller = controller.clone();
        let background = background.clone();
        sources.submit(WorkLifetime::Request, move || {
            Ok(DeferredDrop::new(controller.lease_input()?, background))
        })
    });
    Box::pin(
        stream::once(async move {
            let lease = if let Some(lease) = lease {
                match lease.await {
                    Ok(opened) => Some(opened),
                    Err(err) => {
                        return Box::pin(stream::once(future::ready(Err(err)))) as Replies<_>;
                    }
                }
            } else {
                None
            };
            let replies = snapshots(changes, more, background, move || read(&controller));
            Box::pin(replies.map(move |reply| {
                let _held = (&lease, &output_watch);
                reply
            }))
        })
        .flatten(),
    )
}

fn job_reply(job: &ModelJob, continues: bool) -> Reply<JobReply> {
    Reply::new(Some(JobReply {
        job: job.clone().into(),
    }))
    .set_continues(Some(continues))
}

#[derive(Clone)]
struct Dp2Interface {
    controller: PipelineController,
    sources: WorkQueue,
    models: WorkQueue,
    previews: Arc<PreviewOutputs>,
    background: TaskTracker,
}

#[expect(
    clippy::unused_async,
    clippy::unused_async_trait_impl,
    reason = "zlink::interface awaits every generated method handler"
)]
#[interface(
    interface = "uk.org.orangesquash.dp2",
    types = [
        ColormapInfo,
        DepthMapSettings,
        DepthRangeInfo,
        DimensionsInfo,
        DownloadPolicyInfo,
        EffectGroupInfo,
        EffectInfo,
        EffectParameterInfo,
        EffectSettings,
        InputFormatInfo,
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
        CameraDiscoveryIssueInfo,
        ComputeDeviceInfo,
        ExecutionProviderInfo,
        ParameterChoiceInfo,
        ParameterKindInfo,
        PreviewFrameInfo,
        PreviewStreamInfo,
        PreviewStageInfo,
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

    #[zlink(more)]
    async fn get_effect(
        &self,
        _more: bool,
    ) -> impl Stream<Item = Result<Reply<EffectReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(work::read(self.background.clone(), move || {
            Ok(EffectReply {
                effect: EffectSettings::from(&controller.active_effect()),
            })
        }))
    }

    #[zlink(more)]
    async fn set_effect(
        &mut self,
        _more: bool,
        effect: EffectSettings,
    ) -> impl Stream<Item = Result<Reply<EffectReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.models.submit(WorkLifetime::Mutation, move || {
            let config = EffectConfig::try_from(effect)?;
            let applied = controller.set_effect(config)?;
            Ok(EffectReply {
                effect: EffectSettings::from(&applied),
            })
        }))
    }

    #[zlink(more)]
    async fn list_sources(
        &self,
        _more: bool,
    ) -> impl Stream<Item = Result<Reply<SourcesReply>, Dp2ServiceError>> + Unpin {
        sources_stream(self.controller.clone(), false, self.background.clone())
    }

    #[zlink(more)]
    async fn set_source(
        &mut self,
        _more: bool,
        name: Option<String>,
    ) -> impl Stream<Item = Result<Reply<SourceReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.sources.submit(WorkLifetime::Mutation, move || {
            let name = name.map(SourceName::try_from).transpose()?;
            let info = controller.switch_source(&SourceTarget::from(name))?;
            Ok(SourceReply {
                name: info.name.into(),
                description: info.description,
            })
        }))
    }

    #[zlink(more)]
    async fn import_video(
        &mut self,
        _more: bool,
        path: String,
        select: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<SourceReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.sources.submit(WorkLifetime::Mutation, move || {
            let device = controller.import_video(Path::new(&path), select.unwrap_or(true))?;
            Ok(SourceReply {
                name: device.name.into(),
                description: device.description,
            })
        }))
    }

    #[zlink(more)]
    async fn remove_video(
        &mut self,
        _more: bool,
        name: String,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.sources.submit(WorkLifetime::Mutation, move || {
            controller.remove_video(&SourceName::try_from(name)?)?;
            Ok(AckReply { ok: true })
        }))
    }

    #[zlink(more)]
    async fn list_models(
        &self,
        _more: bool,
        id: Option<String>,
    ) -> impl Stream<Item = Result<Reply<ModelsReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(work::read(self.background.clone(), move || {
            let snapshot = controller.models_snapshot();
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
        }))
    }

    #[zlink(more)]
    async fn set_model(
        &mut self,
        more: bool,
        id: String,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        let queued = self.models.submit(WorkLifetime::Mutation, move || {
            Ok(controller.select_model(&ModelId::new(id))?)
        });
        job_stream(queued, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn download_model(
        &mut self,
        more: bool,
        id: String,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        let queued = self.models.submit(WorkLifetime::Mutation, move || {
            Ok(controller.download_model(&ModelId::new(id))?)
        });
        job_stream(queued, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn refresh_models(
        &mut self,
        more: bool,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        let queued = self.models.submit(WorkLifetime::Mutation, move || {
            Ok(controller.refresh_models()?)
        });
        job_stream(queued, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn get_job(
        &mut self,
        more: bool,
        id: u64,
        notify_job_changes: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<JobReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        let watched = work::read(self.background.clone(), move || {
            Ok(controller.watch_model_job(JobId::from(id))?)
        });
        job_stream(watched, more && notify_job_changes.unwrap_or(false))
    }

    #[zlink(more)]
    async fn list_jobs(
        &self,
        _more: bool,
        id: Option<u64>,
        model: Option<String>,
    ) -> impl Stream<Item = Result<Reply<JobsReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(work::read(self.background.clone(), move || {
            let jobs = controller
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
            Ok(JobsReply { jobs })
        }))
    }

    #[zlink(more)]
    async fn set_downloads_allowed(
        &mut self,
        _more: bool,
        allowed: bool,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.models.submit(WorkLifetime::Mutation, move || {
            controller.set_downloads_allowed(allowed)?;
            Ok(AckReply { ok: true })
        }))
    }

    #[zlink(more)]
    async fn remove_model(
        &mut self,
        _more: bool,
        id: String,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.models.submit(WorkLifetime::Mutation, move || {
            controller.remove_model(&ModelId::new(id))?;
            Ok(AckReply { ok: true })
        }))
    }

    #[zlink(more)]
    async fn cancel_job(
        &mut self,
        _more: bool,
        id: u64,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.models.submit(WorkLifetime::Mutation, move || {
            controller.cancel_model_job(JobId::from(id))?;
            Ok(AckReply { ok: true })
        }))
    }

    #[zlink(more)]
    async fn get_preview(
        &self,
        _more: bool,
        max_width: Option<u32>,
        stage: Option<PreviewStageInfo>,
    ) -> impl Stream<Item = Result<Reply<PreviewReply>, Dp2ServiceError>> + Unpin {
        preview_stream(
            self.controller.clone(),
            preview_request(stage, max_width),
            false,
            &self.sources,
            self.background.clone(),
        )
    }

    #[zlink(more)]
    async fn watch_preview(
        &self,
        more: bool,
        stage: Option<PreviewStageInfo>,
        max_width: Option<u32>,
        stream: Option<bool>,
    ) -> impl Stream<Item = Result<Reply<PreviewReply>, Dp2ServiceError>> + Unpin {
        let request = preview_request(stage, max_width);
        if stream != Some(true) {
            return preview_stream(
                self.controller.clone(),
                request,
                more,
                &self.sources,
                self.background.clone(),
            );
        }
        if !more {
            return Box::pin(stream::once(future::ready(Err(
                Dp2ServiceError::PreviewFailed {
                    message: "preview video streams require a continuing WatchPreview call".into(),
                },
            )))) as Replies<_>;
        }
        if self.controller.preview_output().is_none() {
            return Box::pin(stream::once(future::ready(Err(no_preview_output())))) as Replies<_>;
        }
        let publisher = self.previews.lease(request.stage, self.background.clone());
        let replies = preview_replies(
            self.controller.clone(),
            request.stage,
            true,
            &self.sources,
            self.background.clone(),
            move |controller| publisher.publish(controller),
        );
        let mut previous = None;
        Box::pin(replies.filter(move |reply| {
            let Ok(reply) = reply else {
                return future::ready(true);
            };
            let stream = reply.parameters().and_then(|parameters| parameters.stream);
            future::ready(previous.replace(stream) != Some(stream))
        })) as Replies<_>
    }

    async fn reset_depth_state(&mut self) -> AckReply {
        self.controller.request_depth_reset();
        AckReply { ok: true }
    }

    #[zlink(more)]
    async fn stop(
        &mut self,
        _more: bool,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.sources.submit(WorkLifetime::Mutation, move || {
            controller.stop();
            Ok(AckReply { ok: true })
        }))
    }

    #[zlink(more)]
    async fn start(
        &mut self,
        _more: bool,
    ) -> impl Stream<Item = Result<Reply<AckReply>, Dp2ServiceError>> + Unpin {
        let controller = self.controller.clone();
        deferred_reply(self.sources.submit(WorkLifetime::Mutation, move || {
            controller.start()?;
            Ok(AckReply { ok: true })
        }))
    }

    async fn set_motion_compensation(&mut self, enabled: bool) -> AckReply {
        self.controller.set_motion_compensation(enabled);
        AckReply { ok: true }
    }

    async fn set_standby_after(&mut self, seconds: Option<u64>) -> AckReply {
        self.controller
            .set_standby_after(IdleDelay::from_seconds(seconds));
        AckReply { ok: true }
    }

    async fn set_release_model_after(&mut self, seconds: Option<u64>) -> AckReply {
        self.controller
            .set_release_model_after(IdleDelay::from_seconds(seconds));
        AckReply { ok: true }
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
    ) -> impl Stream<Item = Result<Reply<ModelsStateReply>, Dp2ServiceError>> + Unpin {
        models_stream(self.controller.clone(), more, self.background.clone())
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
        sources_stream(self.controller.clone(), more, self.background.clone())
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

struct ClientService {
    service: Dp2Service,
    shutdown: SourceStop,
    shutdown_ack: ShutdownAck,
}

impl Service<ClientSocket> for ClientService {
    type MethodCall<'de> = <Dp2Service as Service<ClientSocket>>::MethodCall<'de>;
    type ReplyParams<'ser> = <Dp2Service as Service<ClientSocket>>::ReplyParams<'ser>;
    type ReplyError<'ser> = <Dp2Service as Service<ClientSocket>>::ReplyError<'ser>;
    type ReplyStream = <Dp2Service as Service<ClientSocket>>::ReplyStream;
    type ReplyStreamParams = <Dp2Service as Service<ClientSocket>>::ReplyStreamParams;
    type ReplyStreamError = <Dp2Service as Service<ClientSocket>>::ReplyStreamError;
    type Upgrade = <Dp2Service as Service<ClientSocket>>::Upgrade;

    async fn handle<'ser>(
        &'ser mut self,
        call: &'ser Call<Self::MethodCall<'_>>,
        connection: &mut Connection<ClientSocket>,
        fds: Vec<OwnedFd>,
    ) -> HandleResult<
        Self::ReplyParams<'ser>,
        Self::ReplyStream,
        Self::ReplyError<'ser>,
        Self::Upgrade,
    > {
        let (reply, fds) = self.service.handle(call, connection, fds).await;
        if matches!(
            call.method(),
            __Dp2ServiceMethodCall::__Field0(__Dp2InterfaceUserMethods::Shutdown(_))
        ) && matches!(&reply, MethodReply::Single(Some(_)))
        {
            if !call.oneway() {
                self.shutdown_ack.expect_flush();
            }
            self.shutdown.request();
        }
        match reply {
            // zlink only suppresses single replies to oneway calls.
            MethodReply::Multi(mut replies) if call.oneway() => {
                tokio::select! {
                    biased;
                    () = self.shutdown.requested() => {}
                    _ = replies.next() => {}
                }
                (MethodReply::Single(None), Vec::new())
            }
            reply => (reply, fds),
        }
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
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
/// use dp2_varlink::serve_on_listener;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let listener = UnixListener::bind("/tmp/dp2-systemd.sock")?;
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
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
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
/// use dp2_varlink::serve_from_systemd_or_socket;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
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
/// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
/// use dp2_varlink::serve_on_socket;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::default(),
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
    let (sources, source_worker) = WorkQueue::new();
    let (models, model_worker) = WorkQueue::new();
    let background = TaskTracker::new();
    let interface = Dp2Interface {
        controller,
        sources,
        models,
        previews: Arc::default(),
        background: background.clone(),
    };

    let close = SourceStop::new();
    let (result, (), ()) = tokio::join!(
        biased;
        serve_clients(listener, interface, shutdown, &close),
        source_worker.run(&close),
        model_worker.run(&close),
    );
    // A source operation can still start a blocking task to drop an unclaimed
    // lease.
    background.close();
    background.wait().await;
    debug!("stopped Varlink server");
    result
}

async fn serve_clients<F>(
    mut listener: Listener,
    interface: Dp2Interface,
    shutdown: F,
    close: &SourceStop,
) -> Result<(), VarlinkError>
where
    F: Future<Output = ()>,
{
    let mut clients = FuturesUnordered::new();
    tokio::pin!(shutdown);
    let result = loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break Ok(()),
            () = close.requested() => break Ok(()),
            Some(()) = clients.next() => {}
            accepted = listener.accept() => match accepted {
                Ok(Some(connection)) if clients.len() < MAX_CONNECTIONS => {
                    clients.push(serve_client(connection, interface.clone(), close));
                }
                Ok(Some(_)) => debug!(MAX_CONNECTIONS, "Varlink connection limit reached"),
                Ok(None) => break Ok(()),
                Err(err) => break Err(err.into()),
            }
        }
    };
    drop(listener);
    close.request();
    if result.is_err() {
        interface.controller.request_shutdown();
    }
    while clients.next().await.is_some() {}
    result
}

async fn serve_client(
    connection: Connection<UnixStream>,
    interface: Dp2Interface,
    close: &SourceStop,
) {
    // A separate readiness registration leaves zlink's socket readiness intact.
    let peer = connection
        .read()
        .read_half()
        .as_fd()
        .try_clone_to_owned()
        .and_then(|fd| TokioUnixStream::from_std(fd.into()));
    let peer = match peer {
        Ok(peer) => peer,
        Err(err) => {
            debug!(error = %err, "could not monitor Varlink connection");
            return;
        }
    };
    let shutdown_ack = ShutdownAck::default();
    let service = ClientService {
        service: Dp2Service(interface),
        shutdown: close.clone(),
        shutdown_ack: shutdown_ack.clone(),
    };
    // A zlink server awaits each socket write before serving another
    // connection.
    let connection = Connection::new(ClientSocket::from_accepted(
        connection,
        shutdown_ack.clone(),
    ));
    let client = Server::new(NoMoreConnections::default(), service).with_connections([connection]);
    // The server is polled first, so it reads and starts the calls that a
    // client sent just before it closed the connection. Acting on the close
    // first would drop them.
    tokio::select! {
        biased;
        result = client.run_until(shutdown_ack.close_when(close)) => {
            if let Err(err) = result {
                debug!(error = %err, "Varlink connection ended");
            }
        }
        result = peer_disconnected(&peer) => {
            if let Err(err) = result {
                debug!(error = %err, "could not monitor Varlink connection");
            }
        }
    }
}

async fn peer_disconnected(peer: &TokioUnixStream) -> std::io::Result<()> {
    loop {
        if peer.ready(Interest::WRITABLE).await?.is_write_closed() {
            return Ok(());
        }
        // Ignore ordinary writability on this registration. A close event
        // stays ready even if it arrives while writability is being cleared.
        let _: std::io::Result<()> = peer.try_io(Interest::WRITABLE, || {
            Err(std::io::ErrorKind::WouldBlock.into())
        });
    }
}

#[derive(Debug, Default)]
struct NoMoreConnections(bool);

impl zlink::Listener for NoMoreConnections {
    type Socket = ClientSocket;

    async fn accept(&mut self) -> zlink::Result<Option<Connection<ClientSocket>>> {
        if std::mem::replace(&mut self.0, true) {
            return future::pending().await;
        }
        Ok(None)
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
            // A socket that accepts a connection belongs to a running daemon
            // or to systemd's socket unit, and removing it would cut clients
            // off from that listener.
            if std::os::unix::net::UnixStream::connect(socket_path).is_ok() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AddrInUse,
                    format!(
                        "something already listens on '{}': stop that daemon or its socket unit, or choose another socket",
                        socket_path.display()
                    ),
                ));
            }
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
    use std::{
        sync::{Arc, Mutex, mpsc},
        time::Duration,
    };

    use dp2_core::{
        CameraDiscoveryIssue, ChangeSubscription, DeviceFrame, Dimensions, EffectRegistry,
        ErrorCause, Pipeline, PixelFormat, SinkInfo, SourceError, SourceFactory, SourceName,
        SourceTarget, VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource,
        testing::{
            FakeClock, FakeDepthEstimator, FakeModelControl, FakeSourceFactory, FakeVideoSource,
            SpyVideoSink,
        },
    };
    use futures_util::FutureExt;
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::Dp2VarlinkClient;

    #[test]
    fn a_socket_that_something_listens_on_is_left_in_place()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dp2");
        let listener = std::os::unix::net::UnixListener::bind(&path)?;

        let with_a_listener = prepare_socket_path(&path).map_err(|err| err.kind());
        let kept = path.exists();
        drop(listener);
        let abandoned = prepare_socket_path(&path).map_err(|err| err.kind());

        assert_eq!(
            (with_a_listener, kept, abandoned, path.exists()),
            (Err(std::io::ErrorKind::AddrInUse), true, Ok(()), false)
        );
        Ok(())
    }

    fn test_controller() -> Result<PipelineController, dp2_core::EffectError> {
        PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
    }

    #[tokio::test]
    async fn the_server_closes_connections_above_the_limit()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::AsyncReadExt;

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-robust.sock");
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, test_controller()?, async {
            let _ = stopped.await;
        });
        let clients = async {
            let mut connected = Vec::new();
            for _ in 0..64 {
                let mut client = Dp2VarlinkClient::connect(&socket).await?;
                client.get_status().await?;
                connected.push(client);
            }
            let mut excess = TokioUnixStream::connect(&socket).await?;
            let mut received = Vec::new();
            excess.read_to_end(&mut received).await?;
            assert_eq!(received, Vec::<u8>::new());
            connected[0].get_status().await?;
            let _ = shutdown.send(());
            Ok::<_, Box<dyn std::error::Error>>(())
        };

        let (server, clients) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, clients)
        })
        .await?;
        server?;
        clients
    }

    #[tokio::test]
    async fn a_one_way_call_is_served_when_the_client_closes_at_once()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::AsyncWriteExt;

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-oneway.sock");
        let controller = test_controller()?;
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, controller.clone(), async {
            let _ = stopped.await;
        });
        let clients = async {
            // The request and the close reach the server together, so the
            // server must read what the client sent before it acts on the
            // close. Stopping and starting several times gives the two
            // events several chances to arrive in one wake-up.
            for _ in 0..20 {
                let mut changes = controller.subscribe_status();
                let mut client = TokioUnixStream::connect(&socket).await?;
                client
                    .write_all(b"{\"method\":\"uk.org.orangesquash.dp2.Stop\",\"oneway\":true}\0")
                    .await?;
                drop(client);
                while !controller.is_stopped() {
                    changes.changed().await;
                }
                controller.start()?;
            }
            let _ = shutdown.send(());
            Ok::<_, Box<dyn std::error::Error>>(())
        };

        let (server, clients) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, clients)
        })
        .await?;
        server?;
        clients
    }

    #[tokio::test]
    async fn the_request_limit_includes_the_terminator_and_resets_each_message()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-robust.sock");
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, test_controller()?, async {
            let _ = stopped.await;
        });
        let client = async {
            let mut socket = BufReader::new(TokioUnixStream::connect(&socket).await?);
            let mut request = br#"{"method":"uk.org.orangesquash.dp2.ResetDepthState"}"#.to_vec();
            request.resize(64 * 1024 - 1, b' ');
            request.push(0);

            for _ in 0..2 {
                socket.get_mut().write_all(&request).await?;
                let mut reply = Vec::new();
                socket.read_until(0, &mut reply).await?;
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&reply[..reply.len() - 1])?,
                    serde_json::json!({ "parameters": { "ok": true }, "continues": false })
                );
            }

            let terminator = request.last_mut().expect("request terminator");
            *terminator = b' ';
            socket.get_mut().write_all(&request).await?;
            let mut received = Vec::new();
            socket.read_to_end(&mut received).await?;
            assert_eq!(received, Vec::<u8>::new());
            let _ = shutdown.send(());
            Ok::<_, Box<dyn std::error::Error>>(())
        };
        let (server, client) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, client)
        })
        .await?;
        server?;
        client
    }

    fn blocked_socket() -> Result<(Connection<UnixStream>, TokioUnixStream, usize), VarlinkError> {
        use std::{io::Write as _, os::unix::net::UnixStream as StdUnixStream};

        let (mut server, peer) = StdUnixStream::pair()?;
        server.set_nonblocking(true)?;
        peer.set_nonblocking(true)?;
        let mut queued = 0;
        loop {
            match server.write(&[b' '; 8192]) {
                Ok(written) => queued += written,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err.into()),
            }
        }
        Ok((
            Connection::new(UnixStream::try_from(server)?),
            TokioUnixStream::from_std(peer)?,
            queued,
        ))
    }

    fn test_interface(controller: PipelineController) -> Dp2Interface {
        Dp2Interface {
            controller,
            previews: Arc::default(),
            sources: WorkQueue::new().0,
            models: WorkQueue::new().0,
            background: TaskTracker::new(),
        }
    }

    #[tokio::test]
    async fn a_client_with_no_write_progress_is_disconnected()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (connection, mut peer, queued) = blocked_socket()?;
        peer.write_all(b"{\"method\":\"uk.org.orangesquash.dp2.GetStatus\"}\0")
            .await?;
        let close = SourceStop::new();
        let interface = test_interface(test_controller()?);
        tokio::time::timeout(
            Duration::from_secs(8),
            serve_client(connection, interface, &close),
        )
        .await?;
        let mut received = Vec::new();
        peer.read_to_end(&mut received).await?;
        assert_eq!(received, vec![b' '; queued]);
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_flushes_its_acknowledgement_after_the_stop_signal()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let controller = test_controller()?;
        let shutdown = controller.shutdown_signal();
        let (connection, mut peer, queued) = blocked_socket()?;
        let server = Box::pin(serve_client(
            connection,
            test_interface(controller),
            &shutdown,
        ));
        let client = async {
            peer.write_all(b"{\"method\":\"uk.org.orangesquash.dp2.Shutdown\"}\0")
                .await?;
            shutdown.requested().await;
            let mut received = Vec::new();
            peer.read_to_end(&mut received).await?;
            let (prefix, reply) = received.split_at(queued);
            let ack = reply
                .strip_suffix(&[0])
                .map(serde_json::from_slice)
                .transpose()?;
            assert_eq!(prefix, vec![b' '; queued].as_slice());
            assert_eq!(
                ack,
                Some(serde_json::json!({ "parameters": { "ok": true }, "continues": false }))
            );
            Ok::<_, Box<dyn std::error::Error>>(())
        };
        let ((), client) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(server, client)
        })
        .await?;
        client
    }

    #[tokio::test]
    async fn shutdown_closes_a_connection_that_never_reads_the_acknowledgement()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let controller = test_controller()?;
        let shutdown = controller.shutdown_signal();
        let (connection, mut peer, queued) = blocked_socket()?;
        peer.write_all(b"{\"method\":\"uk.org.orangesquash.dp2.Shutdown\"}\0")
            .await?;
        tokio::time::timeout(
            Duration::from_secs(3),
            serve_client(connection, test_interface(controller), &shutdown),
        )
        .await?;

        let mut received = Vec::new();
        peer.read_to_end(&mut received).await?;
        assert_eq!(
            (received, shutdown.is_requested()),
            (vec![b' '; queued], true)
        );
        Ok(())
    }

    struct GatedImport {
        sources: FakeSourceFactory,
        started: tokio::sync::Notify,
        release: Mutex<mpsc::Receiver<()>>,
    }

    impl SourceFactory for GatedImport {
        fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
            self.sources.list_sources()
        }

        fn subscribe(&self) -> ChangeSubscription {
            self.sources.subscribe()
        }

        fn open_source(
            &self,
            target: &SourceTarget,
            stop: SourceStop,
        ) -> Result<Box<dyn VideoSource>, SourceError> {
            self.sources.open_source(target, stop)
        }

        fn import_video(&self, path: &Path) -> Result<VideoDeviceDescriptor, SourceError> {
            self.started.notify_one();
            self.release
                .lock()
                .expect("the import gate was poisoned")
                .recv_timeout(Duration::from_secs(3))
                .map_err(|_| SourceError::NoDefaultSource)?;
            self.sources.import_video(path)
        }

        fn remove_video(&self, name: &SourceName) -> Result<(), SourceError> {
            self.sources.remove_video(name)
        }
    }

    #[tokio::test]
    async fn a_second_client_gets_status_while_an_import_is_preparing()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink.sock");
        let (release, gate) = mpsc::channel();
        let factory = Arc::new(GatedImport {
            sources: FakeSourceFactory::new(),
            started: tokio::sync::Notify::new(),
            release: Mutex::new(gate),
        });
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, controller, async move {
            let _ = stopped.await;
        });
        let clients = async {
            let importer = async {
                Dp2VarlinkClient::connect(&socket)
                    .await?
                    .import_video("/tmp/varlink-clip.webm", true)
                    .await
            };
            let observer = async {
                let mut client = Dp2VarlinkClient::connect(&socket).await?;
                factory.started.notified().await;
                let before = client.get_status().await?;
                release.send(())?;
                Ok::<_, Box<dyn std::error::Error>>(before)
            };
            let result = tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(importer, observer)
            })
            .await;
            let _ = shutdown.send(());
            result
        };
        let (server_result, results) = tokio::join!(server, clients);
        server_result?;
        let (imported, before) = results?;
        assert_eq!(
            (before?.source_name, imported?),
            (
                None,
                SourceReply {
                    name: "dp2-video-varlink-clip".into(),
                    description: "Video: varlink-clip".into(),
                }
            )
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::deferred_reply(false)]
    #[case::oneway(true)]
    #[tokio::test]
    async fn shutdown_closes_client_connections_before_waiting_for_control_work(
        #[case] oneway: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            sync::oneshot,
        };

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-lifecycle-merge.sock");
        let (release, gate) = mpsc::channel();
        let factory = Arc::new(GatedImport {
            sources: FakeSourceFactory::new(),
            started: tokio::sync::Notify::new(),
            release: Mutex::new(gate),
        });
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        let (shutdown, stopped) = oneshot::channel();
        let (finished, mut drained) = oneshot::channel();
        let server = async {
            let result = serve_on_socket(&socket, controller, async {
                let _ = stopped.await;
            })
            .await;
            let _ = finished.send(());
            result
        };
        let client = async {
            let mut importing = tokio::net::UnixStream::connect(&socket).await?;
            let mut call = serde_json::to_vec(&serde_json::json!({
                "method": "uk.org.orangesquash.dp2.ImportVideo",
                "parameters": { "path": "/tmp/clip.webm" },
                "oneway": oneway,
            }))?;
            call.push(0);
            importing.write_all(&call).await?;
            factory.started.notified().await;
            shutdown.send(()).expect("server is waiting for shutdown");
            let mut reply = Vec::new();
            importing.read_to_end(&mut reply).await?;
            assert_eq!(
                (reply, drained.try_recv()),
                (vec![], Err(oneshot::error::TryRecvError::Empty))
            );
            release.send(())?;
            drained.await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        };

        let (server, client) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, client)
        })
        .await?;
        server?;
        client
    }

    #[tokio::test]
    async fn shutdown_waits_for_readback_after_closing_the_preview_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            sync::oneshot,
        };

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-lifecycle-merge.sock");
        let (release, gate) = mpsc::channel();
        let readback = Arc::new(GatedReadback {
            started: tokio::sync::Notify::new(),
            release: Mutex::new(gate),
        });
        let source = FakeVideoSource::from_frames(
            "in",
            "Input",
            vec![VideoFrame::on_device(readback.clone(), 0, 0)],
        );
        let sink = SpyVideoSink::new("out", "Output");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )?;
        Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        )
        .step()?;
        let shutdown = controller.shutdown_signal();
        let (finished, mut drained) = oneshot::channel();
        let server = async {
            let result = serve_on_socket(&socket, controller, shutdown.requested()).await;
            let _ = finished.send(());
            result
        };
        let client = async {
            let mut watch = tokio::net::UnixStream::connect(&socket).await?;
            watch
                .write_all(b"{\"method\":\"uk.org.orangesquash.dp2.WatchPreview\",\"more\":true}\0")
                .await?;
            readback.started.notified().await;
            Dp2VarlinkClient::connect(&socket).await?.shutdown().await?;
            let mut reply = Vec::new();
            watch.read_to_end(&mut reply).await?;
            assert_eq!(
                (reply, drained.try_recv()),
                (vec![], Err(oneshot::error::TryRecvError::Empty))
            );
            release.send(())?;
            drained.await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        };
        let (server, client) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, client)
        })
        .await?;
        server?;
        client
    }

    #[derive(Debug)]
    struct GatedReadback {
        started: tokio::sync::Notify,
        release: Mutex<mpsc::Receiver<()>>,
    }

    impl DeviceFrame for GatedReadback {
        fn dimensions(&self) -> Dimensions {
            Dimensions::new(1, 1).expect("one pixel")
        }

        fn format(&self) -> PixelFormat {
            PixelFormat::Rgb8
        }

        fn download(&self) -> Result<Vec<u8>, ErrorCause> {
            self.started.notify_one();
            self.release
                .lock()
                .expect("readback gate")
                .recv_timeout(Duration::from_secs(10))
                .map_err(ErrorCause::new)?;
            Ok(vec![0; 3])
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[tokio::test]
    async fn watch_status_sends_the_current_status_and_then_each_change_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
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
    async fn watch_status_reports_when_the_camera_discovery_issue_appears_and_clears()
    -> Result<(), dp2_core::EffectError> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        let mut replies = status_stream(controller.clone(), true);
        let issue_of = |reply: Option<Reply<StatusReply>>| {
            reply
                .and_then(Reply::into_parameters)
                .map(|reply| reply.status.camera_discovery_issue)
        };

        let initial = issue_of(replies.next().await);
        controller.set_camera_discovery_issue(Some(CameraDiscoveryIssue::NoActiveSeat));
        let unavailable = issue_of(replies.next().now_or_never().flatten());
        controller.set_camera_discovery_issue(None);
        let cleared = issue_of(replies.next().now_or_never().flatten());

        assert_eq!(
            (initial, unavailable, cleared),
            (
                Some(None),
                Some(Some(CameraDiscoveryIssueInfo::NoActiveSeat)),
                Some(None)
            )
        );
        Ok(())
    }

    #[tokio::test]
    async fn requesting_a_preview_stream_without_a_publisher_returns_a_preview_error()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-preview.sock");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, controller, async {
            let _ = stopped.await;
        });

        let client = async {
            let result = tokio::time::timeout(Duration::from_secs(2), async {
                let mut connection = BufReader::new(TokioUnixStream::connect(&socket).await?);
                connection.write_all(concat!(
                    r#"{"method":"uk.org.orangesquash.dp2.WatchPreview","more":true,"parameters":{"stream":true}}"#,
                    "\0",
                ).as_bytes()).await?;
                let mut reply = Vec::new();
                connection.read_until(0, &mut reply).await?;
                reply.pop();
                Ok::<serde_json::Value, Box<dyn std::error::Error>>(serde_json::from_slice(&reply)?)
            }).await;
            let _ = shutdown.send(());
            result?
        };
        let (server, reply) = tokio::join!(server, client);
        server?;
        assert_eq!(reply?["error"], "uk.org.orangesquash.dp2.PreviewFailed");
        Ok(())
    }

    #[tokio::test]
    async fn following_the_output_preview_keeps_a_watch_on_it()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-watch.sock");
        let demand = dp2_core::OutputPreviewDemand::default();
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .output_preview_demand(demand.clone())
        .build()?;
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, controller, async {
            let _ = stopped.await;
        });

        let client = async {
            let watched = tokio::time::timeout(Duration::from_secs(2), async {
                let mut connection = BufReader::new(TokioUnixStream::connect(&socket).await?);
                connection
                    .write_all(
                        concat!(
                            r#"{"method":"uk.org.orangesquash.dp2.WatchPreview","more":true}"#,
                            "\0",
                        )
                        .as_bytes(),
                    )
                    .await?;
                let mut reply = Vec::new();
                connection.read_until(0, &mut reply).await?;
                Ok::<bool, Box<dyn std::error::Error>>(demand.is_watched())
            })
            .await;
            let _ = shutdown.send(());
            watched?
        };
        let before = demand.is_watched();
        let (server, during) = tokio::join!(server, client);
        server?;

        assert_eq!((before, during?, demand.is_watched()), (false, true, false));
        Ok(())
    }

    #[tokio::test]
    async fn disconnecting_a_quiet_input_preview_closes_the_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink-robust.sock");
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_empty("cam0", "Front Camera");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        controller.switch_source(&SourceTarget::named("cam0").expect("camera name"))?;
        controller.stop();
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = serve_on_socket(&socket, controller, async {
            let _ = stopped.await;
        });

        let client = async {
            let result = tokio::time::timeout(Duration::from_secs(2), async {
                let mut preview = Dp2VarlinkClient::connect(&socket).await?;
                {
                    let replies = preview.watch_preview(PreviewStage::Input, None).await?;
                    tokio::pin!(replies);
                    assert_eq!(
                        (replies.next().await.transpose()?, factory.open_sources()),
                        (Some(None), 1)
                    );
                }
                drop(preview);
                tokio::task::spawn_blocking(move || factory.wait_for_open_sources(0)).await?;
                Ok::<_, Box<dyn std::error::Error>>(())
            })
            .await;
            let _ = shutdown.send(());
            result?
        };
        let (server, client) = tokio::join!(server, client);
        server?;
        client?;
        Ok(())
    }

    #[tokio::test]
    async fn an_abandoned_queued_preview_skips_opening_the_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_empty("cam0", "Front Camera");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        controller.switch_source(&SourceTarget::named("cam0").expect("camera name"))?;
        controller.stop();
        let (opened, camera_opened) = tokio::sync::oneshot::channel();
        factory.on_next_open(move || {
            let _ = opened.send(());
        });
        let (sources, worker) = WorkQueue::new();
        let background = TaskTracker::new();
        let replies = preview_stream(
            controller,
            PreviewRequest {
                stage: PreviewStage::Input,
                width: PreviewWidth::DEFAULT,
            },
            true,
            &sources,
            background.clone(),
        );
        drop(replies);
        let (selected, selection_applied) = tokio::sync::oneshot::channel();
        drop(sources.submit(WorkLifetime::Mutation, move || {
            let _ = selected.send(());
            Ok(())
        }));
        drop(sources);

        tokio::time::timeout(Duration::from_secs(5), worker.run(&SourceStop::new())).await?;
        background.close();
        tokio::time::timeout(Duration::from_secs(5), background.wait()).await?;

        let mut camera_opened = camera_opened;
        assert_eq!(
            (camera_opened.try_recv(), selection_applied.await),
            (
                Err(tokio::sync::oneshot::error::TryRecvError::Empty),
                Ok(())
            )
        );
        Ok(())
    }

    #[tokio::test]
    async fn an_input_preview_stream_keeps_the_input_of_a_stopped_camera_open()
    -> Result<(), Box<dyn std::error::Error>> {
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_empty("cam0", "Front Camera");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        controller.switch_source(
            &dp2_core::SourceTarget::named("cam0").expect("a test source has a name"),
        )?;
        controller.stop();
        let request = |stage| PreviewRequest {
            stage,
            width: PreviewWidth::DEFAULT,
        };

        let (sources, worker) = WorkQueue::new();
        let worker = tokio::spawn(async move { worker.run(&SourceStop::new()).await });
        let background = TaskTracker::new();
        let mut output = preview_stream(
            controller.clone(),
            request(PreviewStage::Output),
            true,
            &sources,
            background.clone(),
        );
        let output_first = output.next().await;
        let open_for_output = factory.open_sources();
        let mut input = preview_stream(
            controller.clone(),
            request(PreviewStage::Input),
            true,
            &sources,
            background.clone(),
        );
        let input_first = output_first.and(input.next().await);
        let open_for_input = factory.open_sources();
        drop(input);
        drop(sources);
        worker.await?;
        background.close();
        tokio::time::timeout(Duration::from_secs(5), background.wait()).await?;

        let frame = |reply: Option<Result<Reply<PreviewReply>, Dp2ServiceError>>| {
            reply
                .and_then(Result::ok)
                .and_then(Reply::into_parameters)
                .map(|preview| preview.frame)
        };
        assert_eq!(
            (
                frame(input_first),
                open_for_output,
                open_for_input,
                factory.open_sources()
            ),
            (Some(None), 0, 1, 0)
        );
        Ok(())
    }

    #[tokio::test]
    async fn watch_sources_sends_the_sources_and_then_each_change()
    -> Result<(), Box<dyn std::error::Error>> {
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_empty("cam0", "Front Camera");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .build()?;
        let mut replies = sources_stream(controller.clone(), true, TaskTracker::new());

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
        let control = Arc::new(FakeModelControl::new());
        control.set_manual(true);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .models(control)
        .build()?;
        let mut replies = models_stream(controller.clone(), true, TaskTracker::new());

        let state = |reply: Option<ReplyItem<ModelsStateReply>>| {
            reply.and_then(Result::ok).and_then(Reply::into_parameters)
        };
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
