// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::Path;

use dp2_core::{EffectConfig, IdleDelay, PreviewStage, PreviewWidth};
use futures_util::StreamExt;
use zlink::{
    proxy,
    tokio::unix::{Stream, connect},
};

use crate::{
    Dp2ServiceError, EffectInfo, EffectSettings, JobStateInfo, ModelJobInfo, ModelsReply,
    ModelsStateReply, PreviewFrameInfo, PreviewStreamInfo, SourceDeviceInfo, SourceReply,
    StatusSnapshot, VarlinkError,
    types::{
        AckReply, EffectReply, EffectsReply, JobReply, JobsReply, PreviewReply, PreviewStageInfo,
        SourcesReply, StatusReply,
    },
};

#[proxy("uk.org.orangesquash.dp2")]
trait Dp2Proxy {
    async fn get_status(&mut self) -> zlink::Result<Result<StatusReply, ()>>;
    #[zlink(more)]
    async fn watch_status(
        &mut self,
    ) -> zlink::Result<impl futures_util::Stream<Item = zlink::Result<Result<StatusReply, ()>>>>;
    #[zlink(more)]
    async fn watch_models(
        &mut self,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<ModelsStateReply, Dp2ServiceError>>>,
    >;
    async fn list_effects(&mut self) -> zlink::Result<Result<EffectsReply, ()>>;
    async fn get_effect(&mut self) -> zlink::Result<Result<EffectReply, Dp2ServiceError>>;
    async fn set_effect(
        &mut self,
        effect: &EffectSettings,
    ) -> zlink::Result<Result<EffectReply, Dp2ServiceError>>;
    async fn list_sources(&mut self) -> zlink::Result<Result<SourcesReply, Dp2ServiceError>>;
    async fn set_source(
        &mut self,
        name: Option<&str>,
    ) -> zlink::Result<Result<SourceReply, Dp2ServiceError>>;
    async fn import_video(
        &mut self,
        path: &str,
        select: Option<bool>,
    ) -> zlink::Result<Result<SourceReply, Dp2ServiceError>>;
    async fn remove_video(
        &mut self,
        name: &str,
    ) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    async fn list_models(
        &mut self,
        id: Option<&str>,
    ) -> zlink::Result<Result<ModelsReply, Dp2ServiceError>>;
    async fn set_model(
        &mut self,
        id: &str,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<Result<JobReply, Dp2ServiceError>>;
    #[zlink(more, rename = "SetModel")]
    async fn follow_set_model(
        &mut self,
        id: &str,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<JobReply, Dp2ServiceError>>>,
    >;
    async fn download_model(
        &mut self,
        id: &str,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<Result<JobReply, Dp2ServiceError>>;
    #[zlink(more, rename = "DownloadModel")]
    async fn follow_download_model(
        &mut self,
        id: &str,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<JobReply, Dp2ServiceError>>>,
    >;
    async fn refresh_models(
        &mut self,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<Result<JobReply, Dp2ServiceError>>;
    #[zlink(more, rename = "RefreshModels")]
    async fn follow_refresh_models(
        &mut self,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<JobReply, Dp2ServiceError>>>,
    >;
    async fn list_jobs(
        &mut self,
        id: Option<u64>,
        model: Option<&str>,
    ) -> zlink::Result<Result<JobsReply, Dp2ServiceError>>;
    async fn get_job(
        &mut self,
        id: u64,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<Result<JobReply, Dp2ServiceError>>;
    #[zlink(more, rename = "GetJob")]
    async fn follow_job(
        &mut self,
        id: u64,
        notify_job_changes: Option<bool>,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<JobReply, Dp2ServiceError>>>,
    >;
    async fn remove_model(&mut self, id: &str) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    #[zlink(more)]
    async fn watch_sources(
        &mut self,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<SourcesReply, Dp2ServiceError>>>,
    >;
    async fn set_downloads_allowed(
        &mut self,
        allowed: bool,
    ) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    async fn cancel_job(&mut self, id: u64) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    async fn get_preview(
        &mut self,
        max_width: Option<u32>,
        stage: Option<PreviewStageInfo>,
    ) -> zlink::Result<Result<PreviewReply, Dp2ServiceError>>;
    #[zlink(more)]
    async fn watch_preview(
        &mut self,
        stage: Option<PreviewStageInfo>,
        max_width: Option<u32>,
        stream: Option<bool>,
    ) -> zlink::Result<
        impl futures_util::Stream<Item = zlink::Result<Result<PreviewReply, Dp2ServiceError>>>,
    >;
    async fn reset_depth_state(&mut self) -> zlink::Result<Result<AckReply, ()>>;
    async fn set_motion_compensation(
        &mut self,
        enabled: bool,
    ) -> zlink::Result<Result<AckReply, ()>>;
    async fn set_standby_after(
        &mut self,
        seconds: Option<u64>,
    ) -> zlink::Result<Result<AckReply, ()>>;
    async fn set_release_model_after(
        &mut self,
        seconds: Option<u64>,
    ) -> zlink::Result<Result<AckReply, ()>>;
    async fn stop(&mut self) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    async fn start(&mut self) -> zlink::Result<Result<AckReply, Dp2ServiceError>>;
    async fn shutdown(&mut self) -> zlink::Result<Result<AckReply, ()>>;
}

/// Typed Varlink client for controlling a running `dp2` daemon.
pub struct Dp2VarlinkClient {
    connection: zlink::Connection<Stream>,
}

impl Dp2VarlinkClient {
    /// Connects to a `dp2` Varlink Unix socket at `socket_path`.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError::Transport`] if connecting to the Unix socket
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _status = client.get_status().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn connect<P: AsRef<Path>>(socket_path: P) -> Result<Self, VarlinkError> {
        let connection = connect(socket_path.as_ref()).await?;
        Ok(Self { connection })
    }

    /// Queries the current [`StatusSnapshot`] from the running daemon.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let status = client.get_status().await?;
    /// assert_eq!(status.sink_name, "dp2-depth");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_status(&mut self) -> Result<StatusSnapshot, VarlinkError> {
        let reply = self
            .connection
            .get_status()
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(reply.status)
    }

    /// Returns a stream of the daemon's status: the current status, and then
    /// the status after every change. While frames are processed, the metrics
    /// change at most once a second.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the call fails. Each item of the stream is
    /// an error if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    /// use futures_util::StreamExt;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let mut statuses = std::pin::pin!(client.watch_status().await?);
    /// while let Some(status) = statuses.next().await {
    ///     println!("{:?}", status?.state);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn watch_status(
        &mut self,
    ) -> Result<
        impl futures_util::Stream<Item = Result<StatusSnapshot, VarlinkError>> + '_,
        VarlinkError,
    > {
        let replies = self.connection.watch_status().await?;
        Ok(replies.map(|reply| -> Result<_, VarlinkError> {
            Ok(reply?.map_err(|()| VarlinkError::EmptyErrorReply)?.status)
        }))
    }

    /// Returns a stream of the models, the unfinished jobs and the download
    /// policy: the current state, and then the state after every change.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the call fails. Each item of the stream is
    /// an error if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    /// use futures_util::StreamExt;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let mut states = std::pin::pin!(client.watch_models().await?);
    /// while let Some(state) = states.next().await {
    ///     println!("{} jobs", state?.jobs.len());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn watch_models(
        &mut self,
    ) -> Result<
        impl futures_util::Stream<Item = Result<ModelsStateReply, VarlinkError>> + '_,
        VarlinkError,
    > {
        let replies = self.connection.watch_models().await?;
        Ok(replies.map(|reply| -> Result<_, VarlinkError> { Ok(reply??) }))
    }

    /// Lists all frame effects registered in the running daemon.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let effects = client.list_effects().await?;
    /// assert!(!effects.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn list_effects(&mut self) -> Result<Vec<EffectInfo>, VarlinkError> {
        let reply = self
            .connection
            .list_effects()
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(reply.effects)
    }

    /// Queries the currently active [`EffectSettings`].
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _effect = client.get_effect().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_effect(&mut self) -> Result<EffectSettings, VarlinkError> {
        let reply = self.connection.get_effect().await??;
        Ok(reply.effect)
    }

    /// Replaces the active effect at runtime using a strongly typed
    /// [`EffectConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError::Service`] if the daemon rejects the effect or
    /// parameters, or [`VarlinkError::Transport`] on IPC failure.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::EffectConfig;
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _applied = client.set_effect(&EffectConfig::Passthrough).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_effect(
        &mut self,
        config: &EffectConfig,
    ) -> Result<EffectSettings, VarlinkError> {
        let wire = EffectSettings::from(config);
        let reply = self.connection.set_effect(&wire).await??;
        Ok(reply.effect)
    }

    /// Lists available PipeWire video sources and imported looping videos.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if discovery or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _sources = client.list_sources().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn list_sources(&mut self) -> Result<Vec<SourceDeviceInfo>, VarlinkError> {
        let reply = self.connection.list_sources().await??;
        Ok(reply.sources)
    }

    /// Follows the list of sources. The stream yields the current list, and
    /// then the new list whenever a source appears or disappears.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the call fails. Each item of the stream is
    /// an error if listing the sources or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    /// use futures_util::StreamExt;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let mut sources = std::pin::pin!(client.watch_sources().await?);
    /// while let Some(list) = sources.next().await {
    ///     println!("{} sources", list?.len());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn watch_sources(
        &mut self,
    ) -> Result<
        impl futures_util::Stream<Item = Result<Vec<SourceDeviceInfo>, VarlinkError>> + '_,
        VarlinkError,
    > {
        let replies = self.connection.watch_sources().await?;
        Ok(replies.map(|reply| -> Result<_, VarlinkError> { Ok(reply??.sources) }))
    }

    /// Switches the active input video source at runtime.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if opening the source or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _source = client.set_source(Some("my-camera")).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_source(&mut self, name: Option<&str>) -> Result<SourceReply, VarlinkError> {
        let reply = self.connection.set_source(name).await??;
        Ok(reply)
    }

    /// Imports a video file as a looping PipeWire source device and optionally
    /// switches to it.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if decoding, publishing, or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _source = client.import_video("/tmp/clip.webm", true).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn import_video(
        &mut self,
        path: &str,
        select: bool,
    ) -> Result<SourceReply, VarlinkError> {
        let reply = self.connection.import_video(path, Some(select)).await??;
        Ok(reply)
    }

    /// Removes a previously imported looping video device.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the device does not exist or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.remove_video("dp2-video-clip").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn remove_video(&mut self, name: &str) -> Result<(), VarlinkError> {
        let _ = self.connection.remove_video(name).await??;
        Ok(())
    }

    /// Lists the selectable Depth Pro 2 models, or only the model `id`, and
    /// whether the daemon may download models.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if `id` is unknown or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let catalogue = client.list_models(None).await?;
    /// println!("{} models", catalogue.models.len());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn list_models(&mut self, id: Option<&str>) -> Result<ModelsReply, VarlinkError> {
        Ok(self.connection.list_models(id).await??)
    }

    /// Queues a job that makes `id` the active model and returns the queued
    /// job without waiting for it.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon rejects the request or IPC
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.set_model("b-stream4").await?;
    /// println!("queued job {}", job.id);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_model(&mut self, id: &str) -> Result<ModelJobInfo, VarlinkError> {
        let reply = self.connection.set_model(id, None).await??;
        Ok(reply.job)
    }

    /// Queues a job that makes `id` the active model, calls `on_update` with
    /// each state of the job, and returns the finished job.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon rejects the request, the reply
    /// stream ends before the job finishes, or IPC fails. A job that finishes
    /// as failed or cancelled is returned, not reported as an error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client
    ///     .follow_set_model("b-stream4", |job| println!("{:?}", job.state))
    ///     .await?;
    /// println!("finished with {:?}", job.result);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn follow_set_model(
        &mut self,
        id: &str,
        on_update: impl FnMut(&ModelJobInfo),
    ) -> Result<ModelJobInfo, VarlinkError> {
        let replies = self.connection.follow_set_model(id, Some(true)).await?;
        read_job_updates(replies, on_update).await
    }

    /// Queues a job that downloads `id` without changing the active model,
    /// and returns the queued job without waiting for it. The model becomes
    /// active only if no model is active when the download finishes.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon rejects the request or IPC
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.download_model("s").await?;
    /// println!("queued job {}", job.id);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn download_model(&mut self, id: &str) -> Result<ModelJobInfo, VarlinkError> {
        let reply = self.connection.download_model(id, None).await??;
        Ok(reply.job)
    }

    /// Queues a job that downloads `id`, calls `on_update` with each state of
    /// the job, and returns the finished job.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon rejects the request, the reply
    /// stream ends before the job finishes, or IPC fails. A job that finishes
    /// as failed or cancelled is returned, not reported as an error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client
    ///     .follow_download_model("s", |job| println!("{:?}", job.state))
    ///     .await?;
    /// println!("finished with {:?}", job.result);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn follow_download_model(
        &mut self,
        id: &str,
        on_update: impl FnMut(&ModelJobInfo),
    ) -> Result<ModelJobInfo, VarlinkError> {
        let replies = self
            .connection
            .follow_download_model(id, Some(true))
            .await?;
        read_job_updates(replies, on_update).await
    }

    /// Queues a job that refreshes every cached model and returns the queued
    /// job without waiting for it.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon cannot refresh models or IPC
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.refresh_models().await?;
    /// println!("queued job {}", job.id);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn refresh_models(&mut self) -> Result<ModelJobInfo, VarlinkError> {
        let reply = self.connection.refresh_models(None).await??;
        Ok(reply.job)
    }

    /// Queues a job that refreshes every cached model, calls `on_update` with
    /// each state of the job, and returns the finished job.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the daemon cannot refresh models, the reply
    /// stream ends before the job finishes, or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.follow_refresh_models(|_| {}).await?;
    /// println!("{:?}", job.refresh_results);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn follow_refresh_models(
        &mut self,
        on_update: impl FnMut(&ModelJobInfo),
    ) -> Result<ModelJobInfo, VarlinkError> {
        let replies = self.connection.follow_refresh_models(Some(true)).await?;
        read_job_updates(replies, on_update).await
    }

    /// Lists unfinished model jobs.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _jobs = client.list_jobs().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn list_jobs(&mut self) -> Result<Vec<ModelJobInfo>, VarlinkError> {
        let reply = self.connection.list_jobs(None, None).await??;
        Ok(reply.jobs)
    }

    /// Returns the current state of the unfinished model job `id`.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if no unfinished job has `id` or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.get_job(3).await?;
    /// println!("{:?}", job.state);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_job(&mut self, id: u64) -> Result<ModelJobInfo, VarlinkError> {
        let reply = self.connection.get_job(id, None).await??;
        Ok(reply.job)
    }

    /// Follows the unfinished model job `id`, which another client may have
    /// started, calls `on_update` with each state of the job, and returns the
    /// finished job.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if no unfinished job has `id`, the reply
    /// stream ends before the job finishes, or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let job = client.follow_job(3, |_| {}).await?;
    /// println!("finished with {:?}", job.result);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn follow_job(
        &mut self,
        id: u64,
        on_update: impl FnMut(&ModelJobInfo),
    ) -> Result<ModelJobInfo, VarlinkError> {
        let replies = self.connection.follow_job(id, Some(true)).await?;
        read_job_updates(replies, on_update).await
    }

    /// Removes the downloaded copy of model `id` from the daemon's model
    /// cache.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the model is not downloaded, is active,
    /// has an unfinished job, or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.remove_model("b").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn remove_model(&mut self, id: &str) -> Result<(), VarlinkError> {
        self.connection.remove_model(id).await??;
        Ok(())
    }

    /// Allows or forbids model downloads in the daemon, which saves the
    /// choice.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if downloads are locked off, the choice cannot
    /// be saved, or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.set_downloads_allowed(false).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_downloads_allowed(&mut self, allowed: bool) -> Result<(), VarlinkError> {
        self.connection.set_downloads_allowed(allowed).await??;
        Ok(())
    }

    /// Cancels the unfinished model job `id`.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if no unfinished job has `id` or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.cancel_job(3).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn cancel_job(&mut self, id: u64) -> Result<(), VarlinkError> {
        self.connection.cancel_job(id).await??;
        Ok(())
    }

    /// Fetches a downsampled RGBA8 preview frame of the newest frame of
    /// `stage`, or `None` while the stage has no frame.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if preview generation or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{PreviewStage, PreviewWidth};
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let _preview = client
    ///     .get_preview(PreviewStage::Output, Some(PreviewWidth::DEFAULT))
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_preview(
        &mut self,
        stage: PreviewStage,
        max_width: Option<PreviewWidth>,
    ) -> Result<Option<PreviewFrameInfo>, VarlinkError> {
        let reply = self
            .connection
            .get_preview(max_width.map(PreviewWidth::get), Some(stage.into()))
            .await??;
        Ok(reply.frame)
    }

    /// Returns a stream of preview frames of `stage`: the newest frame, and
    /// then each new frame. While the stream of the input stage is open, the
    /// daemon keeps the input open even with the camera stopped. A client
    /// that reads slowly receives fewer frames.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the call fails, for example because the
    /// input cannot be opened. Each item of the stream is an error if
    /// preview generation or IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{PreviewStage, PreviewWidth};
    /// use dp2_varlink::Dp2VarlinkClient;
    /// use futures_util::StreamExt;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let mut frames = std::pin::pin!(
    ///     client
    ///         .watch_preview(PreviewStage::Input, Some(PreviewWidth::DEFAULT))
    ///         .await?
    /// );
    /// while let Some(frame) = frames.next().await {
    ///     println!("frame: {}", frame?.is_some());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn watch_preview(
        &mut self,
        stage: PreviewStage,
        max_width: Option<PreviewWidth>,
    ) -> Result<
        impl futures_util::Stream<Item = Result<Option<PreviewFrameInfo>, VarlinkError>> + '_,
        VarlinkError,
    > {
        let replies = self
            .connection
            .watch_preview(Some(stage.into()), max_width.map(PreviewWidth::get), None)
            .await?;
        Ok(replies.map(|reply| -> Result<_, VarlinkError> { Ok(reply??.frame) }))
    }

    /// Follows the PipeWire node for `stage`. A reply is sent when the node
    /// changes.
    ///
    /// # Errors
    ///
    /// Returns a [`VarlinkError`] if the RPC fails or the daemon returns bytes
    /// without providing a stream.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::PreviewStage;
    /// use dp2_varlink::Dp2VarlinkClient;
    /// use futures_util::StreamExt;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// let replies = client.watch_preview_stream(PreviewStage::Input).await?;
    /// let mut replies = std::pin::pin!(replies);
    /// if let Some(Ok(Some(stream))) = replies.next().await {
    ///     println!("{}", stream.serial);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn watch_preview_stream(
        &mut self,
        stage: PreviewStage,
    ) -> Result<
        impl futures_util::Stream<Item = Result<Option<PreviewStreamInfo>, VarlinkError>> + '_,
        VarlinkError,
    > {
        let replies = self
            .connection
            .watch_preview(Some(stage.into()), None, Some(true))
            .await?;
        Ok(replies.map(|reply| {
            let reply = reply??;
            if reply.frame.is_some() {
                return Err(Dp2ServiceError::PreviewFailed {
                    message: "the daemon returned a byte preview".into(),
                }
                .into());
            }
            Ok(reply.stream)
        }))
    }

    /// Requests a reset of the Depth Pro 2 temporal streaming state.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.reset_depth_state().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn reset_depth_state(&mut self) -> Result<(), VarlinkError> {
        let _ = self
            .connection
            .reset_depth_state()
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(())
    }

    /// Stops the camera: the daemon releases the input source and closes the
    /// virtual camera, and keeps running.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.stop().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn stop(&mut self) -> Result<(), VarlinkError> {
        let _ = self.connection.stop().await??;
        Ok(())
    }

    /// Turns motion compensation on or off in the daemon: whether effects
    /// move each depth map to the frame that they apply it to.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.set_motion_compensation(false).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_motion_compensation(&mut self, enabled: bool) -> Result<(), VarlinkError> {
        let _ = self
            .connection
            .set_motion_compensation(enabled)
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(())
    }

    /// Changes how long the camera stays on while nothing reads its video
    /// before the daemon puts it on standby. The daemon saves the choice.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::IdleDelay;
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client
    ///     .set_standby_after(IdleDelay::from_seconds(Some(60)))
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_standby_after(&mut self, delay: IdleDelay) -> Result<(), VarlinkError> {
        let _ = self
            .connection
            .set_standby_after(delay.seconds())
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(())
    }

    /// Changes how long the depth model stays loaded while the camera
    /// publishes no frames. The daemon saves the choice.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if IPC fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::IdleDelay;
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.set_release_model_after(IdleDelay::Never).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn set_release_model_after(&mut self, delay: IdleDelay) -> Result<(), VarlinkError> {
        let _ = self
            .connection
            .set_release_model_after(delay.seconds())
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(())
    }

    /// Starts a stopped camera: the daemon opens the selected source again.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the source cannot be opened or the RPC
    /// call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.start().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn start(&mut self) -> Result<(), VarlinkError> {
        self.connection.start().await??;
        Ok(())
    }

    /// Requests clean shutdown of the running daemon.
    ///
    /// # Errors
    ///
    /// Returns [`VarlinkError`] if the RPC call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_varlink::Dp2VarlinkClient;
    ///
    /// # async fn example() -> Result<(), dp2_varlink::VarlinkError> {
    /// let mut client = Dp2VarlinkClient::connect("/tmp/dp2.sock").await?;
    /// client.shutdown().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn shutdown(&mut self) -> Result<(), VarlinkError> {
        let _ = self
            .connection
            .shutdown()
            .await?
            .map_err(|()| VarlinkError::EmptyErrorReply)?;
        Ok(())
    }
}

/// Reads job replies until one reports the job as finished.
async fn read_job_updates(
    replies: impl futures_util::Stream<Item = zlink::Result<Result<JobReply, Dp2ServiceError>>>,
    mut on_update: impl FnMut(&ModelJobInfo),
) -> Result<ModelJobInfo, VarlinkError> {
    let mut replies = std::pin::pin!(replies);
    while let Some(reply) = replies.next().await {
        let job = reply??.job;
        on_update(&job);
        if job.state == JobStateInfo::Finished {
            return Ok(job);
        }
    }
    Err(VarlinkError::Transport(zlink::Error::UnexpectedEof))
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, os::unix::net::UnixListener as StdUnixListener, sync::Arc};

    use assert_matches::assert_matches;
    use dp2_core::{
        Colormap, DepthMapConfig, DepthRange, Dimensions, EffectConfig, EffectId, EffectRegistry,
        IdleDelay, JobId, ModelId, MotionCompensation, Pipeline, PipelineController, PixelFormat,
        SinkInfo, VideoFrame, VideoSink,
        testing::{
            FakeClock, FakeDepthEstimator, FakeModelControl, FakeSourceFactory, FakeVideoSource,
            SpyVideoSink,
        },
    };
    use pretty_assertions::assert_eq;
    use tokio::sync::oneshot;

    use super::*;
    use crate::{
        DownloadPolicyInfo, JobKindInfo, JobResultInfo, serve_on_listener, service::serve_on_socket,
    };

    #[tokio::test]
    async fn varlink_round_trip_status_list_swap_and_shutdown()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let source_factory = Arc::new(FakeSourceFactory::new());
        source_factory.register_empty("cam0", "USB Camera");
        source_factory.register_empty("cam1", "Desk Camera");
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("s-stream4", "Depth Pro 2 S", "24M", 1.0);
        model_control.register_constant("b-stream4", "Depth Pro 2 B", "97M", 2.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::default(),
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth Pro 2 Camera".into(),
            },
        )
        .sources(source_factory)
        .models(model_control.clone())
        .build()?;
        model_control.set_sink(Arc::new(controller.clone()));

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller.clone(), async move {
            let _ = shutdown_rx.await;
        });

        let swapped_range = DepthRange::new(0.5, 6.0)?;
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;

            let effects = client.list_effects().await?;
            assert_eq!(effects.len(), 11);

            let sources = client.list_sources().await?;
            assert_eq!(sources.len(), 2);
            assert_eq!(sources[0].name, "cam0");
            assert_eq!(sources[1].name, "cam1");

            let switched = client.set_source(Some("cam1")).await?;
            assert_eq!(switched.name, "cam1");

            let imported = client.import_video("/tmp/sample.webm", true).await?;
            assert_eq!(imported.name, "dp2-video-sample");
            client.remove_video("dp2-video-sample").await?;

            let catalogue = client.list_models(None).await?;
            assert_eq!(
                (catalogue.models.len(), catalogue.downloads),
                (2, DownloadPolicyInfo::Allowed)
            );
            client.set_downloads_allowed(false).await?;
            assert_eq!(
                client.list_models(None).await?.downloads,
                DownloadPolicyInfo::Off
            );
            let job = client.set_model("b-stream4").await?;
            assert_eq!(
                (job.state, job.result),
                (JobStateInfo::Finished, Some(JobResultInfo::Done))
            );
            assert_matches!(
                client.list_models(Some("missing")).await,
                Err(VarlinkError::Service(Dp2ServiceError::ModelNotFound { id }))
                    if id == "missing"
            );

            assert_eq!(
                client
                    .get_preview(PreviewStage::Output, Some(PreviewWidth::DEFAULT))
                    .await?,
                None
            );

            let swapped = client
                .set_effect(&EffectConfig::DepthMap(DepthMapConfig {
                    colormap: Colormap::Viridis,
                    range: Some(swapped_range),
                    invert: true,
                }))
                .await?;
            assert_eq!(client.get_effect().await?, swapped);

            let err = client
                .set_effect(&EffectConfig::Custom {
                    id: EffectId::new("nonexistent"),
                    parameters: BTreeMap::new(),
                })
                .await;
            assert_matches!(
                err,
                Err(VarlinkError::Service(Dp2ServiceError::UnknownEffect { id }))
                    if id == "nonexistent"
            );

            client.set_effect(&EffectConfig::Passthrough).await?;
            let status = client.get_status().await?;
            assert_eq!(status.sink_name, "dp2-depth");
            assert_eq!(status.active_effect.id, "passthrough");
            assert_eq!(status.active_model.as_deref(), Some("b-stream4"));

            client.reset_depth_state().await?;
            client.shutdown().await?;
            assert!(controller.is_shutdown_requested());

            let _ = shutdown_tx.send(());
            Ok::<(), VarlinkError>(())
        };

        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;
        client_res?;
        Ok(())
    }

    #[tokio::test]
    async fn a_preview_stream_sends_each_published_frame() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let sink = SpyVideoSink::new("dp2-depth", "Depth");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )
        .build()?;
        let frame = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            0,
            7,
            vec![10, 20, 30, 40, 50, 60],
        )?;
        let mut pipeline = Pipeline::new(
            FakeVideoSource::from_frames("cam0", "Camera", vec![frame]),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(std::time::Duration::from_millis(5)),
            controller.clone(),
        );

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut frames = std::pin::pin!(
                client
                    .watch_preview(PreviewStage::Output, Some(PreviewWidth::MIN))
                    .await?
            );
            let before = frames.next().await.transpose()?;
            pipeline.step()?;
            let after = frames.next().await.transpose()?;
            let _ = shutdown_tx.send(());
            Ok::<_, Box<dyn std::error::Error>>((before, after))
        };

        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;
        let (before, after) = client_res?;
        assert_eq!(
            (
                before,
                after.map(|frame| frame.map(|frame| (frame.width, frame.height, frame.sequence)))
            ),
            (Some(None), Some(Some((2, 1, 7))))
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_client_that_stops_reading_its_preview_does_not_block_status()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink.sock");
        let sink = SpyVideoSink::new("dp2-depth", "Depth");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )?;
        let frame = VideoFrame::packed(
            Dimensions::new(640, 360)?,
            PixelFormat::Rgba8,
            0,
            7,
            vec![255; 640 * 360 * 4],
        )?;
        let mut pipeline = Pipeline::new(
            FakeVideoSource::from_frames("cam0", "Camera", vec![frame]),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(std::time::Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;

        let (shutdown, stopped) = oneshot::channel();
        let server = serve_on_socket(&socket, controller, async move {
            let _ = stopped.await;
        });
        let clients = async {
            let call = async {
                let mut preview = tokio::net::UnixStream::connect(&socket).await?;
                preview
                    .write_all(concat!(
                        r#"{"method":"uk.org.orangesquash.dp2.WatchPreview","more":true,"parameters":{"max_width":640}}"#,
                        "\0"
                    ).as_bytes())
                    .await?;
                let first_byte =
                    tokio::time::timeout(std::time::Duration::from_secs(30), preview.read_u8())
                        .await
                        .expect("the preview reply did not start")?;
                let status = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    Dp2VarlinkClient::connect(&socket).await?.get_status().await
                })
                .await
                .expect("the stalled preview blocked GetStatus")?;
                drop(preview);
                Ok::<_, VarlinkError>((first_byte, status.frames_processed))
            };
            let result = call.await;
            let _ = shutdown.send(());
            result
        };
        let (server_result, observed) = tokio::join!(server, clients);
        server_result?;
        assert_eq!(observed?, (b'{', 1));
        Ok(())
    }

    #[tokio::test]
    async fn a_oneway_command_sends_no_reply_before_the_next_call()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("dp2-varlink.sock");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;
        let (shutdown, stopped) = oneshot::channel();
        let server = serve_on_socket(&socket, controller, async move {
            let _ = stopped.await;
        });
        let client = async {
            let call = async {
                let mut connection = tokio::net::UnixStream::connect(&socket).await?;
                connection
                    .write_all(
                        concat!(
                            r#"{"method":"uk.org.orangesquash.dp2.Stop","oneway":true}"#,
                            "\0",
                            r#"{"method":"uk.org.orangesquash.dp2.GetStatus"}"#,
                            "\0"
                        )
                        .as_bytes(),
                    )
                    .await?;
                let mut reply = Vec::new();
                BufReader::new(connection).read_until(0, &mut reply).await?;
                reply.pop();
                let reply: zlink::Reply<StatusReply> = serde_json::from_slice(&reply)?;
                Ok::<_, Box<dyn std::error::Error>>(reply.into_parameters())
            };
            let result = tokio::time::timeout(std::time::Duration::from_secs(5), call).await;
            let _ = shutdown.send(());
            result
        };
        let (server_result, reply) = tokio::join!(server, client);
        server_result?;
        assert_eq!(
            reply??.map(|reply| (reply.status.sink_name, reply.status.state)),
            Some(("dp2-depth".to_owned(), crate::CameraStateInfo::Stopped))
        );
        Ok(())
    }

    #[tokio::test]
    async fn status_and_model_streams_send_the_state_and_then_each_change()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("b", "Depth Pro 2 B", "97M", 2.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .models(model_control.clone())
        .build()?;
        model_control.set_sink(Arc::new(controller.clone()));

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller.clone(), async move {
            let _ = shutdown_rx.await;
        });
        let client_fut = async {
            let mut status_client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut model_client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut statuses = std::pin::pin!(status_client.watch_status().await?);
            let mut states = std::pin::pin!(model_client.watch_models().await?);
            let first = (
                statuses
                    .next()
                    .await
                    .transpose()?
                    .map(|status| status.active_model),
                states
                    .next()
                    .await
                    .transpose()?
                    .map(|state| state.jobs.len()),
            );
            controller.select_model(&ModelId::new("b"))?;
            let second = (
                statuses
                    .next()
                    .await
                    .transpose()?
                    .map(|status| status.active_model),
                states
                    .next()
                    .await
                    .transpose()?
                    .map(|state| state.models.len()),
            );
            let _ = shutdown_tx.send(());
            Ok::<_, Box<dyn std::error::Error>>((first, second))
        };

        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;
        assert_eq!(
            client_res?,
            ((Some(None), Some(0)), (Some(Some("b".to_owned())), Some(1)))
        );
        Ok(())
    }

    #[tokio::test]
    async fn download_model_reports_a_download_job() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("b", "Depth Pro 2 B", "97M", 2.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .models(model_control)
        .build()?;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let downloaded = client.download_model("b").await;
            let missing = client.download_model("missing").await;
            let _ = shutdown_tx.send(());
            Ok::<_, VarlinkError>((downloaded?, missing))
        };

        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;
        let (downloaded, missing) = client_res?;
        assert_eq!(
            (downloaded.kind, downloaded.state, downloaded.result),
            (
                JobKindInfo::DownloadModel,
                JobStateInfo::Finished,
                Some(JobResultInfo::Done)
            )
        );
        assert_matches!(
            missing,
            Err(VarlinkError::Service(Dp2ServiceError::ModelNotFound { id })) if id == "missing"
        );
        Ok(())
    }

    #[tokio::test]
    async fn following_a_model_job_does_not_block_other_clients()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("b", "Depth Pro 2 B", "97M", 2.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .models(model_control.clone())
        .build()?;
        model_control.set_sink(Arc::new(controller.clone()));
        model_control.set_manual(true);

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller.clone(), async move {
            let _ = shutdown_rx.await;
        });

        let saw_running = tokio::sync::Notify::new();
        let follower = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut updates = Vec::new();
            let finished = client
                .follow_set_model("b", |job| {
                    if job.state == JobStateInfo::Running {
                        saw_running.notify_one();
                    }
                    updates.push((job.state, job.received_bytes, job.total_bytes));
                })
                .await?;
            Ok::<_, VarlinkError>((finished, updates))
        };

        let driver = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut watcher = Dp2VarlinkClient::connect(&socket_path).await?;
            let models = watcher.watch_models().await?;
            let mut queued = std::pin::pin!(models.filter_map(|state| async move {
                state.map(|state| state.jobs.into_iter().next()).transpose()
            }));
            let job = queued.next().await.expect("the models stream ended")?;

            // The follower's call is still open, and this connection is
            // answered while the job is running.
            let status = client.get_status().await?;
            model_control.report_progress(JobId::from(job.id), 5, Some(10));
            saw_running.notified().await;
            model_control.complete_job(JobId::from(job.id));
            Ok::<_, VarlinkError>((job.id, status.active_model))
        };

        let clients = async {
            let result = tokio::try_join!(follower, driver);
            let _ = shutdown_tx.send(());
            result
        };
        let (server_res, client_res) = tokio::join!(server_fut, clients);
        server_res?;
        let ((finished, updates), (job_id, model_while_running)) = client_res?;

        assert_eq!(model_while_running, None);
        assert_eq!(
            (finished.id, finished.state, finished.result),
            (job_id, JobStateInfo::Finished, Some(JobResultInfo::Done))
        );
        assert_eq!(
            updates,
            vec![
                (JobStateInfo::Waiting, None, None),
                (JobStateInfo::Running, Some(5), Some(10)),
                (JobStateInfo::Finished, None, None),
            ]
        );
        assert_eq!(
            controller.status().active_model.map(|model| model.id),
            Some(ModelId::new("b"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_client_turns_motion_compensation_on_and_the_status_reports_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let setting = MotionCompensation::new(false);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .motion_compensation(setting.clone())
        .build()?;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let before = client.get_status().await?.motion_compensation;
            client.set_motion_compensation(true).await?;
            let after = client.get_status().await?.motion_compensation;
            let _ = shutdown_tx.send(());
            Ok::<_, VarlinkError>((before, after))
        };
        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;

        assert_eq!((client_res?, setting.is_on()), ((false, true), true));
        Ok(())
    }

    #[tokio::test]
    async fn a_client_changes_the_idle_delays_and_the_status_reports_them()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .standby_after(IdleDelay::from_seconds(Some(10)))
        .release_model_after(IdleDelay::from_seconds(Some(300)))
        .build()?;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });
        let delays = |status: StatusSnapshot| {
            (
                status.standby_after_seconds,
                status.release_model_after_seconds,
            )
        };
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let before = delays(client.get_status().await?);
            client.set_standby_after(IdleDelay::Never).await?;
            client
                .set_release_model_after(IdleDelay::from_seconds(Some(60)))
                .await?;
            let after = delays(client.get_status().await?);
            let _ = shutdown_tx.send(());
            Ok::<_, VarlinkError>((before, after))
        };
        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;

        assert_eq!(client_res?, ((Some(10), Some(300)), (None, Some(60))));
        Ok(())
    }

    #[tokio::test]
    async fn a_client_follows_the_sources_as_they_change() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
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

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });
        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            assert_matches!(
                client.set_source(Some("")).await,
                Err(VarlinkError::Service(Dp2ServiceError::InvalidSourceName))
            );
            assert_matches!(
                client.remove_video("").await,
                Err(VarlinkError::Service(Dp2ServiceError::InvalidSourceName))
            );

            let names = |list: Option<Result<Vec<SourceDeviceInfo>, VarlinkError>>| {
                list.and_then(Result::ok)
                    .map(|sources| sources.into_iter().map(|s| s.name).collect::<Vec<_>>())
            };
            let lists = {
                let mut sources = std::pin::pin!(client.watch_sources().await?);
                let initial = names(sources.next().await);
                factory.register_empty("cam1", "Back Camera");
                (initial, names(sources.next().await))
            };
            let _ = shutdown_tx.send(());
            Ok::<_, Box<dyn std::error::Error>>(lists)
        };
        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;

        assert_eq!(
            client_res?,
            (
                Some(vec!["cam0".to_owned()]),
                Some(vec!["cam0".to_owned(), "cam1".to_owned()])
            )
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_client_can_follow_a_job_that_it_did_not_start()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2.sock");
        let model_control = Arc::new(FakeModelControl::new());
        model_control.set_manual(true);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .models(model_control.clone())
        .build()?;
        let started = controller.refresh_models()?.job.id;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_socket(&socket_path, controller, async move {
            let _ = shutdown_rx.await;
        });

        let following = tokio::sync::Notify::new();
        let follower = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let mut states = Vec::new();
            let finished = client
                .follow_job(u64::from(started), |job| {
                    following.notify_one();
                    states.push(job.state);
                })
                .await?;
            Ok::<_, VarlinkError>((finished.result, states))
        };
        let driver = async {
            following.notified().await;
            model_control.complete_job(started);
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            Ok::<_, VarlinkError>(client.get_job(u64::from(started)).await)
        };
        let clients = async {
            let result = tokio::try_join!(follower, driver);
            let _ = shutdown_tx.send(());
            result
        };
        let (server_res, client_res) = tokio::join!(server_fut, clients);
        server_res?;
        let ((result, states), after) = client_res?;

        assert_eq!(
            (result, states),
            (
                Some(JobResultInfo::Done),
                vec![JobStateInfo::Waiting, JobStateInfo::Finished]
            )
        );
        assert_matches!(
            after,
            Err(VarlinkError::Service(Dp2ServiceError::NoSuchJob { id })) if id == u64::from(started)
        );
        Ok(())
    }

    #[tokio::test]
    async fn serve_on_inherited_listener_preserves_socket_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("systemd-inherited.sock");
        let std_listener = StdUnixListener::bind(&socket_path)?;

        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )?;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_fut = serve_on_listener(std_listener, controller, async move {
            let _ = shutdown_rx.await;
        });

        let client_fut = async {
            let mut client = Dp2VarlinkClient::connect(&socket_path).await?;
            let status = client.get_status().await?;
            assert_eq!(status.sink_name, "dp2-depth");
            let _ = shutdown_tx.send(());
            Ok::<(), VarlinkError>(())
        };

        let (server_res, client_res) = tokio::join!(server_fut, client_fut);
        server_res?;
        client_res?;
        // Systemd owns the socket inode, so serve_on_listener leaves it in
        // place.
        assert!(socket_path.exists());
        Ok(())
    }
}
