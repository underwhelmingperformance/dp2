// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    pin::Pin,
    thread,
};

use dp2_core::{EffectConfig, EffectError, PreviewStage, PreviewWidth};
use dp2_varlink::{Dp2VarlinkClient, VarlinkError};
use futures_util::{Stream, StreamExt, stream};
use tokio::{sync::mpsc, task::JoinHandle};
use tracing::{debug, info, warn};

use crate::{command::Command, state::Event};

/// The width of the previews in the settings window.
const PREVIEW_WIDTH: u32 = 640;

/// Sends commands to the thread that talks to the daemon. The thread sends
/// what the daemon reports as [`Event`]s, and it ends when the bridge and the
/// event receiver are dropped.
#[derive(Clone)]
pub(crate) struct Bridge {
    commands: mpsc::UnboundedSender<Command>,
}

impl Bridge {
    /// Starts the thread, which connects to the daemon at `socket`.
    pub(crate) fn start(
        socket: PathBuf,
        events: async_channel::Sender<Event>,
    ) -> std::io::Result<Self> {
        let (commands, receiver) = mpsc::unbounded_channel();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        thread::Builder::new()
            .name("dp2-settings-varlink".into())
            .spawn(move || {
                let local = tokio::task::LocalSet::new();
                runtime.block_on(local.run_until(run(&socket, &events, receiver)));
            })?;
        Ok(Self { commands })
    }

    /// Sends `command` to the daemon.
    pub(crate) fn send(&self, command: Command) {
        if self.commands.send(command).is_err() {
            warn!("the connection to the daemon has ended");
        }
    }
}

/// Why a request from the window failed.
#[derive(Debug, thiserror::Error)]
enum RequestError {
    /// The daemon refused the request, or IPC failed.
    #[error(transparent)]
    Varlink(#[from] VarlinkError),
    /// The effect settings do not fit their effect.
    #[error(transparent)]
    Effect(#[from] EffectError),
}

/// Why a session with the daemon ended.
enum SessionEnd {
    /// The window closed.
    Closed,
    /// The connection failed or the daemon went away.
    Lost(VarlinkError),
}

impl From<VarlinkError> for SessionEnd {
    fn from(err: VarlinkError) -> Self {
        Self::Lost(err)
    }
}

/// Aborts the preview task when dropped, which closes its stream and
/// releases the daemon's input lease.
struct PreviewTask(JoinHandle<()>);

impl Drop for PreviewTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The previews that the window follows. They outlive a lost connection, so
/// the next session follows them again.
type Watched = BTreeMap<PreviewStageKey, bool>;

/// [`PreviewStage`] as a map key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PreviewStageKey {
    Input,
    Output,
}

impl From<PreviewStage> for PreviewStageKey {
    fn from(stage: PreviewStage) -> Self {
        match stage {
            PreviewStage::Input => Self::Input,
            PreviewStage::Output => Self::Output,
        }
    }
}

impl From<PreviewStageKey> for PreviewStage {
    fn from(key: PreviewStageKey) -> Self {
        match key {
            PreviewStageKey::Input => Self::Input,
            PreviewStageKey::Output => Self::Output,
        }
    }
}

async fn run(
    socket: &Path,
    events: &async_channel::Sender<Event>,
    mut commands: mpsc::UnboundedReceiver<Command>,
) {
    let mut watched = Watched::new();
    loop {
        if events.send(Event::Reconnecting).await.is_err() {
            return;
        }
        match session(socket, events, &mut commands, &mut watched).await {
            SessionEnd::Closed => return,
            SessionEnd::Lost(err) => {
                warn!(error = %err, "lost the connection to the daemon");
                if events.send(Event::Lost).await.is_err() {
                    return;
                }
            }
        }
        loop {
            match commands.recv().await {
                None => return,
                Some(Command::Reconnect) => break,
                Some(Command::WatchPreview { stage, watching }) => {
                    watched.insert(stage.into(), watching);
                }
                Some(command) => debug!(?command, "ignored a request while disconnected"),
            }
        }
    }
}

async fn session(
    socket: &Path,
    events: &async_channel::Sender<Event>,
    commands: &mut mpsc::UnboundedReceiver<Command>,
    watched: &mut Watched,
) -> SessionEnd {
    match follow(socket, events, commands, watched).await {
        Ok(()) => SessionEnd::Closed,
        Err(end) => end,
    }
}

type Updates<'a> = Pin<Box<dyn Stream<Item = Result<Event, VarlinkError>> + 'a>>;

async fn follow(
    socket: &Path,
    events: &async_channel::Sender<Event>,
    commands: &mut mpsc::UnboundedReceiver<Command>,
    watched: &mut Watched,
) -> Result<(), SessionEnd> {
    let mut control = Dp2VarlinkClient::connect(socket).await?;
    let effects = control.list_effects().await?;
    let mut status_client = Dp2VarlinkClient::connect(socket).await?;
    let mut models_client = Dp2VarlinkClient::connect(socket).await?;
    let mut sources_client = Dp2VarlinkClient::connect(socket).await?;
    let statuses: Updates<'_> = Box::pin(
        status_client
            .watch_status()
            .await?
            .map(|status| status.map(|status| Event::Status(Box::new(status)))),
    );
    let models: Updates<'_> = Box::pin(
        models_client
            .watch_models()
            .await?
            .map(|models| models.map(Event::Models)),
    );
    let sources: Updates<'_> = Box::pin(
        sources_client
            .watch_sources()
            .await?
            .map(|sources| sources.map(Event::Sources)),
    );
    let mut updates = stream::select_all([statuses, models, sources]);
    if events.send(Event::Connected { effects }).await.is_err() {
        return Ok(());
    }
    info!(socket = %socket.display(), "connected to the daemon");

    let mut previews: BTreeMap<PreviewStageKey, PreviewTask> = BTreeMap::new();
    for (stage, watching) in watched.iter() {
        if *watching {
            previews.insert(*stage, start_preview(socket, (*stage).into(), events, true));
        }
    }

    let (submit, requests) = mpsc::unbounded_channel();
    let mut dispatcher = std::pin::pin!(dispatch(control, requests, events));
    loop {
        tokio::select! {
            () = &mut dispatcher => return Ok(()),
            update = updates.next() => match update {
                Some(Ok(event)) => {
                    if events.send(event).await.is_err() {
                        return Ok(());
                    }
                }
                Some(Err(err)) => return Err(err.into()),
                None => return Err(SessionEnd::Lost(VarlinkError::Io(std::io::ErrorKind::UnexpectedEof.into()))),
            },
            command = commands.recv() => match command {
                None => return Ok(()),
                Some(Command::WatchPreview { stage, watching }) => {
                    watched.insert(stage.into(), watching);
                    if watching {
                        previews
                            .entry(stage.into())
                            .or_insert_with(|| start_preview(socket, stage, events, true));
                    } else {
                        previews.remove(&stage.into());
                    }
                }
                Some(Command::PreviewStreamFailed { stage }) => {
                    let key = stage.into();
                    if watched.get(&key) == Some(&true) {
                        previews.insert(key, start_preview(socket, stage, events, false));
                    }
                }
                Some(Command::Reconnect) => {}
                Some(command) => {
                    if submit.send(command).is_err() {
                        return Ok(());
                    }
                }
            },
        }
    }
}

async fn dispatch(
    mut client: Dp2VarlinkClient,
    mut requests: mpsc::UnboundedReceiver<Command>,
    events: &async_channel::Sender<Event>,
) {
    while let Some(command) = requests.recv().await {
        if let Err(err) = execute(&mut client, command).await {
            warn!(error = %err, "a request failed");
            let message = err.to_string();
            if events.send(Event::Failed { message }).await.is_err() {
                return;
            }
        }
    }
}

async fn execute(client: &mut Dp2VarlinkClient, command: Command) -> Result<(), RequestError> {
    match command {
        Command::SetEffect(settings) => {
            client
                .set_effect(&EffectConfig::try_from(settings)?)
                .await?;
        }
        Command::SetSource(name) => {
            client.set_source(Some(&name)).await?;
        }
        Command::ImportVideo(path) => {
            client.import_video(&path.to_string_lossy(), true).await?;
        }
        Command::SetModel(id) => {
            client.set_model(&id).await?;
        }
        Command::DownloadModel(id) => {
            client.download_model(&id).await?;
        }
        Command::CancelJob(id) => client.cancel_job(id).await?,
        Command::RemoveModel(id) => client.remove_model(&id).await?,
        Command::SetDownloadsAllowed(allowed) => client.set_downloads_allowed(allowed).await?,
        Command::SetMotionCompensation(on) => client.set_motion_compensation(on).await?,
        Command::RefreshModels => {
            client.refresh_models().await?;
        }
        Command::ResetDepth => client.reset_depth_state().await?,
        Command::WatchPreview { .. } | Command::PreviewStreamFailed { .. } | Command::Reconnect => {
        }
    }
    Ok(())
}

fn start_preview(
    socket: &Path,
    stage: PreviewStage,
    events: &async_channel::Sender<Event>,
    try_stream: bool,
) -> PreviewTask {
    let socket = socket.to_path_buf();
    let events = events.clone();
    PreviewTask(tokio::task::spawn_local(async move {
        if try_stream {
            match follow_preview_stream(&socket, stage, &events).await {
                Ok(()) => return,
                Err(error) => {
                    warn!(%error, ?stage, "opening the preview stream failed, using bytes");
                }
            }
        }
        if let Err(err) = follow_preview(&socket, stage, &events).await {
            warn!(error = %err, ?stage, "the preview stopped");
        }
    }))
}

async fn follow_preview_stream(
    socket: &Path,
    stage: PreviewStage,
    events: &async_channel::Sender<Event>,
) -> Result<(), VarlinkError> {
    let mut client = Dp2VarlinkClient::connect(socket).await?;
    let mut replies = std::pin::pin!(client.watch_preview_stream(stage).await?);
    while let Some(stream) = replies.next().await {
        if events
            .send(Event::PreviewStream {
                stage,
                stream: stream?,
            })
            .await
            .is_err()
        {
            return Ok(());
        }
    }
    Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into())
}

async fn follow_preview(
    socket: &Path,
    stage: PreviewStage,
    events: &async_channel::Sender<Event>,
) -> Result<(), VarlinkError> {
    let mut client = Dp2VarlinkClient::connect(socket).await?;
    let mut frames = std::pin::pin!(
        client
            .watch_preview(stage, Some(PreviewWidth::clamped(PREVIEW_WIDTH)))
            .await?
    );
    while let Some(frame) = frames.next().await {
        if events
            .send(Event::Preview {
                stage,
                frame: frame?,
            })
            .await
            .is_err()
        {
            break;
        }
    }
    Ok(())
}
