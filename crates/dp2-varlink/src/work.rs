// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::future::Future;

use dp2_core::SourceStop;
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinError,
};
use tokio_util::task::{AbortOnDropHandle, TaskTracker};
use tracing::{Span, error};

use crate::Dp2ServiceError;

type Work = Box<dyn FnOnce() + Send>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkLifetime {
    // Accepted mutations, including oneway commands, outlive their caller.
    Mutation,
    Request,
}

#[derive(Clone)]
pub(crate) struct WorkQueue(mpsc::Sender<Work>);

pub(crate) struct Worker(mpsc::Receiver<Work>);

impl WorkQueue {
    pub(crate) fn new() -> (Self, Worker) {
        let (send, receive) = mpsc::channel(32);
        (Self(send), Worker(receive))
    }

    pub(crate) fn submit<T, F>(
        &self,
        lifetime: WorkLifetime,
        work: F,
    ) -> impl Future<Output = Result<T, Dp2ServiceError>> + use<T, F>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, Dp2ServiceError> + Send + 'static,
    {
        let span = Span::current();
        let (send, receive) = oneshot::channel();
        let queued = self.0.try_send(Box::new(move || {
            if lifetime == WorkLifetime::Request && send.is_closed() {
                return;
            }
            let result = span.in_scope(work);
            let _ = send.send(result);
        }));
        async move {
            queued.map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => Dp2ServiceError::ControlBusy,
                mpsc::error::TrySendError::Closed(_) => Dp2ServiceError::ControlWorkerStopped,
            })?;
            receive
                .await
                .map_err(|_| Dp2ServiceError::ControlWorkerStopped)?
        }
    }
}

pub(crate) struct DeferredDrop<T: Send + 'static> {
    value: Option<T>,
    background: TaskTracker,
}

impl<T: Send + 'static> DeferredDrop<T> {
    pub(crate) fn new(value: T, background: TaskTracker) -> Self {
        Self {
            value: Some(value),
            background,
        }
    }
}

impl<T: Send + 'static> Drop for DeferredDrop<T> {
    fn drop(&mut self) {
        let value = self.value.take();
        self.background.spawn_blocking(move || drop(value));
    }
}

impl Worker {
    pub(crate) async fn run(mut self, shutdown: &SourceStop) {
        let unfinished = loop {
            let work = tokio::select! {
                biased;
                () = shutdown.requested() => break None,
                work = self.0.recv() => match work {
                    Some(work) => work,
                    None => break None,
                },
            };
            let stop = shutdown.clone();
            let mut operation = tokio::task::spawn_blocking(move || {
                if !stop.is_requested() {
                    work();
                }
            });
            tokio::select! {
                biased;
                () = shutdown.requested() => break Some(operation),
                result = &mut operation => report(result),
            }
        };
        drop(self);
        if let Some(operation) = unfinished {
            report(operation.await);
        }
    }
}

fn report(result: Result<(), JoinError>) {
    if let Err(err) = result {
        error!(error = %err, "control operation stopped");
    }
}

pub(crate) async fn read<T: Send + 'static>(
    background: TaskTracker,
    work: impl FnOnce() -> Result<T, Dp2ServiceError> + Send + 'static,
) -> Result<T, Dp2ServiceError> {
    let span = Span::current();
    AbortOnDropHandle::new(background.spawn_blocking(move || span.in_scope(work)))
        .await
        .map_err(|err| {
            error!(error = %err, "control read stopped");
            Dp2ServiceError::ControlWorkerStopped
        })?
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc as sync_mpsc, time::Duration};

    use futures_util::FutureExt;
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn an_abandoned_read_skips_the_blocking_work() -> Result<(), Box<dyn std::error::Error>> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()?
            .block_on(async {
                let background = TaskTracker::new();
                let (release, gate) = sync_mpsc::channel();
                let (started, running) = oneshot::channel();
                let hold = background.spawn_blocking(move || {
                    let _ = started.send(());
                    gate.recv_timeout(Duration::from_secs(5))
                });
                tokio::time::timeout(Duration::from_secs(5), running).await??;

                let (executed, did_execute) = oneshot::channel();
                let job = read(background.clone(), move || {
                    let _ = executed.send(());
                    Ok(())
                });
                assert_eq!(job.now_or_never(), None);
                release.send(())?;
                hold.await??;
                background.close();
                tokio::time::timeout(Duration::from_secs(5), background.wait()).await?;

                assert_matches::assert_matches!(did_execute.await, Err(_));
                Ok(())
            })
    }

    #[tokio::test]
    async fn shutdown_discards_queued_operations_and_joins_the_active_operation()
    -> Result<(), Box<dyn std::error::Error>> {
        let (queue, worker) = WorkQueue::new();
        let shutdown = SourceStop::new();
        let (started, running) = oneshot::channel();
        let (release, gate) = sync_mpsc::channel();
        let (finished, mut drained) = oneshot::channel();
        let active = queue.submit(WorkLifetime::Mutation, move || {
            let _ = started.send(());
            gate.recv_timeout(Duration::from_secs(10))
                .map_err(|_| Dp2ServiceError::ControlWorkerStopped)?;
            Ok(1)
        });
        let queued = queue.submit(WorkLifetime::Mutation, || Ok(2));
        let worker = async {
            worker.run(&shutdown).await;
            let _ = finished.send(());
        };
        let stop = async {
            running.await?;
            shutdown.request();
            assert_eq!(queued.await, Err(Dp2ServiceError::ControlWorkerStopped));
            assert_eq!(
                queue.submit(WorkLifetime::Mutation, || Ok(3)).await,
                Err(Dp2ServiceError::ControlWorkerStopped)
            );
            assert_eq!(drained.try_recv(), Err(oneshot::error::TryRecvError::Empty));
            release.send(())?;
            Ok::<_, Box<dyn std::error::Error>>(())
        };
        let ((), stop) =
            tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(worker, stop) })
                .await?;
        stop?;
        drained.await?;
        assert_eq!(active.now_or_never(), Some(Ok(1)));
        Ok(())
    }
}
