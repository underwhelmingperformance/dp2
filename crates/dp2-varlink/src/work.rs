// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::future::Future;

use tokio::sync::{mpsc, oneshot};
use tracing::{Span, error};

use crate::Dp2ServiceError;

type Work = Box<dyn FnOnce() + Send>;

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
        work: F,
    ) -> impl Future<Output = Result<T, Dp2ServiceError>> + use<T, F>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, Dp2ServiceError> + Send + 'static,
    {
        let span = Span::current();
        let (send, receive) = oneshot::channel();
        let queued = self.0.try_send(Box::new(move || {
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

pub(crate) struct DeferredDrop<T: Send + 'static>(Option<T>);

impl<T: Send + 'static> DeferredDrop<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(Some(value))
    }
}

impl<T: Send + 'static> Drop for DeferredDrop<T> {
    fn drop(&mut self) {
        let value = self.0.take();
        tokio::task::spawn_blocking(move || drop(value));
    }
}

impl Worker {
    pub(crate) async fn run(mut self) {
        while let Some(work) = self.0.recv().await {
            if let Err(err) = tokio::task::spawn_blocking(work).await {
                error!(error = %err, "control operation stopped");
            }
        }
    }
}

pub(crate) async fn read<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Dp2ServiceError> + Send + 'static,
) -> Result<T, Dp2ServiceError> {
    let span = Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(work))
        .await
        .map_err(|err| {
            error!(error = %err, "control read stopped");
            Dp2ServiceError::ControlWorkerStopped
        })?
}
