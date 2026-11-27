// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    io,
    os::fd::{AsFd, BorrowedFd},
    time::Duration,
};

use dp2_core::SourceStop;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use zlink::{
    Connection,
    connection::{
        Socket,
        socket::{ReadHalf, ReadResult, UnixSocket, WriteHalf},
    },
    tokio::unix::Stream as UnixStream,
};

const MAX_REQUEST_BYTES: usize = 64 * 1024;
const WRITE_PROGRESS_LIMIT: Duration = Duration::from_secs(5);
const SHUTDOWN_ACK_LIMIT: Duration = Duration::from_secs(1);

#[derive(Clone, Debug, Default)]
pub(crate) struct ShutdownAck {
    pending: CancellationToken,
    flushed: CancellationToken,
}

impl ShutdownAck {
    pub(crate) fn expect_flush(&self) {
        self.pending.cancel();
    }

    pub(crate) async fn close_when(&self, close: &SourceStop) {
        tokio::select! {
            () = self.flushed.cancelled() => {}
            () = close.requested() => {
                if self.pending.is_cancelled()
                    && timeout(SHUTDOWN_ACK_LIMIT, self.flushed.cancelled()).await.is_err()
                {
                    debug!("timed out flushing the Varlink shutdown acknowledgement");
                }
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct ClientSocket(RequestReader, ReplyWriter);

impl ClientSocket {
    pub(crate) fn from_accepted(
        connection: Connection<UnixStream>,
        shutdown_ack: ShutdownAck,
    ) -> Self {
        let (read, write) = connection.split();
        let ((read, buffered), fds) = read.into_read_half().into_parts();
        debug_assert!(buffered.is_empty() && fds.is_empty());
        Self(
            RequestReader {
                inner: read,
                pending: 0,
            },
            ReplyWriter {
                inner: write.into_write_half(),
                shutdown_ack,
            },
        )
    }
}

impl Socket for ClientSocket {
    type ReadHalf = RequestReader;
    type WriteHalf = ReplyWriter;

    const CAN_TRANSFER_FDS: bool = UnixStream::CAN_TRANSFER_FDS;

    fn split(self) -> (Self::ReadHalf, Self::WriteHalf) {
        (self.0, self.1)
    }

    fn join(read: Self::ReadHalf, write: Self::WriteHalf) -> zlink::Result<Self> {
        let (read_half, write_half) = UnixStream::join(read.inner, write.inner)?.split();
        Ok(Self(
            RequestReader {
                inner: read_half,
                pending: read.pending,
            },
            ReplyWriter {
                inner: write_half,
                shutdown_ack: write.shutdown_ack,
            },
        ))
    }
}

#[derive(Debug)]
pub(crate) struct RequestReader {
    inner: <UnixStream as Socket>::ReadHalf,
    pending: usize,
}

impl ReadHalf for RequestReader {
    async fn read(&mut self, buf: &mut [u8]) -> zlink::Result<ReadResult> {
        let limit = buf.len().min(MAX_REQUEST_BYTES - self.pending);
        let result = self.inner.read(&mut buf[..limit]).await?;
        let size = result.bytes_read();
        self.pending = buf[..size]
            .iter()
            .rposition(|&byte| byte == 0)
            .map_or(self.pending + size, |terminator| size - terminator - 1);
        if self.pending == MAX_REQUEST_BYTES {
            return Err(zlink::Error::BufferOverflow);
        }
        Ok(result)
    }
}

impl AsFd for RequestReader {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.inner.as_fd()
    }
}

impl UnixSocket for RequestReader {}

#[derive(Debug)]
pub(crate) struct ReplyWriter {
    inner: <UnixStream as Socket>::WriteHalf,
    shutdown_ack: ShutdownAck,
}

impl WriteHalf for ReplyWriter {
    async fn write(
        &mut self,
        buf: &[u8],
        fds: &[impl AsFd],
        #[cfg(target_os = "linux")] credentials: Option<&zlink::connection::PassedCredentials>,
    ) -> zlink::Result<usize> {
        let written = timeout(
            WRITE_PROGRESS_LIMIT,
            self.inner.write(
                buf,
                fds,
                #[cfg(target_os = "linux")]
                credentials,
            ),
        )
        .await
        .map_err(io::Error::from)??;
        Ok(written)
    }

    async fn flush(&mut self) -> zlink::Result<()> {
        self.inner.flush().await?;
        if self.shutdown_ack.pending.is_cancelled() {
            self.shutdown_ack.flushed.cancel();
        }
        Ok(())
    }
}
