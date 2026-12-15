// crates/core/src/wait.rs
//! Waiting for asynchronous GPU events.

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};

use crate::util::lock;

/// Mutable state of a [`MapSlot`].
#[derive(Debug, Default)]
struct MapState {
    /// Outcome of the mapping, once known.
    result: Option<core::result::Result<(), String>>,
    /// Waker of the task waiting for the outcome.
    waker: Option<Waker>,
}

/// One-shot mailbox filled by a `map_async` callback.
#[derive(Debug, Default)]
pub(crate) struct MapSlot {
    /// Protected state.
    state: Mutex<MapState>,
}

impl MapSlot {
    /// Stores the outcome and wakes the waiter.
    pub(crate) fn complete(&self, result: core::result::Result<(), String>) {
        let waker = {
            let mut state = lock(&self.state);
            state.result = Some(result);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Takes the outcome if it is already known.
    pub(crate) fn take(&self) -> Option<core::result::Result<(), String>> {
        lock(&self.state).result.take()
    }

    /// Remembers the waker to call on completion.
    fn register(&self, waker: &Waker) {
        lock(&self.state).waker = Some(waker.clone());
    }
}

/// Future resolving when a [`MapSlot`] is completed. It drives the device
/// itself, so it needs no external poller.
#[derive(Debug)]
pub(crate) struct MapWait {
    /// Mailbox to wait on.
    slot: Arc<MapSlot>,
    /// Device to poll while waiting.
    device: wgpu::Device,
}

impl MapWait {
    /// Creates the future.
    pub(crate) fn new(slot: Arc<MapSlot>, device: wgpu::Device) -> Self {
        Self { slot, device }
    }
}

impl Future for MapWait {
    type Output = core::result::Result<(), String>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this: &MapWait = &self;
        if let Some(result) = this.slot.take() {
            return Poll::Ready(result);
        }
        this.slot.register(cx.waker());
        // Native: this fires pending callbacks. Web: no-op, the browser
        // completes the mapping and the callback wakes us.
        let _ = this.device.poll(wgpu::PollType::Poll);
        if let Some(result) = this.slot.take() {
            return Poll::Ready(result);
        }
        // Native has nobody else to drive the device, so ask to be polled
        // again. On the web the callback wakes us; spinning would starve it.
        #[cfg(not(target_arch = "wasm32"))]
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

/// Waker that unparks a thread.
#[cfg(not(target_arch = "wasm32"))]
struct ThreadWaker(std::thread::Thread);

#[cfg(not(target_arch = "wasm32"))]
impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Minimal single-future executor for the blocking entry points.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Blocks until `slot` is completed, polling the device. Bounded: after a few
/// polls without an outcome it reports a mapping failure.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn wait_blocking(
    device: &wgpu::Device,
    slot: &MapSlot,
) -> crate::error::Result<core::result::Result<(), String>> {
    use crate::{
        error::{Error, ErrorKind},
        util::shield,
    };
    for _ in 0..4 {
        shield(|| {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map(|_| ())
                .map_err(|e| Error::new(ErrorKind::Backend, e.to_string()))
        })?;
        if let Some(result) = slot.take() {
            return Ok(result);
        }
    }
    Ok(Err("mapping did not complete".to_owned()))
}

/// Polls `future` once with a no-op waker; `None` if it is not ready.
pub(crate) fn poll_once<F: Future>(future: F) -> Option<F::Output> {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut cx) {
        Poll::Ready(value) => Some(value),
        Poll::Pending => None,
    }
}
