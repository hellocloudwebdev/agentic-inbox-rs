//! Portable time, sleep, and timeout helpers working on both native Tokio and
//! `wasm32-unknown-unknown` (Cloudflare Workers).

#[cfg(not(target_arch = "wasm32"))]
use std::{future::Future, time::Duration};

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
pub fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn sleep(duration: Duration) {
    tokio::time::sleep(duration).await;
}

/// Error returned by [`timeout`] when the deadline expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Elapsed;

#[cfg(not(target_arch = "wasm32"))]
pub async fn timeout<F>(duration: Duration, future: F) -> Result<F::Output, Elapsed>
where
    F: Future,
{
    tokio::time::timeout(duration, future)
        .await
        .map_err(|_| Elapsed)
}

#[cfg(target_arch = "wasm32")]
mod wasm_clock {
    use std::{
        future::Future,
        ops::Add,
        pin::Pin,
        task::{Context, Poll},
        time::Duration,
    };

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    pub struct Instant(f64);

    impl Eq for Instant {}

    impl Ord for Instant {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0
                .partial_cmp(&other.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        }
    }

    impl Instant {
        pub fn now() -> Self {
            Self(js_sys::Date::now())
        }

        pub fn elapsed(self) -> Duration {
            let delta = (js_sys::Date::now() - self.0).max(0.0);
            Duration::from_millis(delta as u64)
        }

        pub fn saturating_duration_since(self, earlier: Self) -> Duration {
            let delta = (self.0 - earlier.0).max(0.0);
            Duration::from_millis(delta as u64)
        }
    }

    impl Add<Duration> for Instant {
        type Output = Self;

        fn add(self, rhs: Duration) -> Self::Output {
            Self(self.0 + rhs.as_secs_f64() * 1000.0)
        }
    }

    pub fn now_unix_secs() -> i64 {
        (js_sys::Date::now() / 1000.0) as i64
    }

    pub async fn sleep(duration: Duration) {
        let ms = duration.as_millis().min(i32::MAX as u128) as i32;
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            let _ = js_sys::global();
            let cb = js_sys::Function::new_with_args("r", "setTimeout(r, arguments[1])");
            let _ = cb.call2(
                &wasm_bindgen::JsValue::UNDEFINED,
                &resolve,
                &wasm_bindgen::JsValue::from_f64(ms as f64),
            );
        });
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }

    pub struct Timeout<F, T> {
        future: Pin<Box<F>>,
        timer: Pin<Box<T>>,
    }

    impl<F, T> Future for Timeout<F, T>
    where
        F: Future,
        T: Future<Output = ()>,
    {
        type Output = Result<F::Output, super::Elapsed>;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if let Poll::Ready(val) = self.future.as_mut().poll(cx) {
                return Poll::Ready(Ok(val));
            }
            if let Poll::Ready(()) = self.timer.as_mut().poll(cx) {
                return Poll::Ready(Err(super::Elapsed));
            }
            Poll::Pending
        }
    }

    pub async fn timeout<F>(duration: Duration, future: F) -> Result<F::Output, super::Elapsed>
    where
        F: Future,
    {
        Timeout {
            future: Box::pin(future),
            timer: Box::pin(sleep(duration)),
        }
        .await
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_clock::{now_unix_secs, sleep, timeout, Instant};
