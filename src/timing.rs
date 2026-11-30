//! Pure timing logic (debounce, rate limit); `now` is always passed in.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const MESSAGE_WINDOW: Duration = Duration::from_millis(3000);
const MENTION_WINDOW: Duration = Duration::from_millis(1500);
/// Discord sends typing_start about every 8s while someone types; the window must outlast it.
pub const TYPING_WINDOW: Duration = Duration::from_secs(10);
const MAX_WAIT: Duration = Duration::from_secs(30);

/// Batches a burst of incoming messages into one tick.
#[derive(Default)]
pub struct Debouncer {
    first: Option<Instant>,
    deadline: Option<Instant>,
}

impl Debouncer {
    pub fn on_message(&mut self, now: Instant, mention: bool) {
        let first = *self.first.get_or_insert(now);
        let window = if mention { MENTION_WINDOW } else { MESSAGE_WINDOW };
        self.deadline = Some((now + window).min(first + MAX_WAIT));
    }

    pub fn on_typing(&mut self, now: Instant) {
        if let Some(first) = self.first {
            self.deadline = Some((now + TYPING_WINDOW).min(first + MAX_WAIT));
        }
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn due(&self, now: Instant) -> bool {
        self.deadline.is_some_and(|d| now >= d)
    }
}

/// One `Debouncer` per channel, so a busy channel never delays a quiet one.
#[derive(Default)]
pub struct Debouncers(HashMap<u64, Debouncer>);

impl Debouncers {
    pub fn on_message(&mut self, channel: u64, now: Instant, mention: bool) {
        self.0.entry(channel).or_default().on_message(now, mention);
    }

    pub fn on_typing(&mut self, channel: u64, now: Instant) {
        if let Some(d) = self.0.get_mut(&channel) {
            d.on_typing(now);
        }
    }

    /// Channels whose window has closed, earliest deadline first.
    pub fn due_channels(&self, now: Instant) -> Vec<u64> {
        let mut due: Vec<(Instant, u64)> =
            self.0.iter().filter(|(_, d)| d.due(now)).filter_map(|(&c, d)| Some((d.deadline()?, c))).collect();
        due.sort();
        due.into_iter().map(|(_, c)| c).collect()
    }

    /// Earliest pending deadline over all channels.
    pub fn deadline(&self) -> Option<Instant> {
        self.0.values().filter_map(Debouncer::deadline).min()
    }

    pub fn reset(&mut self, channel: u64) {
        self.0.remove(&channel);
    }
}

const RATE_MAX: usize = 3;
const RATE_WINDOW: Duration = Duration::from_secs(60);

/// At most `RATE_MAX` bot messages per channel in any `RATE_WINDOW` (sliding).
#[derive(Default)]
pub struct RateLimiter {
    sent: HashMap<u64, VecDeque<Instant>>,
}

impl RateLimiter {
    pub fn try_acquire(&mut self, channel: u64, now: Instant) -> bool {
        let q = self.sent.entry(channel).or_default();
        while q.front().is_some_and(|&t| now.duration_since(t) >= RATE_WINDOW) {
            q.pop_front();
        }
        if q.len() >= RATE_MAX {
            return false;
        }
        q.push_back(now);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn message_opens_a_3s_window() {
        let t0 = Instant::now();
        let mut d = Debouncer::default();
        assert!(!d.due(t0));
        assert_eq!(d.deadline(), None);
        d.on_message(t0, false);
        assert_eq!(d.deadline(), Some(t0 + ms(3000)));
        assert!(!d.due(t0 + ms(2999)));
        assert!(d.due(t0 + ms(3000)));
    }

    #[test]
    fn new_message_restarts_the_window() {
        let t0 = Instant::now();
        let mut d = Debouncer::default();
        d.on_message(t0, false);
        d.on_message(t0 + ms(2000), false);
        assert!(!d.due(t0 + ms(4000)));
        assert!(d.due(t0 + ms(5000)));
    }

    #[test]
    fn typing_extends_a_pending_window_but_does_not_open_one() {
        let t0 = Instant::now();
        let mut d = Debouncer::default();
        d.on_typing(t0);
        assert_eq!(d.deadline(), None);
        d.on_message(t0, false);
        d.on_typing(t0 + ms(2000));
        assert_eq!(d.deadline(), Some(t0 + ms(2000) + TYPING_WINDOW));
        assert!(!d.due(t0 + ms(5000)));
    }

    #[test]
    fn window_is_capped_at_30s_from_first_message() {
        let t0 = Instant::now();
        let mut d = Debouncer::default();
        d.on_message(t0, false);
        for s in 1..40 {
            d.on_typing(t0 + ms(s * 1000));
        }
        assert_eq!(d.deadline(), Some(t0 + ms(30_000)));
        assert!(d.due(t0 + ms(30_000)));
    }

    #[test]
    fn mention_shortens_window_to_1500ms() {
        let t0 = Instant::now();
        let mut d = Debouncer::default();
        d.on_message(t0, true);
        assert!(!d.due(t0 + ms(1499)));
        assert!(d.due(t0 + ms(1500)));
    }

    #[test]
    fn reset_clears_pending_state() {
        let t0 = Instant::now();
        let mut d = Debouncers::default();
        d.on_message(1, t0, false);
        d.reset(1);
        assert_eq!(d.deadline(), None);
        // a fresh burst gets a fresh 30s cap
        d.on_message(1, t0 + ms(40_000), false);
        assert_eq!(d.deadline(), Some(t0 + ms(43_000)));
    }
}

#[cfg(test)]
mod per_channel_tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn activity_in_one_channel_does_not_delay_another() {
        let t0 = Instant::now();
        let mut d = Debouncers::default();
        assert_eq!(d.deadline(), None);
        d.on_message(2, t0, false);
        d.on_message(1, t0 + ms(1000), false);
        for s in 2..6 {
            d.on_message(1, t0 + ms(s * 1000), false);
            d.on_typing(1, t0 + ms(s * 1000));
        }
        // typing in a channel with no pending window opens nothing
        d.on_typing(3, t0);
        assert_eq!(d.deadline(), Some(t0 + ms(3000)));
        assert_eq!(d.due_channels(t0 + ms(2999)), Vec::<u64>::new());
        assert_eq!(d.due_channels(t0 + ms(3000)), vec![2]);
        d.reset(2);
        assert_eq!(d.deadline(), Some(t0 + ms(5000) + TYPING_WINDOW));
        assert_eq!(d.due_channels(t0 + ms(60_000)), vec![1]);
    }

    #[test]
    fn due_channels_come_back_in_deadline_order() {
        let t0 = Instant::now();
        let mut d = Debouncers::default();
        d.on_message(1, t0, false);
        d.on_message(2, t0 + ms(500), true);
        d.on_message(3, t0 + ms(100), false);
        assert_eq!(d.due_channels(t0 + ms(10_000)), vec![2, 1, 3]);
    }
}

#[cfg(test)]
mod rate_tests {
    use super::*;

    #[test]
    fn allows_3_per_60s_per_channel_sliding() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut r = RateLimiter::default();
        assert!(r.try_acquire(1, t0));
        assert!(r.try_acquire(1, t0 + s(10)));
        assert!(r.try_acquire(1, t0 + s(20)));
        assert!(!r.try_acquire(1, t0 + s(30)));
        // other channels are independent
        assert!(r.try_acquire(2, t0 + s(30)));
        // the first slot frees at t0+60, the second at t0+70
        assert!(!r.try_acquire(1, t0 + s(59)));
        assert!(r.try_acquire(1, t0 + s(60)));
        assert!(!r.try_acquire(1, t0 + s(65)));
        assert!(r.try_acquire(1, t0 + s(70)));
    }
}
