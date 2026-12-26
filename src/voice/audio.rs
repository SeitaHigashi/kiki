//! Discord's Opus packets of one speaker -> 16 kHz utterances, and speech that plays while it downloads.

use std::{
    collections::VecDeque,
    io::{Read, Result as IoResult, Seek, SeekFrom},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::Result;
use opus2::{Channels, Decoder};
use songbird::input::core::io::MediaSource;

pub const RATE: u32 = 16_000;
/// Quiet for this long ends an utterance.
const END: Duration = Duration::from_millis(500);
/// shortcut: a fixed loudness threshold (about -40 dBFS), replace with Silero VAD + Smart Turn when noise or pauses in the middle of a sentence get in the way.
const LOUD_RMS: f32 = 300.0;
const PRE_ROLL: usize = RATE as usize * 3 / 10;
const MIN_LOUD: usize = RATE as usize / 5;
const MAX_LEN: usize = RATE as usize * 30;
/// The longest Opus frame is 120 ms.
const MAX_FRAME: usize = RATE as usize * 12 / 100;

/// Packet trouble, counted per utterance.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Trouble {
    pub lost: u32,
    pub late: u32,
    pub broken: u32,
}

#[derive(Debug)]
pub struct Utterance {
    pub pcm: Vec<i16>,
    /// When the last loud packet arrived.
    pub ended: Instant,
    pub trouble: Trouble,
}

pub struct Speaker {
    decoder: Decoder,
    last_seq: Option<u16>,
    pcm: Vec<i16>,
    loud: usize,
    last_loud: Option<Instant>,
    trouble: Trouble,
}

impl Speaker {
    pub fn new() -> Result<Self> {
        Ok(Self { decoder: Decoder::new(RATE, Channels::Mono)?, last_seq: None, pcm: Vec::new(), loud: 0, last_loud: None, trouble: Trouble::default() })
    }

    /// Takes one packet; true when it is loud enough to be speech.
    pub fn packet(&mut self, seq: u16, opus: &[u8], now: Instant) -> bool {
        // shortcut: a reordered packet is dropped and counted, add a jitter buffer if `late` shows up in real calls
        let ahead = self.last_seq.map_or(1, |l| seq.wrapping_sub(l));
        if ahead == 0 || ahead > u16::MAX / 2 {
            self.trouble.late += 1;
            return false;
        }
        self.last_seq = Some(seq);
        if self.last_loud.is_some() && ahead > 1 {
            self.trouble.lost += u32::from(ahead - 1);
        }
        let mut frame = [0i16; MAX_FRAME];
        let Ok(n) = self.decoder.decode(opus, &mut frame, false) else {
            self.trouble.broken += 1;
            return false;
        };
        self.samples(&frame[..n], now)
    }

    fn samples(&mut self, pcm: &[i16], now: Instant) -> bool {
        let loud = rms(pcm) >= LOUD_RMS;
        self.pcm.extend_from_slice(pcm);
        if loud {
            self.last_loud = Some(now);
            self.loud += pcm.len();
        } else if self.last_loud.is_none() {
            let extra = self.pcm.len().saturating_sub(PRE_ROLL);
            self.pcm.drain(..extra);
        }
        loud
    }

    /// In the middle of an utterance.
    pub fn talking(&self) -> bool {
        self.last_loud.is_some()
    }

    /// The utterance, once the speaker has been quiet long enough. Discord sends nothing while a user is
    /// silent, so this must be asked on a timer and not only when a packet comes.
    pub fn finished(&mut self, now: Instant) -> Option<Utterance> {
        let ended = self.last_loud?;
        if now.duration_since(ended) < END && self.pcm.len() < MAX_LEN {
            return None;
        }
        self.last_loud = None;
        let loud = std::mem::take(&mut self.loud);
        let u = Utterance { pcm: std::mem::take(&mut self.pcm), ended, trouble: std::mem::take(&mut self.trouble) };
        (loud >= MIN_LOUD).then_some(u)
    }
}

fn rms(pcm: &[i16]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum: f32 = pcm.iter().map(|&s| f32::from(s).powi(2)).sum();
    (sum / pcm.len() as f32).sqrt()
}

/// Speech that plays while it is still being downloaded: f32 PCM for songbird's `RawAdapter`.
#[derive(Clone, Default)]
pub struct Arriving(Arc<Mutex<(VecDeque<u8>, bool)>>);

impl Arriving {
    pub fn push(&self, pcm: &[i16]) {
        self.0.lock().unwrap().0.extend(pcm.iter().flat_map(|&s| (f32::from(s) / 32768.0).to_le_bytes()));
    }

    /// No more is coming: the track ends after what is there.
    pub fn end(&self) {
        self.0.lock().unwrap().1 = true;
    }
}

impl Read for Arriving {
    /// Never waits, because songbird's mixer reads here: a late download is heard as 10 ms of silence at a time.
    fn read(&mut self, out: &mut [u8]) -> IoResult<usize> {
        const GAP: usize = 4 * 240;
        let (bytes, ended) = &mut *self.0.lock().unwrap();
        if bytes.is_empty() && !*ended {
            let n = out.len().min(GAP);
            out[..n].fill(0);
            return Ok(n);
        }
        bytes.read(out)
    }
}

impl Seek for Arriving {
    fn seek(&mut self, _: SeekFrom) -> IoResult<u64> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

impl MediaSource for Arriving {
    fn is_seekable(&self) -> bool {
        false
    }
    fn byte_len(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use opus2::{Application, Encoder};

    const FRAME: Duration = Duration::from_millis(20);

    /// 48 kHz mono Opus packets of 20 ms, as Discord clients send them: a 220 Hz tone at `amp`.
    pub fn packets(n: usize, amp: f32) -> Vec<Vec<u8>> {
        let mut e = Encoder::new(48_000, Channels::Mono, Application::Voip).unwrap();
        (0..n)
            .map(|f| {
                let pcm: Vec<i16> = (0..960).map(|i| (((f * 960 + i) as f32 / 48_000.0 * 220.0 * std::f32::consts::TAU).sin() * amp) as i16).collect();
                e.encode_vec(&pcm, 1500).unwrap()
            })
            .collect()
    }

    fn feed(s: &mut Speaker, seq: u16, ps: &[Vec<u8>], t0: Instant) -> Instant {
        let mut now = t0;
        for (i, p) in ps.iter().enumerate() {
            s.packet(seq.wrapping_add(i as u16), p, now);
            now += FRAME;
        }
        now
    }

    #[test]
    fn speech_then_no_packets_is_one_utterance() {
        let (mut s, t0) = (Speaker::new().unwrap(), Instant::now());
        // the sequence number wraps in the middle
        let end = feed(&mut s, u16::MAX - 10, &packets(50, 8000.0), t0);
        assert!(s.finished(end).is_none(), "a short pause does not end it");
        let u = s.finished(end + END).expect("quiet for long enough");
        assert_eq!(u.pcm.len(), RATE as usize, "1 s in, 1 s out");
        assert_eq!(u.trouble, Trouble::default());
        assert!(rms(&u.pcm) > 4000.0, "the tone survives: {}", rms(&u.pcm));
        assert!(s.finished(end + END * 2).is_none(), "handed over once");
    }

    #[test]
    fn silence_and_clicks_are_not_utterances() {
        let (mut s, t0) = (Speaker::new().unwrap(), Instant::now());
        let end = feed(&mut s, 0, &packets(100, 0.0), t0);
        assert!(s.finished(end + END).is_none());
        assert!(s.pcm.len() <= PRE_ROLL, "silence does not pile up");
        let end = feed(&mut s, 100, &packets(3, 8000.0), end);
        assert!(s.finished(end + END).is_none(), "60 ms is a click");
    }

    #[test]
    fn lost_late_and_broken_packets_are_counted() {
        let (mut s, t0) = (Speaker::new().unwrap(), Instant::now());
        let ps = packets(40, 8000.0);
        feed(&mut s, 0, &ps[..20], t0);
        let end = feed(&mut s, 23, &ps[23..], t0 + FRAME * 23);
        assert!(!s.packet(21, &ps[21], end), "came after 23");
        s.packet(40, &[0xff; 3], end);
        let u = s.finished(end + END).unwrap();
        assert_eq!(u.trouble, Trouble { lost: 3, late: 1, broken: 1 });
    }

    #[test]
    fn endless_speech_is_cut() {
        let (mut s, t0) = (Speaker::new().unwrap(), Instant::now());
        let end = feed(&mut s, 0, &packets(1500, 8000.0), t0);
        assert_eq!(s.finished(end).unwrap().pcm.len(), MAX_LEN);
    }

    #[test]
    fn arriving_speech_never_blocks_and_ends_once() {
        let (mut a, mut out) = (Arriving::default(), [9u8; 8]);
        assert_eq!((a.read(&mut out).unwrap(), out), (8, [0; 8]), "nothing yet: silence");
        a.push(&[16384]);
        assert_eq!(a.read(&mut out).unwrap(), 4);
        assert_eq!(out[..4], 0.5f32.to_le_bytes());
        a.end();
        assert_eq!(a.read(&mut out).unwrap(), 0);
    }
}
