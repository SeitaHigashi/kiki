//! Voice calls: joins the voice channel of a listed user, turns what they say into text and reads kiki's
//! answers out. The answers are turns of the agent loop (`Agent::voice_turn`); here are Discord and audio.

use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::{atomic::Ordering, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context as _, Result};
use async_trait::async_trait;
use gotoku::{speech::SpeechApi, OpenAiLlm};
use serenity::all::{ChannelId, GuildId, Http, HttpError, UserId, VoiceState};
use songbird::events::context_data::DisconnectReason;
use songbird::input::{Input, RawAdapter};
use songbird::packet::Packet;
use songbird::{driver::DecodeMode, Call, Config, CoreEvent, Event, EventContext, EventHandler as VoiceHandler, Songbird};
use symphonia as _; // only for its "pcm" feature
use tokio::sync::{mpsc, Notify};

use crate::agent::{Agent, DiscordOut, Patience};
use crate::store::Msg;
use crate::{env_or, unix_ms};

mod audio;
use audio::{Arriving, Speaker, Utterance, RATE};

const OPENROUTER: &str = "https://openrouter.ai/api/v1";
const TICK: Duration = Duration::from_millis(50);
const FILLER: &str = "ちょっと調べるね。";
const FAILED: &str = "ごめん、うまく考えられなかった。もう一回言ってくれる？";

pub struct Settings {
    /// Only these users can call kiki, and only their voices are decoded and sent to the speech API.
    users: HashSet<u64>,
    speech: SpeechApi,
    stt_model: String,
    tts_model: String,
    tts_voice: String,
}

/// The settings and the LLM that answers in calls. Off (`None`) without VOICE_USERS, and also when the rest of
/// the settings is broken: the text side goes on.
pub fn from_env() -> Option<(Settings, OpenAiLlm)> {
    let ids = env_or("VOICE_USERS", "");
    if ids.trim().is_empty() {
        return None;
    }
    let settings = || {
        let users = user_ids(&ids)?;
        let base_url = env_or("VOICE_BASE_URL", OPENROUTER);
        let api_key = Some(env_or("VOICE_API_KEY", "")).filter(|k| !k.is_empty());
        if base_url == OPENROUTER && api_key.is_none() {
            bail!("VOICE_API_KEY is not set");
        }
        let mut speech = SpeechApi::new(&base_url)?;
        // a server of its own never gets the key of the other one
        let (llm_url, llm_key) = match env_or("VOICE_LLM_BASE_URL", "") {
            own if own.is_empty() => (base_url, api_key.clone()), // both clients keep the key
            own => (own, Some(env_or("VOICE_LLM_API_KEY", "")).filter(|k| !k.is_empty())),
        };
        speech.api_key = api_key;
        let mut llm = OpenAiLlm::new(&llm_url, &env_or("VOICE_LLM_MODEL", "meta/muse-ember-1.1"))?;
        llm.reasoning_effort = Some(env_or("VOICE_LLM_REASONING_EFFORT", "minimal"));
        llm.api_key = llm_key;
        llm.tool_choice = Some(env_or("LLM_TOOL_CHOICE", "required")).filter(|v| v != "auto");
        let settings = Settings {
            users,
            speech,
            stt_model: env_or("VOICE_STT_MODEL", "mistralai/voxtral-mini-transcribe-3-0"),
            tts_model: env_or("VOICE_TTS_MODEL", "google/gemini-3.8-flash-lite-tts"),
            tts_voice: env_or("VOICE_TTS_VOICE", "Kore"),
        };
        anyhow::Ok((settings, llm))
    };
    settings().map_err(|e| tracing::warn!(error = %format!("{e:#}"), "voice disabled")).ok()
}

fn user_ids(list: &str) -> Result<HashSet<u64>> {
    list.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().with_context(|| format!("bad user id in VOICE_USERS: {s}"))).collect()
}

/// The one call kiki can be in.
pub struct Voice<D> {
    settings: Arc<Settings>,
    /// The same kiki as in the tick loop (store, tools, channels), but with the voice LLM, and not in the
    /// queue of the ticks: behind a running text turn an answer would come many seconds late.
    agent: Arc<tokio::sync::Mutex<Agent<OpenAiLlm, D>>>,
    /// Wakes the tick loop: a call may have made a schedule.
    ticks: Arc<Notify>,
    pub songbird: Arc<Songbird>,
    current: tokio::sync::Mutex<Option<Current>>,
}

struct Current {
    guild: GuildId,
    channel: ChannelId,
    talk: tokio::task::JoinHandle<()>,
}

impl<D: DiscordOut + 'static> Voice<D> {
    pub fn new(settings: Settings, agent: Agent<OpenAiLlm, D>, ticks: Arc<Notify>) -> Self {
        Self {
            settings: Arc::new(settings),
            agent: Arc::new(tokio::sync::Mutex::new(agent)),
            ticks,
            songbird: Songbird::serenity_from_config(Config::default().decode_mode(DecodeMode::Decrypt)),
            current: tokio::sync::Mutex::new(None),
        }
    }

    pub fn may_call(&self, user: UserId) -> bool {
        self.settings.users.contains(&user.get())
    }

    /// Joins the voice channel `user` is in, leaving any other call. The talk belongs to the text channel
    /// `text`. Returns what to tell them.
    pub async fn join(&self, http: &Http, guild: GuildId, user: UserId, text: u64) -> Result<String> {
        let mut current = self.current.lock().await;
        let Some(channel) = channel_of(http, guild, user).await? else {
            return Ok("先にボイスチャンネルに入ってから呼んでね".into());
        };
        self.end(current.take()).await;
        let mut names = HashMap::new();
        for &u in &self.settings.users {
            // someone who is not in this server cannot be in the call
            if let Ok(m) = http.get_member(guild, UserId::new(u)).await {
                names.insert(u, m.display_name().to_owned());
            }
        }
        let (tx, rx) = mpsc::unbounded_channel();
        {
            // before joining: some events fire while the connection is made
            let call = self.songbird.get_or_insert(guild);
            let mut call = call.lock().await;
            call.remove_all_global_events(); // of a join that failed
            for e in [CoreEvent::SpeakingStateUpdate, CoreEvent::RtpPacket, CoreEvent::DriverDisconnect] {
                call.add_global_event(e.into(), Ear(tx.clone())); // one sender per event
            }
        }
        let call = match self.songbird.join(guild, channel).await {
            Ok(c) => c,
            Err(e) => {
                let _ = self.songbird.remove(guild).await; // nothing to leave when it never got in
                return Err(e).context("ボイスチャンネルに入れません");
            }
        };
        tracing::info!(%guild, %channel, "voice call started");
        let (songbird, settings, agent, ticks) = (Arc::clone(&self.songbird), Arc::clone(&self.settings), Arc::clone(&self.agent), Arc::clone(&self.ticks));
        let talk = tokio::spawn(async move {
            if let Err(e) = talk(&settings, &names, &mut *agent.lock().await, text, &ticks, &call, rx).await {
                tracing::warn!(error = %format!("{e:#}"), "voice call ended");
            }
            let _ = songbird.remove(guild).await; // failing means the connection is already gone
        });
        *current = Some(Current { guild, channel, talk });
        Ok(format!("<#{channel}> に入ったよ"))
    }

    /// Leaves the call; false when there is none.
    pub async fn leave(&self) -> bool {
        let current = self.current.lock().await.take();
        self.end(current).await
    }

    /// Leaves when the last listed user has left kiki's channel.
    pub async fn on_voice_state(&self, http: &Http, new: &VoiceState) {
        if !self.may_call(new.user_id) {
            return;
        }
        let mut current = self.current.lock().await;
        let Some(c) = current.as_ref().filter(|c| new.guild_id == Some(c.guild) && new.channel_id != Some(c.channel)) else { return };
        for &u in &self.settings.users {
            // on an error nobody is taken for gone
            if channel_of(http, c.guild, UserId::new(u)).await.map_or(true, |ch| ch == Some(c.channel)) {
                return;
            }
        }
        self.end(current.take()).await;
    }

    async fn end(&self, call: Option<Current>) -> bool {
        let Some(c) = call else { return false };
        let on = !c.talk.is_finished();
        c.talk.abort();
        if on {
            if let Err(e) = self.songbird.remove(c.guild).await {
                tracing::warn!(error = %e, "leaving the voice channel failed");
            }
            tracing::info!(guild = %c.guild, "voice call ended");
        }
        on
    }
}

/// The voice channel `user` is in. Asked over HTTP, so no cache of the server's voice states is needed.
async fn channel_of(http: &Http, guild: GuildId, user: UserId) -> Result<Option<ChannelId>> {
    match http.get_user_voice_state(guild, user).await {
        Ok(s) => Ok(s.channel_id),
        Err(serenity::Error::Http(HttpError::UnsuccessfulRequest(r))) if r.status_code.as_u16() == 404 => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// What the voice connection tells us, in arrival order.
enum Heard {
    User { ssrc: u32, user: u64 },
    Packet { ssrc: u32, seq: u16, opus: Vec<u8> },
    /// The connection is gone for good: kicked, moved, or every reconnect failed.
    Gone,
}

struct Ear(mpsc::UnboundedSender<Heard>);

#[async_trait]
impl VoiceHandler for Ear {
    async fn act(&self, ctx: &EventContext<'_>) -> Option<Event> {
        let heard = match ctx {
            EventContext::SpeakingStateUpdate(s) => Heard::User { ssrc: s.ssrc, user: s.user_id?.0 },
            EventContext::RtpPacket(p) => {
                let rtp = p.rtp();
                Heard::Packet {
                    ssrc: rtp.get_ssrc(),
                    seq: rtp.get_sequence().0 .0,
                    opus: opus_part(rtp.payload(), p.payload_offset, p.payload_end_pad)?.to_vec(),
                }
            }
            EventContext::DriverDisconnect(d) if d.reason != Some(DisconnectReason::AttemptDiscarded) => Heard::Gone,
            _ => return None,
        };
        let _ = self.0.send(heard); // the receiver goes away with the call
        None
    }
}

/// Only the Opus frame. songbird 0.6.1's own decoder also reads the DAVE tail behind it, which garbles the
/// voice without an error, so this takes the bounds of the raw packet event instead.
fn opus_part(payload: &[u8], offset: usize, end_pad: usize) -> Option<&[u8]> {
    payload.get(offset..payload.len().checked_sub(end_pad)?)
}

/// The speakers of one voice connection.
#[derive(Default)]
struct Room {
    users: HashMap<u32, u64>,
    speakers: HashMap<u32, Speaker>,
}

impl Room {
    fn hear(&mut self, h: &Heard, listen_to: &HashSet<u64>, now: Instant) -> Result<()> {
        match h {
            Heard::User { ssrc, user } => {
                self.users.insert(*ssrc, *user);
            }
            Heard::Packet { ssrc, seq, opus } if self.users.get(ssrc).is_some_and(|u| listen_to.contains(u)) => {
                let s = match self.speakers.entry(*ssrc) {
                    Entry::Occupied(e) => e.into_mut(),
                    Entry::Vacant(e) => e.insert(Speaker::new()?),
                };
                s.packet(*seq, opus, now);
            }
            Heard::Packet { .. } => {}
            Heard::Gone => bail!("the voice connection is gone"),
        }
        Ok(())
    }

    fn finished(&mut self, now: Instant) -> Vec<(u64, Utterance)> {
        let users = &self.users;
        self.speakers.iter_mut().filter_map(|(ssrc, s)| Some((*users.get(ssrc)?, s.finished(now)?))).collect()
    }
}

/// The call, until the connection is gone.
async fn talk<D: DiscordOut>(
    s: &Settings,
    names: &HashMap<u64, String>,
    agent: &mut Agent<OpenAiLlm, D>,
    text_channel: u64,
    ticks: &Notify,
    call: &tokio::sync::Mutex<Call>,
    mut rx: mpsc::UnboundedReceiver<Heard>,
) -> Result<()> {
    let (utterances, mut heard) = mpsc::unbounded_channel();
    let (mouth, mut sentences) = mpsc::unbounded_channel::<String>();
    let patience = Patience::new(agent.llm.clone());
    let voice = gotoku::voice::Voice::new(&patience, FILLER, mouth);
    // when the latest unanswered utterance ended
    let waiting: Mutex<Option<Instant>> = Mutex::new(None);

    let listen = async {
        let (mut room, mut tick) = (Room::default(), tokio::time::interval(TICK));
        loop {
            tokio::select! {
                h = rx.recv() => room.hear(&h.unwrap_or(Heard::Gone), &s.users, Instant::now())?,
                _ = tick.tick() => {
                    for u in room.finished(Instant::now()) {
                        patience.transcribing.fetch_add(1, Ordering::Relaxed);
                        utterances.send(u)?;
                    }
                    patience.speaking.store(room.speakers.values().any(Speaker::talking), Ordering::Relaxed);
                }
            }
        }
    };
    let transcribe = async {
        while let Some((user, u)) = heard.recv().await {
            let t0 = Instant::now();
            match s.speech.transcribe(&s.stt_model, "ja", &u.pcm, RATE).await {
                Ok(text) => {
                    // the words themselves stay out of the log
                    tracing::info!(speech_s = u.pcm.len() as f32 / RATE as f32, chars = text.chars().count(), stt_s = t0.elapsed().as_secs_f32(), trouble = ?u.trouble, "heard");
                    if !text.is_empty() {
                        *waiting.lock().unwrap() = Some(u.ended);
                        voice.hear(Msg {
                            id: 0, // given when it is stored
                            channel_id: text_channel,
                            author_id: user,
                            author: names.get(&user).map_or_else(|| user.to_string(), Clone::clone), // one per message
                            content: text,
                            reply_to: None,
                            created_at: unix_ms(),
                            mentions_me: false,
                        });
                    }
                }
                Err(e) => tracing::warn!(error = %format!("{e:#}"), "transcription failed"),
            }
            patience.transcribing.fetch_sub(1, Ordering::Relaxed);
        }
    };
    let speak = async {
        while let Some(text) = sentences.recv().await {
            if let Err(e) = play(s, call, &text, &waiting).await {
                tracing::warn!(error = %format!("{e:#}"), "reading out failed");
            }
        }
    };
    let converse = async {
        loop {
            let words = voice.listen().await;
            match agent.voice_turn(text_channel, &voice, &patience, words, unix_ms()).await {
                Ok(o) => {
                    tracing::info!(end = ?o.end, calls = o.calls.len(), "answered");
                    ticks.notify_one();
                }
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "voice turn failed");
                    voice.say(FAILED.into());
                }
            }
        }
    };
    // on branches of their own, so a slow request never holds up the listening
    tokio::select! {
        r = listen => r,
        () = transcribe => Ok(()),
        () = speak => Ok(()),
        () = converse => Ok(()),
    }
}

/// Queues one sentence as soon as its first sound is here, then downloads the rest behind it.
async fn play(s: &Settings, call: &tokio::sync::Mutex<Call>, text: &str, waiting: &Mutex<Option<Instant>>) -> Result<()> {
    let t0 = Instant::now();
    let mut speech = s.speech.speak(&s.tts_model, &s.tts_voice, text).await?;
    let sound = Arriving::default();
    let (mut samples, mut queued) = (0, false);
    let downloaded = loop {
        let next = speech.next().await;
        if let Ok(Some(pcm)) = &next {
            samples += pcm.len();
            sound.push(pcm);
        }
        let more = matches!(next, Ok(Some(_)));
        // 0.1 s in hand, so the start does not stutter
        if !queued && samples > 0 && (!more || samples >= speech.rate as usize / 10) {
            queued = true;
            let mut call = call.lock().await;
            let ended = call.queue().is_empty().then(|| waiting.lock().unwrap().take()).flatten();
            call.enqueue_with_preload(playable(&sound, speech.rate).into(), None);
            tracing::info!(tts_s = t0.elapsed().as_secs_f32(), reply_s = ended.map(|e| e.elapsed().as_secs_f32()), "speaking");
        }
        if !more {
            break next;
        }
    };
    sound.end(); // also after an error, or the track would never finish
    downloaded?;
    if !queued {
        bail!("empty audio");
    }
    Ok(())
}

fn playable(sound: &Arriving, rate: u32) -> Input {
    RawAdapter::new(sound.clone(), rate, 1).into() // a handle: the download goes on filling it
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dave_tail_is_cut_off() {
        assert_eq!(opus_part(b"extOPUStail", 3, 4), Some(&b"OPUS"[..]));
        assert_eq!(opus_part(b"short", 3, 4), None, "a broken packet is skipped");
        assert_eq!(opus_part(b"x", 0, 4), None);
    }

    #[tokio::test]
    async fn songbird_plays_speech_that_is_still_arriving() {
        let sound = Arriving::default();
        sound.push(&[1000; 2400]);
        let input = playable(&sound, 24_000).make_playable_async(songbird::input::codecs::get_codec_registry(), songbird::input::codecs::get_probe());
        let input = tokio::time::timeout(Duration::from_secs(5), input).await.expect("does not wait for the rest").unwrap();
        let Input::Live(songbird::input::LiveInput::Parsed(mut p), _) = input else { panic!("not playable") };
        sound.push(&[1000; 2400]);
        sound.end();
        let (mut frames, mut loud) = (0, 0);
        while let Ok(packet) = p.format.next_packet() {
            frames += packet.dur();
            loud += packet.buf().chunks(4).filter(|b| b != &[0; 4]).count();
        }
        assert_eq!(loud, 4800, "all of it is played");
        assert!(frames >= 4800, "and the track ends");
    }

    #[test]
    fn only_listed_users_are_decoded() {
        let listen_to = HashSet::from([1]);
        let mut room = Room::default();
        let now = Instant::now();
        let packet = |ssrc| Heard::Packet { ssrc, seq: 1, opus: vec![0xf8, 0xff, 0xfe] };
        room.hear(&packet(10), &listen_to, now).unwrap();
        assert!(room.speakers.is_empty(), "nobody has said whose stream this is");
        for (ssrc, user) in [(10, 1), (20, 2)] {
            room.hear(&Heard::User { ssrc, user }, &listen_to, now).unwrap();
            room.hear(&packet(ssrc), &listen_to, now).unwrap();
        }
        assert_eq!(room.speakers.keys().collect::<Vec<_>>(), [&10]);
        assert!(room.hear(&Heard::Gone, &listen_to, now).is_err(), "ends the call");
    }

    /// Answers every request the way the three APIs do; returns "path: what matters of the body" in order.
    async fn api(l: tokio::net::TcpListener, seen: Arc<Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        loop {
            let (mut s, _) = l.accept().await.unwrap();
            let (mut got, mut buf) = (Vec::new(), [0u8; 4096]);
            let (head, body) = loop {
                let n = s.read(&mut buf).await.unwrap();
                got.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&got).into_owned();
                let len = text.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length: ")?.parse().ok()).unwrap_or(0);
                match got.windows(4).position(|w| w == b"\r\n\r\n") {
                    Some(end) if n == 0 || got.len() >= end + 4 + len => break (text, got.split_off(end + 4)),
                    _ => {}
                }
            };
            let path = head.split(' ').nth(1).unwrap().to_owned();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let (kind, reply, saw) = match path.as_str() {
                "/v1/audio/transcriptions" => ("application/json", r#"{"text":"おはよう"}"#.as_bytes().to_vec(), head.contains("RIFF").to_string()),
                "/v1/chat/completions" => {
                    let say = serde_json::json!({"text": "おはよう！元気？"}).to_string();
                    let call = serde_json::json!([{"index": 0, "id": "c", "function": {"name": "say", "arguments": say}}]);
                    let chunk = serde_json::json!({"choices": [{"delta": {"tool_calls": call}, "finish_reason": "tool_calls"}]});
                    let last = json["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().lines().last().unwrap().to_owned();
                    ("text/event-stream", format!("data: {chunk}\n\ndata: [DONE]\n\n").into_bytes(), last)
                }
                "/v1/audio/speech" => ("audio/pcm;rate=24000", vec![1; 9600], json["input"].to_string()),
                _ => ("application/json", b"{}".to_vec(), String::new()),
            };
            if !saw.is_empty() {
                seen.lock().unwrap().push(format!("{path}: {saw}"));
            }
            let head = format!("HTTP/1.1 200 OK\r\ncontent-type: {kind}\r\nconnection: close\r\ncontent-length: {}\r\n\r\n", reply.len());
            s.write_all(&[head.as_bytes(), &reply].concat()).await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_greeting_is_heard_answered_and_read_out() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        tokio::spawn(api(l, Arc::clone(&seen)));
        let settings = Settings {
            users: HashSet::from([1]),
            speech: SpeechApi::new(&url).unwrap(),
            stt_model: "stt".into(),
            tts_model: "tts".into(),
            tts_voice: "v".into(),
        };
        let store = Arc::new(Mutex::new(crate::store::Store::open(":memory:").unwrap()));
        let mut agent = Agent::new(OpenAiLlm::new(&url, "llm").unwrap(), crate::agent::fakes::FakeDiscord::default(), Arc::clone(&store), vec![10]);
        let names = HashMap::from([(1, "alice".to_owned())]);
        let ticks = Notify::new();
        let call = tokio::sync::Mutex::new(Call::standalone(GuildId::new(1), UserId::new(9)));
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(Heard::User { ssrc: 10, user: 1 }).unwrap();
        for (seq, opus) in audio::tests::packets(20, 8000.0).into_iter().enumerate() {
            tx.send(Heard::Packet { ssrc: 10, seq: seq as u16, opus }).unwrap();
        }
        let hang_up = async {
            while seen.lock().unwrap().len() < 4 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
            assert!(!call.lock().await.queue().is_empty(), "it is played");
            tx.send(Heard::Gone).unwrap();
        };
        let (ended, ()) = tokio::time::timeout(Duration::from_secs(20), async { tokio::join!(talk(&settings, &names, &mut agent, 10, &ticks, &call, rx), hang_up) }).await.unwrap();
        assert!(ended.is_err(), "the call ends with the connection");
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "/v1/audio/transcriptions: true",
                "/v1/chat/completions: alice: おはよう",
                "/v1/audio/speech: \"おはよう！\"",
                "/v1/audio/speech: \"元気？\""
            ]
        );
        let kept: Vec<_> = store.lock().unwrap().context(10, 9, 0).unwrap().into_iter().map(|m| (m.author, m.content)).collect();
        assert_eq!(kept, [("alice".into(), "🔊 おはよう".into()), ("you (bot)".into(), "🔊 おはよう！元気？".to_owned())]);
    }

    #[test]
    fn user_ids_are_checked() {
        assert_eq!(user_ids(" 1, 2,").unwrap(), HashSet::from([1, 2]));
        assert!(user_ids("1,seita").is_err());
    }
}
