mod agent;
mod render;
mod slash;
mod split;
mod store;
mod timing;
mod voice;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context as _, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serenity::all::{
    ChannelId, Client, CommandInteraction, Context, CreateAttachment, CreateEmbed, CreateMessage, CreatePoll, CreatePollAnswer, CreateThread, EditMessage, EventHandler, GatewayIntents, GetMessages, Http,
    Channel, GuildMemberUpdateEvent, Member, Message as DcMessage, MessageId, Reaction, ReactionType, Ready,
    TypingStartEvent, UserId, ActivityData, ShardMessenger, VoiceState,
    CreateInteractionResponse, CreateInteractionResponseMessage, EditInteractionResponse, GuildId, Interaction,
};
use tokio::sync::Notify;
use tracing_subscriber::{filter::{LevelFilter, Targets}, layer::SubscriberExt, util::SubscriberInitExt};

use agent::{Agent, DiscordOut, Embed, PollView, Sandbox, SandboxConfig, Web};
use gotoku::{Llm, OpenAiLlm};
use store::{Msg, Store};
use timing::Debouncers;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.into())
}

fn unix_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// Local time zone as a fixed UTC offset (no DST); default 9 (JST).
fn tz_offset_from_env() -> Result<i32> {
    let v = env_or("TZ_OFFSET_HOURS", "9");
    v.trim().parse().ok().filter(|h: &i32| (-12..=14).contains(h)).with_context(|| format!("TZ_OFFSET_HOURS must be an integer in -12..=14, got {v}"))
}

fn llm_from_env() -> Result<OpenAiLlm> {
    let mut llm = OpenAiLlm::new(
        &env_or("LLM_BASE_URL", "http://127.0.0.1:8888/v1"),
        &env_or("LLM_MODEL", "ternary-bonsai-2.5-27b"),
    )?;
    // "none" disables thinking; this model also accepts low | medium | xhigh (not "high").
    llm.reasoning_effort = Some(env_or("LLM_REASONING_EFFORT", "none"));
    llm.api_key = std::env::var("LLM_API_KEY").ok().filter(|k| !k.is_empty());
    llm.stream = false;
    // "required" forces a tool call every step (no NoToolCall ends); "auto" restores the server default.
    llm.tool_choice = Some(env_or("LLM_TOOL_CHOICE", "required")).filter(|v| v != "auto");
    Ok(llm)
}

/// THREAD_MODELS: comma-separated models a thread may be given besides LLM_MODEL.
fn thread_models_from_env() -> Vec<String> {
    env_or("THREAD_MODELS", "").split(',').map(str::trim).filter(|m| !m.is_empty()).map(String::from).collect()
}

/// The LLM of a thread: the one from the env, with the thread's own model and effort.
fn thread_llm(model: Option<&str>, effort: Option<&str>) -> Result<Arc<dyn Llm>> {
    let mut llm = llm_from_env()?;
    if let Some(m) = model {
        llm.model = m.into();
    }
    if let Some(e) = effort {
        llm.reasoning_effort = Some(e.into());
    }
    Ok(Arc::new(llm))
}

/// web_fetch is always on; web_search needs BRAVE_API_KEY.
fn web_from_env() -> Result<Web> {
    Web::new(std::env::var("BRAVE_API_KEY").ok().filter(|k| !k.is_empty()))
}

/// CODE_MODE=1: ticks call tools from JavaScript (run_code).
fn code_mode_from_env() -> bool {
    env_or("CODE_MODE", "0") == "1"
}

/// Off unless SANDBOX_ENABLE=1 (or a dry-run fixture brings its own `workspace`).
/// Fails closed: if bwrap, systemd-run, the tool closure or a probe run is missing/failing,
/// the tools stay hidden.
async fn sandbox_from_env(workspace: Option<std::path::PathBuf>) -> Option<Sandbox> {
    if workspace.is_none() && env_or("SANDBOX_ENABLE", "0") != "1" {
        return None;
    }
    let make = async {
        // Runtime env wins; the Nix package bakes its own store paths in at build time.
        let get = |k: &str, built: Option<&str>| {
            std::env::var(k).ok().filter(|v| !v.is_empty()).or(built.map(String::from)).with_context(|| format!("{k} is not set"))
        };
        let bwrap = get("KIKI_BWRAP", option_env!("KIKI_BWRAP"))?;
        let tools = get("KIKI_SANDBOX_TOOLS", option_env!("KIKI_SANDBOX_TOOLS"))?;
        let closure = get("KIKI_SANDBOX_CLOSURE", option_env!("KIKI_SANDBOX_CLOSURE"))?;
        let ws = match workspace {
            Some(w) => w,
            None => match std::env::var("SANDBOX_DIR").ok().filter(|v| !v.is_empty()) {
                Some(d) => d.into(),
                None => std::path::PathBuf::from(std::env::var("HOME").context("HOME is not set")?).join(".local/state/kiki/workspace"),
            },
        };
        // Comma-separated host names (`pypi.org`, `*.githubusercontent.com`); empty = no network.
        let net_allow: Vec<String> = env_or("SANDBOX_NET_ALLOW", "").split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
        if let Some(bad) = net_allow.iter().find(|h| h.trim_start_matches("*.").contains(['*', '/', ':', ' '])) {
            bail!("SANDBOX_NET_ALLOW: bad host {bad}");
        }
        let s = Sandbox::new(SandboxConfig {
            bwrap: bwrap.into(),
            tools: tools.into(),
            closure_file: closure.into(),
            workspace: ws.clone(),
            systemd_run: env_or("KIKI_SYSTEMD_RUN", "/run/current-system/sw/bin/systemd-run").into(),
            net_allow,
        })?;
        s.probe().await?;
        tracing::info!(workspace = %ws.display(), net_allow = ?s.net_allow(), "sandbox on");
        anyhow::Ok(s)
    };
    make.await.map_err(|e| tracing::warn!(error = %format!("{e:#}"), "sandbox disabled")).ok()
}

fn to_msg(m: &DcMessage, bot_id: u64) -> Msg {
    Msg {
        id: m.id.get(),
        channel_id: m.channel_id.get(),
        author_id: m.author.id.get(),
        author: m.author.display_name().to_string(),
        content: m.content.clone() + &attachment_lines(&m.attachments),
        reply_to: m.message_reference.as_ref().and_then(|r| r.message_id).map(|id| id.get()),
        created_at: m.timestamp.unix_timestamp() * 1000,
        mentions_me: m.guild_id.is_none() || (bot_id != 0 && m.mentions_user_id(UserId::new(bot_id))),
    }
}

/// One `[attachment: name (type, size bytes) url]` line per file, so the LLM can web_fetch text ones.
fn attachment_lines(atts: &[serenity::all::Attachment]) -> String {
    atts.iter()
        .map(|a| format!("\n[attachment: {} ({}, {} bytes) {}]", a.filename, a.content_type.as_deref().unwrap_or("?"), a.size, a.url))
        .collect()
}

/// Stores a reaction; a pending one (non-ack, on a bot message) feeds the channel's
/// debouncer like a non-mention message. Returns true when the tick loop should wake.
fn apply_reaction(
    store: &Mutex<Store>,
    debouncer: &Mutex<Debouncers>,
    now: Instant,
    message: u64,
    emoji: &str,
    user_id: u64,
    user: &str,
) -> rusqlite::Result<bool> {
    let pending = store.lock().unwrap().record_reaction(message, emoji, user_id, user)?;
    if let Some(ch) = pending {
        debouncer.lock().unwrap().on_message(ch, now, false);
    }
    Ok(pending.is_some())
}

/// Observe-only gateway handler: writes events to the store and wakes the tick loop.
struct Handler {
    store: Arc<Mutex<Store>>,
    debouncer: Arc<Mutex<Debouncers>>,
    notify: Arc<Notify>,
    allowed: Vec<u64>,
    /// LOG_CHANNELS; only their guild is resolved (kv `guild:<ch>`), they are never read
    log_channels: Vec<u64>,
    bot_id: AtomicU64,
    /// (allowed channel, its guild), filled on `ready`; DM channels are absent.
    channel_guilds: Mutex<Vec<(u64, u64)>>,
    /// set in `ready` (again on reconnect); used by the tick loop to set the custom status
    shard: Arc<Mutex<Option<ShardMessenger>>>,
    /// slash commands go to the tick loop, which owns the agent
    commands: tokio::sync::mpsc::Sender<slash::Request>,
    web_search: bool,
    sandbox: bool,
    /// voice calls; None unless configured
    voice: Option<voice::Voice<SerenityOut>>,
}

impl Handler {
    /// `/voice join` | `leave`. It does not go through the tick loop: a call must not wait for a running tick.
    async fn voice_command(&self, voice: &voice::Voice<SerenityOut>, ctx: &Context, cmd: &CommandInteraction) -> Result<String> {
        if !voice.may_call(cmd.user.id) {
            return Ok("VOICE_USERS にいる人だけが使えます".into());
        }
        if cmd.data.options.first().is_some_and(|o| o.name == "leave") {
            return Ok(if voice.leave().await { "通話から抜けたよ" } else { "いまは通話に入っていないよ" }.into());
        }
        let guild = cmd.guild_id.context("サーバーの中で使ってください")?;
        voice.join(&ctx.http, guild, cmd.user.id, cmd.channel_id.get()).await
    }

    /// Allowlisted channel, or a thread kiki created in one.
    fn permits(&self, ch: u64) -> bool {
        self.store.lock().unwrap().is_allowed(&self.allowed, ch)
    }

    /// Stores the bot's display name for every allowed channel of `guild`.
    fn store_name(&self, guild: u64, name: &str) {
        let store = self.store.lock().unwrap();
        for &(ch, _) in self.channel_guilds.lock().unwrap().iter().filter(|(_, g)| *g == guild) {
            if let Err(e) = store.set_kv(&format!("bot_name:{ch}"), name) {
                tracing::error!(error = %e, "storing bot name failed");
            }
        }
        tracing::info!(guild, name, "bot name");
    }
}

#[async_trait]
impl EventHandler for Handler {
    async fn ready(&self, ctx: Context, ready: Ready) {
        self.bot_id.store(ready.user.id.get(), Ordering::Relaxed);
        *self.shard.lock().unwrap() = Some(ctx.shard.clone());
        tracing::info!(user = %ready.user.name, "connected to Discord");
        let global = ready.user.global_name.as_deref().unwrap_or(&ready.user.name);
        if let Err(e) = self.store.lock().unwrap().set_kv("bot_name", global) {
            tracing::error!(error = %e, "storing bot name failed");
        }
        // Nicknames are per server: resolve the bot's member name in each allowed channel's guild.
        let mut guilds = Vec::new();
        for &ch in &self.allowed {
            match ChannelId::new(ch).to_channel(&ctx).await {
                Ok(Channel::Guild(gc)) => guilds.push((ch, gc.guild_id.get())),
                Ok(_) => {}
                Err(e) => tracing::warn!(channel = ch, error = %e, "resolving channel failed"),
            }
        }
        *self.channel_guilds.lock().unwrap() = guilds.clone();
        let mut logs = Vec::new();
        for &ch in &self.log_channels {
            match ChannelId::new(ch).to_channel(&ctx).await {
                Ok(Channel::Guild(gc)) => logs.push((ch, gc.guild_id.get())),
                Ok(_) => tracing::warn!(channel = ch, "log channel is not a server channel"),
                Err(e) => tracing::warn!(channel = ch, error = %e, "resolving log channel failed"),
            }
        }
        for &(ch, g) in guilds.iter().chain(&logs) {
            if let Err(e) = self.store.lock().unwrap().set_kv(&format!("guild:{ch}"), &g.to_string()) {
                tracing::error!(error = %e, "storing guild failed");
            }
        }
        guilds.sort_unstable_by_key(|g| g.1);
        guilds.dedup_by_key(|g| g.1);
        for (_, g) in guilds {
            let mut commands = slash::commands(self.web_search, self.sandbox);
            if self.voice.is_some() {
                commands.push(slash::voice_command());
            }
            if let Err(e) = GuildId::new(g).set_commands(&ctx.http, commands).await {
                tracing::warn!(guild = g, error = %e, "registering slash commands failed");
            }
            match ctx.http.get_member(g.into(), ready.user.id).await {
                Ok(m) => self.store_name(g, m.display_name()),
                Err(e) => tracing::warn!(guild = g, error = %e, "fetching own member failed"),
            }
        }
    }

    /// Sent for the bot itself even without the GUILD_MEMBERS intent: picks up nickname changes.
    async fn guild_member_update(&self, _ctx: Context, _old: Option<Member>, _new: Option<Member>, ev: GuildMemberUpdateEvent) {
        if ev.user.id.get() == self.bot_id.load(Ordering::Relaxed) {
            let name = ev.nick.as_deref().or(ev.user.global_name.as_deref()).unwrap_or(&ev.user.name);
            self.store_name(ev.guild_id.get(), name);
        }
    }

    async fn message(&self, _ctx: Context, m: DcMessage) {
        if m.author.bot || !self.permits(m.channel_id.get()) {
            return;
        }
        let msg = to_msg(&m, self.bot_id.load(Ordering::Relaxed));
        if let Err(e) = self.store.lock().unwrap().insert_message(&msg) {
            tracing::error!(error = %e, "storing message failed");
            return;
        }
        self.debouncer.lock().unwrap().on_message(msg.channel_id, Instant::now(), msg.mentions_me);
        self.notify.notify_one();
    }

    async fn reaction_add(&self, _ctx: Context, r: Reaction) {
        let user = r.user_id.map_or(0, |u| u.get());
        if !self.permits(r.channel_id.get()) || user == self.bot_id.load(Ordering::Relaxed) {
            return;
        }
        let emoji = match &r.emoji {
            ReactionType::Unicode(s) => s.clone(),
            other => other.as_data(),
        };
        let name = r.member.as_ref().map_or_else(|| user.to_string(), |m| m.display_name().to_string());
        match apply_reaction(&self.store, &self.debouncer, Instant::now(), r.message_id.get(), &emoji, user, &name) {
            Ok(true) => self.notify.notify_one(),
            Ok(false) => {}
            Err(e) => tracing::error!(error = %e, "storing reaction failed"),
        }
    }

    async fn interaction_create(&self, ctx: Context, i: Interaction) {
        let Interaction::Command(cmd) = i else { return };
        let say = |text: &str| CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(text).ephemeral(true));
        let r = if !self.permits(cmd.channel_id.get()) {
            cmd.create_response(&ctx.http, say("このチャンネルでは使えません")).await
        } else if let (Some(voice), "voice") = (&self.voice, cmd.data.name.as_str()) {
            // joining can take a few seconds; Discord wants an ack within 3 s
            if let Err(e) = cmd.defer_ephemeral(&ctx.http).await {
                tracing::warn!(error = %e, "deferring slash command failed");
                return;
            }
            let text = self.voice_command(voice, &ctx, &cmd).await.unwrap_or_else(|e| {
                tracing::warn!(error = %format!("{e:#}"), "voice command failed");
                format!("⚠️ {e}")
            });
            cmd.edit_response(&ctx.http, EditInteractionResponse::new().content(text)).await.map(|_| ())
        } else if let Some((tool, args)) = slash::to_tool(&cmd.data.name, &cmd.data.options()) {
            // a tick may hold the agent for several seconds; Discord wants an ack within 3 s
            if let Err(e) = cmd.defer_ephemeral(&ctx.http).await {
                tracing::warn!(error = %e, "deferring slash command failed");
                return;
            }
            let (tx, rx) = tokio::sync::oneshot::channel();
            let req = slash::Request { channel: cmd.channel_id.get(), user_id: cmd.user.id.get(), user: cmd.user.display_name().to_string(), tool, args, reply: tx };
            tracing::info!(tool, args = %req.args, user = req.user_id, "slash command");
            let v = match self.commands.send(req).await {
                Ok(()) => rx.await.unwrap_or_else(|_| serde_json::json!({"error": "kiki stopped"})),
                Err(_) => serde_json::json!({"error": "kiki stopped"}),
            };
            cmd.edit_response(&ctx.http, EditInteractionResponse::new().content(slash::render(&v))).await.map(|_| ())
        } else {
            cmd.create_response(&ctx.http, say("unknown command")).await
        };
        if let Err(e) = r {
            tracing::warn!(error = %e, "slash command response failed");
        }
    }

    async fn voice_state_update(&self, ctx: Context, _old: Option<VoiceState>, new: VoiceState) {
        if let Some(voice) = &self.voice {
            voice.on_voice_state(&ctx.http, &new).await;
        }
    }

    async fn typing_start(&self, _ctx: Context, ev: TypingStartEvent) {
        if self.permits(ev.channel_id.get()) && ev.user_id.get() != self.bot_id.load(Ordering::Relaxed) {
            self.debouncer.lock().unwrap().on_typing(ev.channel_id.get(), Instant::now());
            self.notify.notify_one();
        }
    }
}

struct SerenityOut {
    http: Arc<Http>,
}

#[async_trait]
impl DiscordOut for SerenityOut {
    async fn send(&self, channel: u64, content: &str, reply_to: Option<u64>, embed: Option<&Embed>) -> Result<u64> {
        let mut b = CreateMessage::new();
        if !content.is_empty() {
            b = b.content(content);
        }
        if let Some(r) = reply_to {
            b = b.reference_message((ChannelId::new(channel), MessageId::new(r)));
        }
        if let Some(e) = embed {
            let mut ce = CreateEmbed::new();
            if let Some(t) = &e.title {
                ce = ce.title(t);
            }
            if let Some(d) = &e.description {
                ce = ce.description(d);
            }
            if let Some(c) = e.color {
                ce = ce.color(c);
            }
            b = b.embed(ce);
        }
        Ok(ChannelId::new(channel).send_message(&self.http, b).await?.id.get())
    }

    async fn react(&self, channel: u64, message: u64, emoji: &str) -> Result<()> {
        // custom emoji arrive as `name:id`; serenity parses the `<:name:id>` form
        let parsed = if emoji.contains(':') && !emoji.starts_with('<') {
            ReactionType::try_from(format!("<:{emoji}>"))
        } else {
            ReactionType::try_from(emoji)
        };
        let rt = parsed.map_err(|_| anyhow!("invalid emoji: {emoji}"))?;
        self.http.create_reaction(ChannelId::new(channel), MessageId::new(message), &rt).await?;
        Ok(())
    }

    async fn edit(&self, channel: u64, message: u64, content: &str) -> Result<()> {
        ChannelId::new(channel).edit_message(&self.http, MessageId::new(message), EditMessage::new().content(content)).await?;
        Ok(())
    }

    async fn delete(&self, channel: u64, message: u64) -> Result<()> {
        ChannelId::new(channel).delete_message(&self.http, MessageId::new(message)).await?;
        Ok(())
    }

    async fn send_poll(&self, channel: u64, question: &str, answers: &[String], hours: u16, multi: bool) -> Result<u64> {
        let answers = answers.iter().map(|a| CreatePollAnswer::new().text(a)).collect();
        let mut poll = CreatePoll::new().question(question).answers(answers).duration(Duration::from_secs(u64::from(hours) * 3600));
        if multi {
            poll = poll.allow_multiselect();
        }
        Ok(ChannelId::new(channel).send_message(&self.http, CreateMessage::new().poll(poll)).await?.id.get())
    }

    async fn create_thread(&self, channel: u64, message: u64, name: &str) -> Result<u64> {
        let t = ChannelId::new(channel).create_thread_from_message(&self.http, MessageId::new(message), CreateThread::new(name)).await?;
        Ok(t.id.get())
    }

    async fn poll(&self, channel: u64, message: u64) -> Result<Option<PollView>> {
        let m = ChannelId::new(channel).message(&self.http, MessageId::new(message)).await?;
        Ok(m.poll.map(|p| {
            let count = |id| p.results.as_ref().and_then(|r| r.answer_counts.iter().find(|c| c.id == id)).map_or(0, |c| c.count);
            PollView {
                question: p.question.text.clone().unwrap_or_default(),
                answers: p.answers.iter().map(|a| (a.poll_media.text.clone().unwrap_or_default(), count(a.answer_id))).collect(),
                finalized: p.results.as_ref().is_some_and(|r| r.is_finalized),
                expiry: p.expiry.map(|t| t.to_string()),
            }
        }))
    }

    async fn history(&self, channel: u64, before: Option<u64>, limit: u8) -> Result<Vec<Msg>> {
        let mut q = GetMessages::new().limit(limit);
        if let Some(b) = before {
            q = q.before(MessageId::new(b));
        }
        let mut msgs: Vec<Msg> =
            ChannelId::new(channel).messages(&self.http, q).await?.iter().map(|m| to_msg(m, 0)).collect();
        msgs.reverse(); // Discord returns newest first
        Ok(msgs)
    }

    async fn send_files(&self, channel: u64, content: &str, reply_to: Option<u64>, files: &[(String, Vec<u8>)]) -> Result<u64> {
        let mut b = CreateMessage::new().content(content).add_files(files.iter().map(|(name, data)| CreateAttachment::bytes(data.as_slice(), name.as_str())));
        if let Some(r) = reply_to {
            b = b.reference_message((ChannelId::new(channel), MessageId::new(r)));
        }
        Ok(ChannelId::new(channel).send_message(&self.http, b).await?.id.get())
    }
}

/// Custom status shown in Discord; false until `ready` has handed over the shard.
fn set_status(shard: &Mutex<Option<ShardMessenger>>, text: &str) -> bool {
    if let Some(s) = &*shard.lock().unwrap() {
        s.set_activity(Some(ActivityData::custom(text)));
        return true;
    }
    false
}

/// Self-paced tick loop: runs a tick when the debounce window closes, the model's
/// `sleep` wake time arrives or a schedule is due, and a reflection when one is due.
async fn run_ticks<L: Llm + 'static, D: DiscordOut>(
    mut agent: Agent<L, D>,
    debouncer: Arc<Mutex<Debouncers>>,
    notify: Arc<Notify>,
    shard: Arc<Mutex<Option<ShardMessenger>>>,
    mut commands: tokio::sync::mpsc::Receiver<slash::Request>,
    mut reports: tokio::sync::mpsc::UnboundedReceiver<agent::Finished>,
) {
    // ponytail: reflection due-check polls every 10 min; fine for a 6h cadence
    const IDLE: Duration = Duration::from_secs(600);
    let mut last = String::new();
    let mut status = |text: &str| {
        if text != last && set_status(&shard, text) {
            last = text.to_string();
        }
    };
    // idle status text; carries the latest tick's `idle_thought`
    let mut idle = String::from("待機中");
    loop {
        // slash commands first: they are short and someone is waiting on them
        while let Ok(r) = commands.try_recv() {
            let v = agent.slash_command(r.channel, r.user_id, &r.user, r.tool, r.args, unix_ms()).await;
            let _ = r.reply.send(v);
        }
        while let Ok(f) = reports.try_recv() {
            report(&mut agent, &f).await;
        }
        let (now, now_ms) = (Instant::now(), unix_ms());
        let wakes = agent.wake_times().unwrap_or_default();
        let schedules = agent.store.lock().unwrap().due_schedules(now_ms).unwrap_or_default();
        // serial worker: debounce-due channels in deadline order, then sleep-due, then schedule-due ones
        let mut due = debouncer.lock().unwrap().due_channels(now);
        let woken = wakes.iter().filter(|&&(_, w)| now_ms >= w).map(|&(ch, _)| ch);
        for ch in woken.chain(schedules.iter().map(|s| s.channel_id)) {
            if !due.contains(&ch) {
                due.push(ch);
            }
        }

        if !due.is_empty() {
            status("考え中…");
            for ch in due {
                debouncer.lock().unwrap().reset(ch);
                let wake_due = wakes.iter().any(|&(c, w)| c == ch && now_ms >= w);
                if wake_due {
                    let _ = agent.clear_wake(ch);
                }
                // messages that arrived mid-tick may already have been read by that tick
                let unread = agent.store.lock().unwrap().unread_count(Some(ch)).unwrap_or(0);
                let mine: Vec<_> = schedules.iter().filter(|s| s.channel_id == ch).cloned().collect();
                let result = if !mine.is_empty() {
                    Some(agent.scheduled_tick(ch, &mine, Instant::now(), unix_ms()).await)
                // a thread with a job: the job reads what is written there
                } else if agent.store.lock().unwrap().thread(ch).ok().flatten().is_some_and(|r| r.busy()) {
                    None
                } else if unread > 0 || wake_due {
                    Some(agent.tick(ch, Instant::now(), unix_ms()).await)
                } else {
                    None
                };
                match result {
                    Some(Ok(o)) => {
                        tracing::info!(channel = ch, end = ?o.end, calls = o.calls.len(), scheduled = mine.len(), "tick finished");
                        idle = agent::idle_thought(&o).map_or_else(|| "待機中".into(), |t| format!("待機中（{t}）"));
                    }
                    Some(Err(e)) => {
                        tracing::error!(channel = ch, error = %e, "tick failed");
                        idle = "待機中".into();
                    }
                    None => {}
                }
            }
            continue;
        }
        if agent.should_reflect(now_ms).unwrap_or(false) {
            status("振り返り中…");
            match agent.reflect(now, now_ms).await {
                Ok(o) => tracing::info!(end = ?o.end, "reflection finished"),
                Err(e) => tracing::error!(error = %e, "reflection failed"),
            }
            continue;
        }

        let mut next = now + IDLE;
        if let Some(d) = debouncer.lock().unwrap().deadline() {
            next = next.min(d);
        }
        let sched = agent.store.lock().unwrap().next_schedule_at().ok().flatten();
        for w in wakes.iter().map(|&(_, w)| w).chain(sched) {
            next = next.min(now + Duration::from_millis((w - now_ms).max(0) as u64));
        }
        status(&idle);
        tokio::select! {
            _ = notify.notified() => {}
            Some(f) = reports.recv() => report(&mut agent, &f).await,
            Some(r) = commands.recv() => {
                let v = agent.slash_command(r.channel, r.user_id, &r.user, r.tool, r.args, unix_ms()).await;
                let _ = r.reply.send(v);
            }
            _ = tokio::time::sleep_until(next.into()) => {}
        }
    }
}

/// Main tells the channel what a finished thread reported.
async fn report<L: Llm + 'static, D: DiscordOut>(agent: &mut Agent<L, D>, f: &agent::Finished) {
    match agent.report_turn(f, unix_ms()).await {
        Ok(o) => tracing::info!(channel = f.parent, end = ?o.end, "thread report delivered"),
        Err(e) => tracing::error!(channel = f.parent, error = %e, "thread report failed"),
    }
}

/// Runs thread jobs one at a time (the LLM is shared), next to the ticks.
async fn run_jobs<L: Llm + 'static, D: DiscordOut>(
    mut agent: Agent<L, D>,
    mut jobs: tokio::sync::mpsc::UnboundedReceiver<u64>,
    reports: tokio::sync::mpsc::UnboundedSender<agent::Finished>,
) {
    while let Some(thread) = jobs.recv().await {
        match agent.thread_job(thread, unix_ms()).await {
            Ok(Some(f)) => {
                let _ = reports.send(f);
            }
            Ok(None) => {}
            Err(e) => tracing::error!(thread, error = %e, "thread job failed"),
        }
    }
}

/// THREAD_HEAVY_AT: work calls in one turn from which main is told to use a thread.
fn heavy_at_from_env() -> Result<usize> {
    let v = env_or("THREAD_HEAVY_AT", &agent::HEAVY_AT.to_string());
    v.parse().with_context(|| format!("THREAD_HEAVY_AT must be a number, got {v}"))
}

/// Comma-separated channel ids from env `key` (empty when unset).
fn channel_ids(key: &str) -> Result<Vec<u64>> {
    env_or(key, "")
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().with_context(|| format!("bad channel id in {key}: {s}")))
        .collect()
}

async fn run_bot() -> Result<()> {
    let token = std::env::var("DISCORD_TOKEN").context("DISCORD_TOKEN is not set")?;
    let allowed = channel_ids("ALLOWED_CHANNELS")?;
    if allowed.is_empty() {
        bail!("ALLOWED_CHANNELS is empty");
    }
    let log_channels = channel_ids("LOG_CHANNELS")?;
    if let Some(c) = log_channels.iter().find(|c| allowed.contains(c)) {
        bail!("channel {c} is in both LOG_CHANNELS and ALLOWED_CHANNELS");
    }
    let store = Arc::new(Mutex::new(Store::open(&env_or("DB_PATH", "kiki.db"))?));
    let debouncer = Arc::new(Mutex::new(Debouncers::default()));
    let notify = Arc::new(Notify::new());
    let shard = Arc::new(Mutex::new(None));
    let web = web_from_env()?;
    let sandbox = sandbox_from_env(None).await.map(Arc::new);
    let tz_offset_h = tz_offset_from_env()?;
    let voice = match voice::from_env() {
        Some((settings, llm)) => {
            let out = SerenityOut { http: Arc::new(Http::new(&token)) };
            let mut agent = Agent::new(llm, out, Arc::clone(&store), allowed.clone()); // each agent owns its list
            agent.tz_offset_h = tz_offset_h;
            agent.code_mode = code_mode_from_env();
            agent.web = Some(web_from_env()?);
            agent.sandbox = sandbox.as_ref().map(Arc::clone);
            agent.log_channels.extend(&log_channels);
            Some(voice::Voice::new(settings, agent, Arc::clone(&notify)))
        }
        None => None,
    };
    let songbird = voice.as_ref().map(|v| Arc::clone(&v.songbird));
    let (cmd_tx, cmd_rx) = tokio::sync::mpsc::channel(16);

    let handler = Handler {
        commands: cmd_tx,
        web_search: web.brave_key.is_some(),
        sandbox: sandbox.is_some(),
        voice,
        store: store.clone(),
        debouncer: debouncer.clone(),
        notify: notify.clone(),
        allowed: allowed.clone(),
        log_channels: log_channels.clone(),
        bot_id: AtomicU64::new(0),
        channel_guilds: Mutex::default(),
        shard: shard.clone(),
    };
    let mut intents = GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::GUILD_MESSAGE_REACTIONS
        | GatewayIntents::GUILD_MESSAGE_TYPING;
    if songbird.is_some() {
        intents |= GatewayIntents::GUILDS | GatewayIntents::GUILD_VOICE_STATES;
    }
    let mut builder = Client::builder(&token, intents).event_handler(handler);
    if let Some(songbird) = songbird {
        builder = songbird::serenity::register_with(builder, songbird);
    }
    let mut client = builder.await?;
    let out = SerenityOut { http: client.http.clone() };
    let mut agent = Agent::new(llm_from_env()?, out, store, allowed);
    agent.tz_offset_h = tz_offset_h;
    agent.web = Some(web);
    agent.sandbox = sandbox;
    agent.code_mode = code_mode_from_env();
    agent.log_channels = log_channels;
    agent.vision = env_or("LLM_VISION", "0") == "1";
    let stopped = agent.store.lock().unwrap().fail_unfinished_threads()?;
    if stopped > 0 {
        tracing::warn!(stopped, "thread jobs lost in the last stop are marked failed");
    }
    let (job_tx, job_rx) = tokio::sync::mpsc::unbounded_channel();
    let (report_tx, report_rx) = tokio::sync::mpsc::unbounded_channel();
    agent.jobs = Some(job_tx);
    agent.heavy_at = heavy_at_from_env()?;
    agent.thread_models = thread_models_from_env();
    agent.thread_llm = Some(Arc::new(thread_llm));
    agent.thread_effort = Some(env_or("THREAD_REASONING_EFFORT", "")).filter(|e| !e.is_empty());
    tokio::spawn(run_jobs(agent.fork(), job_rx, report_tx));
    tokio::spawn(run_ticks(agent, debouncer, notify, shard, cmd_rx, report_rx));
    client.start().await?;
    Ok(())
}

/// Dry-run fixture: messages seeded into an in-memory DB before one real-LLM tick.
#[derive(Deserialize)]
struct Fixture {
    /// default channel of messages without their own `channel_id`
    channel_id: u64,
    /// channel that is ticked (default: `channel_id`); other channels are read background
    target_channel: Option<u64>,
    messages: Vec<FixtureMsg>,
    /// the bot's own earlier messages (channel defaults to `channel_id`)
    #[serde(default)]
    bot_messages: Vec<FixtureBotMsg>,
    /// reactions, applied after the bot messages through the live reaction path
    #[serde(default)]
    reactions: Vec<FixtureReaction>,
    /// fixed "now" as local time "YYYY-MM-DD HH:MM" (TZ_OFFSET_HOURS); default: the real clock
    now: Option<String>,
    /// the bot's Discord display name (seeded as kv `bot_name`)
    bot_name: Option<String>,
    /// learned reflection notes (seeded as kv `notes`)
    notes: Option<String>,
    /// files (name -> content) for a fresh sandbox workspace; turns the sandbox on for this run
    workspace: Option<std::collections::BTreeMap<String, String>>,
    /// server of all fixture channels (seeded as kv `guild:<channel>`); enables server-scope
    /// memories and other channels as background (without it, other channels are hidden)
    guild_id: Option<u64>,
    /// pre-seeded memories
    #[serde(default)]
    memories: Vec<FixtureMemory>,
}

#[derive(Deserialize)]
struct FixtureMemory {
    content: String,
    /// "channel" (default) or "server"
    scope: Option<String>,
    /// local time "YYYY-MM-DD HH:MM"
    expires_at: Option<String>,
}

#[derive(Deserialize)]
struct FixtureReaction {
    user: String,
    #[serde(default)]
    user_id: u64,
    emoji: String,
    message_id: u64,
}

#[derive(Deserialize)]
struct FixtureBotMsg {
    id: u64,
    channel_id: Option<u64>,
    content: String,
    #[serde(default)]
    at_s: i64,
}

#[derive(Deserialize)]
struct FixtureMsg {
    id: u64,
    channel_id: Option<u64>,
    author_id: u64,
    author: String,
    content: String,
    #[serde(default)]
    mentions_me: bool,
    /// seconds after the first message
    #[serde(default)]
    at_s: i64,
    /// already handled (shows up as `context`, not as unread)
    #[serde(default)]
    read: bool,
}

/// Logs instead of talking to Discord.
#[derive(Default)]
struct LogOut {
    next_id: AtomicU64,
}

#[async_trait]
impl DiscordOut for LogOut {
    async fn send(&self, channel: u64, content: &str, reply_to: Option<u64>, embed: Option<&Embed>) -> Result<u64> {
        tracing::info!(channel, ?reply_to, ?embed, content, "[dry-run] send_message");
        Ok(9_000 + self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    async fn react(&self, channel: u64, message: u64, emoji: &str) -> Result<()> {
        tracing::info!(channel, message, emoji, "[dry-run] add_reaction");
        Ok(())
    }
    async fn edit(&self, channel: u64, message: u64, content: &str) -> Result<()> {
        tracing::info!(channel, message, content, "[dry-run] edit_message");
        Ok(())
    }
    async fn delete(&self, channel: u64, message: u64) -> Result<()> {
        tracing::info!(channel, message, "[dry-run] delete_message");
        Ok(())
    }
    async fn send_poll(&self, channel: u64, question: &str, answers: &[String], hours: u16, multi: bool) -> Result<u64> {
        tracing::info!(channel, question, ?answers, hours, multi, "[dry-run] create_poll");
        Ok(9_000 + self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    async fn create_thread(&self, channel: u64, message: u64, name: &str) -> Result<u64> {
        tracing::info!(channel, message, name, "[dry-run] create_thread");
        Ok(9_000 + self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    async fn poll(&self, channel: u64, message: u64) -> Result<Option<PollView>> {
        tracing::info!(channel, message, "[dry-run] read_poll (none)");
        Ok(None)
    }
    async fn history(&self, channel: u64, before: Option<u64>, limit: u8) -> Result<Vec<Msg>> {
        tracing::info!(channel, ?before, limit, "[dry-run] read_history (empty)");
        Ok(vec![])
    }
    async fn send_files(&self, channel: u64, content: &str, reply_to: Option<u64>, files: &[(String, Vec<u8>)]) -> Result<u64> {
        let names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
        tracing::info!(channel, ?reply_to, content, ?names, "[dry-run] send_files");
        Ok(9_000 + self.next_id.fetch_add(1, Ordering::Relaxed))
    }
}

/// Seeds the fixture; returns (target channel, allowed channels).
fn seed_fixture(
    fx: &Fixture,
    store_mx: &Mutex<Store>,
    debouncer: &Mutex<Debouncers>,
    now: Instant,
    base: i64,
) -> Result<(u64, Vec<u64>)> {
    let store = store_mx.lock().unwrap();
    let target = fx.target_channel.unwrap_or(fx.channel_id);
    if let Some(name) = &fx.bot_name {
        store.set_kv("bot_name", name)?;
    }
    if let Some(notes) = &fx.notes {
        store.set_kv("notes", notes)?;
    }
    let mut allowed = vec![target];
    for m in &fx.messages {
        let channel_id = m.channel_id.unwrap_or(fx.channel_id);
        if !allowed.contains(&channel_id) {
            allowed.push(channel_id);
        }
        store.insert_message(&Msg {
            id: m.id,
            channel_id,
            author_id: m.author_id,
            author: m.author.clone(),
            content: m.content.clone(),
            reply_to: None,
            created_at: base + m.at_s * 1000,
            mentions_me: m.mentions_me,
        })?;
        if channel_id != target || m.read {
            store.mark_read(&[m.id])?;
        }
    }
    for b in &fx.bot_messages {
        store.record_bot_message(b.id, b.channel_id.unwrap_or(fx.channel_id), &b.content, base + b.at_s * 1000)?;
    }
    drop(store);
    for r in &fx.reactions {
        apply_reaction(store_mx, debouncer, now, r.message_id, &r.emoji, r.user_id, &r.user)?;
    }
    allowed.sort_unstable();
    Ok((target, allowed))
}

/// Seeds the fixture's guild (for all its channels: one server) and memories (needs the
/// clock and offset, unlike `seed_fixture`).
fn seed_memories(fx: &Fixture, store: &Store, target: u64, channels: &[u64], tz: i32, now_ms: i64) -> Result<()> {
    let guild = fx.guild_id;
    if let Some(g) = guild {
        for ch in channels {
            store.set_kv(&format!("guild:{ch}"), &g.to_string())?;
        }
    }
    for m in &fx.memories {
        let exp = match &m.expires_at {
            Some(s) => Some(agent::parse_local(s, tz).with_context(|| format!("memory expires_at must be \"YYYY-MM-DD HH:MM\", got {s}"))?),
            None => None,
        };
        let (ch, g) = match m.scope.as_deref().unwrap_or("channel") {
            "channel" => (Some(target), None),
            "server" => (None, Some(guild.context("a server-scope memory needs guild_id")?)),
            other => bail!("memory scope must be channel or server, got {other}"),
        };
        store.add_memory(ch, g, &m.content, exp, "fixture", now_ms)?;
    }
    Ok(())
}

async fn dry_run(path: &str) -> Result<()> {
    let fx: Fixture = serde_json::from_str(&std::fs::read_to_string(path)?).with_context(|| format!("parsing {path}"))?;
    let store = Arc::new(Mutex::new(Store::open(":memory:")?));
    let tz = tz_offset_from_env()?;
    let now_ms = match &fx.now {
        Some(s) => agent::parse_local(s, tz).with_context(|| format!("fixture now must be \"YYYY-MM-DD HH:MM\", got {s}"))?,
        None => unix_ms(),
    };
    let (target, allowed) = seed_fixture(&fx, &store, &Default::default(), Instant::now(), now_ms - 120_000)?;
    seed_memories(&fx, &store.lock().unwrap(), target, &allowed, tz, now_ms)?;
    let mut agent = Agent::new(llm_from_env()?, LogOut::default(), store.clone(), allowed);
    agent.tz_offset_h = tz;
    agent.vision = env_or("LLM_VISION", "0") == "1";
    agent.web = Some(web_from_env()?);
    let ws = match &fx.workspace {
        Some(files) => {
            let dir = std::env::temp_dir().join(format!("kiki-dryrun-ws-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir)?;
            for (name, content) in files {
                let f = dir.join(name);
                std::fs::create_dir_all(f.parent().unwrap_or(&dir))?;
                std::fs::write(f, content)?;
            }
            Some(dir)
        }
        None => None,
    };
    agent.sandbox = sandbox_from_env(ws.clone()).await.map(Arc::new);
    agent.code_mode = code_mode_from_env();
    let (job_tx, _jobs) = tokio::sync::mpsc::unbounded_channel();
    agent.jobs = Some(job_tx);
    agent.thread_models = thread_models_from_env();
    let started = Instant::now();
    let o = agent.tick(target, Instant::now(), now_ms).await?;
    println!("end: {:?} ({:.1}s)", o.end, started.elapsed().as_secs_f64());
    for (name, args) in &o.calls {
        println!("{name} {args}");
    }
    for s in store.lock().unwrap().list_schedules(target)? {
        println!("stored schedule #{} at {} repeat={} by={}: {}", s.id, agent::fmt_local(s.next_at, tz), s.repeat, s.created_by, s.prompt);
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    // songbird 0.6.1 can only decrypt sender and receiver reports and warns about every other RTCP packet
    let levels = Targets::new().with_default(LevelFilter::INFO).with_target("songbird::driver::tasks::udp_rx", LevelFilter::ERROR);
    tracing_subscriber::registry().with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr)).with(levels).init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--dry-run") => dry_run(args.get(2).context("usage: kiki --dry-run <fixture.json>")?).await,
        None => run_bot().await,
        Some(other) => bail!("unknown argument {other}; usage: kiki [--dry-run <fixture.json>]"),
    }
}

#[cfg(test)]
mod fixture_tests {
    use super::*;

    #[test]
    fn attachments_become_lines() {
        let a: serenity::all::Attachment = serde_json::from_value(serde_json::json!({
            "id": "1", "filename": "log.txt", "size": 12, "url": "https://cdn.discordapp.com/x/log.txt",
            "proxy_url": "https://media.discordapp.net/x/log.txt", "content_type": "text/plain; charset=utf-8"
        }))
        .unwrap();
        assert_eq!(attachment_lines(&[a]), "\n[attachment: log.txt (text/plain; charset=utf-8, 12 bytes) https://cdn.discordapp.com/x/log.txt]");
    }

    #[test]
    fn old_single_channel_fixtures_still_load() {
        let fx: Fixture = serde_json::from_str(&std::fs::read_to_string("fixtures/dryrun-burst.json").unwrap()).unwrap();
        let store = Mutex::new(Store::open(":memory:").unwrap());
        let (target, allowed) = seed_fixture(&fx, &store, &Default::default(), Instant::now(), 0).unwrap();
        let store = store.into_inner().unwrap();
        assert_eq!((target, allowed), (100, vec![100]));
        assert_eq!(store.unread_count(Some(100)).unwrap(), 3);
    }

    #[test]
    fn schedule_fixtures_carry_a_local_now() {
        for case in ["remind", "weekly"] {
            let path = format!("fixtures/dryrun-schedule-{case}.json");
            let fx: Fixture = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let now = agent::parse_local(fx.now.as_deref().unwrap(), 9).unwrap();
            assert_eq!(agent::fmt_local(now, 9), "2026-12-01 (Tue) 14:03 (UTC+09:00)", "{path}");
        }
        let fx: Fixture = serde_json::from_str(&std::fs::read_to_string("fixtures/dryrun-burst.json").unwrap()).unwrap();
        assert!(fx.now.is_none());
    }

    #[test]
    fn memory_fixtures_load_and_seed_guild_and_memories() {
        for case in ["save", "recall", "forget"] {
            let fx: Fixture = serde_json::from_str(&std::fs::read_to_string(format!("fixtures/dryrun-memory-{case}.json")).unwrap()).unwrap();
            let store = Store::open(":memory:").unwrap();
            seed_memories(&fx, &store, 100, &[100], 9, 0).unwrap();
            let guild = store.get_kv("guild:100").unwrap();
            let n = store.memory_count(100, guild.as_deref().and_then(|g| g.parse().ok()), 0).unwrap();
            assert_eq!(n, fx.memories.len(), "{case}");
        }
    }

    #[test]
    fn other_channels_are_seeded_as_already_read_background() {
        let fx: Fixture = serde_json::from_str(
            r#"{"channel_id": 100, "target_channel": 100, "messages": [
                {"id": 1, "channel_id": 200, "author_id": 8, "author": "bob", "content": "deploy"},
                {"id": 2, "author_id": 7, "author": "alice", "content": "q", "at_s": 5}
            ]}"#,
        )
        .unwrap();
        let store = Mutex::new(Store::open(":memory:").unwrap());
        let (target, allowed) = seed_fixture(&fx, &store, &Default::default(), Instant::now(), 1000).unwrap();
        let store = store.into_inner().unwrap();
        assert_eq!((target, allowed), (100, vec![100, 200]));
        assert_eq!(store.unread_count(Some(100)).unwrap(), 1);
        assert_eq!(store.unread_count(Some(200)).unwrap(), 0);
        assert_eq!(store.recent(100, 5).unwrap()[0].created_at, 6000);
    }

    #[test]
    fn read_messages_and_bot_messages_become_context() {
        let fx: Fixture = serde_json::from_str(
            r#"{"channel_id": 100, "messages": [
                {"id": 1, "author_id": 7, "author": "alice", "content": "q", "read": true},
                {"id": 2, "author_id": 7, "author": "alice", "content": "follow-up", "at_s": 30}
            ], "bot_messages": [{"id": 500, "content": "a", "at_s": 10}]}"#,
        )
        .unwrap();
        let store = Mutex::new(Store::open(":memory:").unwrap());
        seed_fixture(&fx, &store, &Default::default(), Instant::now(), 0).unwrap();
        let store = store.into_inner().unwrap();
        assert_eq!(store.unread_count(Some(100)).unwrap(), 1);
        let ctx: Vec<(u64, i64)> = store.context(100, 10, 0).unwrap().iter().map(|m| (m.id, m.created_at)).collect();
        assert_eq!(ctx, [(1, 0), (500, 10_000)]);
    }

    #[test]
    fn only_non_ack_reactions_on_bot_messages_wake_the_channel() {
        let fx: Fixture = serde_json::from_str(
            r#"{"channel_id": 100, "messages": [
                {"id": 1, "author_id": 7, "author": "alice", "content": "q", "read": true}
            ], "bot_messages": [{"id": 500, "content": "a", "at_s": 10}],
            "reactions": [
                {"user": "alice", "emoji": "👍🏽", "message_id": 500},
                {"user": "bob", "emoji": "❤️", "message_id": 500},
                {"user": "bob", "emoji": "❓", "message_id": 1}
            ]}"#,
        )
        .unwrap();
        let store = Mutex::new(Store::open(":memory:").unwrap());
        let deb = Mutex::new(Debouncers::default());
        let t0 = Instant::now();
        seed_fixture(&fx, &store, &deb, t0, 0).unwrap();
        assert_eq!(store.lock().unwrap().unread_count(Some(100)).unwrap(), 0);
        assert_eq!(deb.lock().unwrap().deadline(), None, "nothing woke");

        let fx: Fixture = serde_json::from_str(&std::fs::read_to_string("fixtures/dryrun-reaction-question.json").unwrap()).unwrap();
        let store = Mutex::new(Store::open(":memory:").unwrap());
        seed_fixture(&fx, &store, &deb, t0, 0).unwrap();
        let s = store.lock().unwrap();
        assert_eq!(s.unread_count(Some(100)).unwrap(), 1, "tickable with zero unread messages");
        assert_eq!(s.pending_reaction_count(100).unwrap(), 1);
        assert_eq!(deb.lock().unwrap().due_channels(t0 + Duration::from_secs(3)), vec![100], "wakes like a non-mention message");
    }
}
