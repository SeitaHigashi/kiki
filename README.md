# kiki (聴)

A Discord agent that behaves like Meta's Muse. It does not answer every message. On each
turn the local LLM reads the chat through a tool (`read_chat`) and decides whether to
reply, react, or stay quiet. It speaks with Discord's own features: replies, code blocks,
embeds and reactions. Written in Rust and backed by a local OpenAI-compatible LLM.

The bot calls itself by its Discord name: the nickname it has in each server (set it in
Server Settings → Members, or right-click the bot → Change Nickname), falling back to its
global display name / username. The name is read on connect and updated when the
nickname changes; people can address it by that name without an @mention.

Spec, history and backlog are in `docs/PLAN.md`. Development rules are in `CLAUDE.md`.

## Setup

1. **Create the Discord bot.** In the [Discord Developer Portal](https://discord.com/developers/applications),
   go to Application → **Bot**:
   - Turn on **MESSAGE CONTENT INTENT** under Privileged Gateway Intents and save. If it is
     off, the bot gets disconnected right after starting with
     `Gateway closed 4014: Disallowed intent(s)`.
   - Copy the token.
   - Invite the bot (OAuth2 URL Generator, scopes `bot` and `applications.commands`) with these permissions: View
     Channels, Send Messages, Read Message History, Add Reactions, Embed Links, and for `start_thread`
     Create Public Threads and Send Messages in Threads. For voice calls also Connect and Speak.
2. **Configure.** `cp .env.example .env`, then `chmod 600 .env` and fill in:
   - `DISCORD_TOKEN`
   - `ALLOWED_CHANNELS`: channel ids, comma-separated. The bot reads and posts only in these.
     To copy an id, enable Developer Mode and right-click the channel.
   - `LOG_CHANNELS` (optional): channel ids, comma-separated, at most one per server and not in
     `ALLOWED_CHANNELS`. Each tick's initial context (system prompt + first user message, as a `.md`
     attachment) and every tool call (name, arguments, truncated result) are posted
     to the log channel in the same server as the tick's channel; DMs are not logged. A voice call
     also posts each answer there (what was heard, what kiki said, and its context). Anyone who
     can view a log channel sees search queries, fetched pages and memories, so restrict it.
   - `LLM_BASE_URL`, `LLM_MODEL`: e.g. `chat`, the llama-swap alias.
   - `LLM_API_KEY` (optional): sent as `Authorization: Bearer`; not needed for local llama-swap.
   - `LLM_REASONING_EFFORT`: `none` (default) | `low` | `medium` | `xhigh`.
   - `LLM_TOOL_CHOICE`: `required` (default; every step must call a tool) | `auto`.
   - `LLM_VISION`: `1` sends the newest (max 4) image attachments of the turn context as `image_url` parts (the provider fetches the Discord CDN URL). Default `0`; needs a vision model, e.g. via OpenRouter.
   - `DB_PATH`: the SQLite file, created if missing.
   - `TZ_OFFSET_HOURS`: local time zone as a fixed UTC offset in hours (default `9`, JST;
     no DST). Used for the current time shown to the model and for schedule times.
   - `BRAVE_API_KEY` (optional): Brave Search API key. Enables the `web_search` tool;
     without it only `web_fetch` is offered.
   - `THREAD_REASONING_EFFORT` (optional): the effort of threads not asked for one; empty uses the channel's.
   - `THREAD_MODELS` (optional): comma-separated models a thread may use instead of `LLM_MODEL`; see below.
   - `THREAD_HEAVY_AT` (optional, default `4`): the number of web, file or command calls in one turn from
     which the bot is told to hand the job to a thread. A guideline: no call is refused.
   - `CODE_MODE` (optional, default `0`): `1` turns on code mode. The model calls `send_message`,
     `add_reaction` and the other tools as functions from a `run_code` JavaScript program (embedded
     QuickJS); only `ignore` and `done` stay direct. Voice calls use it too (only `run_code` is direct there). A program that takes more than about 5 s answers with a status first and delivers its result later.
   - `SANDBOX_ENABLE` (optional, default `0`): `1` gives the bot a sandboxed workspace
     (`list_files`, `read_file`, `write_file`, `run_command`); see "Workspace" below.
     `SANDBOX_DIR` overrides its folder (default `~/.local/state/kiki/workspace`).
     `SANDBOX_NET_ALLOW` (default empty = no network) lists HTTPS hosts `run_command` may reach.
   - `VOICE_USERS`, `VOICE_API_KEY` (optional): voice calls; see "Voice calls" below.
3. **Get a dev shell.** `nix develop`, or run `direnv allow` once. Requires that `.env` exists.

## Heavy work goes to threads

In a server channel, the bot answers light requests itself and hands heavy ones to a Discord thread (`start_thread`).
The job runs there next to the channel's chat, one job at a time, and posts its result in the thread. When it
finishes, the channel's chat receives the report and tells the channel in a line or two. `message_thread` and
`read_thread` follow a thread up. A restart marks unfinished jobs as failed. DMs have no threads.

A thread can have its own reasoning effort and model: ask in words when handing work over ("do this in a thread
with effort medium"), or later for an existing thread (it applies from its next job). Models to choose from are
listed in `THREAD_MODELS` (served by the same `LLM_BASE_URL`); without it only the effort can be chosen. The
thread keeps the setting, also for later messages written in it. The channel itself is unaffected.

## Run

```sh
nix develop -c cargo build --release
set -a; . ./.env; set +a
D=~/share/out/kiki/$(date +%Y%m%d-%H%M%S)-live; mkdir -p "$D"
NO_COLOR=1 RUST_LOG=info,serenity=warn ./target/release/kiki > "$D/bot.log" 2>&1
```

- The log line `connected to Discord user=<name>` means it is online.
- Each turn logs one `tool call tool=… args=… result=…` line per call, then `tick finished`.
- `mention guard` in the log means the bot tried to end a turn without answering a
  mention and was sent back once.
- No systemd unit or NixOS module yet; see the backlog in `docs/PLAN.md`. A bot started
  from a shell stops when that shell or session ends.

## Workspace (sandboxed files and commands)

With `SANDBOX_ENABLE=1` the bot gets a private folder and a sandboxed shell: `list_files`,
`read_file`, `write_file`, `run_command` (`src/agent/tools/sandbox.rs`). The bot process
never opens workspace files itself; every call is a bubblewrap child:

- **Filesystem:** only the workspace (at `/work`; read-only for list/read) and the store
  closure of the tool set (busybox, rg, jq, python3, curl, socat, cacert), read-only. The
  sandbox root is a read-only tmpfs; `/tmp` is a private tmpfs. No `$HOME`, `/etc`, `/run`.
- **Process:** empty environment, no capabilities, own user/pid/ipc/uts/net/cgroup
  namespaces, `--die-with-parent`, `--new-session`.
- **Limits per run:** its own systemd scope (`MemoryMax=512M`, no swap, `TasksMax=64`,
  `CPUQuota=100%`), 20 s wall clock, 64 MiB per file (`ulimit -f`), 64 KiB of output kept.
  Once the workspace passes 200 MiB, `write_file` refuses and `run_command` can only shrink
  files (`ulimit -f 0`, so `rm` still works).
- **Network:** none by default. With `SANDBOX_NET_ALLOW`, `run_command` (only) gets an HTTP
  CONNECT proxy (`src/agent/tools/egress.rs`) via a unix socket and a loopback forwarder
  (`HTTPS_PROXY=http://127.0.0.1:3128`). It allows port 443 to listed host names
  (`pypi.org` exact, `*.example.com` subdomains), refuses IP literals, and refuses hosts that
  resolve to any non-public address (loopback, LAN, tailnet), connecting to the address it
  checked. Every decision is logged (`sandbox egress allowed|denied`).

bwrap and the tool closure are baked into the Nix package; in the dev shell they come from
`KIKI_BWRAP`, `KIKI_SANDBOX_TOOLS`, `KIKI_SANDBOX_CLOSURE`. systemd-run defaults to
`/run/current-system/sw/bin/systemd-run` (`KIKI_SYSTEMD_RUN` overrides). If anything is
missing, or the startup probe fails, the log says `sandbox disabled` and the tools stay hidden.

The 200 MiB check runs before each call, so one call can still write more (up to 64 MiB per
file for 20 s). For a hard cap, put the workspace on its own ZFS dataset with a quota
(needs root), e.g. `zfs create -o quota=1G -o mountpoint=legacy dpool/home/kiki-workspace`
plus a NixOS `fileSystems` entry mounting it at `~/.local/state/kiki/workspace`.

Checks against the real sandbox (host files, symlinks, writes outside `/work`, network,
environment, capabilities, timeout, output cap, memory/task/file-size limits, egress
allowlist; the egress test needs internet):

```sh
nix develop -c cargo test sandbox -- --ignored --test-threads=1
```

## Images

Discord shows bold, headings, lists, quotes and code blocks, but not tables or drawings. `send_message`
turns Markdown tables (outside code fences) into PNGs, with the Markdown attached as `tables.md` for
copying, and takes `image_svg` for anything else (diagrams, charts, formulas). Fonts come from
`KIKI_FONTS` (`:`-separated files, set by the flake); without it the system fonts are used.
`edit_message` does not draw.

## PDF

`send_message` takes `pdf_markdown` and attaches a Markdown document as an A4 PDF (`document.pdf`),
for reports, guides and handouts: headings, paragraphs, lists, quotes, code blocks, tables (the
header row repeats on each page) and page numbers, in a light print-friendly layout. Input is limited
to 100 KiB and 40 pages. Fonts come from `KIKI_FONTS` and are embedded as subsets. Bold is drawn
heavier; the bundled font has no italic face, so italic text is upright. Attachments in one message
stay within Discord's 10 files / 10 MiB; an embed cannot be combined with a table, `image_svg` or
`pdf_markdown`.

## Slash commands

Thin wrappers over the existing tools, for people who want to check or fix something without
asking kiki. Registered per server on start (allowed channels only; not in DMs). Replies are
ephemeral; the usual ⏰/📝/✏️/🗑️ notices still post to the channel.

| Command | Tool |
|---|---|
| `/schedule list` \| `add` \| `cancel` | `list_schedules`, `schedule`, `cancel_schedule` |
| `/memory search` \| `save` \| `update` \| `delete` | `search_memory`, `save_memory`, `update_memory`, `delete_memory` |
| `/web fetch` \| `search` | `web_fetch`, `web_search` (search only with `BRAVE_API_KEY`) |
| `/wake minutes` (Manage Server) | `sleep`: makes kiki look at the channel again after N minutes |
| `/files list` \| `read` (Manage Server, sandbox on) | `list_files`, `read_file` |
| `/notes` (Manage Server) | none: shows the learned reflection notes (global, from every server) |
| `/voice join` \| `leave` (`VOICE_USERS` only) | none: starts or ends a voice call |

Commands queue behind a running tick, so a reply can take a few seconds. `/voice` does not queue.

## Voice calls

Off unless `VOICE_USERS` (comma-separated user ids) and `VOICE_API_KEY` (OpenRouter) are set; then
`voice disabled` in the log says what is wrong with the settings, and the text side runs as before.

Go into a voice channel and run `/voice join` in an allowed text channel: kiki joins you, listens, and
answers out loud. `/voice leave` ends the call. It also ends when the last user of `VOICE_USERS` leaves
kiki's channel, when kiki is moved or disconnected, or with `/voice join` from another channel (one
call at a time).

- **Flow:** Discord audio → speech to text → a turn of the agent loop → text to speech, one sentence at a
  time while the LLM is still writing. Words that arrive before the answer starts join the question.
  When what was said sounds unfinished, the LLM calls `wait` and kiki says nothing until the rest arrives, or
  until nobody has been heard for 2 seconds, and then answers. kiki
  cannot be cut off yet: it finishes the sentences it has begun.
- **Speaking is a tool:** only the text of `say` is read out, once the call is complete; `ignore` stays quiet.
  Voice turns send `tool_choice=required` (`LLM_TOOL_CHOICE`, as the written side).
- **The same kiki:** the call belongs to the text channel where `/voice join` was run. It shares that
  channel's memories, schedules and recent conversation, the learned notes and the tools (web, workspace,
  `schedule`, `send_message` for a URL or code). What is said is stored like messages of that channel, marked
  as spoken, so the written side can refer to it later, and the other way round.
- **Short answers:** kiki answers in one sentence (two at most) and stays silent when no answer is needed.
  Longer content goes into a workspace file attached in the text channel (`SANDBOX_ENABLE=1`), otherwise
  into a message there.
- **What differs from a written turn:** the prompt (`prompts/voice.md`), the LLM (`VOICE_LLM_*`), and that
  it does not wait behind a running text turn.
- **Who is heard:** only `VOICE_USERS`. Other people's audio is neither decoded nor sent anywhere.
- **What leaves the machine:** the listed users' speech, and everything a turn sends its LLM (the prompt,
  recent messages of this server's allowed channels, memories and pages it looks up) go to `VOICE_BASE_URL`,
  OpenRouter by default, also when the text LLM is local. `VOICE_LLM_BASE_URL` can keep the LLM part local.
- **Log:** lengths and times of the speech (`reply_s` = from the end of the speech to kiki's voice), and
  tool calls as in any turn.
- **Other models:** `VOICE_LLM_MODEL`, `VOICE_LLM_REASONING_EFFORT`, `VOICE_STT_MODEL`, `VOICE_TTS_MODEL`,
  `VOICE_TTS_VOICE`. `VOICE_LLM_BASE_URL` (+ `VOICE_LLM_API_KEY`) sends only the LLM part elsewhere,
  e.g. to llama-swap; the OpenRouter key is not sent there.

## Schedules (reminders and recurring posts)

Ask the bot in chat, e.g. `@bot 3日後にリマインドして: 本を返す` or
`@bot 毎週月曜9時に今週のまとめを投稿して`. The model calls `schedule` (one-shot at a
local time or in N minutes counted from the request message; `repeat` none, daily or
weekly). The bot itself (not the model) then posts a confirmation as a reply to the
request, e.g. `⏰ スケジュール登録 #3: 2026-12-07 (Mon) 09:00 (UTC+09:00) (毎週)` plus the
quoted prompt; cancelling posts `🗑️ スケジュール削除 #3`. These notices are sent as a grey embed titled
`⚙️ システム通知（自動投稿・エージェントの発言ではありません）` (`SYSTEM_NOTICE_HEADER`), and stored
with that title prepended, so readers (and the model, via `context`) can tell them from the agent speaking. If "in N minutes" has already
passed when the turn runs (a long backlog), it fires a few seconds later.
`list_schedules` and `cancel_schedule` work on the current channel only. At most 20
schedules per channel; the prompt is at most 1000 characters.

Schedules live in the `schedules` table of `DB_PATH`, so they survive restarts. When one
is due, the bot runs a turn in that channel with the stored prompt and must post (it is
sent back once if it tries to end without `send_message`). The schedule is advanced
before that turn runs, so a failing turn does not repeat it. Nothing fires while the
process is down: a schedule missed that way fires once, late, on the next start (the
model is told how late), and a recurring one then moves to its next future slot without
catching up.

```sh
nix develop -c sqlite3 -readonly kiki.db "SELECT * FROM schedules;"
```

## Memory

The model keeps facts across turns with `save_memory`, `update_memory`, `delete_memory`
and `search_memory`. It saves when asked (`覚えておいて`) and on its own judgment; every
write posts a system notice (`📝 記憶 #id`, `✏️ 記憶更新 #id`, `🗑️ 記憶削除 #id`).
- Scope: `channel` (default, only that channel) or `server` (every allowed channel of the
  same guild; refused in DMs). Other channels' and servers' memories are invisible.
- Expiry: optional `expires_in_days` or `expires_at`; expired rows are hidden and purged
  at the start of each turn.
- Recall: the turn message says how many memories are visible; the model searches by
  keyword (substring, any keyword matches, max 10). Nothing is injected into the prompt.
- Caps: 500 characters per memory, 200 per scope.

```sh
nix develop -c sqlite3 -readonly kiki.db "SELECT * FROM memories;"
```

The guild of each channel is stored in kv `guild:<channel>` on `ready`. A dry-run fixture
may set `"guild_id"` and seed `"memories": [{"content", "scope", "expires_at"?}]`.

## Dry run (real LLM, no Discord)

```sh
./target/release/kiki --dry-run fixtures/dryrun-mention.json
```

This seeds the messages from the fixture, runs one turn against the configured LLM, and
prints the tool calls. Nothing is sent to Discord. There is one fixture per behaviour:
mention, celebration, smalltalk, burst, followup, xchan-isolation, xchan-reference,
reaction-question, mention-bare, mention-unanswerable, name-address, schedule-remind and
schedule-weekly, plus the sandbox, web, memory-save/recall/forget and pdf fixtures. After changing the prompt or a tool, run all of them and keep the outputs
in `~/share/out/kiki/<timestamp>/`. A fixture may set `"now": "YYYY-MM-DD HH:MM"`
(local time at `TZ_OFFSET_HOURS`) to pin the clock; otherwise the real time is used. The
dry run also prints any schedules the turn stored. `"bot_name": "..."` sets the bot's
name (default "the bot").

## Test

```sh
nix develop -c cargo test                          # offline unit tests
nix develop -c cargo clippy --all-targets -- -D warnings
nix flake check                                    # sandboxed build + tests
```

## Inspect the DB

```sh
nix develop -c sqlite3 -readonly kiki.db \
  "SELECT author, read, content FROM messages ORDER BY created_at DESC LIMIT 10;"
```

The tables are `messages`, `reactions`, `pending_reactions`, `bot_messages`, `schedules` and `kv`.
`kv` holds the learned `notes` and the per-channel `next_wake_at:<ch>`.
