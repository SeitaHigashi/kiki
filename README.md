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
   - Invite the bot (OAuth2 URL Generator, scope `bot`) with these permissions: View
     Channels, Send Messages, Read Message History, Add Reactions, Embed Links.
2. **Configure.** `cp .env.example .env`, then `chmod 600 .env` and fill in:
   - `DISCORD_TOKEN`
   - `ALLOWED_CHANNELS`: channel ids, comma-separated. The bot reads and posts only in these.
     To copy an id, enable Developer Mode and right-click the channel.
   - `LLM_BASE_URL`, `LLM_MODEL`: e.g. `chat`, the llama-swap alias.
   - `LLM_REASONING_EFFORT`: `none` (default) | `low` | `medium` | `xhigh`.
   - `LLM_TOOL_CHOICE`: `required` (default; every step must call a tool) | `auto`.
   - `DB_PATH`: the SQLite file, created if missing.
   - `TZ_OFFSET_HOURS`: local time zone as a fixed UTC offset in hours (default `9`, JST;
     no DST). Used for the current time shown to the model and for schedule times.
   - `BRAVE_API_KEY` (optional): Brave Search API key. Enables the `web_search` tool;
     without it only `web_fetch` is offered.
   - `SANDBOX_ENABLE` (optional, default `0`): `1` gives the bot a read-only workspace
     (`list_files`, `read_file`); see "Workspace" below. `SANDBOX_DIR` overrides its
     folder (default `~/.local/state/kiki/workspace`).
3. **Get a dev shell.** `nix develop`, or run `direnv allow` once. Requires that `.env` exists.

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

## Workspace (sandboxed files)

With `SANDBOX_ENABLE=1` the bot can list and read files you put in the workspace folder
(read-only for now). The bot process never opens those files itself: every call runs
busybox inside a bubblewrap sandbox (`src/agent/tools/sandbox.rs`) that sees only the
workspace (read-only) and busybox's own store closure. No network, an empty environment,
no capabilities, separate pid/ipc/uts namespaces, 20 s timeout, 64 KiB output cap.
bwrap and the tool closure are baked into the Nix package; in the dev shell they come
from `KIKI_BWRAP`, `KIKI_SANDBOX_TOOLS`, `KIKI_SANDBOX_CLOSURE`. If anything is missing,
or a probe run fails at startup, the log says `sandbox disabled` and the tools stay hidden.

Escape checks against the real sandbox (host files, planted symlinks, `/etc`, `$HOME`,
writes, loopback network, environment, timeout, output cap):

```sh
nix develop -c cargo test sandbox -- --ignored
```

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

## Dry run (real LLM, no Discord)

```sh
./target/release/kiki --dry-run fixtures/dryrun-mention.json
```

This seeds the messages from the fixture, runs one turn against the configured LLM, and
prints the tool calls. Nothing is sent to Discord. There is one fixture per behaviour:
mention, celebration, smalltalk, burst, followup, xchan-isolation, xchan-reference,
reaction-question, mention-bare, mention-unanswerable, name-address, schedule-remind and
schedule-weekly. After changing the prompt or a tool, run all of them and keep the outputs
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
