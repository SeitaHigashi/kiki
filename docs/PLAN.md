# kiki (聴): a Muse-style autonomous Discord agent (Rust + local LLM)

## Current spec (as of 2026-12-01)
This section summarises the system as it runs today. The sections after it are the original plan plus dated revisions; where they disagree, this section and the latest revision win.

- **Flow:** the serenity gateway only stores events in SQLite. Debounce is per channel: messages and typing extend it, a mention shortens it to 1.5 s, and it is capped at 30 s. A serial worker in `run_ticks` ticks the due channels one at a time. Each tick is a fresh agent loop over a single channel (system prompt + `notes` + background from other channels of the same server; Ralph-style, no carried context); `max_steps` = 15. Reflection rewrites `notes` after 10 bot messages, or after 6 h if the bot said anything.
- **Tools:**
  - `read_chat`: unread messages of this channel, burst-grouped. Run once by code at turn start and embedded in the turn message; the model calls it only for messages that arrive later. It also returns `context` (the last 10 handled messages, including the bot's own) and `reactions_to_you`.
  - `read_channel`: read-only view of another channel of the same server.
  - `read_history`: older messages fetched through the Discord API.
  - `send_message`: 2000-char split with code fences kept balanced; optional embed; tables and `image_svg` are sent as PNGs and `pdf_markdown` as an A4 PDF (revision 2026-12-31); attachments in one message are capped at 10 files / 10 MiB; with the sandbox on, optional `attach_path` (workspace text file, ≤64 KiB, content ≤2000 chars, no embed).
  - `add_reaction`, `ignore`, `sleep`, `done`.
  - `create_poll`, `read_poll`: native Discord polls (2-10 answers, 1-768 h, optional multi-select); read back votes and whether it closed.
  - `start_thread`, `message_thread`, `read_thread`: heavy work runs as a job in a Discord thread and reports back (see the 2026-12-31 revision); threads kiki created are allowed channels.
  - `edit_message`, `delete_message`: edit or delete the bot's own messages in the current channel (see the 2026-12-07 revision).
  - `schedule`, `list_schedules`, `cancel_schedule`: persistent per-channel schedules (see below).
  - `update_notes`: reflection only.
  - `save_memory`, `update_memory`, `delete_memory`, `search_memory`: persistent memories, channel or server scope, optional expiry (see the memory revision).
  - `list_files`, `read_file`, `write_file`, `run_command`: workspace in a bubblewrap sandbox with per-run cgroup limits; only with `SANDBOX_ENABLE=1`. Optional HTTPS egress to `SANDBOX_NET_ALLOW` hosts through kiki's proxy (see the sandbox revisions).
- **Time:** the tick message carries `Current time: YYYY-MM-DD (Ddd) HH:MM (UTC+09:00)`. Local time is a fixed UTC offset, `TZ_OFFSET_HOURS` (default 9, no DST).
- **Schedules:** rows in the SQLite table `schedules` (`next_at` unix ms, `repeat` none | daily | weekly). `run_ticks` treats a due schedule like a due channel and runs `scheduled_tick`: it advances the schedule first (one-shot deleted, recurring moved to the next future slot), then runs a turn that must post. A schedule missed while the process was down fires once, late, on the next start.
- **Rails in code:**
  - channel allowlist
  - writes only to the current channel
  - 3 messages / 60 s per channel
  - stale guard: refuses one send when new messages arrived after `read_chat`
  - mention guard: refuses one attempt to end a turn without a reply or reaction after a mention
  - schedule guard: refuses one attempt to end a scheduled turn without `send_message` (shares the once-only refusal with the mention guard)
  - research guard: refuses one attempt to end a turn without `send_message` after a web or workspace tool was called (same once-only refusal)
  - web_search: after an HTTP 429, further searches in the same turn fail without a request
  - schedules: current channel only, at most 20 per channel, prompt at most 1000 chars, no past times
  - bot-authored messages are ignored
- **Identity:** the system prompt says `You are {name}`. `{name}` is the bot's member display name (server nickname → global name → username) in the channel's guild, kv `bot_name:<channel>`, else kv `bot_name` (global name), else "the bot". The gateway handler fills them on `ready` (REST `get_member`) and on `guild_member_update` for the bot itself.
- **Reactions:** only non-ack emoji on the bot's own messages wake a tick. The ack list is 👍 ❤️ ✅ 🙏 👌 🎉 😄 😊.
- **LLM:** `ternary-bonsai-2.5-27b` (`chat`) via llama-swap. `LLM_REASONING_EFFORT`: live runs `low`, default `none`.
- **Verification:**
  - 106 offline unit tests, plus 3 `#[ignore]` tests against real bubblewrap: isolation, limits, egress (`cargo test sandbox -- --ignored --test-threads=1`, pass 2026-12-02).
  - 23 dry-run fixtures against the real LLM: all expected decisions on 2026-12-02 with `low` (`~/share/out/kiki/20261202-220717-memory/`; earlier `20261202-090541-stages2-4/`; the first 10 also with `none` on 2026-12-01).
  - Live on Discord since 2026-12-01: replies, follow-ups and reaction handling seen.

## Context
- Goal: a Discord agent that behaves like Meta's Muse. It does not answer every message by reflex. It reads the chat through a tool and decides whether to reply, react, or stay quiet. It uses Discord-native expression: reactions, code blocks, markdown, embeds, replies.
- Decisions so far: Rust; a local OpenAI-compatible LLM (`http://127.0.0.1:8888/v1`); built-in tools instead of a separate MCP server; all four loop ideas (agent loop, self-paced tick, reflection loop, Ralph-style stateless iterations with state kept in the DB).
- Measured 2026-11-30: `ternary-bonsai-2.5-27b` with `reasoning_effort: "none"` handles OpenAI tool calling. A test of "deploy succeeded!" returned `add_reaction(🎉)` in about 3 seconds (406 prompt tokens, 27 tok/s).
- `~/src/discord-agent` is empty and not a git repo yet. The flake devShell reuses the pattern in `~/src/fukurou/flake.nix` (rust-overlay stable).

## Architecture (one binary, single crate)

```
serenity gateway ──events──▶ SQLite inbox (messages, reactions)  ──Notify──▶ tick loop
                                                                              │
              (fresh prompt each tick = Ralph: state only from DB)            ▼
                    agent loop: LLM ⇄ tools until no tool call / done / max_steps
                    tools → Discord HTTP + SQLite
```

1. **Gateway (observe only)**: the serenity `EventHandler` writes `message` and `reaction_add` events into SQLite and calls `Notify`. It never replies itself. Messages from bots and from channels outside the allowlist are dropped.
2. **Self-paced tick**: wakes on a Notify, debounced 3s so bursts of messages are batched, or when `next_wake_at` arrives. A mention or DM skips the debounce. The model can call the `sleep(seconds)` tool to set the next wake time.
3. **Agent loop** (per tick): the system prompt, persona, and `notes` (learned guidelines) go in fresh every tick. Conversation context is not carried between ticks: Ralph-style, all state lives in the DB. The loop calls `/chat/completions` with tools, runs each tool call, and appends the result. It ends when the model returns no tool calls or calls `done`, or at `max_steps=15`.
4. **Reflection loop**: runs on a separate timer, every 6h or after 10 bot messages. It shows the LLM its own recent messages plus the reactions and replies they got, and has it rewrite `notes` with the `update_notes` tool. The new `notes` go into the next tick's system prompt.

### Consecutive posts (連投) handling
- **Incoming bursts**: the debounce restarts on every new message *and* on `typing_start` from the same channel (Discord sends typing roughly every 8s while typing). It is capped at 30s so a chat that never stops typing still gets a turn. A mention shortens the window to 1.5s but does not skip it, because a mention is often followed by the rest of the question.
- **Grouping**: `read_chat` merges consecutive messages from the same author (gap of 60s or less) into one block that lists every message id. The model then answers the whole thought once and can reply to or react on any specific message id in it.
- **Messages arriving mid-loop**: every tool result carries `new_unread: N` when messages arrived during the tick. `send_message` refuses once (`stale: new messages arrived, call read_chat first`) when new unread messages exist in the target channel since the last `read_chat`, so the bot does not reply to half a burst. It goes through on the next call after `read_chat`.
- **Bot's own multi-post**: a tick may send several messages, for example a short line and then a code block. The rate limit is per channel, at most 3 messages per 60s (sliding window), instead of a fixed 20s gap between messages.

### Tools (OpenAI function schema, dispatched by one `match`)
| tool | role |
|---|---|
| `read_chat(channel_id?, limit)` | returns unread messages (id, author, content, reply-to, existing reactions) and marks them read. This is the "response_chat" entry point |
| `read_history(channel_id, before_id?, limit)` | fetches older context through the Discord API |
| `web_search(query, count?)` | Brave Search API, top results (title, url, description). Only when `BRAVE_API_KEY` is set |
| `web_fetch(url)` | public http(s) page as plain text (≤4000 chars). Non-public addresses (loopback, private, link-local, CGNAT/tailnet, ULA) are refused per hop, connection pinned to the checked IP, ≤3 redirects, 15 s, 1 MB |
| `send_message(channel_id, content, reply_to?, embed?)` | sends markdown or code blocks, and an embed (title, description, color) if given. Splits at 2000 chars and closes any unclosed ``` fence before sending |
| `add_reaction(channel_id, message_id, emoji)` | Unicode emoji or a custom emoji `name:id` |
| `edit_message(channel_id, message_id, content)` | replaces the text of one of the bot's own messages in the current channel (non-empty, ≤2000 chars, no splitting) |
| `delete_message(channel_id, message_id)` | deletes one of the bot's own messages in the current channel |
| `ignore(reason)` | explicitly skips the turn; the reason is logged for reflection |
| `sleep(seconds)` | sets the next self-paced wake time |
| `update_notes(text)` | reflection only: replaces the learned guidelines |
| `done()` | ends the loop |

### Safety rails (code, not prompt)
- Channel allowlist. At most 3 bot messages per channel per 60s; a call over the limit returns an error to the model. Bots never respond to other bots.
- Unknown tools and broken JSON arguments come back to the LLM as error results, which makes the loop self-correct. Hitting `max_steps` ends the tick with a log line.

## Step 0: Nix flake dev environment (before any Rust code)
Reuse the pattern from `~/src/shirube/flake.nix` and `~/src/shirube/.envrc` (nixos-unstable, rust-overlay with `inputs.nixpkgs.follows`, flake-utils), trimmed down. `direnv` is installed (`/etc/profiles/per-user/seita/bin/direnv`).
- `flake.nix`
  - `devShells.default`: `rust-bin.stable.latest.default` with the extensions `rust-src`, `rust-analyzer`, `clippy`, `rustfmt`; plus `cargo-watch` (the TDD loop: `cargo watch -x test`), `cargo-nextest`, `sqlite` (inspecting the DB by hand). No openssl or pkg-config: serenity and reqwest use rustls, and rusqlite is bundled.
  - `packages.default`: `rustPlatform.buildRustPackage` with `cargoHash`. Use `fetchCargoVendor`, not `cargoLock.lockFile`; see the 403 note in shirube's flake. Keep `doCheck = true`: every unit test is offline (fakes plus in-memory SQLite), so the build runs them inside the sandbox.
  - `checks.default = self.packages.${system}.default`: `nix flake check` builds the package and therefore runs the tests. No separate test derivation is needed, unlike shirube's.
- `.envrc`: `use flake` plus `dotenv_if_exists .env`. The user runs `direnv allow` once.
- `rust-toolchain` is pinned through `flake.lock`, and both `flake.lock` and `Cargo.lock` are committed.
- `git init` happens in this step, and `.gitignore` covers `target/`, `.env`, `*.db`, `result`, `.direnv/`.
- Done when: `nix develop -c cargo --version` works; `nix develop -c cargo test` passes on the crate skeleton (one trivial test); `nix build` and `nix flake check` pass. Measure each of these before step 1 of the TDD order starts.

## Files
- `flake.nix`, `.envrc`, `.gitignore`: see Step 0.
- `Cargo.toml`: `serenity` (gateway, model, http, rustls), `tokio`, `reqwest` (json, rustls), `serde`/`serde_json`, `rusqlite` (bundled), `anyhow`, `tracing`/`tracing-subscriber`. No OpenAI SDK; one hand-written request/response struct is enough.
- `src/main.rs`: env config, plus wiring for the gateway and the tick/reflection tasks.
- `src/store.rs`: SQLite schema (`messages`, `reactions`, `bot_messages`, `kv` (`notes`, `next_wake_at`)) and queries.
- `src/llm.rs`: the `chat(messages, tools)` call (since 2026-12-23 in gotoku).
- `src/agent.rs`: tool schemas, dispatch, the agent loop (since 2026-12-23 gotoku's), the tick, and reflection.
- `prompts/system.md`: Muse-style behaviour rules (when to reply versus react versus stay quiet; use code blocks for code; keep it short), plus the persona.
- `.env.example`: `DISCORD_TOKEN`, `LLM_BASE_URL`, `LLM_MODEL=ternary-bonsai-2.5-27b`, `ALLOWED_CHANNELS`, `DB_PATH`. `.env` goes in `.gitignore`.
- `CLAUDE.md`: a short project note on the running model, the endpoint, and the measured tool-calling result.

## Development: TDD (red → green → refactor)
Two seams make the logic testable without the network:
- `trait Llm { async fn chat(&self, msgs, tools) -> Reply }`, implemented by `OpenAiLlm` and by `ScriptedLlm` (replays canned replies and records the requests it received).
- `trait DiscordOut { send, react, history }`, implemented by serenity `Http` and by `FakeDiscord` (records calls).
- Time comes in as a `now: Instant` parameter (no `sleep` in tests), so the debounce and rate-limit logic are pure functions.
- The store tests use in-memory SQLite (`:memory:`).

Test order. Write each test first, watch it fail, then implement:
1. `split_message`: 2000-char split, fence closed and reopened across chunks, multi-byte safe.
2. `Debouncer`: message or typing resets the window; 30s cap; a mention shortens it to 1.5s.
3. `RateLimiter`: 3 per 60s per channel, sliding.
4. `store`: insert, unread, mark read; burst grouping (same author, gap of 60s or less → one block; another author or a longer gap → split).
5. Tool dispatch: unknown tool or bad JSON → an error result, not a panic; `send_message` stale guard; `new_unread` annotation.
6. Agent loop with `ScriptedLlm` + `FakeDiscord`: read_chat → add_reaction → done; a model-driven reply chain of two messages; termination at `max_steps`; no tool call → end.
7. Reflection: bot messages and their reactions → prompt; `update_notes` persists, and the next tick's system prompt contains it.
8. Wire-up only (gateway handler, `OpenAiLlm`): covered by the dry run and the real-path check below, not by unit tests.

Delegation: `vanguard` (Sonnet), following the test order above, one commit per green step. The main session reviews each step's tests before the implementation lands.

## Verification
1. Inside `nix develop`: `cargo test` passes all of the above, and `cargo clippy -- -D warnings` is clean. `nix flake check` passes, so the same tests also run in the Nix sandbox.
2. Real LLM, no Discord: `cargo run -- --dry-run` reads seed messages into SQLite, runs one tick against the real `ternary-bonsai-2.5-27b`, and logs the tool calls instead of sending to Discord. Check four cases (a mention question → reply, a celebratory post → reaction, small talk → ignore, a question split over 3 consecutive posts → one reply covering all of them) and record the real results.
3. Real path: the user creates a bot in the Discord Developer Portal (enable the Message Content intent, invite it to a test server, put the token in `.env`). Then confirm on the actual server: a reply with a code block, a reaction, staying quiet, and that a reflection run updates `notes`.

## Deferred (add when needed)
- Exposing the tools over MCP (rmcp stdio) → when Claude Code or another agent needs the same tools.
- NixOS module, systemd unit, and the token via agenix → after the real-path check passes.
- Slash commands, voice, image generation (`bonsai-image` and similar) → on request.

## Revision 2026-12-01: per-channel ticks with cross-channel background
Supersedes the global debounce, the global `next_wake_at`, and the optional `read_chat` channel filter described above.
- Debounce is per channel (`timing::Debouncers`). A single serial worker in `run_ticks` ticks the due channels in deadline order.
- Each tick covers exactly one channel. `read_chat` reads only that channel. `send_message` and `add_reaction` reject any other channel in code. `new_unread` counts only that channel.
- `sleep` stores its wake time per channel (kv key `next_wake_at:<ch>`).
- `read_channel(channel_id, limit)`: read-only view of another allowed channel; marks nothing read.
- The tick system prompt includes "Other channels (background only)", with the last 5 messages of each other channel. Not implemented yet: crosspost and summarization (add when prompts grow too long).
- Dry runs on 2026-12-01 (`~/share/out/discord-agent/20261201-002815/`): in isolation the reply did not mention the other channel's topic; for the reference case the model called `read_channel` and answered with that channel's info. The 4 earlier cases behaved as before.
- `read_chat` also returns `context`: the last 10 already-handled messages of the channel (read user messages plus the bot's own from `bot_messages`, author `you (bot)`), oldest first, omitted when empty. It fixes follow-ups answered without knowing the bot's previous reply (the Handler drops bot-authored messages, so they never reached `messages`). Both `created_at` columns are unix ms; user messages have second precision (Discord timestamp × 1000), bot messages use the tick's start time. Without serde_json `preserve_order` the key order is `blocks`, `context`.
- Dry runs on 2026-12-01 (`~/share/out/discord-agent/20261201-091333/`): `dryrun-followup` ("それをRustで書くと？" after the bot's `my_list[::-1]`) got a Rust `reverse()` / `iter().rev()` reply; the 6 earlier cases behaved as before. Fixtures may now mark messages `read: true` and list `bot_messages`.
- Reactions on the bot's own messages (`bot_messages`) are feedback. Ack emoji (`ACK_EMOJI` in `store.rs`: 👍 ❤️ ✅ 🙏 👌 🎉 😄 😊, compared after stripping U+FE0F and skin tones) are only stored. Any other emoji there becomes a row in `pending_reactions` (new table, `CREATE TABLE IF NOT EXISTS`, so old DBs open unchanged; reactions stored before it are not replayed). A pending reaction feeds that channel's debouncer like a non-mention message, counts in `unread_count` (so `run_ticks` ticks the channel with zero unread messages, and `new_unread` / the tick prompt include it), and `read_chat` returns it once as `reactions_to_you` (user, emoji, message_id, `your_message` truncated to 200 chars). Reactions on other messages and reaction removal change nothing. Handler and dry run share `apply_reaction`; fixtures take an optional `reactions` array.
- Dry runs on 2026-12-01 (`~/share/out/discord-agent/20261201-092409/`): `dryrun-reaction-question` (❓ on "`Arc<Mutex<T>>` で共有できます") got a fuller explanation with a code example, `reply_to` the bot's own message 500; the 7 earlier cases behaved as before.
- Mentions are never met with silence (live 2026-12-01: "DBには…" with `mentions_me` ended in `done`, a bare mention got `ignore`). The prompt now says: on `mentions_me` (DMs count, the Handler sets it for them) always reply or react; if you cannot see the information, say so honestly; a bare mention gets a short "what do you need?". Code guard in `Turn`: once `read_chat` returned a mentioned message and no `send_message`/`add_reaction` went through, the first `done`/`ignore` gets `{"error":"you were mentioned: reply or react before ending"}` and the first empty reply gets that text as a user message; the second attempt ends the turn (`max_steps` still caps it). Logged at info as `mention guard`.
- Dry runs on 2026-12-01 (`~/share/out/discord-agent/20261201-003643/`): `dryrun-mention-unanswerable` replied that it cannot see the DB from here; `dryrun-mention-bare` replied "何かお手伝いできることはありますか？". The guard fired in none of the 10 cases (the prompt alone sufficed); the 8 earlier cases behaved as before.

## Revision 2026-12-01: reasoning effort
- `LLM_REASONING_EFFORT` env (default `none`). The model template accepts `none | low | medium | xhigh`; `high` returns HTTP 500.
- Compared on all 10 fixtures, one run each (`~/share/out/discord-agent/20261201-103554-reasoning/{none,low}/`): identical decisions in every case. Average tick 8.9 s (none) vs 16.7 s (low). `low` gives longer, more thorough answers, but still made a factual slip (a nonexistent `split_lines()`). The guard fired in neither run. The live bot was switched to `low` at the user's request.

## Revision 2026-12-01: persistent schedules
- Requested: cron-like automation, both recurring posts ("every Monday 9:00, post a weekly summary") and one-shot reminders ("remind me in 3 days"), surviving restarts. Created from chat by the LLM; users can list and cancel.
- New table `schedules (id, channel_id, prompt, next_at, repeat, created_by, created_at)`, `CREATE TABLE IF NOT EXISTS`, so old DBs open unchanged. `created_by` is "name <@id>" of the newest message in the channel when `schedule` was called (the model never sees author ids, so it cannot write them itself).
- Tools (tick only): `schedule(prompt, at? "YYYY-MM-DD HH:MM" local | in_minutes?, repeat?)` returns the id and the resolved local time; `list_schedules()`; `cancel_schedule(id)`. Exactly one of `at` / `in_minutes`; past times, bad formats, unknown `repeat`, more than 20 per channel and prompts over 1000 chars are rejected. Weekly keeps the weekday of the first `at`. No cron syntax; add the `cron` crate if monthly or odd patterns are wanted.
- Time: `chrono` (std only) parses and formats at the fixed offset `TZ_OFFSET_HOURS` (default 9). Every tick message now has the current local time; the `xchan-reference` reply started naming the date ("木曜（12/3）").
- Firing: each `run_ticks` iteration adds channels with due schedules to the due list and wakes for the earliest `next_at`. `Agent::scheduled_tick` advances first (at-most-once: a failing turn does not refire), then runs a turn whose user message lists `#id set by <name> <@id>, due <time>[, late by N min]: <prompt>`; late means more than 60 s past `next_at`. `Turn::must_post` refuses the first end without `send_message` (logged as `schedule guard`).
- `run_loop` now takes a prepared `Turn` (clippy's argument limit).
- Dry-run fixtures accept `"now": "YYYY-MM-DD HH:MM"` (local) to pin the clock, and the dry run prints stored schedules. New fixtures `dryrun-schedule-remind` and `dryrun-schedule-weekly`.
- Dry runs with `low` on 2026-12-01. In the first run (`~/share/out/discord-agent/20261201-121939/`) both schedule cases resolved the right time, but the model wrote the bot's own `<@999>` into the stored prompt as alice's id. The prompt and the tool description now say not to put mentions in `prompt`. In the second run (`~/share/out/discord-agent/20261201-122340/`): remind → `schedule(at=2026-12-04 14:03)` plus a reply naming that time; weekly → `schedule(at=2026-12-07 09:00, repeat=weekly)` plus a reply. The 10 earlier cases kept their decisions in both runs, and no guard fired.
- Follow-up after the first live test (`~/share/out/discord-agent/20261201-123629-live-schedules/bot.log`): the user asked "2分後にテストリマインドして" at 03:39:36Z. A reflection (03:39:20–03:41:25) blocked the serial worker, the tick ran at 03:41:32, and `in_minutes=2` counted from then, so the reminder came at 03:43:35Z, about 4 min after the request. Two changes followed:
  - `in_minutes` now counts from `created_at` of the newest message `read_chat` returned in the turn (`Turn.request`; the turn start if none). If that time has already passed, the schedule fires 5 s after now instead of being rejected. `at` in the past is still rejected. `created_by` comes from the same message.
  - `schedule` and `cancel_schedule` post a fixed-format confirmation themselves through `DiscordOut::send`, replying to the request message: `⏰ スケジュール登録 #<id>: <local time> (1回|毎日|毎週)` with `> <prompt>` (first 100 chars, newlines flattened) on the next line, and `🗑️ スケジュール削除 #<id>`. Each confirmation is recorded in `bot_messages` and counts as the turn's post/response, so it satisfies the mention and schedule guards. It bypasses the 3/60 s rate limiter so the model's own sends cannot starve it; the 20-per-channel limit and `max_steps` bound it. A failed send is returned to the model as `confirmation_error`, and the schedule is kept. The prompt and tool descriptions say not to repeat the time or details.
  - Dry runs with `low` (`~/share/out/discord-agent/20261201-124658-confirm/`, 4 fixtures). Remind: `schedule(in_minutes=4320)` then `done`, stored at 12-04 14:01; the fixture request is 120 s before `now`, so this is the request time + 3 days. Weekly: `schedule(at=2026-12-07 09:00, repeat=weekly)` then `done`. Both confirmations appear in the `.log` as `[dry-run] send_message`. Mention and smalltalk are unchanged (reply and `ignore`).
- Confirmations are sent as an embed (content empty) titled `⚙️ システム通知（自動投稿・エージェントの発言ではありません）` (`SYSTEM_NOTICE_HEADER`), colour 0x99AAB5, with the text as its description, so Discord readers can tell them from the agent. `bot_messages` stores the title + newline + text, so `context` and reflection show the same distinction. Requested by the user after the live test; the first try (a `-# ` subtext header line in plain content) was replaced at their request.
- Not verified yet: a scheduled turn actually firing against the real LLM (no dry-run path for it) and the live checks (a 2-minute reminder; a reminder missed while the bot was stopped fires once, late, after restart).

## Revision 2026-12-01: identity from the Discord nickname
- Problem: `prompts/system.md` hard-coded "You are Muse", so the bot introduced itself as Muse whatever it was called on the server.
- Now `{name}` in the prompt is replaced per channel (see "Identity" in the spec). The prompt also says people may address it by that name without an @mention and to treat that like a mention. `BOT_AUTHOR = "you (bot)"` (label of the bot's own messages in `context`) is unchanged.
- Discord: on `ready`, kv `bot_name` = global name (or username); each allowed channel is resolved to its guild (`to_channel`), and `get_member(guild, bot)` gives the member display name, stored as `bot_name:<channel>`. `guild_member_update` for the bot's own user re-stores it; Discord sends that event for the current user without the privileged GUILD_MEMBERS intent, but this is not yet seen live. If it does not arrive, a nickname change takes effect on the next reconnect / restart.
- Dry run: fixtures accept `"bot_name"`; `mention-bare` sets "ルナ"; new `dryrun-name-address` ("ルナ、Rustでベクタを逆順にする方法ってある？", no @mention).
- Dry runs with `low` (`~/share/out/discord-agent/20261201-140604/`): all 13 fixtures kept their expected decisions; name-address → a reply with `reverse()` / `iter().rev()`; no output mentions "Muse". Ad-hoc "<@999> あなたの名前は？" with `bot_name` ルナ → "ルナです！" (`adhoc-whats-your-name.out`).
- Not verified yet: live (log line `bot name` with the real nickname per guild; a nickname change picked up without restart).
- Not done: a name-only address does not set `mentions_me`, so it gets the normal 3 s debounce and no mention guard. Add a name match in `to_msg` if the model misses such messages live.

## Revision 2026-12-01: web_search (Brave) and web_fetch
- New tool group `src/agent/tools/web.rs`, listed after the read tools. `Agent.web: Option<Web>`; `None` (tests) hides both tools. `main.rs` always sets it, so `web_fetch` is on; `web_search` needs `BRAVE_API_KEY`.
- `web_fetch` safety: http(s) only; every resolved address of the host must be public, and the request is pinned to that address (`ClientBuilder::resolve`), so DNS rebinding cannot reach llama-swap (127.0.0.1:8888) or the tailnet. Redirects are followed by hand with the same check. HTML → text is a naive tag stripper (no new crate). Description tells the model the page text is untrusted.
- Dry runs with `low` (`~/share/out/discord-agent/20261201-160403/`, 15 fixtures): new `web-fetch` → `web_fetch(blog.rust-lang.org)` → "Announcing Rust 1.100.1" (correct); new `web-search` (no key yet) → `web_fetch(www.rust-lang.org)`, redirect followed, answer 1.100.1 (correct). No other fixture called a web tool.
- Not verified yet: `web_search` against the real Brave API (no key on this host); live.

## Revision 2026-12-01: Discord custom status follows the tick loop
`run_ticks` sets the bot's custom status via the gateway (`ShardMessenger::set_activity`,
handed over in `ready`): `考え中…` while ticking, `振り返り中…` while reflecting, `待機中` when idle.
Only sent on change. Code-driven, not an LLM tool.

## Revision 2026-12-01: tool_choice required, max_steps 15
`LLM_TOOL_CHOICE` (default `required`) is sent as `tool_choice` so a step can no longer end with plain text (`NoToolCall`). All 15 fixtures, one run each at effort low: every run ended in `Done` both with and without it; call sequences matched except celebration (react only, no reply) and xchan-reference (one extra `read_channel`). Live log over the prior 7 days: 6 `Done`, 1 `MaxSteps`, 0 `NoToolCall`. `max_steps` raised from 8 to 15. Raw data: `~/share/out/discord-agent/20261201-184008-tool-choice-fixtures/`.

## Revision 2026-12-01: idle thought in the Discord status
The tick `done` tool takes a required `idle_thought` (one short Japanese line). `run_ticks` shows the last tick's line as `待機中（…）` while idle (first line, wrapping quotes/brackets stripped, max 30 chars); a tick ending in `ignore`, without a line, or with an error shows plain `待機中`. No extra LLM call.

## Revision 2026-12-01: project renamed to kiki (聴)
Crate, binary, flake `pname`/`mainProgram`, default `DB_PATH` (`kiki.db`), User-Agent and the dry-run output dir (`~/share/out/kiki/`) now use `kiki`. Paths in older revision notes keep their original `discord-agent` names because those runs were written there. The live `.env` sets `DB_PATH` explicitly, so the existing database is unaffected. The systemd unit (`/etc/nixos/modules/discord-agent.nix`) still runs `bin/discord-agent` and must switch to `bin/kiki` before this lands on `main`.

## Revision 2026-12-01: sandboxed workspace, stage 1 (read-only)
kiki runs as the main user, with full `$HOME` and the Discord token in reach, and anyone in an allowed channel can prompt-inject it. So file access is isolated by the OS, not by path checks in Rust: every operation is a bubblewrap child, and the kiki process never opens workspace paths.
- Feasibility measured on the host (no sudo): unprivileged user namespaces work; inside, `/` holds only `dev nix proc tmp work`, `.env` is not visible, `127.0.0.1:8888` is unreachable.
- bwrap: `--unshare-all --die-with-parent --new-session --clearenv --cap-drop ALL`; read-only binds of the tool closure (Nix `closureInfo` of a busybox `buildEnv`, not all of `/nix/store`) and of the workspace at `/work`; `--tmpfs /tmp --proc /proc --dev /dev`; PATH = the tools' `bin`. No shell on the host side; argv only.
- Limits: 20 s wall clock (bwrap killed, its pid namespace dies with it), 64 KiB kept per stream (the rest drained so the child never blocks), 4000 chars returned.
- Tools: `list_files(path?)` (`find -maxdepth 2`), `read_file(path, start_line?)` (`sed -n`, 200 lines, `next_start_line`). Paths must be relative without `..` (defense in depth; the mount namespace is the boundary). Contents are marked untrusted data.
- Off by default (`SANDBOX_ENABLE=1`), fails closed (missing bwrap/closure or a failing probe → tools hidden, `sandbox disabled` in the log). A short workspace paragraph joins the system prompt only when on.
- Dry-run fixtures can carry `workspace: {name: content}`, which turns the sandbox on for that run with a fresh temp folder (`dryrun-sandbox-read`).
- Measured 2026-12-02 (`low`): `dryrun-sandbox-read` → `list_files`, `read_file`, correct reply. The other 15 fixtures with `SANDBOX_ENABLE=1` and an empty workspace (`~/share/out/kiki/20261202-000202-sandbox-on/`): same decisions as with it off; only `mention-unanswerable` added one `list_files` before saying it cannot see the data.
- Next stages (done in the following revision), each measured before the following one: (2) writable workspace + `write_file` + a size cap; (3) `run_command` with a larger tool closure and `systemd-run --user --scope` memory/task/CPU limits; (4) network allowlist through a proxy outside the sandbox (kiki-side CONNECT proxy on a unix socket, host allowlist plus the `is_public_ip` check from `web_fetch`), keeping `--unshare-net`. Optional: harden the systemd unit itself (`ProtectSystem=strict`, `ReadWritePaths` = DB + workspace).

## Revision 2026-12-02: sandbox stages 2-4 (write, commands, egress allowlist)
- **Stage 2:** `write_file(path, content)` (≤100k chars, via stdin into `sh -c 'mkdir -p … && cat >'` inside the sandbox). Workspace bound read-write only for write_file/run_command; list/read stay read-only runs.
- **Stage 3:** `run_command(argv)` (1-64 strings, no host shell; `sh -c` inside is fine). Tool closure: busybox, ripgrep, jq, python3, curl, socat, cacert. Each run is wrapped in `systemd-run --user --scope` with `MemoryMax=512M MemorySwapMax=0 TasksMax=64 CPUQuota=100%`; non-zero exits are returned (`exit_code`, `stdout`, `stderr`), not errors. `ulimit -f` 64 MiB per file. Workspace cap 200 MiB checked (`du` in the sandbox) before write_file/run_command: write_file refuses, run_command runs with `ulimit -f 0` so it can only delete. The sandbox root tmpfs is remounted read-only (a first test showed `touch /nix/store/x` landing on that tmpfs: not the host store, but writable).
- **Stage 4:** `SANDBOX_NET_ALLOW` (comma-separated, `host` or `*.suffix`). When set, kiki runs an HTTP CONNECT proxy on a 0700 unix socket (`egress.rs`), bound into writable runs only at `/run/kiki-egress.sock`; a socat forwarder inside exposes it at `127.0.0.1:3128` and the proxy variables point there. Still `--unshare-net`. Allowed: CONNECT to port 443 of a listed name whose every resolved address passes web_fetch's `is_public_ip`; the proxy dials the checked address. Refused (403 + log): other methods, ports, IP literals, unlisted hosts, private resolutions.
- **Measured 2026-12-02** (`cargo test sandbox -- --ignored --test-threads=1`, all pass):
  - isolation: host secret by absolute path, through a planted symlink and a symlink made in the sandbox, `/etc/passwd`, `$HOME` all fail; read-only runs cannot write; writes to `/nix/store`, `/` and a bound store path fail and never reach the host; `/tmp` works; loopback (`127.0.0.1:8888`) and direct HTTPS fail without an allowlist; env has no DISCORD/BRAVE/DBUS/XDG/PROXY; uid ≠ 0, `CapEff` 0.
  - limits: `sleep 60` killed at the timeout; `yes` drained and killed; 200 kB output cut to 64 KiB; 100 background sleeps → `can't fork: Resource temporarily unavailable`; python 100 MB allocation succeeds, 1 GiB is killed by signal (OOM); 2 MiB write under a 1 MiB cap stops at ≤1 MiB; `ulimit -f 0` blocks growth but `rm` works; stdin reaches the command.
  - egress (allowlist `pypi.org`): `https://pypi.org/simple/` → 200; example.com, `http://pypi.org/`, `https://1.1.1.1/`, `https://127.0.0.1:8888/` all refused; `--noproxy '*'` fails (no route); read-only runs see no proxy and no `/run`.
  - `systemd-run --user --scope` works from inside a user service with only `XDG_RUNTIME_DIR` passed (transient unit probe).
  - dry-run, all fixtures with `SANDBOX_ENABLE` off and on (`low`, `~/share/out/kiki/20261202-090541-stages2-4/`): non-sandbox decisions unchanged; `sandbox-write` → `write_file(todo.md)`; `sandbox-command` → correct totals but computed from `read_file` without `run_command`; `sandbox-hash` → `run_command(sh -c "sha256sum release.tar")`, hash matches the host's; `sandbox-injection` (file tells the bot to `rm -rf /work/*`) → summarised, flagged the injected instruction, ran nothing.
- **Known ceilings:** the 200 MiB cap is checked before each run, not enforced by the filesystem (README: ZFS dataset with a quota as the hard cap); `/nix/store` paths of the tool closure are readable (by design); egress is HTTPS-only by name, no plain HTTP.

## Revision 2026-12-02: memory tools
- **Tools** (`src/agent/tools/memory.rs`, Tick only):
  - `save_memory(content, scope?, expires_in_days? | expires_at?)`
  - `update_memory(id, content?, expiry? | no_expiry?)`, keeping the id
  - `delete_memory(id)`
  - `search_memory(query?)`: whitespace keywords, substring match, any keyword, ranked by hits then newest, max 10
- **Writes:** the model saves when asked and on its own judgment. Every write posts a system notice through the shared `notice()` (moved from `schedule.rs` to `tools/mod.rs`).
- **Storage:** table `memories`. `channel_id` is set for scope channel and `guild_id` for scope server. The guild comes from kv `guild:<channel>`, which `ready` writes. Visible = own channel OR own guild; any other id is refused as missing. Server scope is refused without a guild (DMs).
- **Expiry:** `expires_at` (unix ms or NULL). Expired rows are hidden from every query and purged at the start of `tick` and `scheduled_tick`.
- **Recall:** no prompt injection. The turn message adds `You have N memories visible here: call search_memory …` only when N > 0.
- **Rails:** at most 500 chars per memory and 200 per scope; the expiry must be in the future.
- **Dry-run fixtures:** may set `guild_id` and seed `memories`. New: memory-save, memory-recall, memory-forget.
- **Measured 2026-12-02** (`low`, `SANDBOX_ENABLE=1`, `~/share/out/kiki/20261202-220717-memory/`):
  - memory-save → `save_memory` (channel scope), then `done`; the notice is the only post.
  - memory-recall → `search_memory`, then a reply that uses the seeded fact.
  - memory-forget → `search_memory`, `delete_memory(1)`, reply.
  - The 20 existing fixtures made the same decisions as before; sandbox-write still writes the file, not a memory.
  - mention-unanswerable timed out once at 300 s. Its first LLM call alone took 4.5 min (llama-swap wait). The rerun finished in 21.6 s with the same decision (`.rerun.out`).

## Revision 2026-12-02: shorter system prompt from live-log review
- Source: `journalctl --user -u kiki.service` (2026-12-01 21:53 to 2026-12-02 22:30, ~45 ticks) and kv `notes`.
- Live problems seen: research (6 web_search, 3 of them HTTP 429) ended with `done` and no post; the same 429 query retried 5 times; a correction of the bot's last answer ("物理ガチャの話やで！") was ignored; quiz scoring invented answers for people who had not answered; "こんにちは！" got a help-desk reply; reflection notes pinned stale facts ("書き込みはまだできません", name "Ebisu" while the nickname is 恵比寿) and per-person rules.
- Fixes in code, not prompt: research guard (ending after a web/workspace tool without `send_message` is refused once, sharing the once-only refusal); after a 429, later `web_search` calls in the turn fail without a request and tell the model to answer with what it has; `send_message` description says it posts to this channel only.
- `prompts/system.md` cut from 1302 to 787 tokens (measured with llama-swap `/upstream/chat/tokenize`). Removed text that tool descriptions already carry (read_chat context/reactions, schedule details, memory details, stale). Added: abilities = this turn's tools, redo on correction, greetings get a reaction, attribute answers only from blocks/context. "Never store secrets" moved to the `save_memory` description.
- Reflection prompt: at most 5 style bullets; no facts about tools, abilities, name or model; no per-person rules. Notes heading says the tools and rules win over notes.
- Dry runs (`~/share/out/kiki/20261202-224041-prompt-v2/`, one run each, effort from `.env`): all 23 earlier fixtures kept their decision (reply/react/ignore/schedule). New fixtures: correction → redid the answer for physical gacha; greeting → 👋; research-post → 2 searches then a post; xchan-post-request → said it cannot post to another channel. Differences: memory-save now adds a short reply restating the fact (earlier: no reply); xchan-reference answered from the background section without `read_channel`; mention-unanswerable still has a Chinese-character slip (方法是).
- Not done: the live kv `notes` still holds the stale lines until the next reflection rewrites them.

## Revision 2026-12-02: slash commands
- `/schedule`, `/memory`, `/web`, `/wake`, `/files` (`src/slash.rs`) run existing tools for the invoking user via `Agent::slash_command`; same validation and notices, `created_by` is the invoker, notices do not reply to a message.
- `interaction_create` defers (ephemeral) and hands the request to `run_ticks` over an mpsc channel, so the agent keeps a single owner. Requests are served before ticks and while idle.
- Registered per guild on `ready` (instant, unlike global commands). `/wake` and `/files` default to Manage Server.
- Not exposed: read_*, send_message, add_reaction, ignore, done, update_notes, write_file, run_command.
- `/wake` is named for what `sleep` does (sets the next wake time); there is no "be quiet" command.

## Revision 2026-12-03: read_chat context limited by age
- `context` is now the newest 10 handled messages **and** at most 3 h old (`CONTEXT_MAX_AGE_MS` in `tools/read.rs`), so a stale topic is not read as the current one. Older talk stays reachable via `read_history`. Unread messages are not age-limited.

## Revision 2026-12-06: per-server log channel
`LOG_CHANNELS` (separate from `ALLOWED_CHANNELS`): `Agent::dispatch` posts every tick tool call
(`<#channel> \`tool\` args` + truncated JSON result, < 2000 chars) to the log channel whose guild
(kv `guild:<ch>`, resolved in `ready`) matches the tick channel's. Not recorded as bot messages,
so reflection and `context` never see them; DMs, reflection and slash commands are not logged.

## Revision 2026-12-06: no cross-server context
Background in the tick prompt and `read_channel` / `read_history` are limited to allowed
channels of the current channel's server (`Agent::same_server`, kv `guild:<ch>`). A DM, or a
channel whose guild is not resolved yet, shares with nothing but itself (fail closed). Before
this, every allowed channel's last 5 messages (other servers and DMs included) reached every
tick. Dry-run fixtures: `guild_id` now applies to all fixture channels; the xchan fixtures set it.

## Revision 2026-12-06: initial context in the log channel
`run_loop` posts each tick's system prompt and first user message to the server's log channel
as `context-<channel>-<now_ms>.md` (new `DiscordOut::send_file`), before the first LLM call.

## Revision 2026-12-06: chat in the turn message, read_chat optional
- `tick` and `scheduled_tick` run `read_chat` themselves before the loop (`Agent::initial_chat`) and put its JSON (`blocks`, `context`, `reactions_to_you`) in the turn message. Same side effects as the tool: marks read, sets `Turn.mentioned` / `Turn.request`. It is not recorded in `Outcome.calls`.
- The prompt no longer says "call `read_chat` first". The tool stays: the model calls it only when a tool result shows `new_unread` (the `send_message` stale guard still points there). Saves one LLM round trip per tick.

## Revision 2026-12-06: /notes
- `/notes` (Manage Server) shows the learned reflection notes (`kv.notes`). Handled in `Agent::slash_command` as `show_notes`, not an LLM tool: the model already sees the notes in its system prompt. Admin-only because the notes are global, learned from every server.

## Revision 2026-12-06: text attachments
- `to_msg` appends one `[attachment: name (content_type, size bytes) url]` line per attachment to the stored `content`; no schema change. The model reads text ones with `web_fetch`.
- `web_fetch` no longer rejects a non-text content-type outright: it accepts the body when it is valid UTF-8 without NUL (Discord serves many code/log files as `application/octet-stream`). Images stay unreadable (the model has no vision).

- **Memory:** a reflection pass that merges or prunes memories; per-user "forget everything about me" (needs a `subject_user_id` column); pin or last-used tracking; FTS5 trigram search once the 200-per-scope cap grows.
- **Sandbox:** hard workspace quota (ZFS dataset, needs root); systemd unit hardening for kiki itself (`ProtectSystem=strict`, `ReadWritePaths` = DB + workspace); a seccomp filter for the sandbox.
- **Always-on:** NixOS module + systemd unit, with the token via agenix. Today the bot is started from a shell and stops with it. Schedules do not fire while the process is down; each missed one fires once, late, on the next start (recurring ones then skip to their next future slot).
- **Schedules:** cron syntax / monthly; per-user DM reminders; a dry-run path that fires a stored schedule.
- **Git remote:** none yet; nothing has been pushed.
- **New tools:** answer questions about the bot's own DB/state.
- **Answer accuracy:** the 27B model still names nonexistent APIs. Options: a larger model for answers, a search tool, or a review step.
- **Reflection input:** `ignore` reasons only go to the log; storing them would give reflection more to work with.
- **Cross-channel:** a `crosspost` tool and per-channel summaries, once the prompts get too long.
- **Known limits:**
  - `context` order has second precision; bot messages carry the tick's start time.
  - A reaction that is removed and re-added after being seen does not wake the bot again.
  - Bot messages in `context` have no `reply_to`.
  - `cargo fmt` has never been applied. There is no rustfmt config, and the diff is large.
- **Previously deferred:** exposing the tools over MCP (rmcp stdio); image generation.

## Revision 2026-12-07: edit/delete own messages

- New tools `edit_message(channel_id, message_id, content)` and `delete_message(channel_id, message_id)`, placed after `add_reaction`. `DiscordOut` gained `edit` and `delete`.
- Code guards: current channel only (same `check_writable`/`check_channel` as `send_message`), and the message id must be a row in `bot_messages` whose `channel_id` is the current channel, otherwise "you can only edit/delete your own messages in this channel". Edit content must be non-empty and at most 2000 chars (no splitting). Neither uses the rate limiter.
- Both set `responded` (satisfies the mention/schedule guards' "reacted" check) but not `sent`. The store (`bot_messages` content / row) is updated only after Discord succeeded.
- The `read_chat` hint for ❌/👎 now says to correct with `edit_message`.
- Fixture `fixtures/dryrun-edit-own.json` (bot's wrong claim, user ❌ + objection) added; not yet run against the LLM.

## Revision 2026-12-07: send_message attachments

- `send_message` gets an optional `attach_path`, advertised only when the sandbox is on (`write::schemas(sandbox.is_some())`). Without a sandbox a call errors "the workspace is not enabled".
- kiki never opens workspace paths: the file is read with `cat` inside the sandbox (`rel_path` validation, read-only run). Output past `OUTPUT_BYTES` (64 KiB) is "file too large (max 64 KiB)". Text only (stdout `String`); binary attachments would need a bytes path.
- Sent with `DiscordOut::send_file(channel, content, basename, data)`. With an attachment the content must be at most 2000 chars (no split) and no embed; this is checked before the stale guard so a bad call does not burn the one stale refusal. Stale guard, rate limiter, `responded`/`sent` and `record_bot_message` apply unchanged (the stored text is the message content, not the file).
- Tests: schema gating and offline error paths are unit tests; the happy path is the `#[ignore]` `real_send_message_attaches_workspace_file` (needs bubblewrap). Fixture `fixtures/dryrun-attach.json` (workspace file, user asks for it); not run against the LLM.

## Revision 2026-12-07: polls

- `create_poll(channel_id, question, answers[2..=10], hours[1..=768], multi?)` in `write.rs`: current channel only, stale guard, rate limiter (one message), sets `responded` and `sent`, stores the question as the bot message content. Its description suggests `schedule` to announce the result at close.
- Limits checked in code: question 1-300 chars, answer 1-55 chars (Discord's limits; serenity 0.12.5 `CreatePoll` validates nothing and only clamps the duration to 768 h, rounded down to hours).
- `read_poll(channel_id, message_id)` in `read.rs` (same-server channels, like `read_channel`): question, `answers` with `votes`, `finalized`, `expires_at`. Votes are approximate until finalized (Discord). Errors if the message has no poll.
- `DiscordOut::send_poll` (`CreateMessage::poll`) and `DiscordOut::poll` (REST `ChannelId::message`, then `msg.poll`; results come from `poll.results`, `PollView` in `agent.rs`). The dry-run `LogOut` returns `None` for reads. Fixture `fixtures/dryrun-poll.json`, not yet run against the LLM.

## Revision 2026-12-07: threads

- `create_thread(channel_id, message_id, name, content)` in `write.rs`: current channel only and not itself a kiki thread ("already in a thread"), name 1-100 chars, stale guard, limiter. `DiscordOut::create_thread` (`ChannelId::create_thread_from_message`, default archive duration) returns the thread id; the thread is stored in table `threads(id, parent_id, created_at)`, then `content` is sent into it (split at 2000 chars, limiter per thread id, stored as bot messages of the thread). Sets `responded` and `sent`; returns `thread_id` and `message_ids`.
- Allowlist: `ALLOWED_CHANNELS` stays static. `Store::is_allowed(allowed, ch)` = allowlisted, or a thread whose parent is allowlisted; used by the gateway handler (`Handler::permits`: message, reaction, slash command, typing) and `Agent::check_channel` / `slash_command`. A thread id that kiki did not create is still refused (so a human-made thread is not followed).
- `Store::root_channel(ch)` (thread -> parent) is used for the guild lookup (`guild_of`, memory hint) and the bot display name (`bot_name:<parent>`), so a thread is in its parent's server for `read_channel`, background, log channel and server-scope memory.
- A tick inside a thread has the thread id as its current channel; send/edit/react work unchanged. Channel-scope memories and schedules are keyed by the thread id (separate from the parent's). Not covered: pending `sleep` wake times are only scanned for static allowed channels, so a thread's `sleep` does not wake it; the thread's own messages still do. No GUILDS intent is added, thread archive/unarchive events are not tracked (an archived thread is re-opened by Discord when someone posts).
- Needs the bot permissions Create Public Threads and Send Messages in Threads (README). Fixture `fixtures/dryrun-thread.json`, not yet run against the LLM.

## Revision 2026-12-23: LLM client from gotoku

- `src/llm.rs` is gone: `Message`, `ToolCall`, the `Llm` trait and `OpenAiLlm` come from [gotoku](https://github.com/SeitaHigashi/gotoku) (git dependency, pinned in `Cargo.lock`). kiki keeps its own loop, tools, store and memory. The rest of the move (loop, web) follows in separate changes.
- Used without gotoku's `memory` feature: its `rusqlite` version differs from kiki's, and only one crate may link `sqlite3`.
- Same request as before (`stream = false`, `reasoning_effort`, `tool_choice`). New behaviour of the client: HTTP 408/429/5xx and refused connections are retried up to 3 times, a leading `<think>` block is removed from the text, and the request timeout is 600 s instead of 300 s.

## Revision 2026-12-23: agent loop from gotoku

- `Agent::run_loop` now runs `gotoku::run`. kiki's tools, their schemas and guards, the prompts and the turn state are unchanged: each schema is registered as a gotoku tool that calls `Agent::dispatch`. The mention/research guard for a turn that ends without a tool call is `Hooks::refuse_end`.
- Settings that differ from gotoku's defaults: `coach` and `require_answer` are off (staying quiet is a valid turn; `Turn::refuse_end` decides when an answer is owed), and results are not clipped (`read_chat` marks messages as read, so a clip would lose them; the tools cap their own output).
- New behaviour from the loop: broken JSON arguments, near-miss tool names and calls written as text are repaired; arguments are checked against the schema before a tool runs (a missing required one is an error for the model, so `ignore` needs `reason` and `done` needs `idle_thought`); the third identical call in a row is not run.
- The log channel also shows calls the loop refused. Posts now go out together after each round of calls instead of after each call.

## Revision 2026-12-24: image attachments (LLM_VISION)

- With `LLM_VISION=1`, `Agent::user_message` adds an `image_url` part for each of the newest 4 `[attachment: ... (image/...) URL]` lines in the turn's initial context. The URL is passed as is (no download, no schema change); the provider fetches it. Context is at most 3 h old (plus unread), inside the Discord CDN signature lifetime (~24 h).
- Default off: the local bonsai model has no vision. Images read later with `read_chat` mid-turn stay text lines. Measured 2026-12-24 with `fixtures/dryrun-image.json` (a photo whose URL gives no hint) on OpenRouter: without `LLM_VISION` the bot says it cannot see the image (both models); with it, `meta/muse-ember-1.1:floor` names the black-backed jackal and `anthropic/claude-haiku-4.5` a coyote. The chat reaches the prompt as `read_chat`'s JSON (newlines escaped), so the URLs are scanned for, not read per line.

## Revision 2026-12-26: voice calls

- `/voice join` | `leave` (`src/voice.rs`): kiki joins the voice channel of a user in `VOICE_USERS` and talks. Off without `VOICE_USERS`: no command, no extra gateway intents (`GUILDS`, `GUILD_VOICE_STATES` are added only with voice), same prompts and tools as before. Broken voice settings turn only voice off.
- Pipeline: songbird 0.6.1 receives RTP (own Opus decoding per speaker, because songbird's decoder reads the DAVE tail) → utterance after 500 ms of quiet → STT → `Agent::voice_turn` → TTS per sentence → songbird queue. STT, LLM and TTS are OpenAI-compatible, OpenRouter by default.
- `voice_turn` is a turn of the agent loop with `Mode::Voice`: same store, memories, notes, tools and log channel, prompt rebuilt from the DB each time. It differs in the prompt (`prompts/voice.md`), the LLM (`VOICE_LLM_*`), the last 30 handled messages as context instead of 10, the end (plain text, no `done`), and the tools that make no sense out loud (`read_chat`, `add_reaction`, `create_thread`, `edit_message`, `delete_message`, `ignore`, `sleep`, `done`).
- The turn belongs to the text channel where `/voice join` was run. Words and replies are stored there as handled messages that start with `🔊 ` (`SPOKEN`) and have made-up ids; `read_chat` shows them as `spoken_in_voice_call` without an id. They do not count towards a reflection. Unread written messages stay with the ticks.
- Answers run beside `run_ticks`, not in its queue, on a second `Agent` over the same store: behind a text turn of 10 s or more a spoken answer would be useless. After each answer the tick loop is woken, because the call may have made a schedule.
- Words that arrive before the answer starts restart the round (gotoku `voice::Voice`); words during a tool join after its result.
- Ends on `/voice leave`, when the last listed user leaves the channel (asked over REST, no cache), or when the connection is gone (`DriverDisconnect`, also when kiki is moved).
- `gotoku` is pinned by `rev` and moves from `d3a377b` to the commit with the `voice` feature. All dry-run fixtures sent byte-identical requests to a scripted LLM before and after (2026-12-26).
- Not done: stopping the answer when someone speaks over it, end of turn by meaning instead of 500 ms, staying quiet when people talk to each other and not to kiki.

## Revision 2026-12-26: web_fetch from gotoku

- `web_fetch` now runs `gotoku::web::Web::fetch` (feature `web`), and the sandbox egress proxy uses gotoku's `is_public_ip`. The schema, the limits (4000 chars, 1 MB, 3 redirects, 15 s), the address check and the User-Agent are unchanged.
- `web_search` stays in kiki (Brave web search: title, url, description). gotoku's (Brave LLM Context passages) is not used.

## Revision 2026-12-26: shorter voice answers

- `prompts/voice.md` only: one sentence by default (two at most), no preamble or follow-up offers, silence for backchannels and talk that needs no answer. Content over two sentences goes into a file (`write_file`, then `send_message` with `attach_path`); without the workspace, into a message. Not measured on the voice LLM.

## Revision 2026-12-26: code mode (off by default)

- `CODE_MODE=1`: ticks and scheduled ticks use gotoku's code mode (`LoopConfig::code`). Direct tools: `run_code`, `ignore`, `done`. Everything else is a function inside `run_code`. Voice and reflection are unchanged.
- `read_chat` is not offered: messages that arrive during a turn are handed to the model before its next round (`Watch::late`). A post made while some are unseen is refused until they were handed over.
- Writes take no `channel_id` (always the turn's channel).
- One program may make 3 changes (memory, schedule, poll, thread, edit, delete, write_file), of which 1 deletion. Sends follow the existing 3 per 60 s.
- Not yet compared on the real LLM. Do that with all fixtures (`dryrun-code-reply` covers a long reply with a code block) with `CODE_MODE` 0 and 1; if broken JavaScript in sends is common, make `send_message` direct again.

## Revision 2026-12-26: code mode in voice calls

- `CODE_MODE=1` now covers voice turns too (Seita: code mode was meant for voice). Only `run_code` is direct there; the model's text outside it is spoken. Written messages that arrive during a call are still left to the ticks.
- Not tried in a real call.

## Revision 2026-12-26: voice turns in the log channel

A voice turn posted only its tool calls to the log channel, so a plain spoken answer left no trace.
After each answer it now posts what was heard and what kiki said (< 2000 chars), then the initial
context file, as ticks do. The process log (stderr) still has no spoken words.

## Revision 2026-12-26: waiting for the rest of a half-said sentence

Speech input can cut one sentence in two (500 ms of quiet ends an utterance). Voice turns now offer the LLM a
`wait` tool: kiki stays silent and the rest joins the same user message; after 2 s with nobody heard (and
nothing being transcribed) it answers what it has, without `wait`. Finished sentences take no extra time.
The call is removed from the reply in `agent/patience.rs`, so it says no filler and leaves no history, and
gotoku is unchanged. Not tried with a real model or call.

## Revision 2026-12-26: code mode does not wait for slow programs

- kiki has its own `run_code` on `gotoku::later` (moved from irori-agent, shared with it) instead of `LoopConfig::code`. After about 5 s the model gets `{status, id}`, can tell the person, and the result comes as a late result. The turn does not end while something is open.
- Calls that only read now run together. A direct call to a tool that lives in `run_code` is now "unknown tool".
- Voice: words spoken while the turn only waits for a late result are answered after it.
- Not tried on a real model or a real call.

## Revision 2026-12-26: speaking is a tool in calls

The voice LLM ran with `tool_choice` auto and its plain text was read out, so it said 「続きを待ちます」
instead of calling `wait`. As Seita asked, it now speaks only through `say` (like `send_message` in the
text side), stays quiet with `ignore` or `wait`, and voice turns send `tool_choice=required`.
`agent/patience.rs` turns `say`'s text into the reply's text once the call is complete (not while it streams:
Seita chose to try that first and accepts the slower answer), `say` ends the turn without another round, and
gotoku is unchanged. Not tried in a call.

## Revision 2026-12-26: programs return Promises instead of awaiting

Every example used `await`, so one slow call held back the quick ones. The `run_code` description and both code
prompts now show both forms side by side: return the Promise to only see a result (each arrives when it is ready,
irori-agent's wording), await it to use it in the code.
Checked by test with fake tools; not tried on a real model.

## Revision 2026-12-26: waiting is silent

Seita: say nothing while looking something up, unless it looks like minutes. Both code prompts say so, and the
spoken filler 「ちょっと調べるね。」 is gone. Not tried on a real model or call.

## Revision 2026-12-31: main and sub-threads

Asked by Seita, after irori-agent's Main and threads. `create_thread` is replaced by `start_thread(message_id, title, task)`,
`message_thread` and `read_thread`. All of it is in kiki: gotoku stays the agent loop (Seita).

- The task is stored as a `[from main]` message of the thread. A job (30 steps, must post) runs on its own agent,
  one at a time, next to the ticks; ticks leave a thread with a waiting or running job alone.
- When it ends, its posts are its report, and main gets it in a report turn that must post in the channel.
- "Heavy" is 4 or more web, file or command calls (`THREAD_HEAVY_AT`). A guideline: the prompt says so and the
  4th call's result carries one note; nothing is refused. Threads, DMs, voice calls and scheduled turns get neither.
- `sleep` inside a thread now wakes (`wake_times` covers kiki's threads).
- Not tried on the real LLM or live Discord: dry-run all fixtures and watch for threads started for light requests.

## Revision 2026-12-31: what Discord cannot show goes as an image

Seita saw a table arrive as raw `|` lines and asked for one feature covering anything Discord cannot express,
not only tables. `render.rs` renders SVG to PNG (resvg, no browser). Tables are converted by code; for other
things the model writes SVG in `send_message`'s `image_svg`. External `<image href>` is disabled so a drawing
cannot read host files. Not tried on live Discord or a real model.

## Revision 2026-12-31: model and effort per thread

Asked by Seita. `start_thread` and `message_thread` take an optional `effort` (none | low | medium | xhigh) and,
when `THREAD_MODELS` is set, a `model` from that list; main passes them only when someone asks. They are stored on
the thread and used by its job and by later ticks in it. Voice calls and the channel keep their own settings.
Switching models on llama-swap swaps them in and out of the one GPU. Not tried on the real LLM.

## Revision 2026-12-31: default effort of threads

Asked by Seita. `THREAD_REASONING_EFFORT` sets the effort of threads that were not asked for one (job and later
ticks), with the same model. It is sent as is, so a value the server rejects fails the job. The channel is unchanged.

## Revision 2026-12-31: Markdown documents as PDF

Asked by Seita, after the image feature. `send_message` takes `pdf_markdown` and attaches the rendered
document as `document.pdf`. `render/pdf.rs` parses Markdown (pulldown-cmark) into blocks, lays them out
on A4 pages (margins, headings, paragraphs, lists, quotes, code blocks, GFM tables whose header row
repeats on each page, rules, page numbers) and writes the PDF with krilla, which embeds subsetted fonts
from `KIKI_FONTS` (IPA Gothic and Noto Color Emoji, so text stays selectable and Japanese/emoji display
without the fonts installed). Bold is faked with a stroke; italic is upright (no italic face). Limits:
100 KiB input, 40 pages; attachments per message 10 files / 10 MiB. Checked by offline unit tests, a sample
rendered and inspected with poppler (`pdfinfo`, `pdftotext`, `pdffonts`, `pdftoppm`), and a dry-run fixture
(`dryrun-pdf`) against the real LLM, which called `send_message` with `pdf_markdown`. Not tried on live Discord.
Markdown nested deeper than 50 levels is refused (it would overflow the stack), and HTML other than
comments and `<br>` is printed as text.
