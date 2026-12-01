# discord-agent

A Discord agent that behaves like Meta's Muse. It does not answer every message. On each
turn the local LLM reads the chat through a tool (`read_chat`) and decides whether to
reply, react, or stay quiet. It speaks with Discord's own features: replies, code blocks,
embeds and reactions. Written in Rust and backed by a local OpenAI-compatible LLM.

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
   - `DB_PATH`: the SQLite file, created if missing.
3. **Get a dev shell.** `nix develop`, or run `direnv allow` once. Requires that `.env` exists.

## Run

```sh
nix develop -c cargo build --release
set -a; . ./.env; set +a
D=~/share/out/discord-agent/$(date +%Y%m%d-%H%M%S)-live; mkdir -p "$D"
NO_COLOR=1 RUST_LOG=info,serenity=warn ./target/release/discord-agent > "$D/bot.log" 2>&1
```

- The log line `connected to Discord user=<name>` means it is online.
- Each turn logs one `tool call tool=… args=… result=…` line per call, then `tick finished`.
- `mention guard` in the log means the bot tried to end a turn without answering a
  mention and was sent back once.
- No systemd unit or NixOS module yet; see the backlog in `docs/PLAN.md`. A bot started
  from a shell stops when that shell or session ends.

## Dry run (real LLM, no Discord)

```sh
./target/release/discord-agent --dry-run fixtures/dryrun-mention.json
```

This seeds the messages from the fixture, runs one turn against the configured LLM, and
prints the tool calls. Nothing is sent to Discord. There is one fixture per behaviour:
mention, celebration, smalltalk, burst, followup, xchan-isolation, xchan-reference,
reaction-question, mention-bare and mention-unanswerable. After changing the prompt or a
tool, run all of them and keep the outputs in `~/share/out/discord-agent/<timestamp>/`.

## Test

```sh
nix develop -c cargo test                          # offline unit tests
nix develop -c cargo clippy --all-targets -- -D warnings
nix flake check                                    # sandboxed build + tests
```

## Inspect the DB

```sh
nix develop -c sqlite3 -readonly discord-agent.db \
  "SELECT author, read, content FROM messages ORDER BY created_at DESC LIMIT 10;"
```

The tables are `messages`, `reactions`, `pending_reactions`, `bot_messages` and `kv`.
`kv` holds the learned `notes` and the per-channel `next_wake_at:<ch>`.
