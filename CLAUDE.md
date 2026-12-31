# kiki (聴)

Muse-style autonomous Discord agent in Rust. It does not auto-reply: each tick the
LLM calls `read_chat` and decides to reply / react / ignore / sleep via tools.
Spec, history and backlog: `docs/PLAN.md`. Setup/operation: `README.md`.

## Environment
- Dev shell: `nix develop` (or `direnv allow` once). TDD loop: `cargo watch -x test`.
- `nix build` runs the unit tests (`doCheck = true`); `nix flake check` = build + tests.
  All unit tests must stay offline (fakes + `:memory:` SQLite) or the sandbox breaks.
- **When `Cargo.lock` changes, `cargoHash` in `flake.nix` goes stale.** Set it to
  `pkgs.lib.fakeHash`, run `nix build`, paste the `got:` hash.
- New files must be `git add`ed before any `nix` command sees them.
- `dontCargoUseSystemLibs = true` in `flake.nix` is load-bearing: nixpkgs' cargo hook
  otherwise forces `LIBSQLITE3_SYS_USE_PKG_CONFIG=1`, ignoring rusqlite `bundled` (link fails).
- Package builds with nixpkgs' rustc (1.99 as of 2026-11-30); the dev shell uses
  rust-overlay stable (1.100). Don't rely on features newer than nixpkgs' rustc.

- `gotoku` is pinned by `rev` in `Cargo.toml`; changing it changes `Cargo.lock`, so `cargoHash` too.
- Voice (`songbird`) needs libopus and pkg-config, in the package and in the dev shell.

## Code layout
- `src/voice.rs`, `src/voice/audio.rs`: voice calls (Discord and audio only). An answer is `Agent::voice_turn`,
  a turn with `Mode::Voice` and `prompts/voice.md`; joining words to a running turn, cutting sentences and
  the speech API client are gotoku's `voice` and `speech`.
- `src/render.rs`: Markdown tables and `image_svg` to PNG (resvg); `src/render/pdf.rs`: `pdf_markdown` to A4 PDF (krilla, embedded subset fonts); fonts from `KIKI_FONTS`.
- Tools: one group per file in `src/agent/tools/` (`read`, `write`, `schedule`, `control`),
  schema + handler together. The order the LLM sees is set in `tools/mod.rs::tool_schemas`.

## LLM
- Local llama-swap, OpenAI-compatible: `http://127.0.0.1:8888/v1`.
- Model `ternary-bonsai-2.5-27b` (alias `chat`; `.env` uses `LLM_MODEL=chat`).
- `LLM_REASONING_EFFORT` (default `none`) is sent as `reasoning_effort`. The model's
  template accepts `none | low | medium | xhigh`; `high` returns HTTP 500. Omitting it
  means `xhigh` (thinking on).
- Live bot runs with `low` since 2026-12-01. Measured that day on all 10 fixtures
  (one run each): identical decisions for none and low, avg tick 8.9 s vs 16.7 s;
  both still make occasional factual slips (e.g. nonexistent Rust APIs).
- `LLM_TOOL_CHOICE` (default `required`, `auto` to disable) is sent as `tool_choice`. Measured
  2026-12-01 on all fixtures (one run each, effort low): same decisions as `auto`, no lost replies.
  A 2-tool toy prompt with `required` put the reply in `content` and only called `done`, so
  re-check fixtures after changing tools.
- Measured 2026-11-30: tool calling works (celebration message -> `add_reaction(🎉)`,
  ~3 s, 406 prompt tokens, ~27 tok/s).
- Dry run (real LLM, no Discord): `cargo run -- --dry-run fixtures/dryrun-<case>.json`
  prints the tool calls of one tick. Re-run all fixtures after any prompt/tool change
  and write outputs to `~/share/out/kiki/<YYYYMMDD-HHMMSS>/<case>.out`.

## Docs
- `prompts/system.md` is 787 tokens (measured 2026-12-02); keep it short: prefer code guards and tool descriptions over new prompt rules.
- `README.md`: setup and operation. `docs/PLAN.md`: current spec summary at the top,
  revision history, backlog at the end. Append a revision note when behaviour changes.
