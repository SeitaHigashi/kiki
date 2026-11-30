# discord-agent

Muse-style autonomous Discord agent in Rust. It does not auto-reply: each tick the
LLM calls `read_chat` and decides to reply / react / ignore / sleep via tools.
Design and TDD order: see `docs/PLAN.md`.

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

## LLM
- Local llama-swap, OpenAI-compatible: `http://127.0.0.1:8888/v1`.
- Model `ternary-bonsai-2.5-27b`, send `reasoning_effort: "none"`.
- Measured 2026-11-30: tool calling works (celebration message -> `add_reaction(🎉)`,
  ~3 s, 406 prompt tokens, ~27 tok/s).
- Dry run (real LLM, no Discord): `cargo run -- --dry-run fixtures/dryrun-<case>.json`
  prints the tool calls of one tick.
