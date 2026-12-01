{
  description = "discord-agent - Muse-style autonomous Discord agent on a local OpenAI-compatible LLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; overlays = [ (import rust-overlay) ]; };
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [ "rust-src" "rust-analyzer" "clippy" "rustfmt" ];
        };
      in
      {
        # Unit tests are offline (fakes + in-memory SQLite), so the sandboxed build runs them.
        packages.default = pkgs.rustPlatform.buildRustPackage {
          pname = "discord-agent";
          version = "0.1.0";
          src = ./.;
          # cargoHash (fetchCargoVendor) instead of cargoLock.lockFile: importCargoLock
          # fetches crates one by one and has hit sporadic crates.io 403s (see shirube).
          cargoHash = "sha256-UGmDPzkNgyJKCqovQhfVrdg07ljTLAfuWUe0mzDryEE=";
          doCheck = true;
          # nixpkgs' cargoSetupHook exports LIBSQLITE3_SYS_USE_PKG_CONFIG=1, which overrides
          # rusqlite's `bundled` feature and links a system libsqlite3 we don't provide.
          dontCargoUseSystemLibs = true;
          meta.mainProgram = "discord-agent";
        };

        # `nix flake check` = build + tests.
        checks.default = self.packages.${system}.default;

        devShells.default = pkgs.mkShell {
          packages = [
            rustToolchain
            pkgs.cargo-watch # TDD loop: cargo watch -x test
            pkgs.cargo-nextest
            pkgs.sqlite # inspect the agent DB by hand
          ];
        };
      });
}
