{
  description = "kiki (聴) - Muse-style autonomous Discord agent on a local OpenAI-compatible LLM";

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
        # Sandbox (src/agent/tools/sandbox.rs): the only programs the workspace tools can run,
        # and their closure, the only host paths bound into the bubblewrap sandbox.
        # socat: loopback forwarder to the egress proxy socket; cacert: TLS through that proxy.
        sandboxTools = pkgs.buildEnv {
          name = "kiki-sandbox-tools";
          paths = with pkgs; [ busybox ripgrep jq python3 curl socat cacert ];
        };
        sandboxEnv = {
          # fonts of the images kiki draws (src/render.rs): Japanese text, then emoji
          KIKI_FONTS = "${pkgs.ipafont}/share/fonts/truetype/ipag.ttf:${pkgs.noto-fonts-color-emoji}/share/fonts/noto/NotoColorEmoji.ttf";
          KIKI_BWRAP = "${pkgs.bubblewrap}/bin/bwrap";
          KIKI_SANDBOX_TOOLS = "${sandboxTools}";
          KIKI_SANDBOX_CLOSURE = "${pkgs.closureInfo { rootPaths = [ sandboxTools ]; }}/store-paths";
        };
      in
      {
        # Unit tests are offline (fakes + in-memory SQLite), so the sandboxed build runs them.
        packages.default = pkgs.rustPlatform.buildRustPackage ({
          pname = "kiki";
          version = "0.1.0";
          src = ./.;
          # cargoHash (fetchCargoVendor) instead of cargoLock.lockFile: importCargoLock
          # fetches crates one by one and has hit sporadic crates.io 403s (see shirube).
          cargoHash = "sha256-HS6lXu6QPkRZFgqYKYCQJGuvBW3cYZCS9e/9SfJcSPg=";
          doCheck = true;
          # nixpkgs' cargoSetupHook exports LIBSQLITE3_SYS_USE_PKG_CONFIG=1, which overrides
          # rusqlite's `bundled` feature and links a system libsqlite3 we don't provide.
          dontCargoUseSystemLibs = true;
          # voice calls: the opus crate links the system libopus it finds with pkg-config
          nativeBuildInputs = [ pkgs.pkg-config ];
          buildInputs = [ pkgs.libopus ];
          meta.mainProgram = "kiki";
          # Baked in via option_env!; the store paths stay in the runtime closure.
        } // sandboxEnv);

        # `nix flake check` = build + tests.
        checks.default = self.packages.${system}.default;

        devShells.default = pkgs.mkShell (sandboxEnv // {
          packages = [
            rustToolchain
            pkgs.cargo-watch # TDD loop: cargo watch -x test
            pkgs.cargo-nextest
            pkgs.sqlite # inspect the agent DB by hand
            pkgs.pkg-config
            pkgs.libopus
          ];
        });
      });
}
