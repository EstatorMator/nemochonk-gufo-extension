{
  description = "Gufo 0.45.0 with the NemoChonk Nano LoRA replacement module";
  inputs.gufo.url = "github:gufo-org/gufo/3b440f2445c2901626220821dc0f0ebb7b6a52c1";
  inputs.nixpkgs.follows = "gufo/nixpkgs";
  outputs = { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      sdk = gufo.packages.${system}.release-sdk;
      # Gufo already includes a provider with this name. The normal
      # withExtensionModules helper does not request replacement.
      modules = pkgs.runCommand "nemochonk-nano-extensions" { } ''
        export HOME="$TMPDIR" GUFO_EXTENSIONS_DIR="$out"
        ${sdk}/bin/gufo extension install ${self} --replace-builtin --yes
        rm -f "$out/.lock"
        ${sdk}/bin/gufo extension list
      '';
    in {
      packages.${system}.default = pkgs.runCommand "gufo-nemochonk-lora" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        meta.mainProgram = "gufo";
        passthru = { inherit modules; };
      } ''
        mkdir -p "$out/bin"
        makeWrapper ${sdk}/bin/gufo "$out/bin/gufo" \
          --set-default GUFO_EXTENSIONS_DIR ${modules}
      '';
    };
}
