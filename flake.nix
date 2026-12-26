{
  description = "Local NPU translation backend (OpenVINO, Intel AI Boost)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    # uv2nix builds the server's Python environment from uv.lock (packages.default, which the
    # NixOS module runs), with the same versions `uv sync` puts in the dev shell's .venv.
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
    }:
    let
      inherit (nixpkgs) lib;
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      python = pkgs.python312;

      # OpenVINO >= 2026.0 loads the NPU compiler from its own libs dir; it is not in the pip wheel.
      npuCompiler = pkgs.stdenv.mkDerivation {
        pname = "intel-npu-compiler";
        version = "2026.38-rc1";
        src = pkgs.fetchurl {
          url = "https://github.com/openvinotoolkit/npu_compiler/releases/download/npu_ud_2026_38_rc1/l_vpux_compiler_l0_linux_ubuntu_24_04-7_10_0-Release_dyntbb_postcommit_cid_0b38f7d42113ff329ac2bdd33583d123de4ccf2f_260902_1709.tar.gz";
          hash = "sha256-hdAS06yitjDMNJcs5ABoBOs3e0PF6MNn6UpAjK7cvsM=";
        };
        sourceRoot = ".";
        nativeBuildInputs = [ pkgs.autoPatchelfHook ];
        buildInputs = with pkgs; [ stdenv.cc.cc.lib level-zero zlib zstd tbb_2022 ];
        installPhase = ''
          mkdir -p $out/lib
          cp cid/lib/*.so $out/lib/
        '';
      };

      runtimeLibs = with pkgs; [ stdenv.cc.cc.lib zlib ocl-icd tbb_2022 level-zero ];
      # For the dev shell and the package alike. The NPU user-mode driver and level-zero must match the
      # kernel firmware: use the system ones first.
      libraryPath = "/run/opengl-driver/lib:${lib.makeLibraryPath runtimeLibs}";

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

      # The wheels' native libraries are patched by autoPatchelf; these say where to find what the
      # OpenVINO wheels need, and put the NPU compiler next to OpenVINO's NPU plugin.
      openvinoLibs = final: "${final.openvino}/${python.sitePackages}/openvino/libs";
      overrides = final: prev: {
        openvino = prev.openvino.overrideAttrs (old: {
          buildInputs = (old.buildInputs or [ ]) ++ runtimeLibs;
          postInstall = (old.postInstall or "") + ''
            ln -s ${npuCompiler}/lib/*.so $out/${python.sitePackages}/openvino/libs/
          '';
        });
        openvino-tokenizers = prev.openvino-tokenizers.overrideAttrs (old: {
          buildInputs = (old.buildInputs or [ ]) ++ runtimeLibs;
          preFixup = (old.preFixup or "") + ''
            addAutoPatchelfSearchPath ${openvinoLibs final}
          '';
        });
        openvino-genai = prev.openvino-genai.overrideAttrs (old: {
          buildInputs = (old.buildInputs or [ ]) ++ runtimeLibs;
          preFixup = (old.preFixup or "") + ''
            addAutoPatchelfSearchPath ${openvinoLibs final}
          '';
        });
      };

      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope (
        lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          overrides
        ]
      );

      # Only what serving needs: no dev or convert (torch) groups.
      venv = pythonSet.mkVirtualEnv "npu-translator-env" workspace.deps.default;

      # The server from the store. Its converted model and compile cache stay in a checkout:
      # NPU_TRANSLATOR_HOME (default: the current directory) names it.
      npuTranslator =
        pkgs.runCommand "npu-translator-${pythonSet.npu-translator.version}"
          {
            nativeBuildInputs = [ pkgs.makeWrapper ];
            meta.mainProgram = "npu-translator";
          }
          ''
            makeWrapper ${venv}/bin/npu-translator $out/bin/npu-translator \
              --prefix LD_LIBRARY_PATH : ${libraryPath} \
              --run 'export NPU_TRANSLATOR_HOME="''${NPU_TRANSLATOR_HOME:-$PWD}"' \
              --run 'export HF_HOME="''${HF_HOME:-$NPU_TRANSLATOR_HOME/.cache/hf}"'
          '';
    in
    {
      # The server as a systemd user service (see nix/module.nix), running packages.default.
      nixosModules.default =
        { lib, pkgs, ... }:
        {
          imports = [ ./nix/module.nix ];
          services.npu-translator.package =
            lib.mkDefault
              self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        };

      packages.${system} = {
        default = npuTranslator;
        npu-compiler = npuCompiler;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.uv pkgs.git pkgs.curl pkgs.jq ];
        shellHook = ''
          export LD_LIBRARY_PATH="${libraryPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export UV_PYTHON="${python}/bin/python3.12"
          export UV_PYTHON_DOWNLOADS=never
          export HF_HOME="$PWD/.cache/hf"
          # Expose the NPU compiler next to the OpenVINO NPU plugin (refreshed on every shell entry).
          for d in .venv/lib/python3.12/site-packages/openvino/libs; do
            [ -d "$d" ] && ln -sf ${npuCompiler}/lib/*.so "$d"/
          done
        '';
      };
    };
}
