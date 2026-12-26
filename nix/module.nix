# NixOS module: the translation server as a systemd user service on localhost:11434.
#
# It runs the flake's package (the server and its Python environment, built from uv.lock), so the
# system pins it, garbage collection keeps it, and a switch that changes it restarts the service.
# The converted model and the compile cache stay in a checkout of this repository (`directory`);
# see the README for the one-time model conversion. Started at login, restarted on failure. The
# server frees the model after `idleUnloadSeconds` idle and reloads it in ~2 s.
#
# Code changes reach the service through the flake input: push, update the input, switch. To try
# local changes first, stop the service and use `./run.sh` in the checkout.
{
  config,
  lib,
  ...
}:

let
  cfg = config.services.npu-translator;
in
{
  options.services.npu-translator = {
    enable = lib.mkEnableOption "the NPU translation server as a user service";

    user = lib.mkOption {
      type = lib.types.str;
      example = "alice";
      description = "User account that runs the server (the service only starts for this user).";
    };

    directory = lib.mkOption {
      type = lib.types.str;
      default = "${config.users.users.${cfg.user}.home}/local-llm-npu-translator";
      defaultText = lib.literalExpression ''"''${config.users.users.''${user}.home}/local-llm-npu-translator"'';
      description = "Checkout of this repository, with the converted model (models/) and the compile cache (.cache/).";
    };

    package = lib.mkOption {
      type = lib.types.package;
      defaultText = lib.literalExpression "local-llm-npu-translator.packages.\${system}.default";
      description = "The server to run (the flake's module sets its own package).";
    };

    devices = lib.mkOption {
      type = lib.types.enum [
        "npu"
        "all"
      ];
      default = "npu";
      description = ''
        Devices the server may use. `npu`: the NPU only. `all`: NPU, GPU and CPU are served; a
        plain model name still runs on the NPU, and clients pick the others with names like
        `translategemma:4b@GPU`. Replicas load on first use and cost RAM only while loaded.
      '';
    };

    idleUnloadSeconds = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 300;
      description = "Free the model's memory after this many idle seconds; 0 keeps it loaded.";
    };
  };

  config = lib.mkIf cfg.enable {
    systemd.user.services.npu-translator = {
      description = "TranslateGemma on the NPU, Ollama-compatible API on localhost:11434";
      wantedBy = [ "default.target" ];
      unitConfig.ConditionUser = cfg.user;

      # Models and caches are found in the checkout (the package's own code is in the store).
      environment = {
        NPU_TRANSLATOR_HOME = cfg.directory;
        HF_HOME = "${cfg.directory}/.cache/hf";
      };

      serviceConfig = {
        WorkingDirectory = cfg.directory;
        ExecStart = lib.escapeShellArgs (
          [
            (lib.getExe cfg.package)
            "--idle-unload"
            (toString cfg.idleUnloadSeconds)
          ]
          ++ (
            if cfg.devices == "all" then
              [
                "--device"
                "NPU,GPU,CPU"
                "--default-device"
                "NPU"
              ]
            else
              [
                "--device"
                "NPU"
              ]
          )
        );
        # Never swap the model's memory out: weights read from disk make every token far slower.
        MemorySwapMax = 0;
        Restart = "on-failure";
        RestartSec = 5;
      };
    };
  };
}
