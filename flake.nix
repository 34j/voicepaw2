{
  description = "voicepaw2 — NixOS CUDA development environment for uv + PyTorch";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      runtimeLibs = with pkgs; [
        stdenv.cc.cc.lib
        zlib
        libsndfile
        libGL
        glib
        libffi
        openssl
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "voicepaw2-cuda";

        packages = with pkgs; [
          python313
          uv
          ffmpeg
          git
          pkg-config
        ];

        LD_LIBRARY_PATH = pkgs.lib.concatStringsSep ":" [
          "/run/opengl-driver/lib"
          "/run/opengl-driver-32/lib"
          (pkgs.lib.makeLibraryPath runtimeLibs)
        ];

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib:${pkgs.lib.makeLibraryPath runtimeLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export UV_PYTHON_PREFERENCE="only-system"
          export UV_PYTHON="${pkgs.python313}/bin/python"
        '';
      };
    };
}
