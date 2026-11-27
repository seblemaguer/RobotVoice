#!/usr/bin/env bash
# Downloads the free plugins VoiceDesigner uses, and installs their Linux x86_64 VST3 bundles in VSTs/
# (or in the folder given as argument). A bundle already there is kept: delete it to reinstall or upgrade.
#
# Not included:
# - the Auburn Sounds plugins (Graillon 3, Lens, Selene), whose free editions are downloaded from
#   https://www.auburnsounds.com, then their .vst3 folder copied in VSTs/;
# - Surge XT Effects and Airwindows Consolidated: their parameters are generic slots named after the effect active when
#   they are loaded, and the effect can't be chosen reliably through a parameter, so this host can't drive them.
#
# Needs curl, tar, unzip and 7z (p7zip).
set -euo pipefail

DEST="$(realpath -m "${1:-VSTs}")"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$DEST"

LSP_VERSION=1.2.37
DRAGONFLY_VERSION=3.2.10
TAL_VOCODER_VERSION=2.2.1

for tool in curl tar unzip 7z; do
    command -v "$tool" >/dev/null || { echo "Missing $tool, install it first" >&2; exit 1; }
done

download() {
    echo "Downloading $1"
    curl -fsSL --retry 3 -o "$2" "$1"
}

# Copies the .vst3 bundles found in $1 to the destination, only those named $2 if given
install_bundles() {
    local found=0
    while IFS= read -r -d '' bundle; do
        local name
        name="$(basename "$bundle")"
        [ -n "${2:-}" ] && [ "$name" != "$2" ] && continue
        found=1
        if [ -e "$DEST/$name" ]; then
            echo "  $name is already installed"
        else
            cp -r "$bundle" "$DEST/"
            echo "  installed $name"
        fi
    done < <(find "$1" -type d -name '*.vst3' -prune -print0)
    [ "$found" = 1 ] || { echo "  no VST3 bundle ${2:-} found in the archive" >&2; return 1; }
}

echo "== LSP Plugins $LSP_VERSION (equalizers, de-essers, dynamics...), the ones to load are listed in the configuration"
download "https://github.com/lsp-plugins/lsp-plugins/releases/download/$LSP_VERSION/lsp-plugins-$LSP_VERSION-Linux-x86_64.7z" "$WORK/lsp.7z"
7z x -y -o"$WORK/lsp" "$WORK/lsp.7z" >/dev/null
install_bundles "$WORK/lsp"

echo "== Dragonfly Reverb $DRAGONFLY_VERSION (hall, room, plate, early reflections)"
download "https://github.com/michaelwillis/dragonfly-reverb/releases/download/$DRAGONFLY_VERSION/dragonfly-reverb-$DRAGONFLY_VERSION-linux-x86_64.tar.xz" "$WORK/dragonfly.tar.xz"
mkdir "$WORK/dragonfly" && tar -xJf "$WORK/dragonfly.tar.xz" -C "$WORK/dragonfly"
install_bundles "$WORK/dragonfly"

echo "== TAL-Vocoder-2 $TAL_VOCODER_VERSION"
download "https://tal-software.com/downloads/plugins/Tal-Vocoder-2_64_linux-$TAL_VOCODER_VERSION.zip" "$WORK/tal.zip"
unzip -q "$WORK/tal.zip" -d "$WORK/tal"
install_bundles "$WORK/tal"

echo "Done: restart the backend to discover the new plugins."
