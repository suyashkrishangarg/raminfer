#!/bin/sh
# raminfer installer for Linux (x86-64). No root needed.
#
#   curl -fsSL https://github.com/suyashkrishangarg/raminfer/releases/latest/download/install.sh | sh
#
# Options (after `sh -s --` when piped):
#   --dir DIR         where to install   [RAMINFER_DIR]     default: ~/.local/share/raminfer
#   --bin DIR         where the `raminfer` command is linked [RAMINFER_BIN]  default: ~/.local/bin
#   --models DIR      where models go    [RAMINFER_MODELS]  default: <dir>/models
#   --version vX.Y.Z  a specific release [RAMINFER_VERSION] default: the latest
#   --source DIR|URL  take the files from here instead of GitHub
#   --no-path         do not touch the shell profile
#   --uninstall       remove the program; downloaded models are kept
set -eu

die() { echo "raminfer install: $*" >&2; exit 1; }

# Everything runs from main(), so a download cut off half way executes nothing.
main() {
    repo=https://github.com/suyashkrishangarg/raminfer/releases
    tarball=raminfer-linux-x64.tar.gz
    dir=${RAMINFER_DIR:-} bin=${RAMINFER_BIN:-} models=${RAMINFER_MODELS:-} version=${RAMINFER_VERSION:-}
    src='' path=1 uninstall=0
    while [ $# -gt 0 ]; do
        case $1 in
            --dir|--bin|--models|--version|--source) [ $# -ge 2 ] || die "$1 needs a value" ;;
        esac
        case $1 in
            --dir) dir=$2; shift ;;
            --bin) bin=$2; shift ;;
            --models) models=$2; shift ;;
            --version) version=$2; shift ;;
            --source) src=$2; shift ;;
            --no-path) path=0 ;;
            --uninstall) uninstall=1 ;;
            *) die "unknown option $1" ;;
        esac
        shift
    done
    [ -n "$dir" ] || dir=$HOME/.local/share/raminfer
    [ -n "$bin" ] || bin=$HOME/.local/bin
    case $dir in /*) ;; *) dir=$PWD/$dir ;; esac
    case $bin in /*) ;; *) bin=$PWD/$bin ;; esac
    case $models in ''|/*) ;; *) models=$PWD/$models ;; esac

    if [ "$uninstall" = 1 ]; then
        [ -f "$dir/raminfer" ] || die "raminfer is not installed in $dir"
        rm -f "$dir/raminfer" "$dir/README-FIRST.txt" "$dir/THIRD_PARTY_NOTICES.md" "$dir/models-folder.txt"
        if [ "$(readlink "$bin/raminfer" 2>/dev/null || true)" = "$dir/raminfer" ]; then rm -f "$bin/raminfer"; fi
        rmdir "$dir" 2>/dev/null || echo "Kept your models and saved files in $dir (delete the folder to remove them too)."
        echo "raminfer was removed."
        return
    fi

    [ "$(uname -s)" = Linux ] || die "this installer is for Linux; on Windows use install.ps1"
    case $(uname -m) in x86_64|amd64) ;; *) die "raminfer needs an x86-64 processor (this is $(uname -m))" ;; esac
    if [ -r /proc/cpuinfo ] && ! grep -qw avx2 /proc/cpuinfo; then die "raminfer needs a processor with AVX2 (2013 or later)"; fi
    command -v sha256sum >/dev/null || die "sha256sum is needed"

    if [ -z "$src" ]; then
        if [ -n "$version" ]; then
            case $version in v*) ;; *) version=v$version ;; esac
            src=$repo/download/$version
        else
            src=$repo/latest/download
        fi
    fi
    fetch() {
        case $src in
            http://*|https://*)
                if command -v curl >/dev/null; then curl -fL --retry 3 -sS -o "$2" "$src/$1"
                elif command -v wget >/dev/null; then wget -q -O "$2" "$src/$1"
                else die "curl or wget is needed"; fi ;;
            *) cp "$src/$1" "$2" ;;
        esac || die "could not get $1 from $src"
    }

    mkdir -p "$dir" "$bin"
    tmp=$(mktemp -d "$dir/.install-XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    echo "Getting raminfer from $src ..."
    fetch SHA256SUMS "$tmp/SHA256SUMS"
    fetch "$tarball" "$tmp/$tarball"
    want=$(awk -v f="$tarball" '{ sub(/^\*/, "", $2); sub(/\r$/, "", $2) } $2 == f { print $1 }' "$tmp/SHA256SUMS")
    [ -n "$want" ] || die "SHA256SUMS has no entry for $tarball. Nothing was installed."
    got=$(sha256sum "$tmp/$tarball" | cut -d' ' -f1)
    [ "$got" = "$want" ] || die "the download is damaged or was changed (SHA-256 is $got, expected $want). Nothing was installed."

    tar -xzf "$tmp/$tarball" -C "$tmp"
    chmod +x "$tmp/raminfer/raminfer"
    "$tmp/raminfer/raminfer" help >/dev/null || die "the new program does not start on this computer. Nothing was changed."
    mv -f "$tmp/raminfer/raminfer" "$dir/raminfer" # a rename: safe even while the old one runs
    cp "$tmp/raminfer/README-FIRST.txt" "$tmp/raminfer/THIRD_PARTY_NOTICES.md" "$dir/"
    # raminfer reads this file: with it, models go to one fixed folder whatever folder a command is run in.
    if [ -n "$models" ] || [ ! -f "$dir/models-folder.txt" ]; then printf '%s\n' "${models:-models}" > "$dir/models-folder.txt"; fi
    ln -sfn "$dir/raminfer" "$bin/raminfer"

    echo
    echo "raminfer is installed in $dir"
    case ":$PATH:" in
        *":$bin:"*) ;;
        *)
            if [ "$path" = 1 ] && [ "$bin" = "$HOME/.local/bin" ]; then
                profile=$HOME/.profile
                case ${SHELL:-} in */zsh) profile=$HOME/.zshrc ;; */bash) profile=$HOME/.bashrc ;; esac
                # shellcheck disable=SC2016  # $HOME and $PATH are meant to be expanded by the profile
                line='export PATH="$HOME/.local/bin:$PATH" # raminfer'
                grep -qsF "$line" "$profile" || printf '\n%s\n' "$line" >> "$profile"
                echo "Open a new terminal first ($bin was added to PATH in $profile)."
            else
                echo "Add $bin to your PATH to use the short command."
            fi ;;
    esac
    echo "  raminfer chat    chat here (offers to download a model the first time)"
    echo "  raminfer web     chat in your browser"
}

main "$@"
