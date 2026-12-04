#!/usr/bin/env bash
# Reconstruct the historical H100 layout only for the command being replayed.
set -euo pipefail
if (($# == 0)); then
    echo "Usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi
platform=$(cd "$(dirname "$0")" && pwd -P)
flags=(--mount --propagation private)
if ((EUID != 0)); then flags+=(--user --map-root-user); fi

exec unshare "${flags[@]}" bash -c '
    set -euo pipefail
    platform=$1
    shift
    checkout=$(dirname "$platform")
    scratch=$(mktemp -d)
    cleanup() {
        umount -l "$scratch" 2>/dev/null || true
        rmdir "$scratch"
    }
    trap cleanup EXIT
    mount -t tmpfs tmpfs "$scratch"
    view=$scratch/historical
    mkdir "$view"
    bind_item() {
        if [[ -d "$1" ]]; then
            mkdir "$2"
            mount --bind "$1" "$2"
        else
            touch "$2"
            mount --bind "$1" "$2"
        fi
    }

    # A bound results directory still routes new measurements to the real archive.
    shopt -s dotglob nullglob
    for item in "$platform"/*; do
        archive=$item/tmp
        target=$view/${item##*/}
        if [[ ! -f "$archive/representative.md.in" ]]; then
            bind_item "$item" "$target"
            continue
        fi
        mkdir "$target"
        for src in "$archive"/{scripts,manifests,history}/* "$archive"/*; do
            [[ -e "$src" ]] || continue
            case "$src" in
                "$archive"/scripts|"$archive"/manifests|"$archive"/history|"$archive"/representative.md.in|"$archive"/.original-docs|"$archive"/__pycache__) continue ;;
            esac
            dest=$target/${src##*/}
            [[ -e "$dest" ]] || bind_item "$src" "$dest"
        done
        if [[ -d "$archive/.original-docs" ]]; then
            while IFS= read -r -d "" doc; do
                mount --bind "$doc" "$target/${doc#"$archive/.original-docs/"}"
            done < <(find "$archive/.original-docs" -type f -print0)
        fi
    done
    mkdir "$view/layer_norm/backward_dx"
    mount --rbind "$view/layer_norm_backward_dx" "$view/layer_norm/backward_dx"

    # Preserve access to the physical layout and repository metadata in this view.
    bind_item "$platform/all_report_h100.md" "$view/all_report.md"
    for item in "$checkout"/*; do
        dest=$view/${item##*/}
        [[ -e "$dest" ]] || bind_item "$item" "$dest"
    done
    # A command may use either checkout-relative or frozen absolute paths.
    legacy=/root/ops-ttir-dev
    mount --rbind "$view" "$checkout"
    if [[ "$checkout" != "$legacy" && -d "$legacy" ]]; then
        mount --rbind "$view" "$legacy"
        cd "$legacy"
    else
        cd "$checkout"
    fi
    export GIT_DISCOVERY_ACROSS_FILESYSTEM=1
    "$@"
' replay "$platform" "$@"
