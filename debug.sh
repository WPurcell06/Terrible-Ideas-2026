#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/private/tmp/vd-module-cache}"
export VD_WIDTH="${VD_WIDTH:-7680}"
export VD_HEIGHT="${VD_HEIGHT:-4320}"

swiftc vd_helper.swift VDPrivateBridge.m -import-objc-header VDPrivateBridge.h -o vd_helper -framework AppKit -framework CoreGraphics

helper_log="$(mktemp -t vd_helper.XXXXXX.log)"
./vd_helper "$VD_WIDTH" "$VD_HEIGHT" >"$helper_log" 2>vd_helper.err &
helper_pid=$!

cleanup() {
  if kill -0 "$helper_pid" 2>/dev/null; then
    kill "$helper_pid" 2>/dev/null || true
    wait "$helper_pid" 2>/dev/null || true
  fi
  rm -f "$helper_log"
}
trap cleanup EXIT INT TERM

sleep 2
echo "vd_helper stdout:"
cat "$helper_log"
echo
echo "vd_helper.err:"
cat vd_helper.err
