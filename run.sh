#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/private/tmp/vd-module-cache}"
export VD_WIDTH="${VD_WIDTH:-7680}"
export VD_HEIGHT="${VD_HEIGHT:-4320}"
export VIEWPORT_WIDTH="${VIEWPORT_WIDTH:-1920}"
export VIEWPORT_HEIGHT="${VIEWPORT_HEIGHT:-1080}"
export ZOOM_SCREEN_FRACTION="${ZOOM_SCREEN_FRACTION:-0.62}"
export OVERVIEW_SCREEN_FRACTION="${OVERVIEW_SCREEN_FRACTION:-0.28}"

swiftc vd_helper.swift VDPrivateBridge.m -import-objc-header VDPrivateBridge.h -o vd_helper -framework AppKit -framework CoreGraphics
swiftc viewer.swift -o viewer -framework AppKit -framework ScreenCaptureKit -framework CoreMedia -framework CoreImage -framework CoreGraphics -framework AVFoundation -framework Vision

helper_log="$(mktemp -t vd_helper.XXXXXX.log)"
echo "creating virtual display ${VD_WIDTH}x${VD_HEIGHT}; zoom viewport is ${VIEWPORT_WIDTH}x${VIEWPORT_HEIGHT}"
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

display_id=""
for _ in {1..80}; do
  if ! kill -0 "$helper_pid" 2>/dev/null; then
    echo "vd_helper exited early:" >&2
    cat vd_helper.err >&2 || true
    exit 1
  fi

  if [[ -s "$helper_log" ]]; then
    display_id="$(head -n 1 "$helper_log" | tr -dc '0-9')"
    if [[ -n "$display_id" ]]; then
      break
    fi
  fi
  sleep 0.1
done

if [[ -z "$display_id" ]]; then
  echo "Timed out waiting for vd_helper to print a displayID." >&2
  cat vd_helper.err >&2 || true
  exit 1
fi

echo "virtual display id: $display_id"
echo "vd_helper diagnostics:"
cat vd_helper.err >&2 || true
./viewer "$display_id"
