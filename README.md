# VirtualDisplay Prototype

This folder contains a small macOS prototype for a real virtual display workflow:

1. `vd_helper` creates a private CoreGraphics virtual display.
2. macOS/WindowServer registers it as a display.
3. `viewer` captures that display with ScreenCaptureKit.
4. The viewer shows a smaller AppKit viewport on your physical display.

## Run

```sh
chmod +x run.sh
./run.sh
```

Defaults:

- Virtual display: `7680x4320`, matching an 8K UHD monitor
- Zoom window: 62% of the largest attached non-virtual secondary screen
- Overview window: 28% of the largest attached non-virtual secondary screen
- Virtual viewport shown inside the viewer: `1920x1080`

You can override these without editing code:

```sh
VD_WIDTH=7680 VD_HEIGHT=4320 VIEWPORT_WIDTH=1920 VIEWPORT_HEIGHT=1080 ZOOM_SCREEN_FRACTION=0.62 OVERVIEW_SCREEN_FRACTION=0.28 ./run.sh
```

Manual build:

```sh
swiftc vd_helper.swift VDPrivateBridge.m -import-objc-header VDPrivateBridge.h -o vd_helper -framework AppKit -framework CoreGraphics
swiftc viewer.swift -o viewer -framework AppKit -framework ScreenCaptureKit -framework CoreMedia -framework CoreImage -framework CoreGraphics -framework AVFoundation -framework Vision
```

Manual run:

```sh
./vd_helper 7680 4320
./viewer DISPLAY_ID_PRINTED_BY_HELPER
```

## Permissions

ScreenCaptureKit requires Screen Recording permission:

System Settings -> Privacy & Security -> Screen Recording

Grant permission to the built `viewer` executable or to the terminal app launching it. If permission changes while the app is running, quit and run it again.

## Controls

- Arrow keys: pan
- Shift + arrow: pan faster
- Control + arrow: pan slower
- R: reset viewport
- Q: quit
- Click in overview window: center the zoomed viewport there
- **E: toggle eye/face tracking** (uses front camera)
- **C: recalibrate eye tracking center** (look straight ahead, hold still ~1.5 s)

## Eye tracking

Press **E** to enable. The front camera detects your face and uses your head position to pan the viewport — move your head left/right/up/down to pan the virtual display.

First time: macOS will prompt for Camera permission for your terminal app. Grant it, then press E again if needed.

**Calibration** (press C while tracking is on): Look straight at the screen and hold still. After ~1.5 s the neutral center is recorded. Moving your head from that center position pans the viewport. Recalibrate any time your camera or seating changes.

The eye tracking HUD line appears in green at the bottom-left of the viewport window while active.

The viewer opens two windows on the largest attached non-virtual secondary screen when one is available, and otherwise falls back to the largest available screen. The zoom window shows the smaller captured viewport, which defaults to 1920x1080. The overview window shows the whole virtual display scaled down with a yellow rectangle for the zoomed area. Arrow keys pan the zoomed viewport, and clicking the overview jumps to that part of the virtual display.

## Notes

`CGVirtualDisplay` and `CGVirtualDisplayDescriptor` are private CoreGraphics APIs. This is not App Store safe and can break across macOS releases.

The helper starts with a 7680x4320 virtual display intentionally. Very large virtual displays can consume substantial memory and capture bandwidth, so reduce `VD_WIDTH` and `VD_HEIGHT` if capture becomes sluggish.

## Debug

To inspect what macOS actually created without launching the viewer:

```sh
./debug.sh
```

The helper diagnostics are also printed by `./run.sh` before the viewer opens. Check whether `active mode`, `CGDisplayPixelsWide/High`, and the `SCDisplay` size all match the requested `7680x4320`.
