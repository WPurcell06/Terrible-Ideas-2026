import AppKit
import CoreGraphics
import Foundation

private final class VirtualDisplayOwner {
    private var display: NSObject?

    func create(width: UInt32, height: UInt32, name: String) -> UInt32? {
        guard let virtualDisplay = VDCreateVirtualDisplay(width, height, name) else {
            fputs("error: failed to create CGVirtualDisplay through dynamic Objective-C bridge.\n", stderr)
            return nil
        }

        display = virtualDisplay

        let displayID = VDDisplayID(virtualDisplay)
        if displayID == 0 {
            fputs("warning: virtual display was created, but displayID is 0. WindowServer may not have registered it yet.\n", stderr)
        }
        return displayID
    }

    func cleanup() {
        guard let display else { return }
        VDDestroyVirtualDisplay(display)
        self.display = nil
    }
}

private let owner = VirtualDisplayOwner()

private func installSignalHandlers() {
    signal(SIGINT) { _ in
        owner.cleanup()
        exit(0)
    }
    signal(SIGTERM) { _ in
        owner.cleanup()
        exit(0)
    }
}

installSignalHandlers()

private func logDisplayDiagnostics(displayID: CGDirectDisplayID, requestedWidth: UInt32, requestedHeight: UInt32) {
    fputs("diagnostic: requested virtual display \(requestedWidth)x\(requestedHeight)\n", stderr)
    fputs("diagnostic: displayID \(displayID)\n", stderr)

    let bounds = CGDisplayBounds(displayID)
    fputs("diagnostic: CGDisplayBounds \(Int(bounds.width))x\(Int(bounds.height)) at \(Int(bounds.origin.x)),\(Int(bounds.origin.y))\n", stderr)
    fputs("diagnostic: CGDisplayPixelsWide/High \(CGDisplayPixelsWide(displayID))x\(CGDisplayPixelsHigh(displayID))\n", stderr)

    if let mode = CGDisplayCopyDisplayMode(displayID) {
        fputs("diagnostic: active mode \(mode.width)x\(mode.height) pixels \(mode.pixelWidth)x\(mode.pixelHeight) refresh \(mode.refreshRate) ioFlags \(mode.ioFlags)\n", stderr)
    } else {
        fputs("diagnostic: active mode unavailable\n", stderr)
    }

    let options: CFDictionary = [kCGDisplayShowDuplicateLowResolutionModes: true] as CFDictionary
    guard let modes = CGDisplayCopyAllDisplayModes(displayID, options) as? [CGDisplayMode] else {
        fputs("diagnostic: display modes unavailable\n", stderr)
        return
    }

    fputs("diagnostic: \(modes.count) available modes\n", stderr)
    for mode in modes.prefix(20) {
        fputs("diagnostic: mode \(mode.width)x\(mode.height) pixels \(mode.pixelWidth)x\(mode.pixelHeight) refresh \(mode.refreshRate) ioFlags \(mode.ioFlags)\n", stderr)
    }
}

private func activateRequestedMode(displayID: CGDirectDisplayID, requestedWidth: UInt32, requestedHeight: UInt32) {
    let options: CFDictionary = [kCGDisplayShowDuplicateLowResolutionModes: true] as CFDictionary
    guard let modes = CGDisplayCopyAllDisplayModes(displayID, options) as? [CGDisplayMode] else {
        fputs("warning: could not enumerate display modes before activation.\n", stderr)
        return
    }

    guard let target = modes.first(where: {
        $0.width == requestedWidth && $0.height == requestedHeight
    }) ?? modes.first(where: {
        $0.pixelWidth == requestedWidth && $0.pixelHeight == requestedHeight
    }) else {
        fputs("warning: requested mode \(requestedWidth)x\(requestedHeight) was not in CGDisplayCopyAllDisplayModes.\n", stderr)
        return
    }

    let error = CGDisplaySetDisplayMode(displayID, target, nil)
    if error == .success {
        fputs("diagnostic: CGDisplaySetDisplayMode activated \(target.width)x\(target.height) pixels \(target.pixelWidth)x\(target.pixelHeight)\n", stderr)
    } else {
        fputs("warning: CGDisplaySetDisplayMode failed for \(requestedWidth)x\(requestedHeight): \(error.rawValue)\n", stderr)
    }
}

private func uint32Value(argument index: Int, environment key: String, default defaultValue: UInt32) -> UInt32 {
    let rawValue = CommandLine.arguments.dropFirst(index).first ?? ProcessInfo.processInfo.environment[key]
    guard let rawValue, let value = UInt32(rawValue), value > 0 else {
        return defaultValue
    }
    return value
}

let width = uint32Value(argument: 1, environment: "VD_WIDTH", default: 7680)
let height = uint32Value(argument: 2, environment: "VD_HEIGHT", default: 4320)

guard let displayID = owner.create(width: width, height: height, name: "Virtual Desktop") else {
    exit(1)
}

print(displayID)
fflush(stdout)

fputs("created virtual display \(displayID) at \(width)x\(height). Keeping helper alive; press Ctrl-C to exit.\n", stderr)
activateRequestedMode(displayID: displayID, requestedWidth: width, requestedHeight: height)
logDisplayDiagnostics(displayID: displayID, requestedWidth: width, requestedHeight: height)
RunLoop.main.run()
