import AppKit
import AVFoundation
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit
import Vision

private final class CaptureManager: NSObject, SCStreamOutput, SCStreamDelegate {
    var onFrame: ((CGImage, Int, Int) -> Void)?
    var onStatus: ((String) -> Void)?

    private let requestedDisplayID: CGDirectDisplayID?
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let sampleQueue = DispatchQueue(label: "VirtualDisplay.viewer.samples")
    private var stream: SCStream?

    init(displayID: CGDirectDisplayID?) {
        self.requestedDisplayID = displayID
        super.init()
    }

    func start() {
        Task {
            do {
                let content = try await SCShareableContent.current
                let display = try chooseDisplay(from: content.displays)
                await MainActor.run {
                    self.onStatus?("Starting ScreenCaptureKit stream for display \(display.displayID)...")
                }

                let filter = SCContentFilter(display: display, excludingWindows: [])
                let config = SCStreamConfiguration()
                config.width = display.width
                config.height = display.height
                config.minimumFrameInterval = CMTime(value: 1, timescale: 30)
                config.queueDepth = 3
                config.pixelFormat = kCVPixelFormatType_32BGRA
                config.showsCursor = true

                let stream = SCStream(filter: filter, configuration: config, delegate: self)
                try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: sampleQueue)
                try await stream.startCapture()
                self.stream = stream

                await MainActor.run {
                    self.onStatus?("Waiting for frames from display \(display.displayID)...")
                }
            } catch {
                await MainActor.run {
                    self.onStatus?("Capture failed: \(error.localizedDescription)\n\nGrant Screen Recording permission to this executable in System Settings, then run again.")
                }
            }
        }
    }

    func stop() {
        guard let stream else { return }
        Task {
            try? await stream.stopCapture()
        }
    }

    private func chooseDisplay(from displays: [SCDisplay]) throws -> SCDisplay {
        logAvailableDisplays(displays)

        if let requestedDisplayID {
            if let match = displays.first(where: { $0.displayID == requestedDisplayID }) {
                return match
            }
            let seen = displays.map { "\($0.displayID)(\($0.width)x\($0.height))" }.joined(separator: ", ")
            throw ViewerError.message("No SCDisplay matched displayID \(requestedDisplayID). Seen displays: \(seen)")
        }

        let mainID = CGMainDisplayID()
        if let nonMain = displays.first(where: { $0.displayID != mainID }) {
            return nonMain
        }
        if let first = displays.first {
            return first
        }
        throw ViewerError.message("ScreenCaptureKit returned no displays.")
    }

    private func logAvailableDisplays(_ displays: [SCDisplay]) {
        let requested = requestedDisplayID.map(String.init) ?? "none"
        fputs("diagnostic: requested ScreenCaptureKit displayID \(requested)\n", stderr)
        fputs("diagnostic: ScreenCaptureKit returned \(displays.count) displays\n", stderr)
        for display in displays {
            fputs("diagnostic: SCDisplay id=\(display.displayID) size=\(display.width)x\(display.height) frame=\(Int(display.frame.origin.x)),\(Int(display.frame.origin.y)) \(Int(display.frame.width))x\(Int(display.frame.height))\n", stderr)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        DispatchQueue.main.async {
            self.onStatus?("Capture stopped: \(error.localizedDescription)")
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of outputType: SCStreamOutputType) {
        guard outputType == .screen else { return }
        guard CMSampleBufferIsValid(sampleBuffer), CMSampleBufferDataIsReady(sampleBuffer) else { return }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let extent = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(image, from: extent) else { return }

        DispatchQueue.main.async {
            self.onFrame?(cgImage, cgImage.width, cgImage.height)
        }
    }
}

// MARK: - Eye Tracking

private final class EyeTrackingManager: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    var onGazeNormalized: ((CGPoint) -> Void)?
    var onStatusMessage: ((String) -> Void)?
    var onCalibrationTargetChanged: ((CGPoint?) -> Void)?
    var onCameraFrame: ((CGImage) -> Void)?
    var onHeadPose: ((Double, Double) -> Void)?  // smoothed pitch, yaw (Vision coords)
    private(set) var isRunning = false

    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let cameraQueue = DispatchQueue(label: "VirtualDisplay.eyetracking", qos: .userInitiated)
    private let faceRectRequest = VNDetectFaceRectanglesRequest()  // populates pitch reliably
    private let faceRequest = VNDetectFaceLandmarksRequest()
    private let cameraDisplayContext = CIContext(options: [.useSoftwareRenderer: false])
    private var cameraFrameCount = 0

    private var smoothX: Double = 0.5
    private var smoothY: Double = 0.5
    private let alpha: Double = 0.15

    private var smoothHeadYaw: Double = 0.0
    private var smoothHeadPitch: Double = 0.0
    private let headAlpha: Double = 0.12
    private let headBlend: Double = 0.55  // 0 = eye only, 1 = head only
    private let maxYaw: Double = 0.5      // ~29 degrees each side
    private let maxPitch: Double = 0.4    // ~23 degrees up/down

    // Multi-point calibration targets (normalized screen coords: 0=top-left, 1=bottom-right)
    private let calibTargets: [CGPoint] = [
        CGPoint(x: 0.5,  y: 0.5),   // center
        CGPoint(x: 0.05, y: 0.05),  // top-left
        CGPoint(x: 0.95, y: 0.05),  // top-right
        CGPoint(x: 0.95, y: 0.95),  // bottom-right
        CGPoint(x: 0.05, y: 0.95),  // bottom-left
    ]
    private static let calibStepNames = ["CENTER", "TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]

    private var calibStep = 0
    private var calibSamples: [(Double, Double)] = []
    private var calibData: [(rx: Double, ry: Double, sx: Double, sy: Double)] = []
    private(set) var isCalibrating = false

    // Linear calibration model: gazeX = scaleX * rawX + offsetX
    private var scaleX: Double = 5.0
    private var offsetX: Double = -2.0
    private var scaleY: Double = 5.0
    private var offsetY: Double = -2.0

    func start() {
        guard !isRunning else { return }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            DispatchQueue.main.async {
                guard let self else { return }
                if granted {
                    self.setupSession()
                } else {
                    self.onStatusMessage?("Eye track: camera access denied — grant Camera permission to Terminal in System Settings, then press E again.")
                }
            }
        }
    }

    func stop() {
        guard isRunning else { return }
        cameraQueue.async { self.session.stopRunning() }
        isRunning = false
    }

    func beginCalibration() {
        calibStep = 0
        calibSamples = []
        calibData = []
        isCalibrating = true
        advanceCalibStep()
    }

    private func advanceCalibStep() {
        let name = Self.calibStepNames[calibStep]
        let total = calibTargets.count
        onStatusMessage?("Calibrating (\(calibStep + 1)/\(total)) — look at \(name)")
        onCalibrationTargetChanged?(calibTargets[calibStep])
    }

    private func finishCalibration() {
        isCalibrating = false
        onCalibrationTargetChanged?(nil)
        guard calibData.count >= 2 else { return }

        // Least squares: screen = scale * raw + offset
        func fitLinear(_ pairs: [(raw: Double, screen: Double)]) -> (scale: Double, offset: Double) {
            let n = Double(pairs.count)
            let sr = pairs.map(\.raw).reduce(0, +)
            let ss = pairs.map(\.screen).reduce(0, +)
            let srr = pairs.map { $0.raw * $0.raw }.reduce(0, +)
            let srs = pairs.map { $0.raw * $0.screen }.reduce(0, +)
            let denom = n * srr - sr * sr
            guard abs(denom) > 1e-10 else { return (5.0, 0.5 - 5.0 * (sr / n)) }
            let scale = (n * srs - sr * ss) / denom
            let offset = (ss - scale * sr) / n
            return (scale, offset)
        }

        let xFit = fitLinear(calibData.map { (raw: $0.rx, screen: $0.sx) })
        let yFit = fitLinear(calibData.map { (raw: $0.ry, screen: $0.sy) })
        scaleX = xFit.scale
        offsetX = xFit.offset
        scaleY = yFit.scale
        offsetY = yFit.offset

        if let center = calibData.first(where: { $0.sx == 0.5 && $0.sy == 0.5 }) {
            smoothX = center.rx
            smoothY = center.ry
        }

        onStatusMessage?("Eye track: ON (calibrated)  E=toggle  C=recalibrate")
    }

    private func setupSession() {
        session.beginConfiguration()
        session.sessionPreset = .medium

        let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
            ?? AVCaptureDevice.default(for: .video)

        guard let device,
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            onStatusMessage?("Eye track: no camera found.")
            session.commitConfiguration()
            return
        }
        session.addInput(input)

        videoOutput.setSampleBufferDelegate(self, queue: cameraQueue)
        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }

        session.commitConfiguration()
        cameraQueue.async { self.session.startRunning() }
        isRunning = true
        onStatusMessage?("Eye track: ON  E=toggle  C=recalibrate")
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        // Emit camera frames at ~10fps for the overview panel
        cameraFrameCount += 1
        if cameraFrameCount % 3 == 0, let cb = onCameraFrame {
            let ci = CIImage(cvPixelBuffer: pixelBuffer).oriented(.upMirrored)
            if let cg = cameraDisplayContext.createCGImage(ci, from: ci.extent) {
                DispatchQueue.main.async { cb(cg) }
            }
        }

        // upMirrored: front camera is upright but mirrored left-right; Vision corrects it
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .upMirrored, options: [:])
        // Run rect request first — it reliably populates pitch/yaw/roll
        try? handler.perform([faceRectRequest])
        // Feed rect results into landmarks request so it reuses the same face region
        faceRequest.inputFaceObservations = faceRectRequest.results
        try? handler.perform([faceRequest])

        // Pose angles come from rect observation; landmarks come from face observation
        guard let poseRef = faceRectRequest.results?.first else { return }
        guard let face = faceRequest.results?.first ?? faceRectRequest.results?.first else { return }

        let rawX: Double
        let rawY: Double

        if let landmarks = face.landmarks,
           let leftPupil = landmarks.leftPupil,
           let rightPupil = landmarks.rightPupil,
           let leftEye = landmarks.leftEye,
           let rightEye = landmarks.rightEye,
           let leftPupilPt = leftPupil.normalizedPoints.first,
           let rightPupilPt = rightPupil.normalizedPoints.first {

            // Pupil position as a ratio within its eye's bounding box (0=left/bottom, 1=right/top)
            let leftBox = boundingBox(of: leftEye.normalizedPoints)
            let rightBox = boundingBox(of: rightEye.normalizedPoints)

            let leftGazeX = leftBox.width > 0 ? Double((leftPupilPt.x - leftBox.minX) / leftBox.width) : 0.5
            let rightGazeX = rightBox.width > 0 ? Double((rightPupilPt.x - rightBox.minX) / rightBox.width) : 0.5
            // Landmark Y is bottom-up; invert so "looking up" = smaller rawY (toward top of display)
            let leftGazeY = leftBox.height > 0 ? 1.0 - Double((leftPupilPt.y - leftBox.minY) / leftBox.height) : 0.5
            let rightGazeY = rightBox.height > 0 ? 1.0 - Double((rightPupilPt.y - rightBox.minY) / rightBox.height) : 0.5

            rawX = (leftGazeX + rightGazeX) / 2
            rawY = (leftGazeY + rightGazeY) / 2
        } else {
            // Fallback to face-center heuristic when eye landmarks are unavailable
            rawX = Double(face.boundingBox.midX)
            rawY = 1.0 - Double(face.boundingBox.midY)
        }

        let headYaw: Double = poseRef.yaw.map { $0.doubleValue } ?? 0.0
        let headPitch: Double = poseRef.pitch.map { $0.doubleValue } ?? 0.0

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }

            if self.isCalibrating {
                self.calibSamples.append((rawX, rawY))
                if self.calibSamples.count >= 45 {
                    let meanX = self.calibSamples.map(\.0).reduce(0, +) / Double(self.calibSamples.count)
                    let meanY = self.calibSamples.map(\.1).reduce(0, +) / Double(self.calibSamples.count)
                    let target = self.calibTargets[self.calibStep]
                    self.calibData.append((rx: meanX, ry: meanY, sx: Double(target.x), sy: Double(target.y)))
                    self.calibStep += 1
                    self.calibSamples = []
                    if self.calibStep >= self.calibTargets.count {
                        self.finishCalibration()
                    } else {
                        self.advanceCalibStep()
                    }
                }
                return
            }

            self.smoothX = self.alpha * rawX + (1 - self.alpha) * self.smoothX
            self.smoothY = self.alpha * rawY + (1 - self.alpha) * self.smoothY

            let gazeX = min(max(self.scaleX * self.smoothX + self.offsetX, 0), 1)
            let gazeY = min(max(self.scaleY * self.smoothY + self.offsetY, 0), 1)

            self.smoothHeadYaw = self.headAlpha * headYaw + (1 - self.headAlpha) * self.smoothHeadYaw
            self.smoothHeadPitch = self.headAlpha * headPitch + (1 - self.headAlpha) * self.smoothHeadPitch
            // Vision's yaw = up/down nodding, pitch = left/right turning (opposite of standard naming)
            let headNormX = min(max(0.5 - self.smoothHeadPitch / self.maxPitch, 0.0), 1.0)
            let headNormY = min(max(0.5 - self.smoothHeadYaw / self.maxYaw, 0.0), 1.0)

            let finalX = self.headBlend * headNormX + (1.0 - self.headBlend) * gazeX
            let finalY = self.headBlend * headNormY + (1.0 - self.headBlend) * gazeY
            self.onGazeNormalized?(CGPoint(x: finalX, y: finalY))
            self.onHeadPose?(self.smoothHeadPitch, self.smoothHeadYaw)
        }
    }

    private func boundingBox(of points: [CGPoint]) -> CGRect {
        guard !points.isEmpty else { return .zero }
        let xs = points.map(\.x), ys = points.map(\.y)
        return CGRect(x: xs.min()!, y: ys.min()!, width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
    }
}

private enum ViewerError: LocalizedError {
    case message(String)

    var errorDescription: String? {
        switch self {
        case .message(let message): return message
        }
    }
}

private final class ViewportView: NSView {
    var latestImage: CGImage? {
        didSet {
            missingFrameTimer?.invalidate()
            missingFrameTimer = nil
            needsDisplay = true
        }
    }

    var virtualW: Int = 3840
    var virtualH: Int = 2160
    var viewportX: CGFloat = 0
    var viewportY: CGFloat = 0
    var viewportW: CGFloat = 480
    var viewportH: CGFloat = 270

    var targetViewportX: CGFloat = 0
    var targetViewportY: CGFloat = 0
    private var dampingLink: CADisplayLink?
    private let viewportDamping: CGFloat = 0.15
    var onViewportChanged: (() -> Void)?
    var onEyeTrackingToggle: (() -> Void)?
    var onEyeTrackingCalibrate: (() -> Void)?
    var calibrationTarget: CGPoint? {  // normalized (0,0)=top-left; nil = not calibrating
        didSet { needsDisplay = true }
    }
    var normalizedGaze: CGPoint? {    // current gaze position (0,0)=top-left; nil = eye tracking off
        didSet { needsDisplay = true }
    }
    var eyeTrackingStatus: String? {
        didSet { needsDisplay = true }
    }
    var statusText = "Starting..." {
        didSet { needsDisplay = true }
    }

    private var missingFrameTimer: Timer?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        startDisplayLink()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        startDisplayLink()
    }

    deinit {
        dampingLink?.invalidate()
    }

    private func startDisplayLink() {
        let link = displayLink(target: self, selector: #selector(tickDamping))
        link.add(to: .main, forMode: .common)
        dampingLink = link
    }

    @objc private func tickDamping() {
        let dx = targetViewportX - viewportX
        let dy = targetViewportY - viewportY
        guard abs(dx) > 0.5 || abs(dy) > 0.5 else { return }
        viewportX += dx * viewportDamping
        viewportY += dy * viewportDamping
        clampViewport()
        needsDisplay = true
        onViewportChanged?()
    }

    override var acceptsFirstResponder: Bool { true }
    override var isFlipped: Bool { true }

    func startMissingFrameTimer() {
        missingFrameTimer?.invalidate()
        missingFrameTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: false) { [weak self] _ in
            guard let self, self.latestImage == nil else { return }
            self.statusText = "No frames yet.\n\nIf this is the first run, grant Screen Recording permission to the viewer executable in System Settings, then run again."
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.windowBackgroundColor.setFill()
        bounds.fill()

        guard let image = latestImage else {
            drawPlaceholder()
            return
        }

        virtualW = image.width
        virtualH = image.height
        clampViewport()

        let cropW = min(CGFloat(image.width) - viewportX, viewportW)
        let cropH = min(CGFloat(image.height) - viewportY, viewportH)
        guard cropW > 1, cropH > 1 else { return }

        let source = CGRect(x: viewportX, y: viewportY, width: cropW, height: cropH)
        if let cropped = image.cropping(to: source) {
            NSGraphicsContext.current?.imageInterpolation = .high
            drawImageUpright(cropped, in: bounds)
        }

        if let target = calibrationTarget {
            NSColor.black.withAlphaComponent(0.45).setFill()
            bounds.fill()
            drawCalibrationTarget(target)
        }
    }

    private func drawImageUpright(_ image: CGImage, in rect: CGRect) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }

        context.saveGState()
        context.translateBy(x: 0, y: rect.maxY)
        context.scaleBy(x: 1, y: -1)
        context.draw(image, in: CGRect(x: rect.minX, y: 0, width: rect.width, height: rect.height))
        context.restoreGState()
    }

    override func keyDown(with event: NSEvent) {
        if handleKeyDown(event) {
            return
        }

        super.keyDown(with: event)
    }

    @discardableResult
    func handleKeyDown(_ event: NSEvent) -> Bool {
        let slow = event.modifierFlags.contains(.control)
        let fast = event.modifierFlags.contains(.shift)
        let step: CGFloat = slow ? 20 : (fast ? 480 : 120)

        switch event.keyCode {
        case 123: viewportX -= step
        case 124: viewportX += step
        case 125: viewportY += step
        case 126: viewportY -= step
        default:
            let chars = event.charactersIgnoringModifiers?.lowercased()
            if chars == "r" {
                viewportX = 0
                viewportY = 0
            } else if chars == "q" {
                NSApp.terminate(nil)
            } else if chars == "e" {
                onEyeTrackingToggle?()
            } else if chars == "c" {
                onEyeTrackingCalibrate?()
            } else {
                return false
            }
        }

        clampViewport()
        targetViewportX = viewportX
        targetViewportY = viewportY
        needsDisplay = true
        onViewportChanged?()
        return true
    }

    func recenter(on point: CGPoint) {
        targetViewportX = point.x - viewportW / 2
        targetViewportY = point.y - viewportH / 2
        let maxX = max(0, CGFloat(virtualW) - viewportW)
        let maxY = max(0, CGFloat(virtualH) - viewportH)
        targetViewportX = min(max(targetViewportX, 0), maxX)
        targetViewportY = min(max(targetViewportY, 0), maxY)
        needsDisplay = true
        onViewportChanged?()
    }

    func applyGaze(_ normalizedPoint: CGPoint) {
        normalizedGaze = normalizedPoint
        targetViewportX = normalizedPoint.x * CGFloat(max(virtualW - Int(viewportW), 0))
        targetViewportY = normalizedPoint.y * CGFloat(max(virtualH - Int(viewportH), 0))
    }

    override func scrollWheel(with event: NSEvent) {
        let scaleX = viewportW / max(bounds.width, 1)
        let scaleY = viewportH / max(bounds.height, 1)
        viewportX -= event.scrollingDeltaX * scaleX
        viewportY -= event.scrollingDeltaY * scaleY
        clampViewport()
        targetViewportX = viewportX
        targetViewportY = viewportY
        needsDisplay = true
        onViewportChanged?()
    }

    private func clampViewport() {
        let maxX = max(0, CGFloat(virtualW) - viewportW)
        let maxY = max(0, CGFloat(virtualH) - viewportH)
        viewportX = min(max(viewportX, 0), maxX)
        viewportY = min(max(viewportY, 0), maxY)
    }

    private func drawGazeDot(_ normalized: CGPoint) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        let cx = normalized.x * bounds.width
        let cy = normalized.y * bounds.height
        let outerR: CGFloat = 11
        let innerR: CGFloat = 5

        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 5, color: NSColor.black.cgColor)
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.9).cgColor)
        ctx.setLineWidth(2)
        ctx.addEllipse(in: CGRect(x: cx - outerR, y: cy - outerR, width: outerR * 2, height: outerR * 2))
        ctx.strokePath()
        ctx.setFillColor(NSColor.systemGreen.withAlphaComponent(0.75).cgColor)
        ctx.addEllipse(in: CGRect(x: cx - innerR, y: cy - innerR, width: innerR * 2, height: innerR * 2))
        ctx.fillPath()
        ctx.restoreGState()
    }

    private func drawCalibrationTarget(_ normalized: CGPoint) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }

        let cx = normalized.x * bounds.width
        let cy = normalized.y * bounds.height  // isFlipped=true: y=0 is top
        let outerR: CGFloat = 22
        let innerR: CGFloat = 4
        let armLen: CGFloat = 32

        ctx.saveGState()

        // Draw arms with black shadow then white foreground
        for (color, width): (CGColor, CGFloat) in [
            (NSColor.black.withAlphaComponent(0.85).cgColor, 3.5),
            (NSColor.white.cgColor, 2)
        ] {
            ctx.setStrokeColor(color)
            ctx.setLineWidth(width)
            ctx.move(to: CGPoint(x: cx - armLen, y: cy));  ctx.addLine(to: CGPoint(x: cx - outerR, y: cy))
            ctx.move(to: CGPoint(x: cx + outerR, y: cy));  ctx.addLine(to: CGPoint(x: cx + armLen, y: cy))
            ctx.move(to: CGPoint(x: cx, y: cy - armLen));  ctx.addLine(to: CGPoint(x: cx, y: cy - outerR))
            ctx.move(to: CGPoint(x: cx, y: cy + outerR));  ctx.addLine(to: CGPoint(x: cx, y: cy + armLen))
            ctx.strokePath()
        }

        // Outer circle
        let outerRect = CGRect(x: cx - outerR, y: cy - outerR, width: outerR * 2, height: outerR * 2)
        ctx.setLineWidth(3.5); ctx.setStrokeColor(NSColor.black.withAlphaComponent(0.85).cgColor)
        ctx.addEllipse(in: outerRect); ctx.strokePath()
        ctx.setLineWidth(2); ctx.setStrokeColor(NSColor.white.cgColor)
        ctx.addEllipse(in: outerRect); ctx.strokePath()

        // Inner dot
        ctx.setFillColor(NSColor.systemRed.cgColor)
        ctx.addEllipse(in: CGRect(x: cx - innerR, y: cy - innerR, width: innerR * 2, height: innerR * 2))
        ctx.fillPath()

        ctx.restoreGState()
    }

    private func drawPlaceholder() {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center

        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 16),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: paragraph
        ]

        let rect = bounds.insetBy(dx: 40, dy: 40)
        statusText.draw(in: rect, withAttributes: attrs)
    }

    private func drawHUD() {
        let mainText = "display \(virtualW)x\(virtualH)  viewport \(Int(viewportX)),\(Int(viewportY)) \(Int(viewportW))x\(Int(viewportH))"
        let mainAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .medium),
            .foregroundColor: NSColor.white
        ]
        let pad: CGFloat = 8

        if let statusLine = eyeTrackingStatus {
            let statusAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .medium),
                .foregroundColor: NSColor.systemGreen
            ]
            let mainSize = mainText.size(withAttributes: mainAttrs)
            let statusSize = statusLine.size(withAttributes: statusAttrs)
            let boxW = max(mainSize.width, statusSize.width) + pad * 2
            let boxH = mainSize.height + statusSize.height + pad + 4
            let rect = CGRect(x: 12, y: bounds.height - boxH - 14, width: boxW, height: boxH)
            NSColor.black.withAlphaComponent(0.55).setFill()
            NSBezierPath(roundedRect: rect, xRadius: 5, yRadius: 5).fill()
            mainText.draw(at: CGPoint(x: rect.minX + pad, y: rect.minY + pad / 2), withAttributes: mainAttrs)
            statusLine.draw(at: CGPoint(x: rect.minX + pad, y: rect.minY + pad / 2 + mainSize.height + 4), withAttributes: statusAttrs)
        } else {
            let size = mainText.size(withAttributes: mainAttrs)
            let rect = CGRect(x: 12, y: bounds.height - size.height - 18, width: size.width + pad * 2, height: size.height + pad)
            NSColor.black.withAlphaComponent(0.55).setFill()
            NSBezierPath(roundedRect: rect, xRadius: 5, yRadius: 5).fill()
            mainText.draw(at: CGPoint(x: rect.minX + pad, y: rect.minY + pad / 2), withAttributes: mainAttrs)
        }
    }

    private func drawMinimap() {
        let mapW: CGFloat = 220
        let mapH = mapW * CGFloat(virtualH) / max(CGFloat(virtualW), 1)
        let mapRect = CGRect(x: bounds.width - mapW - 16, y: 16, width: mapW, height: mapH)

        NSColor.black.withAlphaComponent(0.55).setFill()
        NSBezierPath(roundedRect: mapRect, xRadius: 5, yRadius: 5).fill()

        NSColor.white.withAlphaComponent(0.25).setStroke()
        NSBezierPath(rect: mapRect).stroke()

        let viewW = min(CGFloat(virtualW), viewportW)
        let viewH = min(CGFloat(virtualH), viewportH)
        let vx = mapRect.minX + viewportX / CGFloat(virtualW) * mapRect.width
        let vy = mapRect.minY + viewportY / CGFloat(virtualH) * mapRect.height
        let vw = viewW / CGFloat(virtualW) * mapRect.width
        let vh = viewH / CGFloat(virtualH) * mapRect.height
        let viewRect = CGRect(x: vx, y: vy, width: max(vw, 6), height: max(vh, 6))

        NSColor.systemYellow.withAlphaComponent(0.9).setStroke()
        let path = NSBezierPath(rect: viewRect)
        path.lineWidth = 2
        path.stroke()
    }
}

private final class ViewerWindow: NSWindow {
    weak var viewportView: ViewportView?

    override var canBecomeKey: Bool { true }

    override func keyDown(with event: NSEvent) {
        if viewportView?.handleKeyDown(event) == true {
            return
        }

        super.keyDown(with: event)
    }
}

private final class OverviewView: NSView {
    var latestImage: CGImage? {
        didSet { needsDisplay = true }
    }
    weak var viewportView: ViewportView? {
        didSet { needsDisplay = true }
    }
    var statusText = "Waiting for frames..." {
        didSet { needsDisplay = true }
    }
    var cameraImage: CGImage? {
        didSet { needsDisplay = true }
    }
    var headPose: (pitch: Double, yaw: Double) = (0, 0)

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.windowBackgroundColor.setFill()
        bounds.fill()

        guard let image = latestImage else {
            drawPlaceholder()
            return
        }

        let imageRect = aspectFitRect(imageSize: NSSize(width: image.width, height: image.height), in: bounds)
        drawImageUpright(image, in: imageRect)
        drawViewportRect(in: imageRect, imageSize: NSSize(width: image.width, height: image.height))
        drawCameraPanel()
        drawHUD()
    }

    override func mouseDown(with event: NSEvent) {
        guard let image = latestImage else { return }
        let point = convert(event.locationInWindow, from: nil)
        let imageRect = aspectFitRect(imageSize: NSSize(width: image.width, height: image.height), in: bounds)
        guard imageRect.contains(point) else { return }

        let virtualPoint = CGPoint(
            x: (point.x - imageRect.minX) / imageRect.width * CGFloat(image.width),
            y: (point.y - imageRect.minY) / imageRect.height * CGFloat(image.height)
        )
        viewportView?.recenter(on: virtualPoint)
        needsDisplay = true
    }

    private func drawImageUpright(_ image: CGImage, in rect: CGRect) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }

        context.saveGState()
        context.translateBy(x: 0, y: rect.maxY)
        context.scaleBy(x: 1, y: -1)
        context.draw(image, in: CGRect(x: rect.minX, y: 0, width: rect.width, height: rect.height))
        context.restoreGState()
    }

    private func drawViewportRect(in imageRect: CGRect, imageSize: NSSize) {
        guard let viewportView else { return }

        let x = imageRect.minX + viewportView.viewportX / imageSize.width * imageRect.width
        let y = imageRect.minY + viewportView.viewportY / imageSize.height * imageRect.height
        let width = viewportView.viewportW / imageSize.width * imageRect.width
        let height = viewportView.viewportH / imageSize.height * imageRect.height
        let rect = CGRect(x: x, y: y, width: max(width, 4), height: max(height, 4))

        NSColor.systemYellow.withAlphaComponent(0.95).setStroke()
        let path = NSBezierPath(rect: rect)
        path.lineWidth = 2
        path.stroke()
    }

    private func drawCameraPanel() {
        guard let cam = cameraImage else { return }
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }

        let panelW: CGFloat = 240
        let aspect = CGFloat(cam.height) / max(CGFloat(cam.width), 1)
        let panelH = panelW * aspect
        let annotH: CGFloat = 118  // gyro indicator + value text
        let gap: CGFloat = 6
        let labelH: CGFloat = 16
        let x = bounds.width - panelW - 12
        // position so entire panel (label + camera + annotation) fits above HUD
        let y = bounds.height - labelH - panelH - gap - annotH - 36

        // Background
        NSColor.black.withAlphaComponent(0.75).setFill()
        NSBezierPath(roundedRect: CGRect(x: x - 3, y: y - 3,
                                         width: panelW + 6,
                                         height: labelH + panelH + gap + annotH + 6),
                     xRadius: 5, yRadius: 5).fill()

        // "eye cam" label above camera image
        let labelAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 10, weight: .medium),
            .foregroundColor: NSColor.white.withAlphaComponent(0.8)
        ]
        "eye cam".draw(at: CGPoint(x: x + 4, y: y + 2), withAttributes: labelAttrs)

        let camY = y + labelH
        // Camera image (CGContext draws y-up; isFlipped=true means we need to re-flip)
        ctx.saveGState()
        ctx.translateBy(x: 0, y: camY + panelH)
        ctx.scaleBy(x: 1, y: -1)
        ctx.draw(cam, in: CGRect(x: x, y: 0, width: panelW, height: panelH))
        ctx.restoreGState()

        drawHeadPoseAnnotation(at: CGPoint(x: x, y: camY + panelH + gap),
                               width: panelW,
                               pitch: headPose.pitch, yaw: headPose.yaw)
    }

    private func drawHeadPoseAnnotation(at origin: CGPoint, width: CGFloat,
                                        pitch: Double, yaw: Double) {
        let maxPitch = 0.4
        let maxYaw = 0.5
        let indicatorSize: CGFloat = 96
        let cx = origin.x + width / 2
        let cy = origin.y + indicatorSize / 2
        let indicatorRect = CGRect(x: cx - indicatorSize / 2, y: cy - indicatorSize / 2,
                                   width: indicatorSize, height: indicatorSize)
        let innerRadius = indicatorSize / 2 - 8

        // Background square
        NSColor(white: 0.13, alpha: 0.95).setFill()
        NSBezierPath(roundedRect: indicatorRect, xRadius: 4, yRadius: 4).fill()

        // Outer ring
        NSColor.white.withAlphaComponent(0.15).setStroke()
        let ring = NSBezierPath(ovalIn: indicatorRect.insetBy(dx: 4, dy: 4))
        ring.lineWidth = 0.5
        ring.stroke()

        // Axis lines
        let axisColor = NSColor.white.withAlphaComponent(0.25)
        axisColor.setStroke()
        let hLine = NSBezierPath()
        hLine.move(to: CGPoint(x: indicatorRect.minX + 6, y: cy))
        hLine.line(to: CGPoint(x: indicatorRect.maxX - 6, y: cy))
        hLine.lineWidth = 0.5
        hLine.stroke()

        let vLine = NSBezierPath()
        vLine.move(to: CGPoint(x: cx, y: indicatorRect.minY + 6))
        vLine.line(to: CGPoint(x: cx, y: indicatorRect.maxY - 6))
        vLine.lineWidth = 0.5
        vLine.stroke()

        // Axis labels: turn (yaw) = horizontal, nod (pitch) = vertical
        let axisAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 7, weight: .regular),
            .foregroundColor: NSColor.white.withAlphaComponent(0.4)
        ]
        "L".draw(at: CGPoint(x: indicatorRect.minX + 6, y: cy - 8), withAttributes: axisAttrs)
        "R".draw(at: CGPoint(x: indicatorRect.maxX - 11, y: cy - 8), withAttributes: axisAttrs)
        "U".draw(at: CGPoint(x: cx + 3, y: indicatorRect.minY + 4), withAttributes: axisAttrs)
        "D".draw(at: CGPoint(x: cx + 3, y: indicatorRect.maxY - 12), withAttributes: axisAttrs)

        // Physical mapping: yaw = left/right turn → horizontal; pitch = up/down nod → vertical
        // (gaze formula has these inverted due to camera orientation, but annotation shows physical head motion)
        let dotX = cx + CGFloat(yaw / maxYaw) * CGFloat(innerRadius)
        let dotY = cy - CGFloat(pitch / maxPitch) * CGFloat(innerRadius)

        // Shadow ring
        NSColor.black.withAlphaComponent(0.4).setFill()
        NSBezierPath(ovalIn: CGRect(x: dotX - 7, y: dotY - 7, width: 14, height: 14)).fill()
        // Dot
        NSColor.systemGreen.withAlphaComponent(0.95).setFill()
        NSBezierPath(ovalIn: CGRect(x: dotX - 5, y: dotY - 5, width: 10, height: 10)).fill()

        // Degree values below indicator
        let deg = 180.0 / Double.pi
        let turnDeg = Int((yaw   * deg).rounded())
        let nodDeg  = Int((pitch * deg).rounded())
        let sign: (Int) -> String = { $0 >= 0 ? "+" : "" }
        let valueText = "turn \(sign(turnDeg))\(turnDeg)°   nod \(sign(nodDeg))\(nodDeg)°"
        let valueAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9, weight: .regular),
            .foregroundColor: NSColor.white.withAlphaComponent(0.65)
        ]
        let textSize = valueText.size(withAttributes: valueAttrs)
        valueText.draw(at: CGPoint(x: origin.x + (width - textSize.width) / 2,
                                   y: origin.y + indicatorSize + 6),
                       withAttributes: valueAttrs)
    }

    private func drawHUD() {
        guard let image = latestImage else { return }
        let text = "overview \(image.width)x\(image.height)  click to jump"
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .medium),
            .foregroundColor: NSColor.white
        ]
        let pad: CGFloat = 8
        let size = text.size(withAttributes: attrs)
        let rect = CGRect(x: 12, y: bounds.height - size.height - 18, width: size.width + pad * 2, height: size.height + pad)
        NSColor.black.withAlphaComponent(0.55).setFill()
        NSBezierPath(roundedRect: rect, xRadius: 5, yRadius: 5).fill()
        text.draw(at: CGPoint(x: rect.minX + pad, y: rect.minY + pad / 2), withAttributes: attrs)
    }

    private func drawPlaceholder() {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 14),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: paragraph
        ]
        statusText.draw(in: bounds.insetBy(dx: 24, dy: 24), withAttributes: attrs)
    }

    private func aspectFitRect(imageSize: NSSize, in rect: CGRect) -> CGRect {
        let scale = min(rect.width / imageSize.width, rect.height / imageSize.height)
        let width = imageSize.width * scale
        let height = imageSize.height * scale
        return CGRect(x: rect.midX - width / 2, y: rect.midY - height / 2, width: width, height: height)
    }
}

private final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: ViewerWindow!
    private var overviewWindow: NSWindow!
    private var view: ViewportView!
    private var overviewView: OverviewView!
    private var capture: CaptureManager!
    private var eyeTracking: EyeTrackingManager!
    private var hasWarnedAboutCapturedSize = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        let displayID = CommandLine.arguments.dropFirst().first.flatMap { CGDirectDisplayID($0) }

        let targetScreen = AppDelegate.targetScreen(excludingDisplayID: displayID)
        let initialSize = AppDelegate.zoomWindowSize(for: targetScreen)
        view = ViewportView(frame: CGRect(origin: .zero, size: initialSize))
        view.statusText = displayID.map { "Looking for virtual display \($0)..." } ?? "Looking for a non-main display..."
        overviewView = OverviewView(frame: CGRect(origin: .zero, size: AppDelegate.overviewWindowSize(for: targetScreen)))
        overviewView.viewportView = view
        view.onViewportChanged = { [weak self] in
            self?.overviewView.needsDisplay = true
        }

        window = ViewerWindow(
            contentRect: view.frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Virtual Display Viewport"
        window.viewportView = view
        window.contentView = view
        window.minSize = NSSize(width: 480, height: 270)

        overviewWindow = NSWindow(
            contentRect: overviewView.frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        overviewWindow.title = "Virtual Display Overview"
        overviewWindow.contentView = overviewView
        overviewWindow.minSize = NSSize(width: 360, height: 180)

        AppDelegate.arrange(viewportWindow: window, overviewWindow: overviewWindow, on: targetScreen)
        window.makeKeyAndOrderFront(nil)
        overviewWindow.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)

        capture = CaptureManager(displayID: displayID)
        capture.onStatus = { [weak self] status in
            self?.view.statusText = status
            self?.overviewView.statusText = status
        }
        capture.onFrame = { [weak self] image, width, height in
            guard let self else { return }
            self.warnIfCapturedSizeIsUnexpected(width: width, height: height)
            self.view.virtualW = width
            self.view.virtualH = height
            let viewportSize = AppDelegate.virtualViewportSize(width: width, height: height)
            self.view.viewportW = viewportSize.width
            self.view.viewportH = viewportSize.height
            self.view.latestImage = image
            self.overviewView.latestImage = image
        }
        capture.start()
        view.startMissingFrameTimer()

        // ── Motor-position IPC ────────────────────────────────────────────────
        // Poll /tmp/vd_position.json (written by motor_bridge.py) at 10 Hz.
        // Maps physical mm → normalised [0,1] and calls view.applyGaze() to
        // pan the virtual display viewport to the monitor's current position.
        Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self else { return }
            let url = URL(fileURLWithPath: "/tmp/vd_position.json")
            guard let data = try? Data(contentsOf: url),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Double],
                  let xMM   = json["x_mm"],
                  let yMM   = json["y_mm"],
                  let boardW = json["board_w"],
                  let boardH = json["board_h"],
                  boardW > 0, boardH > 0
            else { return }

            let normX = max(0.0, min(1.0, xMM / boardW))
            let normY = max(0.0, min(1.0, yMM / boardH))
            // Pan the viewport directly — don't use applyGaze() as that
            // draws the gaze dot on screen which we don't want here.
            let maxX = CGFloat(max(self.view.virtualW - Int(self.view.viewportW), 0))
            let maxY = CGFloat(max(self.view.virtualH - Int(self.view.viewportH), 0))
            self.view.targetViewportX = normX * maxX
            self.view.targetViewportY = normY * maxY
        }

        eyeTracking = EyeTrackingManager()
        eyeTracking.onGazeNormalized = { [weak self] point in
            self?.view.applyGaze(point)
        }
        eyeTracking.onStatusMessage = { [weak self] message in
            self?.view.eyeTrackingStatus = message
        }
        view.onEyeTrackingToggle = { [weak self] in
            guard let self else { return }
            if self.eyeTracking.isRunning {
                self.eyeTracking.stop()
                self.view.eyeTrackingStatus = nil
                self.view.normalizedGaze = nil
                self.overviewView.cameraImage = nil
            } else {
                self.eyeTracking.start()
            }
        }
        view.onEyeTrackingCalibrate = { [weak self] in
            guard let self, self.eyeTracking.isRunning else { return }
            self.eyeTracking.beginCalibration()
        }
        eyeTracking.onCalibrationTargetChanged = { [weak self] target in
            self?.view.calibrationTarget = target
        }
        eyeTracking.onCameraFrame = { [weak self] frame in
            self?.overviewView.cameraImage = frame
        }
        eyeTracking.onHeadPose = { [weak self] pitch, yaw in
            self?.overviewView.headPose = (pitch: pitch, yaw: yaw)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        capture?.stop()
        eyeTracking?.stop()
    }

    private static func targetScreen(excludingDisplayID displayID: CGDirectDisplayID?) -> NSScreen? {
        // Always place the viewer windows on the main physical display,
        // never on the virtual display being captured.
        return NSScreen.main
    }

    private static func zoomWindowSize(for screen: NSScreen?) -> NSSize {
        let fallback = NSSize(width: 2100, height: 880)
        guard let visibleFrame = screen?.visibleFrame ?? NSScreen.main?.visibleFrame else {
            return fallback
        }

        let fraction = AppDelegate.doubleValue(environment: "ZOOM_SCREEN_FRACTION", default: 0.62)
        return AppDelegate.windowSize(
            fittingAspect: AppDelegate.virtualDisplayAspect(),
            maxWidth: visibleFrame.width * min(max(fraction, 0.1), 1.0),
            maxHeight: visibleFrame.height * 0.9
        )
    }

    private static func overviewWindowSize(for screen: NSScreen?) -> NSSize {
        let fallback = NSSize(width: 900, height: 380)
        guard let visibleFrame = screen?.visibleFrame ?? NSScreen.main?.visibleFrame else {
            return fallback
        }

        let fraction = AppDelegate.doubleValue(environment: "OVERVIEW_SCREEN_FRACTION", default: 0.28)
        return AppDelegate.windowSize(
            fittingAspect: AppDelegate.virtualDisplayAspect(),
            maxWidth: visibleFrame.width * min(max(fraction, 0.1), 1.0),
            maxHeight: visibleFrame.height * 0.45
        )
    }

    private static func windowSize(fittingAspect aspect: CGFloat, maxWidth: CGFloat, maxHeight: CGFloat) -> NSSize {
        let aspect = max(aspect, 0.1)

        var width = maxWidth
        var height = width / aspect
        if height > maxHeight {
            height = maxHeight
            width = height * aspect
        }

        return NSSize(width: floor(width), height: floor(height))
    }

    private static func virtualDisplayAspect() -> CGFloat {
        let width = AppDelegate.doubleValue(environment: "VD_WIDTH", default: 7680)
        let height = AppDelegate.doubleValue(environment: "VD_HEIGHT", default: 4320)
        return CGFloat(width / max(height, 1))
    }

    private static func virtualViewportSize(width: Int, height: Int) -> NSSize {
        let viewportWidth = AppDelegate.doubleValue(environment: "VIEWPORT_WIDTH", default: 1920)
        let viewportHeight = AppDelegate.doubleValue(environment: "VIEWPORT_HEIGHT", default: 1080)
        return NSSize(
            width: min(max(1, floor(viewportWidth)), Double(width)),
            height: min(max(1, floor(viewportHeight)), Double(height))
        )
    }

    private func warnIfCapturedSizeIsUnexpected(width: Int, height: Int) {
        guard !hasWarnedAboutCapturedSize else { return }
        hasWarnedAboutCapturedSize = true

        let requestedWidth = Int(AppDelegate.doubleValue(environment: "VD_WIDTH", default: 7680))
        let requestedHeight = Int(AppDelegate.doubleValue(environment: "VD_HEIGHT", default: 4320))
        guard width != requestedWidth || height != requestedHeight else { return }

        let message = "Captured display is \(width)x\(height), requested virtual display was \(requestedWidth)x\(requestedHeight). macOS may have selected a lower mode."
        fputs("warning: \(message)\n", stderr)
        view.statusText = message
        overviewView.statusText = message
    }

    private static func arrange(viewportWindow: NSWindow, overviewWindow: NSWindow, on screen: NSScreen?) {
        guard let screen else {
            viewportWindow.center()
            overviewWindow.center()
            return
        }

        let visibleFrame = screen.visibleFrame
        let gap: CGFloat = 18
        let viewportFrame = viewportWindow.frame
        let overviewFrame = overviewWindow.frame
        let totalWidth = viewportFrame.width + overviewFrame.width + gap

        if totalWidth <= visibleFrame.width {
            let startX = visibleFrame.midX - totalWidth / 2
            viewportWindow.setFrameOrigin(NSPoint(
                x: startX,
                y: visibleFrame.midY - viewportFrame.height / 2
            ))
            overviewWindow.setFrameOrigin(NSPoint(
                x: startX + viewportFrame.width + gap,
                y: visibleFrame.midY - overviewFrame.height / 2
            ))
        } else {
            viewportWindow.setFrameOrigin(NSPoint(
                x: visibleFrame.midX - viewportFrame.width / 2,
                y: visibleFrame.midY - viewportFrame.height / 2
            ))
            overviewWindow.setFrameOrigin(NSPoint(
                x: visibleFrame.maxX - overviewFrame.width - gap,
                y: visibleFrame.maxY - overviewFrame.height - gap
            ))
        }
    }

    private static func doubleValue(environment key: String, default defaultValue: Double) -> Double {
        guard let rawValue = ProcessInfo.processInfo.environment[key],
              let value = Double(rawValue),
              value.isFinite else {
            return defaultValue
        }
        return value
    }
}

private extension NSScreen {
    var displayID: CGDirectDisplayID? {
        guard let number = deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
            return nil
        }
        return CGDirectDisplayID(number.uint32Value)
    }
}

private extension CGRect {
    var area: CGFloat { width * height }
}

private let app = NSApplication.shared
private let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.activate(ignoringOtherApps: true)
app.run()
