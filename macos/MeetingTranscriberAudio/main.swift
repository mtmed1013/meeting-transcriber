import AVFoundation
import CoreMedia
import Darwin
import Foundation
import ScreenCaptureKit

private let targetSampleRate = 16_000
private let outputChannelCount = 1
private let systemAudioSource: UInt8 = 83 // "S"
#if NATIVE_MICROPHONE
private let microphoneAudioSource: UInt8 = 77 // "M"
#endif

final class FramedAudioWriter {
    private let queue = DispatchQueue(label: "meeting-transcriber.audio-writer")
    private let output = FileHandle.standardOutput

    func write(samples: [Float32], source: UInt8, presentationTime: CMTime) {
        guard !samples.isEmpty else { return }

        let sampleDuration = UInt64(
            (Double(samples.count) / Double(targetSampleRate)) * 1_000_000_000
        )
        // Callbacks can arrive in bursts: arrival time is not audio time.
        // Map CoreMedia's host-clock PTS to the monotonic clock used by Python.
        let now = DispatchTime.now().uptimeNanoseconds
        let hostNow = CMClockGetTime(CMClockGetHostTimeClock())
        let offset = CMTimeGetSeconds(CMTimeSubtract(presentationTime, hostNow))
        var timestamp = now &- sampleDuration
        if presentationTime.isValid && offset.isFinite {
            let mapped = Double(now) + offset * 1_000_000_000
            if mapped >= 0 && mapped < Double(UInt64.max) {
                timestamp = UInt64(mapped.rounded())
            }
        }

        queue.sync {
            var count = UInt32(samples.count).littleEndian
            var packet = Data([source])
            timestamp = timestamp.littleEndian
            withUnsafeBytes(of: &timestamp) { packet.append(contentsOf: $0) }
            withUnsafeBytes(of: &count) { packet.append(contentsOf: $0) }
            samples.withUnsafeBytes { packet.append(contentsOf: $0) }
            output.write(packet)
        }
    }
}

final class CaptureOutput: NSObject, SCStreamOutput, SCStreamDelegate {
    private let writer: FramedAudioWriter
    private var reportedAudioSample = false
#if NATIVE_MICROPHONE
    private var reportedMicrophoneSample = false
#endif
    /// Called when ScreenCaptureKit stops the stream; the controller reopens it.
    var onStreamStop: ((Error) -> Void)?
    /// Uptime of the last delivered microphone sample, used to detect a silent loss.
    private(set) var lastMicrophoneSampleAt: UInt64 = 0

    init(writer: FramedAudioWriter) {
        self.writer = writer
    }

    func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of outputType: SCStreamOutputType
    ) {
#if NATIVE_MICROPHONE
        let isSupportedAudioOutput = outputType == .audio || outputType == .microphone
#else
        let isSupportedAudioOutput = outputType == .audio
#endif
        guard isSupportedAudioOutput else {
            return
        }

        guard sampleBuffer.isValid else {
            if !reportedAudioSample {
                fputs("ERROR: ScreenCaptureKit entregó un sample de audio inválido\n", stderr)
                fflush(stderr)
                reportedAudioSample = true
            }
            return
        }

        guard let samples = monoFloatSamples(from: sampleBuffer) else {
            if !reportedAudioSample {
                fputs("ERROR: No se pudo convertir el primer sample de audio macOS\n", stderr)
                fflush(stderr)
                reportedAudioSample = true
            }
            return
        }

#if NATIVE_MICROPHONE
        if outputType == .microphone {
            lastMicrophoneSampleAt = DispatchTime.now().uptimeNanoseconds
            if !reportedMicrophoneSample {
                fputs("MEETING_AUDIO_MIC_READY\n", stderr)
                fflush(stderr)
                reportedMicrophoneSample = true
            }
        }
#endif

        if outputType == .audio && !reportedAudioSample {
            fputs("MEETING_AUDIO_SAMPLE_READY\n", stderr)
            fflush(stderr)
            reportedAudioSample = true
        }

#if NATIVE_MICROPHONE
        let source = outputType == .microphone
            ? microphoneAudioSource
            : systemAudioSource
#else
        let source = systemAudioSource
#endif
        writer.write(
            samples: samples,
            source: source,
            presentationTime: CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        )
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        // A microphone swap or unplug stops the stream; exiting here is what used
        // to end the whole session. The controller reopens it instead.
        fputs("WARN: ScreenCaptureKit se detuvo: \(error)\n", stderr)
        fflush(stderr)
        onStreamStop?(error)
    }
}

private func monoFloatSamples(from sampleBuffer: CMSampleBuffer) -> [Float32]? {
    guard let formatDescription = sampleBuffer.formatDescription,
          let basicDescription = CMAudioFormatDescriptionGetStreamBasicDescription(formatDescription)?.pointee
    else {
        return nil
    }

    let channels = max(Int(basicDescription.mChannelsPerFrame), 1)
    let bitsPerChannel = Int(basicDescription.mBitsPerChannel)
    let formatFlags = basicDescription.mFormatFlags
    let isFloat = (formatFlags & kAudioFormatFlagIsFloat) != 0
    let isSignedInteger = (formatFlags & kAudioFormatFlagIsSignedInteger) != 0
    let isLittleEndian = (formatFlags & kAudioFormatFlagIsBigEndian) == 0

    var requiredBufferListSize = 0
    var retainedBlockBuffer: CMBlockBuffer?

    let sizeStatus = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sampleBuffer,
        bufferListSizeNeededOut: &requiredBufferListSize,
        bufferListOut: nil,
        bufferListSize: 0,
        blockBufferAllocator: nil,
        blockBufferMemoryAllocator: nil,
        flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
        blockBufferOut: &retainedBlockBuffer
    )

    guard requiredBufferListSize > 0,
          sizeStatus == noErr || sizeStatus == kCMSampleBufferError_ArrayTooSmall
    else {
        return nil
    }

    let rawBufferList = UnsafeMutableRawPointer.allocate(
        byteCount: requiredBufferListSize,
        alignment: MemoryLayout<AudioBufferList>.alignment
    )
    defer { rawBufferList.deallocate() }
    let bufferList = rawBufferList.assumingMemoryBound(to: AudioBufferList.self)

    let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sampleBuffer,
        bufferListSizeNeededOut: nil,
        bufferListOut: bufferList,
        bufferListSize: requiredBufferListSize,
        blockBufferAllocator: nil,
        blockBufferMemoryAllocator: nil,
        flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
        blockBufferOut: &retainedBlockBuffer
    )

    guard status == noErr else { return nil }

    let buffers = UnsafeMutableAudioBufferListPointer(bufferList)
    let bytesPerSample = max(bitsPerChannel / 8, 1)
    let bufferFrameCounts = buffers.map {
        Int($0.mDataByteSize) / bytesPerSample / max(Int($0.mNumberChannels), 1)
    }
    guard let firstFrameCount = bufferFrameCounts.min(), firstFrameCount > 0 else {
        return nil
    }

    func sampleValue(at pointer: UnsafePointer<UInt8>, index: Int) -> Float32? {
        let offset = index * bytesPerSample

        if isFloat && bitsPerChannel == 32 {
            var raw: UInt32 = 0
            memcpy(&raw, pointer.advanced(by: offset), 4)
            if !isLittleEndian {
                raw = UInt32(bigEndian: raw)
            }
            return Float32(bitPattern: raw)
        }

        if isSignedInteger && bitsPerChannel == 16 {
            var raw: UInt16 = 0
            memcpy(&raw, pointer.advanced(by: offset), 2)
            if !isLittleEndian {
                raw = UInt16(bigEndian: raw)
            }
            return Float32(Int16(bitPattern: raw)) / 32_768.0
        }

        if isSignedInteger && bitsPerChannel == 32 {
            var raw: UInt32 = 0
            memcpy(&raw, pointer.advanced(by: offset), 4)
            if !isLittleEndian {
                raw = UInt32(bigEndian: raw)
            }
            return Float32(Int32(bitPattern: raw)) / 2_147_483_648.0
        }

        return nil
    }

    var mono = [Float32](repeating: 0, count: firstFrameCount)
    for frame in 0..<firstFrameCount {
        var sum: Float32 = 0
        var values = 0

        for buffer in buffers {
            guard let data = buffer.mData else { continue }
            let bufferChannels = max(Int(buffer.mNumberChannels), 1)
            let pointer = data.assumingMemoryBound(to: UInt8.self)

            if buffers.count == 1 {
                for channel in 0..<channels {
                    guard let value = sampleValue(
                        at: pointer,
                        index: frame * channels + channel
                    ) else {
                        return nil
                    }
                    sum += value
                    values += 1
                }
            } else {
                for channel in 0..<bufferChannels {
                    guard let value = sampleValue(
                        at: pointer,
                        index: frame * bufferChannels + channel
                    ) else {
                        return nil
                    }
                    sum += value
                    values += 1
                }
            }
        }

        guard values > 0 else { return nil }
        mono[frame] = sum / Float32(values)
    }

    guard isFloat || isSignedInteger,
          (bitsPerChannel == 16 || bitsPerChannel == 32)
    else {
        fputs("ERROR: Formato de audio no compatible: \(bitsPerChannel) bits\n", stderr)
        fflush(stderr)
        return nil
    }

    let inputRate = basicDescription.mSampleRate
    guard inputRate > 0, abs(inputRate - Double(targetSampleRate)) > 1 else {
        return mono
    }

    let outputCount = max(Int(Double(mono.count) * Double(targetSampleRate) / inputRate), 1)
    var resampled = [Float32](repeating: 0, count: outputCount)
    for index in 0..<outputCount {
        let position = Double(index) * inputRate / Double(targetSampleRate)
        let lower = min(Int(position), mono.count - 1)
        let upper = min(lower + 1, mono.count - 1)
        let fraction = Float32(position - Double(lower))
        resampled[index] = mono[lower] + (mono[upper] - mono[lower]) * fraction
    }
    return resampled
}

final class CaptureController {
    private let writer = FramedAudioWriter()
    private let output: CaptureOutput
    private var stream: SCStream?
    private let recoveryQueue = DispatchQueue(label: "meeting-transcriber.recovery")
    private var watchdog: DispatchSourceTimer?
    private var observers: [NSObjectProtocol] = []
    private var capturing = false
    private var reportedReady = false
    private var recoveryAttempts = 0
    private var recoveryInFlight = false
    private var healthySince: UInt64 = 0
    private var microphoneEnabled = false
#if NATIVE_MICROPHONE
    private var microphoneIdentifier = ""
#endif

    /// An unplugged or swapped microphone must degrade the session, never end it.
    private let maxRecoveryAttempts = 12
    private let microphoneSilenceSeconds: UInt64 = 5
    private let stableSecondsBeforeRetryingMicrophone: UInt64 = 60

    init() {
        output = CaptureOutput(writer: writer)
        output.onStreamStop = { [weak self] error in
            self?.scheduleRecovery(reason: "ScreenCaptureKit se detuvo: \(error)")
        }
    }

    func checkPermissions() {
        SCShareableContent.getExcludingDesktopWindows(
            false,
            onScreenWindowsOnly: false
        ) { [weak self] availableContent, error in
            guard let self else { return }

            if let error {
                self.fail(
                    "macOS no autorizó la captura del audio del sistema. " +
                    "En Ajustes del Sistema > Privacidad y seguridad > " +
                    "Grabación de pantalla y del audio del sistema, activa " +
                    "la aplicación que aparece en el aviso de macOS " +
                    "(normalmente Terminal). " +
                    "Detalle: \(error)"
                )
                return
            }

            guard let availableContent, !availableContent.displays.isEmpty else {
                self.fail(
                    "macOS no encontró una pantalla disponible para comprobar " +
                    "el permiso de captura."
                )
                return
            }

            fputs("MEETING_AUDIO_PERMISSION_READY\n", stderr)
            fflush(stderr)
            exit(0)
        }
    }

    func start() {
        capturing = true
        installDeviceObservers()
        startWatchdog()
        beginCapture(preferMicrophone: true)
    }

    /// Resolves shareable content and hands it to `configureAndStart`.
    private func beginCapture(preferMicrophone: Bool) {
        SCShareableContent.getExcludingDesktopWindows(
            false,
            onScreenWindowsOnly: false
        ) { [weak self] availableContent, error in
            guard let self else { return }

            if let error {
                self.scheduleRecovery(
                    reason: "No se pudo consultar el contenido compartible: \(error)"
                )
                return
            }

            guard let display = availableContent?.displays.first else {
                self.scheduleRecovery(reason: "No se encontró una pantalla disponible")
                return
            }

            self.configureAndStart(display: display, preferMicrophone: preferMicrophone)
        }
    }

    private func configureAndStart(display: SCDisplay, preferMicrophone: Bool) {
        let filter = SCContentFilter(display: display, excludingWindows: [])
        let configuration = SCStreamConfiguration()
        configuration.capturesAudio = true
        configuration.excludesCurrentProcessAudio = true
        configuration.sampleRate = targetSampleRate
        configuration.channelCount = outputChannelCount

        var usesMicrophone = false
        var microphoneID = ""
#if NATIVE_MICROPHONE
        if preferMicrophone, let microphone = AVCaptureDevice.default(for: .audio) {
            configuration.captureMicrophone = true
            configuration.microphoneCaptureDeviceID = microphone.uniqueID
            usesMicrophone = true
            microphoneID = microphone.uniqueID
        } else {
            configuration.captureMicrophone = false
        }
        if !usesMicrophone && microphoneEnabled {
            fputs(
                "WARN: Micrófono no disponible; se sigue con el audio del sistema\n",
                stderr
            )
            fflush(stderr)
        }
#endif

        do {
            let stream = SCStream(
                filter: filter,
                configuration: configuration,
                delegate: self.output
            )
            try stream.addStreamOutput(
                self.output,
                type: .audio,
                sampleHandlerQueue: DispatchQueue(label: "meeting-transcriber.system-audio")
            )
#if NATIVE_MICROPHONE
            if usesMicrophone {
                try stream.addStreamOutput(
                    self.output,
                    type: .microphone,
                    sampleHandlerQueue: DispatchQueue(
                        label: "meeting-transcriber.microphone-audio"
                    )
                )
                if !microphoneEnabled {
                    fputs("MEETING_AUDIO_MIC_ENABLED\n", stderr)
                    fflush(stderr)
                }
            }
#endif
            self.stream = stream
            self.microphoneEnabled = usesMicrophone
#if NATIVE_MICROPHONE
            self.microphoneIdentifier = microphoneID
#endif
            stream.startCapture { [weak self] error in
                guard let self else { return }
                if let error {
                    self.scheduleRecovery(
                        reason: "No se pudo iniciar la captura de audio: \(error)"
                    )
                    return
                }
                self.recoveryQueue.async {
                    self.recoveryInFlight = false
                    self.healthySince = DispatchTime.now().uptimeNanoseconds
                }
                if !self.reportedReady {
                    self.reportedReady = true
                    fputs("MEETING_AUDIO_READY\n", stderr)
                    fflush(stderr)
                }
            }
        } catch {
            scheduleRecovery(reason: "No se pudo configurar ScreenCaptureKit: \(error)")
        }
    }

    /// Reopens the stream with a bounded backoff. After a few failures the
    /// microphone is dropped and the session keeps the system audio.
    private func scheduleRecovery(reason: String) {
        recoveryQueue.async { [weak self] in
            guard let self, self.capturing, !self.recoveryInFlight else { return }
            self.recoveryInFlight = true
            self.recoveryAttempts += 1
            if self.recoveryAttempts > self.maxRecoveryAttempts {
                self.fail("La captura de audio no se pudo recuperar: \(reason)")
                return
            }
            let step = UInt64(min(self.recoveryAttempts - 1, 3))
            let delay = min(UInt64(1) << step, 8)
            fputs("WARN: \(reason); se reabre la captura en \(delay)s\n", stderr)
            fflush(stderr)
            self.teardownStream()
            let preferMicrophone = self.recoveryAttempts <= 3
            self.recoveryQueue.asyncAfter(deadline: .now() + .seconds(Int(delay))) {
                self.recoveryInFlight = false
                self.beginCapture(preferMicrophone: preferMicrophone)
            }
        }
    }

    private func teardownStream() {
        guard let current = stream else { return }
        stream = nil
        current.stopCapture { _ in }
    }

    /// Follows the default input device and reopens the stream when it stops
    /// delivering samples, so a swapped microphone does not silence the meeting.
    private func startWatchdog() {
        let timer = DispatchSource.makeTimerSource(queue: recoveryQueue)
        timer.schedule(deadline: .now() + 2, repeating: 2)
        timer.setEventHandler { [weak self] in
            guard let self, self.capturing else { return }
            let now = DispatchTime.now().uptimeNanoseconds
            if self.healthySince != 0,
               now &- self.healthySince > self.stableSecondsBeforeRetryingMicrophone * 1_000_000_000 {
                self.recoveryAttempts = 0
            }
#if NATIVE_MICROPHONE
            if self.microphoneEnabled, let current = AVCaptureDevice.default(for: .audio),
               current.uniqueID != self.microphoneIdentifier {
                self.recoveryAttempts = 0
                let name = current.localizedName
                self.scheduleRecovery(reason: "Cambió el micrófono predeterminado a \(name)")
                return
            }
            if self.microphoneEnabled {
                let last = self.output.lastMicrophoneSampleAt
                if last != 0, now &- last > self.microphoneSilenceSeconds * 1_000_000_000 {
                    self.scheduleRecovery(
                        reason: "El micrófono dejó de entregar muestras; se reabre la captura"
                    )
                }
            }
#endif
        }
        timer.resume()
        watchdog = timer
    }

    private func installDeviceObservers() {
#if NATIVE_MICROPHONE
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(
                forName: AVCaptureDevice.wasConnectedNotification,
                object: nil,
                queue: nil
            ) { [weak self] _ in
                self?.recoveryQueue.async {
                    guard let self, self.capturing, !self.microphoneEnabled else { return }
                    self.recoveryAttempts = 0
                    self.scheduleRecovery(reason: "Se conectó un micrófono")
                }
            }
        )
        observers.append(
            center.addObserver(
                forName: AVCaptureDevice.wasDisconnectedNotification,
                object: nil,
                queue: nil
            ) { [weak self] _ in
                self?.recoveryQueue.async {
                    guard let self, self.capturing, self.microphoneEnabled else { return }
                    // Prefer the system audio on the first reopen: the microphone
                    // that just left is not coming back immediately.
                    self.recoveryAttempts = 3
                    self.scheduleRecovery(reason: "Se desconectó un micrófono")
                }
            }
        )
#endif
    }

    private func fail(_ message: String) {
        fputs("ERROR: \(message)\n", stderr)
        fflush(stderr)
        exit(1)
    }
}

@main
struct MeetingTranscriberAudio {
    static func main() {
        let controller = CaptureController()
        if CommandLine.arguments.dropFirst().contains("--check-permissions") {
            controller.checkPermissions()
        } else {
            controller.start()
        }
        dispatchMain()
    }
}
