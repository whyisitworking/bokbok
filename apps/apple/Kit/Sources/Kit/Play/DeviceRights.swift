#if os(iOS)
import AVFAudio

/// iPhone: the audio session, its interruptions and routes. Mac: the output device.
public final class DeviceRights: SoundRights {
    public var onLost: ((Cause) -> Void)?
    private var isHeld = false
    /// The app has one audio session for all of these, so the last one to give it back switches it off.
    private static var holders = 0

    public init() {
        let center = NotificationCenter.default
        _ = center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) {
            @Sendable [weak self] note in
            let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let reason = note.userInfo?[AVAudioSessionInterruptionReasonKey] as? UInt
            Task { @MainActor in self?.interrupted(type: type, reason: reason) }
        }
        _ = center.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: nil) {
            @Sendable [weak self] note in
            let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            guard reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue else { return }
            Task { @MainActor in self?.lose(.headphones) }
        }
        // A reset puts the session back to its defaults, which do not play in the background.
        _ = center.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification, object: nil, queue: nil) {
            @Sendable [weak self] _ in
            Task { @MainActor in
                if self?.isHeld == true { self?.activate() }
            }
        }
    }

    public func take() -> Bool {
        if !isHeld, activate() {
            isHeld = true
            Self.holders += 1
        }
        return isHeld
    }

    public func giveBack() {
        guard isHeld else { return }
        isHeld = false
        Self.holders -= 1
        // A moment later: switching off at once would cut the end of a pause, which falls to silence.
        Task {
            try? await Task.sleep(for: .milliseconds(50))
            if Self.holders == 0 {
                try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            }
        }
    }

    @discardableResult
    private func activate() -> Bool {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: [])
            try session.setActive(true)
            return true
        } catch {
            return false
        }
    }

    private func interrupted(type: UInt?, reason: UInt?) {
        // Never goes on by itself at the end of an interruption.
        guard type == AVAudioSession.InterruptionType.began.rawValue else { return }
        // Raw values: one case is deprecated, the other is newer than iOS 16.4.
        switch reason {
        case 1: return  // appWasSuspended: an old interruption, told late
        case 4: lose(.headphones)  // routeDisconnected
        default: lose(.otherSound)
        }
    }

    private func lose(_ cause: Cause) {
        guard isHeld else { return }
        giveBack()
        onLost?(cause)
    }
}
#else
import CoreAudio

/// iPhone: the audio session, its interruptions and routes. Mac: the output device.
public final class DeviceRights: SoundRights {
    public var onLost: ((Cause) -> Void)?
    private var isHeld = false
    private var device = AudioObjectID(kAudioObjectUnknown)
    private var source: UInt32?

    public init() {}

    public func take() -> Bool {
        if !isHeld {
            isHeld = true
            listen(system, kAudioHardwarePropertyDefaultOutputDevice)
            follow(defaultDevice)
        }
        return true
    }

    public func giveBack() {
        guard isHeld else { return }
        isHeld = false
        unlisten(system, kAudioHardwarePropertyDefaultOutputDevice)
        follow(AudioObjectID(kAudioObjectUnknown))
    }

    fileprivate func changed() {
        guard isHeld else { return }
        if device != kAudioObjectUnknown {
            let isAlive = read(device, kAudioDevicePropertyDeviceIsAlive) ?? 0 != 0
            let unplugged =
                source == code("hdpn")
                && read(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput) == code("ispk")
            if !isAlive || unplugged {
                giveBack()
                onLost?(.headphones)
                return
            }
        }
        // The person chose another device, or headphones went into the jack: go on, and follow that.
        follow(defaultDevice)
    }

    private var system: AudioObjectID { AudioObjectID(kAudioObjectSystemObject) }
    private var defaultDevice: AudioObjectID {
        read(system, kAudioHardwarePropertyDefaultOutputDevice) ?? AudioObjectID(kAudioObjectUnknown)
    }

    private func follow(_ new: AudioObjectID) {
        if new != device {
            if device != kAudioObjectUnknown {
                unlisten(device, kAudioDevicePropertyDeviceIsAlive)
                unlisten(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput)
            }
            device = new
            if device != kAudioObjectUnknown {
                listen(device, kAudioDevicePropertyDeviceIsAlive)
                listen(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput)
            }
        }
        // Not every device has a data source.
        source = read(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput)
    }

    // The functions with a C callback: a Swift block is bridged anew on each call, so it could not be removed.
    private func listen(
        _ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
        _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) {
        var address = address(selector, scope)
        AudioObjectAddPropertyListener(object, &address, deviceChanged, Unmanaged.passUnretained(self).toOpaque())
    }

    private func unlisten(
        _ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
        _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) {
        var address = address(selector, scope)
        AudioObjectRemovePropertyListener(object, &address, deviceChanged, Unmanaged.passUnretained(self).toOpaque())
    }

    private func read(
        _ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
        _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) -> UInt32? {
        var address = address(selector, scope)
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr ? value : nil
    }

    private func address(
        _ selector: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope
    ) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }

    private func code(_ letters: String) -> UInt32 { letters.utf8.reduce(0) { $0 << 8 | UInt32($1) } }
}

// CoreAudio calls this on a thread of its own.
private nonisolated func deviceChanged(
    _: AudioObjectID, _: UInt32, _: UnsafePointer<AudioObjectPropertyAddress>, _ data: UnsafeMutableRawPointer?
) -> OSStatus {
    let rights = Unmanaged<DeviceRights>.fromOpaque(data!).takeUnretainedValue()
    Task { @MainActor in rights.changed() }
    return noErr
}
#endif
