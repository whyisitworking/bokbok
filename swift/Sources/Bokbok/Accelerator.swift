/// What does the heaviest part of the work. The app chooses; the library never changes to the GPU by itself.
///
/// Minor versions may add cases, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum Accelerator: Sendable {
    /// Nothing but the processor. The default.
    case cpu
    /// The graphics processor, through Metal. It needs iOS 26 or macOS 26, and a chip from the A14 or M1 on.
    ///
    /// On an iPhone 14 Pro it was about twice as fast for Kokoro and mini, a third faster for pico, and no faster for
    /// nano. It takes more memory: 828 MB at the peak with Kokoro, instead of 544 MB. Chatterbox Nano was 1.9 times as fast,
    /// and Turbo 1.7 times.
    ///
    /// An iPhone or iPad does not let an app use it in the background, also while the screen is locked. An app that
    /// speaks there needs `cpuFallback`, or changes to ``cpu`` in time.
    case gpu
}
