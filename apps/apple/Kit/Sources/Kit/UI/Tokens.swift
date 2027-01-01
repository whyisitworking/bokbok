import CoreText
import SwiftUI

// The only place with sizes, colours and letters. Values: docs/superpowers/specs, "Look".

nonisolated public enum Space {
    public static let xs: CGFloat = 4, s: CGFloat = 8, m: CGFloat = 12, l: CGFloat = 16, xl: CGFloat = 24, xxl: CGFloat = 48
    #if os(macOS)
    /// From the edge of the screen or window to what stands in it.
    public static let edge = xl
    #else
    public static let edge = l
    #endif
}

nonisolated public enum Size {
    public static let icon: CGFloat = 24, smallIcon: CGFloat = 20, target: CGFloat = 48
    public static let button: CGFloat = 56, smallButton: CGFloat = 40
    public static let playWidth: CGFloat = 72, playHeight: CGFloat = 56
    public static let row: CGFloat = 56, tallRow: CGFloat = 72, sidebarRow: CGFloat = 64, topBar: CGFloat = 64
    /// The bar, with the times below.
    public static let barBlock: CGFloat = 64
    public static let bar: CGFloat = 4, thumbWidth: CGFloat = 4, thumbHeight: CGFloat = 20
    public static let switchWidth: CGFloat = 52, switchHeight: CGFloat = 32
    /// The widest that the content gets.
    public static let content: CGFloat = 640
    public static let textArea: CGFloat = 152, line: CGFloat = 1
    /// A screen narrower than this has less room between things.
    public static let narrow: CGFloat = 390
    /// How far an icon button moves out, so that the icon itself stands on the edge: (48 - 24) / 2.
    public static let iconInset: CGFloat = 12

    // The Mac
    public static let window = CGSize(width: 1080, height: 720), smallestWindow = CGSize(width: 800, height: 560)
    public static let sidebar: CGFloat = 280, popover: CGFloat = 400
}

nonisolated public enum Corner { public static let small: CGFloat = 4, notice: CGFloat = 12, sheet: CGFloat = 28 }

nonisolated public let dimmed = 0.38

nonisolated extension Color {
    public static let surface = both(0xFAFAFD, 0x111218)
    /// Sheets and fields: surfaceContainerLowest.
    public static let sheet = both(0xFFFFFF, 0x1C1D25)
    /// The voice button, notices, the sidebar: surfaceContainer.
    public static let container = both(0xECEDF5, 0x272933)
    public static let ink = both(0x191A24, 0xE6E7EF)
    /// Second lines, times: onSurfaceVariant.
    public static let faint = both(0x50525F, 0xB4B6C4)
    /// Spoken words, the bar, the main button: primary.
    public static let strong = both(0x2F3BE0, 0xF4DB6A)
    public static let onStrong = both(0xFFFFFF, 0x2A2400)
    /// The word being heard, the chosen tab: primaryContainer.
    public static let pale = both(0xE0E2FF, 0x454020)
    public static let onPale = both(0x1B2494, 0xFBE992)
    public static let outline = both(0x767887, 0x8E90A0)
    public static let rowLine = both(0xD5D6E0, 0x3A3C49)
    public static let scrim = both(0x000000, 0x000000, 0.32, 0.56)

    private static func both(_ light: UInt32, _ dark: UInt32, _ lightAlpha: Double = 1, _ darkAlpha: Double = 1) -> Color {
        Color(platform(light, dark, lightAlpha, darkAlpha))
    }
}

#if os(macOS)
public typealias PlatformColor = NSColor
public typealias PlatformFont = NSFont
#else
public typealias PlatformColor = UIColor
public typealias PlatformFont = UIFont
#endif

nonisolated private func platform(_ light: UInt32, _ dark: UInt32, _ lightAlpha: Double, _ darkAlpha: Double) -> PlatformColor {
    @Sendable func color(_ hex: UInt32, _ alpha: Double) -> PlatformColor {
        PlatformColor(
            red: CGFloat(hex >> 16 & 255) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha)
    }
    #if os(macOS)
    return NSColor(name: nil) { $0.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? color(dark, darkAlpha) : color(light, lightAlpha) }
    #else
    return UIColor { $0.userInterfaceStyle == .dark ? color(dark, darkAlpha) : color(light, lightAlpha) }
    #endif
}

/// Material's styles, in Rubik. On the iPhone they grow with the system's setting, up to 200%.
public enum Letters: CaseIterable {
    case headlineMedium, headlineSmall, titleLarge, titleMedium, bodyLarge, bodyMedium, labelLarge, labelMedium

    public var size: CGFloat {
        switch self {
        case .headlineMedium: 28
        case .headlineSmall: 24
        case .titleLarge: 22
        case .titleMedium, .bodyLarge: 16
        case .bodyMedium, .labelLarge: 14
        case .labelMedium: 12
        }
    }
    public var lineHeight: CGFloat {
        switch self {
        case .headlineMedium: 36
        case .headlineSmall: 32
        case .titleLarge: 28
        case .titleMedium, .bodyLarge: 24
        case .bodyMedium, .labelLarge: 20
        case .labelMedium: 16
        }
    }
    public var tracking: CGFloat {
        switch self {
        case .headlineMedium, .headlineSmall, .titleLarge: 0
        case .titleMedium: 0.15
        case .bodyLarge, .labelMedium: 0.5
        case .bodyMedium: 0.25
        case .labelLarge: 0.1
        }
    }
    public var isMedium: Bool { [.titleMedium, .labelLarge, .labelMedium].contains(self) }

    /// How much larger letters are than their size says: 1 to 2.
    public static func growth(_ size: DynamicTypeSize) -> CGFloat {
        switch size {
        case .xSmall, .small, .medium, .large: 1
        case .xLarge: 1.12
        case .xxLarge: 1.24
        case .xxxLarge: 1.35
        case .accessibility1: 1.6
        case .accessibility2: 1.8
        default: 2
        }
    }

    /// For text views.
    public func font(growth: CGFloat = 1) -> PlatformFont {
        Self.register
        let wanted = CTFontDescriptorCreateWithAttributes([
            kCTFontFamilyNameAttribute: "Rubik",
            kCTFontVariationAttribute: [0x7767_6874: isMedium ? 500 : 400],  // "wght"
        ] as CFDictionary)
        return CTFontCreateWithFontDescriptor(wanted, size * growth, nil) as PlatformFont
    }

    private static let register: Void = {
        let url = Bundle.module.url(forResource: "Rubik", withExtension: "ttf")!
        CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
    }()
}

private struct LettersModifier: ViewModifier {
    @Environment(\.dynamicTypeSize) private var typeSize
    let letters: Letters

    func body(content: Content) -> some View {
        let growth = Letters.growth(typeSize)
        // Rubik's own line is 1.185 times its size.
        let extra = (letters.lineHeight - letters.size * 1.185) * growth
        content.font(Font(letters.font(growth: growth) as CTFont)).tracking(letters.tracking)
            .lineSpacing(extra).padding(.vertical, extra / 2)
    }
}

extension View {
    /// The font with its line height. Nothing else sets a font.
    public func letters(_ letters: Letters) -> some View { modifier(LettersModifier(letters: letters)) }
}

/// Google's Material Symbols, by their names.
public enum Symbol: String, CaseIterable {
    case add, arrowBack = "arrow_back", arrowDropDown = "arrow_drop_down", audioFile = "audio_file", bedtime, check, close
    case closedCaption = "closed_caption", contentPaste = "content_paste", delete, download, edit, flag, folderOpen = "folder_open"
    case forward10 = "forward_10", graphicEq = "graphic_eq", history, info, lock, menuBook = "menu_book", mic, notes, pause
    case playArrow = "play_arrow", refresh, replay10 = "replay_10", send, settings, share, signalCellularAlt = "signal_cellular_alt"
    case stop, timer, toc, tune, wifi

    /// It takes the colour of the text around it. Has no spoken name: the button or row around it has.
    public func image(_ size: CGFloat = Size.icon) -> some View {
        Image(rawValue, bundle: .module).resizable().frame(width: size, height: size).accessibilityHidden(true)
    }
}
