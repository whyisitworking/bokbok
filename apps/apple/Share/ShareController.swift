import Kit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Puts what was shared into the Inbox, and says how it went. It may not open the app.
final class ShareController: UIViewController {
    override init(nibName: String?, bundle: Bundle?) {
        super.init(nibName: nibName, bundle: bundle)
        // The other app stays visible behind the sheet.
        modalPresentationStyle = .overFullScreen
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        modalPresentationStyle = .overFullScreen
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .clear
        let items = extensionContext?.inputItems as? [NSExtensionItem] ?? []
        let providers = items.flatMap { $0.attachments ?? [] }
        Task { show(await take(providers)) }
    }

    private func show(_ outcome: Outcome) {
        let (title, line): (String, String?) = switch outcome {
        case .ready: (Words.sharedTitle, Words.sharedText)
        case .link: (Words.linkTitle, Words.linkText)
        case .full: (Words.pausedFull, nil)
        case .unreadable(let name): (Words.unreadableTitle, name.map(Words.unreadable))
        }
        let host = UIHostingController(rootView: ShareSheet(title: title, line: line) { [weak self] in
            self?.extensionContext?.completeRequest(returningItems: nil)
        })
        host.view.backgroundColor = .clear
        addChild(host)
        host.view.frame = view.bounds
        host.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        view.addSubview(host.view)
        host.didMove(toParent: self)
        UIAccessibility.post(notification: .screenChanged, argument: host.view)
    }

    /// A file before a text, a text before a link.
    private func take(_ providers: [NSItemProvider]) async -> Outcome {
        // The app takes from the same folder.
        guard let group = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: "group.io.github.whyisitworking.bokbok")
        else { return .unreadable(nil) }
        let inbox = Inbox(group.appending(path: "Inbox"))
        for provider in providers {
            if let type = fileType(of: provider) { return await putFile(provider, type, into: inbox) }
        }
        if let provider = providers.first(where: { $0.has(.plainText) }) { return await putText(provider, into: inbox) }
        if providers.contains(where: { $0.has(.url) && !$0.has(.fileURL) }) { return .link }
        return .unreadable(providers.first?.suggestedName)
    }

    /// Selected text has no name and no address of a file: that tells it from a text file.
    private func fileType(of provider: NSItemProvider) -> UTType? {
        if provider.has(.epub) { return .epub }
        if provider.has(.pdf) { return .pdf }
        if provider.has(.plainText), provider.suggestedName != nil || provider.has(.fileURL) { return .plainText }
        return nil
    }

    private func putFile(_ provider: NSItemProvider, _ type: UTType, into inbox: Inbox) async -> Outcome {
        let name = provider.suggestedName
        return await withCheckedContinuation { done in
            // The file is gone when this returns. The inbox copies it as a file, so its size does not matter.
            _ = provider.loadFileRepresentation(forTypeIdentifier: type.identifier) { @Sendable file, error in
                guard let file else { return done.resume(returning: .failed(error, name: name)) }
                do {
                    try inbox.put(file, name: file.lastPathComponent)
                    done.resume(returning: .ready)
                } catch {
                    done.resume(returning: .failed(error, name: file.lastPathComponent))
                }
            }
        }
    }

    private func putText(_ provider: NSItemProvider, into inbox: Inbox) async -> Outcome {
        await withCheckedContinuation { done in
            // Safari packs selected text as an object, which only `loadItem` unpacks; others give plain bytes.
            provider.loadItem(forTypeIdentifier: UTType.plainText.identifier) { @Sendable item, _ in
                if let text = item as? String { return done.resume(returning: .putting(text, into: inbox)) }
                _ = provider.loadObject(ofClass: String.self) { @Sendable text, error in
                    done.resume(returning: text.map { .putting($0, into: inbox) } ?? .failed(error, name: nil))
                }
            }
        }
    }
}

nonisolated private enum Outcome: Sendable {
    case ready, link, full
    case unreadable(String?)

    static func putting(_ text: String, into inbox: Inbox) -> Outcome {
        // Many apps share a link as text. The same rule as on the page.
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("http://") || trimmed.hasPrefix("https://"), !trimmed.contains(where: \.isWhitespace) {
            return .link
        }
        do {
            try inbox.put(text)
            return .ready
        } catch {
            return .failed(error, name: nil)
        }
    }

    static func failed(_ error: Error?, name: String?) -> Outcome {
        var next = error as NSError?
        while let error = next {
            if error.domain == NSCocoaErrorDomain && error.code == NSFileWriteOutOfSpaceError
                || error.domain == NSPOSIXErrorDomain && error.code == ENOSPC { return .full }
            next = error.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        return .unreadable(name)
    }
}

extension NSItemProvider {
    fileprivate func has(_ type: UTType) -> Bool { hasItemConformingToTypeIdentifier(type.identifier) }
}
