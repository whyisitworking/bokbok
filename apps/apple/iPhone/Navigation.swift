import SwiftUI

/// What SwiftUI leaves to the navigation controller. On the first page, which stays for as long as the app.
///
/// With the system's bar hidden, its swipe from the edge is off: the recogniser gets a delegate again. And the keyboard
/// has to wait until a page over this one is gone, else nothing moves out of its way.
struct Navigation: UIViewControllerRepresentable {
    let wantsKeyboard: Bool
    let raiseKeyboard: () -> Void

    func makeUIViewController(context: Context) -> NavigationProbe { NavigationProbe() }

    func updateUIViewController(_ controller: NavigationProbe, context: Context) {
        controller.whenInSight = wantsKeyboard ? raiseKeyboard : nil
    }
}

final class NavigationProbe: UIViewController, UIGestureRecognizerDelegate {
    /// Done once, as soon as no transition is under way.
    var whenInSight: (() -> Void)? {
        // After SwiftUI's update, which may only now begin the transition.
        didSet { if whenInSight != nil { DispatchQueue.main.async { self.act() } } }
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        take()
        DispatchQueue.main.async { self.act() }
    }
    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        take()
    }

    private func act() {
        // While this page is still away, viewDidAppear is yet to come.
        guard let work = whenInSight, viewIfLoaded?.window != nil else { return }
        if let transition = navigationController?.transitionCoordinator {
            transition.animate(alongsideTransition: nil) { _ in DispatchQueue.main.async { self.act() } }
            return
        }
        whenInSight = nil
        work()
    }

    private func take() { navigationController?.interactivePopGestureRecognizer?.delegate = self }

    func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
        // On the first page a swipe would leave the navigation stuck.
        (navigationController?.viewControllers.count ?? 0) > 1
    }
}
