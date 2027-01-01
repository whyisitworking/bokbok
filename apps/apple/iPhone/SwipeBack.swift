import SwiftUI

/// With the system's bar hidden, its swipe from the edge is off. This gives the recogniser a delegate again.
/// On the first page, which stays for as long as the app.
struct SwipeBack: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> SwipeBackController { SwipeBackController() }
    func updateUIViewController(_ controller: SwipeBackController, context: Context) {}
}

final class SwipeBackController: UIViewController, UIGestureRecognizerDelegate {
    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        take()
    }
    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        take()
    }

    private func take() { navigationController?.interactivePopGestureRecognizer?.delegate = self }

    func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
        // On the first page a swipe would leave the navigation stuck.
        (navigationController?.viewControllers.count ?? 0) > 1
    }
}
