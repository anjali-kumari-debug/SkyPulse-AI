// A private AppKit target. Only its own views can be rendered or clicked.
import AppKit

final class Panel: NSView {
    override var isFlipped: Bool { true }
}

final class Demo: NSObject {
    let panel = Panel(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
    let search = NSButton(title: "Search", target: nil, action: nil)
    let status = NSTextField(labelWithString: "Ready")
    var clicks = 0

    override init() {
        super.init()
        panel.wantsLayer = true
        panel.layer?.backgroundColor = NSColor.windowBackgroundColor.cgColor
        let title = NSTextField(labelWithString: "SkyPulse   /   Native demo")
        title.font = .boldSystemFont(ofSize: 24)
        title.frame = NSRect(x: 36, y: 40, width: 560, height: 40)
        panel.addSubview(title)
        status.frame = NSRect(x: 36, y: 112, width: 560, height: 40)
        panel.addSubview(status)
        search.frame = NSRect(x: 48, y: 234, width: 160, height: 36)
        search.target = self
        search.action = #selector(clicked)
        panel.addSubview(search)
    }

    @objc func clicked() {
        clicks += 1
        status.stringValue = "Search clicked (\(clicks))"
    }

    func handle(_ line: String) -> String {
        guard panel.window?.isVisible == true else { return "closed" }
        switch line {
        case "count": return String(clicks)
        case "snapshot":
            panel.displayIfNeeded()
            guard let bitmap = panel.bitmapImageRepForCachingDisplay(in: panel.bounds)
                else { return "error" }
            panel.cacheDisplay(in: panel.bounds, to: bitmap)
            return bitmap.representation(using: .png, properties: [:])?.base64EncodedString() ?? "error"
        default:
            let parts = line.split(separator: " ")
            guard parts.count == 3, ["check", "click"].contains(parts[0]),
                  let x = Int(parts[1]), let y = Int(parts[2]),
                  search.isEnabled, !search.isHidden else { return "denied" }
            // The normalized target uses our flipped panel. NSView.hitTest takes
            // a point in the parent coordinate system, with the opposite Y axis.
            let point = panel.convert(NSPoint(x: x, y: y), to: panel.superview)
            guard panel.hitTest(point) === search else { return "denied" }
            if parts[0] == "click" { search.performClick(nil) }
            return "ok"
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let demo = Demo()
let window = NSWindow(contentRect: demo.panel.bounds, styleMask: [.titled, .closable],
                      backing: .buffered, defer: false)
window.title = "SkyPulse AI"
window.isReleasedWhenClosed = false
window.contentView = demo.panel
window.center()
window.orderFrontRegardless()
DispatchQueue.global().async {
    while let request = readLine() {
        DispatchQueue.main.sync {
            autoreleasepool {
                let answer = demo.handle(request)
                FileHandle.standardOutput.write(Data((answer + "\n").utf8))
            }
        }
    }
    DispatchQueue.main.async { app.terminate(nil) }
}
app.run()
