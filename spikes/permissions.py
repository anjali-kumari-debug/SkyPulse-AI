"""M0: report macOS permissions without prompting for them."""
import Quartz
from ApplicationServices import AXIsProcessTrusted
print("screen recording :", Quartz.CGPreflightScreenCaptureAccess())
print("accessibility    :", AXIsProcessTrusted())
print("input monitoring :", Quartz.CGPreflightListenEventAccess())
