# Opening ORSS on a Mac

**At the end:** ORSS is open on your Mac, started from the download.

No download is published yet. Until then, [build it from source](install.md). This page is what the first Mac download will need. It is `ORSS-macos-arm64.dmg`, for Macs with Apple silicon and macOS 14 or later.

## The first time

ORSS is **not signed with an Apple Developer ID and not notarised**, because the project does not pay for an Apple developer membership. macOS therefore cannot tell who made it and says it could not check it for malicious software. That is true: the check has not been made. To open it anyway:

1. Open `ORSS-macos-arm64.dmg` and drag ORSS to Applications.
2. Double-click ORSS there. In the message, choose **Done**, not Move to Trash.
3. Within about an hour, open System Settings, **Privacy & Security**, scroll down to Security and choose **Open Anyway**.
4. Confirm again and give your password. On a managed Mac an administrator may be needed. macOS asks all this once.

**We have not tried these steps ourselves** with a downloaded copy, and not on macOS 14. They follow Apple's pages ([Safely open apps on your Mac](https://support.apple.com/102445)) and reports of others. We have also not tried whether one **Open Anyway** covers every program inside ORSS.

Do not turn Gatekeeper or another protection off for it. You can compare the download with `SHA256SUMS` on the release page.

## After that

| | |
|---|---|
| Start | double-click ORSS. It opens in your browser and has no Dock icon |
| Back to it | double-click it again |
| End it | **Quit ORSS** in the Studio |
| After an update | if the old version is still running, a dialog offers **Quit the old one** (running work in it stops) or **Cancel** |
| Move ORSS to your Applications folder | ORSS does not run from the disk image. If it is already in Applications, move it to the Desktop and back with Finder, then open it again |
| It does not start | the dialog names a log in `~/Library/Logs/ORSS` in your home folder |

The licences are in the `Licences` folder of the disk image.

The application also holds the command line: see [With the download](command-line.md#with-the-download).

**Next:** [Your first image](getting-started.md)
