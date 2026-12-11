# iOS layer

```
SmishGuardCore/                        Swift package: analyzer + scorer + tests
SmishGuardApp/
  SmishGuardApp.xcodeproj              app + extension targets
  SmishGuardApp/ContentView.swift      paste-a-message demo screen
  MessageFilter/                       the extension target
    MessageFilterExtension.swift       the handler
    Info.plist
```

The handler lives **only** inside the extension target. An earlier reference
copy at `ios/MessageFilterExtension/` was deleted: two copies of a file where
one is built and one is not is exactly how they drift apart.

## Why a Swift package, and why it is tested on macOS

`SmishGuardCore` declares `.macOS(.v14)` alongside `.iOS(.v17)` so `swift test`
runs on the host — no simulator, no signing, no device. The test suite is the
real guarantee of this project: it checks the Swift scorer against scikit-learn
across the entire corpus.

```bash
python -I scripts/export_linear_model.py     # writes artifacts/ (gitignored)
cd ios/SmishGuardCore && swift test
```

Current result: **max |Δp| = 5.55e-16 over 9,130 rows, 0 label disagreements.**
13 tests across 4 suites. The handler also typechecks clean against the
iOS 27.2 SDK in Swift 6 language mode — though that was a single-module check;
the Xcode build is the real cross-module test.
That is floating-point epsilon — the Swift reimplementation is exact.

The analyzer is the part that is easy to get subtly wrong. Documented traps, all
covered by fixtures generated from sklearn's own `build_analyzer()`:

| trap | why it bites |
|---|---|
| lowercase **then** strip accents | reversing the order changes `CAFÉ` |
| iterate `unicodeScalars`, not `Character` | Swift Characters are grapheme clusters; Python iterates code points |
| `strip_accents="unicode"` = NFKD + drop **canonical combining class ≠ 0** | not the same as general category `Mn` |
| `\w` = `isalnum() or "_"` | ICU's `\w` disagrees, so the predicate is hand-rolled |
| `\b\w\w+\b` drops length-1 tokens | `u` and `½` both vanish |

`LinearModel` refuses to load an export whose `vectorizer_params` differ from
what it implements, rather than scoring differently in silence.

## Wiring it up in Xcode (do this yourself — it needs your Apple ID)

1. **Create the app.** Xcode → New Project → iOS App, name `SmishGuardApp`,
   save into `ios/`.
2. **Add the extension.** File → New → Target → **Message Filter Extension**,
   Product Name `MessageFilter`. The handler is already written into
   `SmishGuardApp/MessageFilter/MessageFilterExtension.swift`.

   Two things the template gets wrong for this project, both already fixed:
   - It plants `ILMessageFilterExtensionNetworkURL` pointing at
     `example-sms-filter-application.com` in Info.plist. That declares a server
     to defer messages to. This filter is offline by design, so the key is
     removed — leaving it would contradict the privacy claim.
   - It stubs `ILMessageFilterCapabilitiesQueryHandling` with TODO sub-actions.
     Ours conforms but returns an empty response: that struct carries only
     *transactional* and *promotional* sub-actions, and this filter emits
     `.junk`, which is neither.
3. **Add the package.** File → Add Package Dependencies → Add Local →
   select `ios/SmishGuardCore`. Add it to **both** targets.
4. **Bundle the model.** Drag `artifacts/model.json` into the **extension**
   target (and the app target if the host UI scores too). In the sheet,
   **uncheck "Copy items if needed"** and add it as a reference. If Xcode
   copies it, the file the app ships and the file `swift test` checks parity
   against become two different files that can drift apart silently.
   Each target getting its own bundled reference avoids needing an App Group.
5. **Signing.** Select your Personal Team on both targets.
6. **Run on your iPhone.** This is the real test — whether a free Apple ID can
   install an Identity Lookup extension at all is unverified.

One API trap, already handled in the committed handler: the Objective-C
selector is `handleQueryRequest:context:completion:`, but `IdentityLookup.apinotes`
renames it for Swift to **`handle(_:context:completion:)`**. Using the ObjC
spelling compiles fine as an unrelated method and simply never gets called.

## Testing the filter on a device

- Settings → Messages → Unknown & Spam → enable **SmishGuardApp**.
  Only one filter can be active at a time.
- The extension is invoked **only** for SMS/MMS from senders **not in your
  Contacts**, and **never for iMessage**. Both conditions bite:
  - If the sender is saved in Contacts, iOS delivers directly and the
    extension never runs. Delete the contact first, or have them text
    from a number you have not saved.
  - If the sender has an iPhone the message goes as iMessage (blue) and
    the filter never sees it. The sender needs to be on Android, or to
    turn iMessage off, so it arrives as SMS (green).
  A friend who meets both conditions is enough; a second phone of your
  own is not required.
- A flagged message does not arrive silently: it lands under
  **Messages → Filters → Junk**, not in the main list. Check there, and
  confirm the verdict in Console.app — select the iPhone, then filter on
  subsystem `com.smishguard.filter` (category `classify`). The handler
  logs `action=junk` or `action=none` once per message.
- The Simulator cannot deliver SMS to the filter. For demo video purposes,
  build a "paste a message" screen in the host app — that exercises the same
  `LinearModel` code path and runs anywhere.
