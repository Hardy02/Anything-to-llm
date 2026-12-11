Anything to LLM for Mac (Apple silicon: M1 or newer)

1. Drag "Anything to LLM" into the Applications folder.
2. The first time, open it like this, because the app is not signed by Apple:
   - Right-click (or Control-click) the app in Applications and pick "Open", then "Open".
   - If macOS only offers "Done" or "Move to Bin": open System Settings > Privacy & Security,
     scroll down, and click "Open Anyway" next to "Anything to LLM".
   - If macOS says the app "is damaged", open Terminal and run:
       xattr -cr "/Applications/Anything to LLM.app"
3. The app opens in your web browser. It runs only on your Mac and works offline.
   Training uses the Mac's GPU (Metal) automatically.

Your models are saved in the "Anything to LLM" folder in your home folder.
To close the app, click "Quit" at the top right of its page.
