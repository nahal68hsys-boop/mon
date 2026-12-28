"""BanglaTranscriber Pro desktop application entry point."""
from __future__ import annotations

import os
import sys

# A windowed (no console) Windows build has no stdout/stderr, which makes the
# progress bars used during model downloads fail. Give them a harmless sink.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test":
        from core.smoke_test import run
        return run(sys.argv[2])
    try:
        from ui.main_window import MainWindow
        app = MainWindow()
        app.mainloop()
        return 0
    except Exception as exc:
        message = f"BanglaTranscriber Pro could not start: {exc}"
        print(message, file=sys.stderr)
        try:
            import tkinter.messagebox as messagebox
            messagebox.showerror("BanglaTranscriber Pro", message)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
