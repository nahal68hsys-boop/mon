"""Offline Ed25519 license activation dialog."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from typing import Callable

try:  # UI dependencies are optional for core-only test environments.
    import customtkinter as ctk
except ImportError:  # pragma: no cover - exercised on core-only environments
    ctk = None

from security.license_manager import LicenseManager


if ctk is not None:
    class ActivationDialog(ctk.CTkToplevel):
        def __init__(
            self,
            master,
            device_id: str,
            license_manager: LicenseManager | None = None,
            on_activated: Callable[[], None] | None = None,
        ) -> None:
            super().__init__(master)
            self.title("Activate BanglaTranscriber Pro")
            self.geometry("560x330")
            self.resizable(False, False)
            self.transient(master)
            self.grab_set()
            self.device_id = device_id
            self.license_manager = license_manager or LicenseManager()
            self.on_activated = on_activated

            frame = ctk.CTkFrame(self, corner_radius=14)
            frame.pack(fill="both", expand=True, padx=18, pady=18)
            ctk.CTkLabel(frame, text="Activate your lifetime license", font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w", padx=18, pady=(16, 5))
            ctk.CTkLabel(frame, text="Send this Device ID to the administrator to receive your offline license key.", wraplength=490, justify="left").pack(anchor="w", padx=18, pady=(0, 12))

            ctk.CTkLabel(frame, text="YOUR DEVICE ID", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=18)
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=(5, 14))
            self.device_entry = ctk.CTkEntry(row, height=38)
            self.device_entry.pack(side="left", fill="x", expand=True)
            self.device_entry.insert(0, device_id)
            self.device_entry.configure(state="readonly")
            ctk.CTkButton(row, text="Copy ID", width=90, command=self._copy_device_id).pack(side="left", padx=(8, 0))

            ctk.CTkLabel(frame, text="LICENSE KEY", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=18)
            self.key_entry = ctk.CTkEntry(frame, height=40, placeholder_text="Paste your BTP1 license key")
            self.key_entry.pack(fill="x", padx=18, pady=(5, 10))
            self.status_label = ctk.CTkLabel(frame, text="Activation works completely offline.", anchor="w", text_color=("#555555", "#bbbbbb"))
            self.status_label.pack(fill="x", padx=18, pady=(0, 10))
            ctk.CTkButton(frame, text="Activate License", height=40, command=self._activate).pack(fill="x", padx=18, pady=(0, 16))
            self.key_entry.bind("<Return>", lambda _event: self._activate())

        def _copy_device_id(self) -> None:
            self.clipboard_clear()
            self.clipboard_append(self.device_id)
            self.status_label.configure(text="Device ID copied.")

        def _activate(self) -> None:
            key = self.key_entry.get().strip()
            if not key:
                self.status_label.configure(text="Enter the license key first.", text_color="#d97706")
                return
            try:
                self.license_manager.activate(key, self.device_id)
            except Exception as exc:
                self.status_label.configure(text=str(exc), text_color="#dc2626")
                return
            messagebox.showinfo("Activation successful", "Your Pro lifetime license is activated on this device.", parent=self)
            if self.on_activated:
                self.on_activated()
            self.destroy()
else:
    class ActivationDialog:  # pragma: no cover - dependency guard
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("CustomTkinter is not installed. Run: pip install -r requirements.txt")
