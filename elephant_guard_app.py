import customtkinter
from customtkinter import CTkImage
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import queue
import time
import os
import sys
import json
import sqlite3
import csv
import requests
from dataclasses import dataclass
from collections import deque
from tkinter import filedialog
import multiprocessing
import hashlib
import shutil

# =============================================================================
# CONFIGURATION
# =============================================================================

TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
CHAT_ID = "YOUR_TELEGRAM_CHAT_ID"

COLORS = {
    "bg_dark":       "#0a0e17",
    "bg_panel":      "#111827",
    "bg_card":       "#1a2332",
    "bg_card_hover": "#1e2d42",
    "accent_green":  "#00ff88",
    "accent_red":    "#ff3b3b",
    "accent_amber":  "#ffaa00",
    "accent_blue":   "#3b82f6",
    "text_primary":  "#e2e8f0",
    "text_secondary":"#64748b",
    "border":        "#1e293b",
}

VIDEO_W, VIDEO_H = 880, 495
CONFIG_FILE = "config.json"
EVIDENCE_FOLDER = "alert_evidence"
DB_FILE = "detection_log.db"


@dataclass
class AlertRecord:
    timestamp: float
    confidence: float
    image_path: str
    telegram_sent: bool


def resolve_path(filename: str) -> str:
    if getattr(sys, 'frozen', False):
        exe_path = os.path.join(os.path.dirname(sys.executable), filename)
        if os.path.exists(exe_path):
            return exe_path
        bundle_path = os.path.join(getattr(sys, '_MEIPASS', ''), filename)
        if os.path.exists(bundle_path):
            return bundle_path
        return exe_path
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, filename)


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class ElephantGuardApp(customtkinter.CTk):

    def __init__(self):
        super().__init__()

        # Window setup
        self.title("Jumbo Informer")
        self.configure(fg_color=COLORS["bg_dark"])
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # Set window icon
        icon_path = resolve_path("general/app_icon.ico")
        if os.path.exists(icon_path):
            self.iconbitmap(icon_path)

        # State
        self._stop_event = threading.Event()
        self._stop_event.set()
        self._update_queue = queue.Queue(maxsize=10)
        self._alert_queue = queue.Queue()  # Unlimited — alerts must never be dropped
        self._worker_thread = None
        self._alert_log = deque(maxlen=50)
        self._detections_today = 0
        self._start_time = 0.0
        self._last_alert_time = 0.0
        self._alert_cooldown = 30
        self._model = None
        self._is_running = False

        # Load config
        self._config = self._load_config()

        # Ensure evidence folder
        os.makedirs(resolve_path(EVIDENCE_FOLDER), exist_ok=True)

        # Initialize detection database
        self._init_db()

        # Show login or registration screen
        self.geometry("500x550")
        self.minsize(500, 550)
        self.resizable(False, False)
        self._center_window(500, 550)
        self._build_login_screen()

    def _center_window(self, w, h):
        sx = self.winfo_screenwidth()
        sy = self.winfo_screenheight()
        x = (sx - w) // 2
        y = (sy - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

    def _hash_password(self, password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def _build_login_screen(self):
        has_account = "username" in self._config and "password_hash" in self._config
        self._login_frame = customtkinter.CTkFrame(self, fg_color=COLORS["bg_panel"],
                                                     corner_radius=16)
        self._login_frame.place(relx=0.5, rely=0.5, anchor="center")

        # FPMSB Logo
        logo_img_path = resolve_path("general/fpmsb_logo.png")
        if os.path.exists(logo_img_path):
            pil_logo = Image.open(logo_img_path)
            # Scale to fit login frame width with padding
            display_w = 250
            aspect = pil_logo.height / pil_logo.width
            display_h = int(display_w * aspect)
            pil_logo = pil_logo.resize((display_w * 2, display_h * 2), Image.LANCZOS)
            self._login_logo = CTkImage(light_image=pil_logo, dark_image=pil_logo, size=(display_w, display_h))
            logo_label = customtkinter.CTkLabel(self._login_frame, image=self._login_logo, text="")
            logo_label.pack(padx=20, pady=(25, 2))

        site_label = customtkinter.CTkLabel(self._login_frame, text="FPMSB Bukit Kuantan",
                                             font=("Segoe UI", 13, "bold"),
                                             text_color=COLORS["text_secondary"])
        site_label.pack(pady=(0, 15))

        mode_text = "Login to continue" if has_account else "Create your account"
        mode_label = customtkinter.CTkLabel(self._login_frame, text=mode_text,
                                             font=("Segoe UI", 13),
                                             text_color=COLORS["text_secondary"])
        mode_label.pack(pady=(0, 12))

        # Username
        self._login_user = customtkinter.CTkEntry(
            self._login_frame, placeholder_text="Username", width=280, height=40,
            font=("Segoe UI", 13),
            fg_color=COLORS["bg_card"], border_color=COLORS["border"],
            text_color=COLORS["text_primary"])
        self._login_user.pack(pady=(0, 10))

        # Password
        self._login_pass = customtkinter.CTkEntry(
            self._login_frame, placeholder_text="Password", width=280, height=40,
            font=("Segoe UI", 13), show="*",
            fg_color=COLORS["bg_card"], border_color=COLORS["border"],
            text_color=COLORS["text_primary"])
        self._login_pass.pack(pady=(0, 5))

        # Error label
        self._login_error = customtkinter.CTkLabel(
            self._login_frame, text="", font=("Segoe UI", 11),
            text_color=COLORS["accent_red"])
        self._login_error.pack(pady=(0, 8))

        # Button
        btn_text = "Login" if has_account else "Create Account"
        action = self._do_login if has_account else self._do_register
        btn = customtkinter.CTkButton(
            self._login_frame, text=btn_text, width=280, height=42,
            font=("Segoe UI", 14, "bold"),
            fg_color=COLORS["accent_blue"],
            hover_color="#2563eb",
            text_color="#ffffff",
            corner_radius=10,
            command=action)
        btn.pack(pady=(0, 10))

        # Reset credentials link (only if account exists)
        if has_account:
            reset_btn = customtkinter.CTkButton(
                self._login_frame, text="Reset Username & Password",
                width=280, height=30,
                font=("Segoe UI", 11),
                fg_color="transparent",
                hover_color=COLORS["bg_card"],
                text_color=COLORS["text_secondary"],
                command=self._do_reset_credentials)
            reset_btn.pack(pady=(0, 20))
        else:
            # Spacer for consistent layout
            spacer = customtkinter.CTkLabel(self._login_frame, text="", height=10)
            spacer.pack(pady=(0, 15))

        # Bind Enter key
        self._login_pass.bind("<Return>", lambda e: action())
        self._login_user.bind("<Return>", lambda e: self._login_pass.focus())
        self._login_user.focus()

    def _do_register(self):
        username = self._login_user.get().strip()
        password = self._login_pass.get().strip()
        if len(username) < 3:
            self._login_error.configure(text="Username must be at least 3 characters")
            return
        if len(password) < 4:
            self._login_error.configure(text="Password must be at least 4 characters")
            return
        self._config["username"] = username
        self._config["password_hash"] = self._hash_password(password)
        with open(resolve_path(CONFIG_FILE), "w") as f:
            json.dump(self._config, f, indent=2)
        self._enter_main_app()

    def _do_login(self):
        username = self._login_user.get().strip()
        password = self._login_pass.get().strip()
        if (username == self._config.get("username") and
                self._hash_password(password) == self._config.get("password_hash")):
            self._enter_main_app()
        else:
            self._login_error.configure(text="Invalid username or password")

    def _do_reset_credentials(self):
        self._config.pop("username", None)
        self._config.pop("password_hash", None)
        with open(resolve_path(CONFIG_FILE), "w") as f:
            json.dump(self._config, f, indent=2)
        self._login_frame.destroy()
        self._build_login_screen()

    def _enter_main_app(self):
        self._login_frame.destroy()
        self.resizable(True, True)
        self.geometry("1380x800")
        self.minsize(1200, 700)
        self._center_window(1380, 800)

        # Build main UI
        self._build_ui()

        # Populate from config
        if self._config.get("camera_source"):
            self.source_entry.insert(0, self._config["camera_source"])
        if self._config.get("confidence"):
            self.confidence_slider.set(self._config["confidence"])
            self._update_confidence_label(self._config["confidence"])

        # Show guide if not dismissed
        if not self._config.get("hide_guide", False):
            self.after(300, self._show_guide)

    # =========================================================================
    # HOW TO USE GUIDE
    # =========================================================================

    def _show_guide(self):
        self._guide_window = customtkinter.CTkToplevel(self)
        self._guide_window.title("How to Use - FPMSB")
        self._guide_window.geometry("620x580")
        self._guide_window.resizable(False, False)
        self._guide_window.configure(fg_color=COLORS["bg_dark"])
        self._guide_window.transient(self)
        self._guide_window.grab_set()

        # Center on parent
        self.update_idletasks()
        px = self.winfo_x() + (self.winfo_width() - 620) // 2
        py = self.winfo_y() + (self.winfo_height() - 580) // 2
        self._guide_window.geometry(f"620x580+{px}+{py}")

        # Set icon
        icon_path = resolve_path("general/app_icon.ico")
        if os.path.exists(icon_path):
            self._guide_window.after(200, lambda: self._guide_window.iconbitmap(icon_path))

        # Main frame
        frame = customtkinter.CTkFrame(self._guide_window, fg_color=COLORS["bg_panel"],
                                        corner_radius=12)
        frame.pack(fill="both", expand=True, padx=15, pady=15)

        # Title
        title = customtkinter.CTkLabel(frame, text="How to Use FPMSB",
                                        font=("Consolas", 22, "bold"),
                                        text_color=COLORS["text_primary"])
        title.pack(pady=(20, 5))

        subtitle = customtkinter.CTkLabel(frame, text="AI Elephant Detection System",
                                           font=("Segoe UI", 11),
                                           text_color=COLORS["text_secondary"])
        subtitle.pack(pady=(0, 15))

        # Guide content
        guide_text = (
            "STEP 1: SET CAMERA SOURCE\n"
            "Enter your RTSP camera URL in the Camera Source field.\n"
            "Example: rtsp://admin:password@192.168.1.100:554/stream\n"
            "Or type 0 for laptop webcam, or click Browse for a video file.\n"
            "\n"
            "STEP 2: ADJUST CONFIDENCE\n"
            "Use the Confidence slider to set detection sensitivity.\n"
            "Higher value = fewer false alarms (recommended: 0.80 - 0.90).\n"
            "Lower value = detects more but may have false positives.\n"
            "\n"
            "STEP 3: START SURVEILLANCE\n"
            "Click the green START button to begin monitoring.\n"
            "The video feed will appear with real-time AI detection.\n"
            "\n"
            "STEP 4: AUTOMATIC ALERTS\n"
            "When an elephant is detected, the system will:\n"
            "  - Draw a bounding box on the video feed\n"
            "  - Save a screenshot to the alert_evidence folder\n"
            "  - Send a photo alert via Telegram instantly\n"
            "  - Log the detection in the Alert Log sidebar\n"
            "\n"
            "STEP 5: STOP SURVEILLANCE\n"
            "Click the red STOP button to end monitoring.\n"
            "Your camera source is saved automatically for next time."
        )

        content = customtkinter.CTkTextbox(
            frame, font=("Segoe UI", 12), width=550, height=320,
            fg_color=COLORS["bg_card"], text_color=COLORS["text_primary"],
            border_color=COLORS["border"], border_width=1,
            corner_radius=8, wrap="word", activate_scrollbars=True
        )
        content.pack(padx=20, pady=(0, 10))
        content.insert("1.0", guide_text)
        content.configure(state="disabled")

        # Checkbox - do not show again
        self._guide_checkbox_var = customtkinter.BooleanVar(value=False)
        checkbox = customtkinter.CTkCheckBox(
            frame, text="Understood, do not show again",
            font=("Segoe UI", 12),
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["accent_blue"],
            hover_color="#2563eb",
            border_color=COLORS["border"],
            variable=self._guide_checkbox_var
        )
        checkbox.pack(pady=(0, 10))

        # Close button
        close_btn = customtkinter.CTkButton(
            frame, text="Got it!", width=200, height=40,
            font=("Segoe UI", 14, "bold"),
            fg_color=COLORS["accent_blue"],
            hover_color="#2563eb",
            text_color="#ffffff",
            corner_radius=10,
            command=self._close_guide
        )
        close_btn.pack(pady=(0, 20))

    def _close_guide(self):
        if self._guide_checkbox_var.get():
            self._config["hide_guide"] = True
            with open(resolve_path(CONFIG_FILE), "w") as f:
                json.dump(self._config, f, indent=2)
        self._guide_window.destroy()

    # =========================================================================
    # DETECTION HISTORY WINDOW
    # =========================================================================

    def _show_history(self):
        import datetime
        import tkinter as tk

        win = customtkinter.CTkToplevel(self)
        win.title("Detection History - Jumbo Informer")
        win.geometry("950x780")
        win.minsize(800, 650)
        win.configure(fg_color=COLORS["bg_dark"])
        win.transient(self)

        # Center on parent
        self.update_idletasks()
        px = self.winfo_x() + (self.winfo_width() - 950) // 2
        py = self.winfo_y() + (self.winfo_height() - 780) // 2
        win.geometry(f"950x780+{px}+{py}")

        icon_path = resolve_path("general/app_icon.ico")
        if os.path.exists(icon_path):
            win.after(200, lambda: win.iconbitmap(icon_path))

        # Main frame
        main = customtkinter.CTkFrame(win, fg_color=COLORS["bg_panel"], corner_radius=12)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        # Title row with maximize toggle
        title_row = customtkinter.CTkFrame(main, fg_color="transparent")
        title_row.pack(fill="x", padx=15, pady=(12, 8))
        customtkinter.CTkLabel(title_row, text="DETECTION HISTORY",
                               font=("Consolas", 20, "bold"),
                               text_color=COLORS["text_primary"]).pack(side="left")

        def _toggle_maximize():
            if win.state() == "zoomed":
                win.state("normal")
            else:
                win.state("zoomed")

        customtkinter.CTkButton(title_row, text="Maximize", width=80, height=28,
                                font=("Segoe UI", 10),
                                fg_color=COLORS["bg_card"],
                                hover_color=COLORS["bg_card_hover"],
                                text_color=COLORS["text_primary"],
                                corner_radius=6,
                                command=_toggle_maximize).pack(side="right")

        # --- Summary Cards ---
        stats_frame = customtkinter.CTkFrame(main, fg_color="transparent")
        stats_frame.pack(fill="x", padx=15, pady=(0, 8))
        for i in range(3):
            stats_frame.grid_columnconfigure(i, weight=1)

        today_count, week_count, month_count = self._query_stats()
        stat_data = [
            ("TODAY", str(today_count), COLORS["accent_red"]),
            ("THIS WEEK", str(week_count), COLORS["accent_amber"]),
            ("THIS MONTH", str(month_count), COLORS["accent_green"]),
        ]
        for i, (label, value, color) in enumerate(stat_data):
            card = customtkinter.CTkFrame(stats_frame, fg_color=COLORS["bg_card"], corner_radius=10, height=70)
            card.grid(row=0, column=i, padx=5, sticky="nsew")
            card.grid_propagate(False)
            card.grid_columnconfigure(0, weight=1)
            customtkinter.CTkLabel(card, text=label, font=("Segoe UI", 9),
                                   text_color=COLORS["text_secondary"]).grid(row=0, column=0, pady=(12, 0))
            customtkinter.CTkLabel(card, text=value, font=("Consolas", 24, "bold"),
                                   text_color=color).grid(row=1, column=0, pady=(0, 10))

        # --- Chart Controls (Row 1: Range dropdown + Date entries) ---
        chart_ctrl_1 = customtkinter.CTkFrame(main, fg_color="transparent")
        chart_ctrl_1.pack(fill="x", padx=15, pady=(0, 3))

        customtkinter.CTkLabel(chart_ctrl_1, text="GRAPH",
                               font=("Segoe UI", 9, "bold"),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(0, 8))

        # State
        range_state = {"from": datetime.date.today() - datetime.timedelta(days=6),
                       "to": datetime.date.today()}
        chart_type = {"value": "bar"}
        time_state = {"start_hour": 0, "end_hour": 24}

        # Range presets
        range_presets = {
            "Past 7 Days": 6, "Past 5 Days": 4, "Past 3 Days": 2,
            "Past 2 Days": 1, "Today": 0, "Yesterday": -1,
            "This Week": "week", "This Month": "month",
            "Past 14 Days": 13, "Past 30 Days": 29, "Custom Range": "custom",
        }
        preset_names = ["Today", "Yesterday", "Past 2 Days", "Past 3 Days",
                         "Past 5 Days", "Past 7 Days", "Past 14 Days",
                         "Past 30 Days", "This Week", "This Month", "Custom Range"]

        def _on_preset_change(choice):
            today = datetime.date.today()
            val = range_presets[choice]
            if val == "custom":
                # Don't change dates — let user edit From/To manually
                return
            elif val == "week":
                range_state["from"] = today - datetime.timedelta(days=today.weekday())
                range_state["to"] = today
            elif val == "month":
                range_state["from"] = today.replace(day=1)
                range_state["to"] = today
            elif val == -1:  # Yesterday
                range_state["from"] = today - datetime.timedelta(days=1)
                range_state["to"] = today - datetime.timedelta(days=1)
            else:
                range_state["from"] = today - datetime.timedelta(days=val)
                range_state["to"] = today
            # Update date entries
            from_entry.delete(0, "end")
            from_entry.insert(0, range_state["from"].strftime("%d/%m/%Y"))
            to_entry.delete(0, "end")
            to_entry.insert(0, range_state["to"].strftime("%d/%m/%Y"))
            # Sync time from dropdowns before refresh
            _sync_time_from_dropdowns()
            _refresh_chart()

        range_dropdown = customtkinter.CTkOptionMenu(
            chart_ctrl_1, values=preset_names, width=140, height=28,
            font=("Segoe UI", 10), dropdown_font=("Segoe UI", 10),
            fg_color=COLORS["bg_card"], button_color=COLORS["bg_card_hover"],
            button_hover_color=COLORS["accent_blue"],
            dropdown_fg_color=COLORS["bg_panel"],
            dropdown_hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            command=_on_preset_change)
        range_dropdown.set("Past 7 Days")
        range_dropdown.pack(side="left", padx=(0, 10))

        # From / To date entries
        customtkinter.CTkLabel(chart_ctrl_1, text="From:", font=("Segoe UI", 10),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(0, 2))
        from_entry = customtkinter.CTkEntry(chart_ctrl_1, width=88, height=26, font=("Consolas", 10),
                                             fg_color=COLORS["bg_card"], text_color=COLORS["text_primary"],
                                             border_color=COLORS["border"])
        from_entry.pack(side="left", padx=2)
        from_entry.insert(0, range_state["from"].strftime("%d/%m/%Y"))

        customtkinter.CTkLabel(chart_ctrl_1, text="To:", font=("Segoe UI", 10),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(6, 2))
        to_entry = customtkinter.CTkEntry(chart_ctrl_1, width=88, height=26, font=("Consolas", 10),
                                           fg_color=COLORS["bg_card"], text_color=COLORS["text_primary"],
                                           border_color=COLORS["border"])
        to_entry.pack(side="left", padx=2)
        to_entry.insert(0, range_state["to"].strftime("%d/%m/%Y"))

        # Graph type toggle (right side of row 1)
        def _toggle_chart():
            chart_type["value"] = "line" if chart_type["value"] == "bar" else "bar"
            toggle_btn.configure(text=f"Mode: {chart_type['value'].title()}")
            _sync_time_from_dropdowns()
            _refresh_chart()

        toggle_btn = customtkinter.CTkButton(chart_ctrl_1, text="Mode: Bar", width=80, height=26,
                                              font=("Segoe UI", 10),
                                              fg_color=COLORS["bg_card"],
                                              hover_color=COLORS["bg_card_hover"],
                                              text_color=COLORS["accent_amber"],
                                              corner_radius=6,
                                              command=_toggle_chart)
        toggle_btn.pack(side="right", padx=3)

        # --- Chart Controls (Row 2: Time filter + Apply) ---
        chart_ctrl_2 = customtkinter.CTkFrame(main, fg_color="transparent")
        chart_ctrl_2.pack(fill="x", padx=15, pady=(0, 4))

        customtkinter.CTkLabel(chart_ctrl_2, text="Time Filter:",
                               font=("Segoe UI", 10),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(0, 4))

        # Hour options
        hour_options = ["All Day"] + [f"{h:02d}:00" for h in range(24)]

        def _on_time_from_change(choice):
            if choice == "All Day":
                time_to_dropdown.set("All Day")
            elif time_to_dropdown.get() == "All Day":
                time_to_dropdown.set("23:00")

        def _on_time_to_change(choice):
            if choice == "All Day":
                time_from_dropdown.set("All Day")
            elif time_from_dropdown.get() == "All Day":
                time_from_dropdown.set("00:00")

        time_from_dropdown = customtkinter.CTkOptionMenu(
            chart_ctrl_2, values=hour_options, width=85, height=26,
            font=("Consolas", 10), dropdown_font=("Consolas", 10),
            fg_color=COLORS["bg_card"], button_color=COLORS["bg_card_hover"],
            button_hover_color=COLORS["accent_blue"],
            dropdown_fg_color=COLORS["bg_panel"],
            dropdown_hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            command=_on_time_from_change)
        time_from_dropdown.set("All Day")
        time_from_dropdown.pack(side="left", padx=2)

        customtkinter.CTkLabel(chart_ctrl_2, text="to", font=("Segoe UI", 10),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=3)

        time_to_dropdown = customtkinter.CTkOptionMenu(
            chart_ctrl_2, values=hour_options, width=85, height=26,
            font=("Consolas", 10), dropdown_font=("Consolas", 10),
            fg_color=COLORS["bg_card"], button_color=COLORS["bg_card_hover"],
            button_hover_color=COLORS["accent_blue"],
            dropdown_fg_color=COLORS["bg_panel"],
            dropdown_hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            command=_on_time_to_change)
        time_to_dropdown.set("All Day")
        time_to_dropdown.pack(side="left", padx=2)

        # Apply button — reads ALL controls and refreshes
        def _apply_chart():
            # Read dates from entries
            try:
                d_from = datetime.datetime.strptime(from_entry.get().strip(), "%d/%m/%Y").date()
                d_to = datetime.datetime.strptime(to_entry.get().strip(), "%d/%m/%Y").date()
                if d_from > d_to:
                    d_from, d_to = d_to, d_from
                if (d_to - d_from).days > 365:
                    d_from = d_to - datetime.timedelta(days=365)
                range_state["from"] = d_from
                range_state["to"] = d_to
            except ValueError:
                pass
            # Read time from dropdowns
            _sync_time_from_dropdowns()
            _refresh_chart()

        def _sync_time_from_dropdowns():
            """Read current time dropdown values into time_state."""
            tf = time_from_dropdown.get()
            tt = time_to_dropdown.get()
            if tf == "All Day" or tt == "All Day":
                time_state["start_hour"] = 0
                time_state["end_hour"] = 24
            else:
                time_state["start_hour"] = int(tf.split(":")[0])
                time_state["end_hour"] = int(tt.split(":")[0])

        customtkinter.CTkButton(chart_ctrl_2, text="Apply", width=65, height=26,
                                font=("Segoe UI", 10, "bold"),
                                fg_color=COLORS["accent_blue"],
                                hover_color="#2563eb",
                                text_color="#ffffff",
                                corner_radius=6,
                                command=_apply_chart).pack(side="left", padx=(8, 0))

        # Time hint
        customtkinter.CTkLabel(chart_ctrl_2, text="(Overnight: e.g. 22:00 to 06:00)",
                               font=("Segoe UI", 8),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(8, 0))

        # --- Chart Area ---
        chart_frame = customtkinter.CTkFrame(main, fg_color=COLORS["bg_card"], corner_radius=10)
        chart_frame.pack(fill="x", padx=15, pady=(0, 8))

        chart_info = customtkinter.CTkLabel(chart_frame, text="",
                                             font=("Segoe UI", 9),
                                             text_color=COLORS["text_secondary"])
        chart_info.pack(pady=(6, 0))

        canvas = tk.Canvas(chart_frame, bg=COLORS["bg_card"], highlightthickness=0,
                           height=200)
        canvas.pack(fill="x", padx=15, pady=(2, 10))

        def _refresh_chart():
            canvas.delete("all")
            d_from = range_state["from"]
            d_to = range_state["to"]
            sh = time_state["start_hour"]
            eh = time_state["end_hour"]
            daily = self._query_range_counts(d_from, d_to, sh, eh)
            total = sum(c for _, c in daily)
            num_days = (d_to - d_from).days + 1
            time_text = "All Day" if (sh == 0 and eh == 24) else f"{sh:02d}:00 — {eh:02d}:00"
            chart_info.configure(
                text=f"{d_from.strftime('%d/%m/%Y')} — {d_to.strftime('%d/%m/%Y')}   |   {num_days} days   |   {time_text}   |   Total: {total} detections")

            if not daily:
                return

            canvas.update_idletasks()
            cw = canvas.winfo_width() or 800
            ch = 180
            pad_left, pad_right, pad_top, pad_bottom = 50, 20, 15, 30
            plot_w = cw - pad_left - pad_right
            plot_h = ch - pad_top - pad_bottom

            max_count = max((c for _, c in daily), default=1) or 1

            n = len(daily)

            # Draw grid lines
            for i in range(5):
                y = pad_top + int(plot_h * (1 - i / 4))
                val = int(max_count * i / 4)
                canvas.create_line(pad_left, y, cw - pad_right, y,
                                   fill=COLORS["border"], dash=(2, 4))
                canvas.create_text(pad_left - 8, y, text=str(val), anchor="e",
                                   fill=COLORS["text_secondary"], font=("Consolas", 8))

            if chart_type["value"] == "bar":
                if n <= 31:
                    bar_w = max(plot_w // n - 4, 6)
                    gap = max((plot_w - n * bar_w) // (n + 1), 2)
                else:
                    bar_w = max(plot_w // n, 2)
                    gap = 0

                for i, (lbl, count) in enumerate(daily):
                    x = pad_left + gap + i * (bar_w + gap)
                    bar_h = max(int((count / max_count) * plot_h), 2) if count > 0 else 2
                    y_top = pad_top + plot_h - bar_h
                    y_bot = pad_top + plot_h
                    color = COLORS["accent_green"] if count > 0 else COLORS["border"]
                    canvas.create_rectangle(x, y_top, x + bar_w, y_bot, fill=color, outline="")
                    # Labels: show every Nth to avoid overlap
                    if n <= 14 or i % max(n // 10, 1) == 0:
                        canvas.create_text(x + bar_w // 2, y_bot + 12, text=lbl,
                                           fill=COLORS["text_secondary"], font=("Segoe UI", 7))
                    if count > 0 and n <= 20:
                        canvas.create_text(x + bar_w // 2, y_top - 8, text=str(count),
                                           fill=COLORS["text_primary"], font=("Consolas", 8, "bold"))

            else:  # Line graph
                points = []
                step = plot_w / max(n - 1, 1)
                for i, (lbl, count) in enumerate(daily):
                    x = pad_left + int(i * step)
                    y = pad_top + plot_h - int((count / max_count) * plot_h)
                    points.append((x, y))
                    # Dot
                    r = 3 if n <= 31 else 2
                    canvas.create_oval(x - r, y - r, x + r, y + r,
                                       fill=COLORS["accent_green"], outline="")
                    # Labels
                    if n <= 14 or i % max(n // 10, 1) == 0:
                        canvas.create_text(x, pad_top + plot_h + 12, text=lbl,
                                           fill=COLORS["text_secondary"], font=("Segoe UI", 7))
                    if count > 0 and n <= 20:
                        canvas.create_text(x, y - 10, text=str(count),
                                           fill=COLORS["text_primary"], font=("Consolas", 8, "bold"))

                # Draw lines between points
                if len(points) >= 2:
                    for i in range(len(points) - 1):
                        canvas.create_line(points[i][0], points[i][1],
                                           points[i + 1][0], points[i + 1][1],
                                           fill=COLORS["accent_green"], width=2)

        # Initial chart draw (after canvas is mapped)
        win.after(100, _refresh_chart)

        # --- Date Navigation for Detection List ---
        nav_frame = customtkinter.CTkFrame(main, fg_color="transparent")
        nav_frame.pack(fill="x", padx=15, pady=(4, 3))

        customtkinter.CTkLabel(nav_frame, text="DETECTION LOG",
                               font=("Segoe UI", 9, "bold"),
                               text_color=COLORS["text_secondary"]).pack(side="left", padx=(0, 10))

        self._history_date = datetime.date.today()

        prev_btn = customtkinter.CTkButton(nav_frame, text="<", width=35, height=28,
                                            font=("Segoe UI", 12, "bold"),
                                            fg_color=COLORS["bg_card"],
                                            hover_color=COLORS["bg_card_hover"],
                                            text_color=COLORS["text_primary"],
                                            corner_radius=6,
                                            command=lambda: _change_date(-1))
        prev_btn.pack(side="left", padx=(0, 3))

        date_label = customtkinter.CTkLabel(nav_frame,
                                             text=self._history_date.strftime("%d/%m/%Y"),
                                             font=("Consolas", 13, "bold"),
                                             text_color=COLORS["text_primary"], width=100)
        date_label.pack(side="left", padx=3)

        next_btn = customtkinter.CTkButton(nav_frame, text=">", width=35, height=28,
                                            font=("Segoe UI", 12, "bold"),
                                            fg_color=COLORS["bg_card"],
                                            hover_color=COLORS["bg_card_hover"],
                                            text_color=COLORS["text_primary"],
                                            corner_radius=6,
                                            command=lambda: _change_date(1))
        next_btn.pack(side="left", padx=(3, 8))

        today_btn = customtkinter.CTkButton(nav_frame, text="Today", width=55, height=28,
                                             font=("Segoe UI", 10),
                                             fg_color=COLORS["accent_blue"],
                                             hover_color="#2563eb",
                                             text_color="#ffffff",
                                             corner_radius=6,
                                             command=lambda: _go_today())
        today_btn.pack(side="left", padx=(0, 8))

        day_count_label = customtkinter.CTkLabel(nav_frame, text="",
                                                  font=("Consolas", 10),
                                                  text_color=COLORS["text_secondary"])
        day_count_label.pack(side="left", padx=5)

        export_btn = customtkinter.CTkButton(nav_frame, text="Export CSV", width=85, height=28,
                                              font=("Segoe UI", 10),
                                              fg_color=COLORS["bg_card"],
                                              hover_color=COLORS["bg_card_hover"],
                                              text_color=COLORS["accent_amber"],
                                              corner_radius=6,
                                              command=self._export_csv)
        export_btn.pack(side="right")

        def _confirm_delete():
            """Open confirmation dialog to delete detections in the From/To date+time range."""
            try:
                d_from = datetime.datetime.strptime(from_entry.get().strip(), "%d/%m/%Y").date()
                d_to = datetime.datetime.strptime(to_entry.get().strip(), "%d/%m/%Y").date()
                if d_from > d_to:
                    d_from, d_to = d_to, d_from
            except ValueError:
                return

            # Sync time filter from dropdowns
            _sync_time_from_dropdowns()
            sh = time_state["start_hour"]
            eh = time_state["end_hour"]

            # Count how many detections will be deleted (with time filter)
            total = self._query_range_total(d_from, d_to, sh, eh)
            if total == 0:
                # Show "nothing to delete" message
                msg_win = customtkinter.CTkToplevel(win)
                msg_win.title("Delete Detections")
                msg_win.geometry("360x140")
                msg_win.resizable(False, False)
                msg_win.configure(fg_color=COLORS["bg_panel"])
                msg_win.transient(win)
                msg_win.grab_set()
                icon_path = resolve_path("general/app_icon.ico")
                if os.path.exists(icon_path):
                    msg_win.after(200, lambda: msg_win.iconbitmap(icon_path))
                customtkinter.CTkLabel(msg_win, text="No detections found in this date range.",
                                       font=("Segoe UI", 12),
                                       text_color=COLORS["text_primary"]).pack(pady=(25, 15))
                customtkinter.CTkButton(msg_win, text="OK", width=80, height=30,
                                        fg_color=COLORS["accent_blue"],
                                        hover_color="#2563eb",
                                        text_color="#ffffff",
                                        command=msg_win.destroy).pack()
                return

            # Confirmation dialog
            confirm_win = customtkinter.CTkToplevel(win)
            confirm_win.title("Confirm Delete")
            confirm_win.geometry("440x220")
            confirm_win.resizable(False, False)
            confirm_win.configure(fg_color=COLORS["bg_panel"])
            confirm_win.transient(win)
            confirm_win.grab_set()
            icon_path = resolve_path("general/app_icon.ico")
            if os.path.exists(icon_path):
                confirm_win.after(200, lambda: confirm_win.iconbitmap(icon_path))

            customtkinter.CTkLabel(confirm_win, text="DELETE DETECTIONS",
                                   font=("Consolas", 16, "bold"),
                                   text_color=COLORS["accent_red"]).pack(pady=(18, 8))

            range_text = f"{d_from.strftime('%d/%m/%Y')} — {d_to.strftime('%d/%m/%Y')}"
            time_text = "All Day" if (sh == 0 and eh == 24) else f"{sh:02d}:00 — {eh:02d}:00"
            customtkinter.CTkLabel(confirm_win,
                                   text=f"Date Range: {range_text}\nTime: {time_text}\n\nThis will permanently delete {total} detection(s)\nand their evidence images.",
                                   font=("Segoe UI", 11),
                                   text_color=COLORS["text_primary"],
                                   justify="center").pack(pady=(0, 15))

            btn_frame = customtkinter.CTkFrame(confirm_win, fg_color="transparent")
            btn_frame.pack(pady=(0, 15))

            def _do_delete():
                records, images = self._delete_detections_range(d_from, d_to, sh, eh)
                confirm_win.destroy()
                # Refresh chart and detection list
                _refresh_chart()
                _populate_list()
                # Update summary cards
                today_c, week_c, month_c = self._query_stats()
                stat_values = [today_c, week_c, month_c]
                for idx, card in enumerate(stats_frame.winfo_children()):
                    labels = [w for w in card.winfo_children()
                              if isinstance(w, customtkinter.CTkLabel)]
                    if len(labels) >= 2:
                        labels[1].configure(text=str(stat_values[idx]))
                # Show result
                result_win = customtkinter.CTkToplevel(win)
                result_win.title("Deleted")
                result_win.geometry("360x140")
                result_win.resizable(False, False)
                result_win.configure(fg_color=COLORS["bg_panel"])
                result_win.transient(win)
                result_win.grab_set()
                icon_path2 = resolve_path("general/app_icon.ico")
                if os.path.exists(icon_path2):
                    result_win.after(200, lambda: result_win.iconbitmap(icon_path2))
                customtkinter.CTkLabel(result_win,
                                       text=f"Deleted {records} record(s) and {images} image(s).",
                                       font=("Segoe UI", 12),
                                       text_color=COLORS["accent_green"]).pack(pady=(25, 15))
                customtkinter.CTkButton(result_win, text="OK", width=80, height=30,
                                        fg_color=COLORS["accent_blue"],
                                        hover_color="#2563eb",
                                        text_color="#ffffff",
                                        command=result_win.destroy).pack()

            customtkinter.CTkButton(btn_frame, text="Cancel", width=100, height=32,
                                    font=("Segoe UI", 11),
                                    fg_color=COLORS["bg_card"],
                                    hover_color=COLORS["bg_card_hover"],
                                    text_color=COLORS["text_primary"],
                                    corner_radius=6,
                                    command=confirm_win.destroy).pack(side="left", padx=10)

            customtkinter.CTkButton(btn_frame, text="Delete", width=100, height=32,
                                    font=("Segoe UI", 11, "bold"),
                                    fg_color=COLORS["accent_red"],
                                    hover_color="#cc2222",
                                    text_color="#ffffff",
                                    corner_radius=6,
                                    command=_do_delete).pack(side="left", padx=10)

        delete_btn = customtkinter.CTkButton(nav_frame, text="Delete Range", width=95, height=28,
                                              font=("Segoe UI", 10),
                                              fg_color=COLORS["bg_card"],
                                              hover_color=COLORS["bg_card_hover"],
                                              text_color=COLORS["accent_red"],
                                              corner_radius=6,
                                              command=_confirm_delete)
        delete_btn.pack(side="right", padx=(0, 8))

        # --- Detection List ---
        list_frame = customtkinter.CTkScrollableFrame(main, fg_color=COLORS["bg_dark"],
                                                       corner_radius=8)
        list_frame.pack(fill="both", expand=True, padx=15, pady=(3, 12))
        list_frame.grid_columnconfigure(0, weight=1)

        def _populate_list():
            for widget in list_frame.winfo_children():
                widget.destroy()

            date_str = self._history_date.strftime("%Y-%m-%d")
            rows = self._query_detections(date_str)

            day_count_label.configure(text=f"({len(rows)} detections)")

            if not rows:
                customtkinter.CTkLabel(list_frame, text="No detections on this date",
                                       font=("Segoe UI", 12),
                                       text_color=COLORS["text_secondary"]).pack(pady=30)
                return

            for row in rows:
                ts, conf, img_path, tg_sent, class_name = row
                card = customtkinter.CTkFrame(list_frame, fg_color=COLORS["bg_card"],
                                              corner_radius=8, height=46)
                card.pack(fill="x", padx=4, pady=2)
                card.pack_propagate(False)

                time_str = time.strftime("%H:%M:%S", time.localtime(ts))
                tg_status = "Sent" if tg_sent else "Failed"
                tg_color = COLORS["accent_green"] if tg_sent else COLORS["accent_red"]

                info = customtkinter.CTkLabel(card,
                    text=f"  {time_str}   |   Conf: {conf:.0%}   |   {class_name}",
                    font=("Consolas", 11, "bold"),
                    text_color=COLORS["text_primary"])
                info.pack(side="left", padx=8, pady=8)

                tg_label = customtkinter.CTkLabel(card, text=f"TG: {tg_status}",
                    font=("Consolas", 9), text_color=tg_color)
                tg_label.pack(side="left", padx=(10, 0), pady=8)

                if img_path and os.path.exists(img_path):
                    view_btn = customtkinter.CTkButton(card, text="View", width=50, height=24,
                        font=("Segoe UI", 10),
                        fg_color=COLORS["accent_blue"],
                        hover_color="#2563eb",
                        text_color="#ffffff",
                        corner_radius=6,
                        command=lambda p=img_path: self._show_detection_image(p))
                    view_btn.pack(side="right", padx=8, pady=8)

        def _change_date(delta):
            self._history_date += datetime.timedelta(days=delta)
            date_label.configure(text=self._history_date.strftime("%d/%m/%Y"))
            _populate_list()

        def _go_today():
            self._history_date = datetime.date.today()
            date_label.configure(text=self._history_date.strftime("%d/%m/%Y"))
            _populate_list()

        _populate_list()

    def _show_detection_image(self, image_path):
        try:
            pil_img = Image.open(image_path)
            # Scale to fit max 700x450
            w, h = pil_img.size
            scale = min(700 / w, 450 / h, 1.0)
            new_w, new_h = int(w * scale), int(h * scale)
            pil_img = pil_img.resize((new_w, new_h))

            win = customtkinter.CTkToplevel(self)
            win.title("Detection Evidence")
            win.geometry(f"{new_w + 20}x{new_h + 60}")
            win.resizable(False, False)
            win.configure(fg_color=COLORS["bg_dark"])
            win.transient(self)

            icon_path = resolve_path("general/app_icon.ico")
            if os.path.exists(icon_path):
                win.after(200, lambda: win.iconbitmap(icon_path))

            ctk_img = CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
            img_label = customtkinter.CTkLabel(win, image=ctk_img, text="")
            img_label.pack(padx=10, pady=(10, 5))
            img_label._img_ref = ctk_img

            ts_str = os.path.basename(image_path).replace("alert_", "").replace(".jpg", "")
            try:
                time_text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(ts_str)))
            except ValueError:
                time_text = os.path.basename(image_path)

            customtkinter.CTkLabel(win, text=time_text, font=("Consolas", 11),
                                   text_color=COLORS["text_secondary"]).pack(pady=(0, 10))
        except Exception:
            pass

    # =========================================================================
    # CONFIG
    # =========================================================================

    def _load_config(self) -> dict:
        try:
            with open(resolve_path(CONFIG_FILE), "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {"camera_source": "", "confidence": 0.85}

    def _save_config(self):
        config = dict(self._config)
        config["camera_source"] = self.source_entry.get().strip()
        config["confidence"] = round(self.confidence_slider.get(), 2)
        self._config = config
        with open(resolve_path(CONFIG_FILE), "w") as f:
            json.dump(config, f, indent=2)

    # =========================================================================
    # DETECTION DATABASE
    # =========================================================================

    def _init_db(self):
        db_path = resolve_path(DB_FILE)
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                confidence REAL NOT NULL,
                image_path TEXT,
                telegram_sent INTEGER DEFAULT 0,
                class_name TEXT DEFAULT 'elephant',
                camera_source TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _log_detection(self, timestamp, confidence, image_path, telegram_sent, class_name="elephant"):
        try:
            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            conn.execute(
                "INSERT INTO detections (timestamp, confidence, image_path, telegram_sent, class_name, camera_source) VALUES (?, ?, ?, ?, ?, ?)",
                (timestamp, confidence, image_path, int(telegram_sent), class_name,
                 str(getattr(self, '_camera_source', '')))
            )
            conn.commit()
            conn.close()
        except Exception:
            try:
                self._update_queue.put(("status", "DB write failed — detection not saved to history"), block=False)
            except queue.Full:
                pass

    def _ensure_disk_space(self):
        """Auto-delete oldest evidence images if disk space is below 500 MB."""
        try:
            evidence_dir = resolve_path(EVIDENCE_FOLDER)
            disk = shutil.disk_usage(evidence_dir)
            free_mb = disk.free / (1024 * 1024)
            if free_mb < 500:
                # Get all evidence images sorted oldest first
                files = sorted(
                    [os.path.join(evidence_dir, f) for f in os.listdir(evidence_dir) if f.endswith(".jpg")],
                    key=os.path.getmtime
                )
                deleted = 0
                for f in files:
                    try:
                        os.remove(f)
                        deleted += 1
                    except OSError:
                        continue
                    # Stop deleting once we have 1 GB free
                    disk = shutil.disk_usage(evidence_dir)
                    if disk.free / (1024 * 1024) >= 1000:
                        break
                if deleted > 0:
                    try:
                        self._update_queue.put(("status", f"Disk low — deleted {deleted} old evidence images"), block=False)
                    except queue.Full:
                        pass
        except Exception:
            pass

    def _query_detections(self, date_str):
        """Query detections for a specific date (YYYY-MM-DD)."""
        try:
            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            import datetime
            dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            start = dt.timestamp()
            end = (dt + datetime.timedelta(days=1)).timestamp()
            rows = conn.execute(
                "SELECT timestamp, confidence, image_path, telegram_sent, class_name FROM detections WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp DESC",
                (start, end)
            ).fetchall()
            conn.close()
            return rows
        except Exception:
            return []

    def _query_stats(self):
        """Returns (today_count, week_count, month_count)."""
        try:
            import datetime
            now = datetime.datetime.now()
            today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            week_start = (now - datetime.timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()

            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            today = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ?", (today_start,)).fetchone()[0]
            week = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ?", (week_start,)).fetchone()[0]
            month = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ?", (month_start,)).fetchone()[0]
            conn.close()
            return today, week, month
        except Exception:
            return 0, 0, 0

    def _query_daily_counts(self, days=7):
        """Returns list of (date_str, count) for last N days."""
        try:
            import datetime
            results = []
            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            for i in range(days - 1, -1, -1):
                day = datetime.datetime.now() - datetime.timedelta(days=i)
                start = day.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
                end = (day.replace(hour=0, minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)).timestamp()
                count = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ? AND timestamp < ?", (start, end)).fetchone()[0]
                results.append((day.strftime("%d/%m"), count))
            conn.close()
            return results
        except Exception:
            return []

    def _query_range_counts(self, start_date, end_date, start_hour=0, end_hour=24):
        """Returns list of (date_str, count) for a date range with optional hour filter."""
        try:
            import datetime
            results = []
            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            current = start_date
            while current <= end_date:
                day_start = datetime.datetime.combine(current, datetime.time.min)
                if start_hour < end_hour:
                    # Normal range: e.g. 08:00 - 17:00
                    t_start = (day_start + datetime.timedelta(hours=start_hour)).timestamp()
                    t_end = (day_start + datetime.timedelta(hours=end_hour)).timestamp()
                    count = conn.execute(
                        "SELECT COUNT(*) FROM detections WHERE timestamp >= ? AND timestamp < ?",
                        (t_start, t_end)).fetchone()[0]
                elif start_hour > end_hour:
                    # Overnight: e.g. 22:00 - 06:00 = [22:00-24:00) + [00:00-06:00)
                    t1_start = (day_start + datetime.timedelta(hours=start_hour)).timestamp()
                    t1_end = (day_start + datetime.timedelta(hours=24)).timestamp()
                    t2_start = day_start.timestamp()
                    t2_end = (day_start + datetime.timedelta(hours=end_hour)).timestamp()
                    c1 = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ? AND timestamp < ?", (t1_start, t1_end)).fetchone()[0]
                    c2 = conn.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ? AND timestamp < ?", (t2_start, t2_end)).fetchone()[0]
                    count = c1 + c2
                else:
                    # Same hour = zero-width window, no detections
                    count = 0
                results.append((current.strftime("%d/%m"), count))
                current += datetime.timedelta(days=1)
            conn.close()
            return results
        except Exception:
            return []

    def _query_range_total(self, start_date, end_date, start_hour=0, end_hour=24):
        """Returns total detection count for a date range with optional hour filter."""
        try:
            counts = self._query_range_counts(start_date, end_date, start_hour, end_hour)
            return sum(c for _, c in counts)
        except Exception:
            return 0

    def _delete_detections_range(self, start_date, end_date, start_hour=0, end_hour=24):
        """Delete detections and their evidence images for a date range with hour filter.
        Returns (records_deleted, images_deleted)."""
        try:
            import datetime
            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)

            # Build list of timestamp windows for each day (same logic as _query_range_counts)
            all_rows = []
            current = start_date
            while current <= end_date:
                day_start = datetime.datetime.combine(current, datetime.time.min)
                if start_hour < end_hour:
                    t_start = (day_start + datetime.timedelta(hours=start_hour)).timestamp()
                    t_end = (day_start + datetime.timedelta(hours=end_hour)).timestamp()
                    rows = conn.execute(
                        "SELECT image_path FROM detections WHERE timestamp >= ? AND timestamp < ?",
                        (t_start, t_end)).fetchall()
                    all_rows.extend(rows)
                    conn.execute("DELETE FROM detections WHERE timestamp >= ? AND timestamp < ?",
                                 (t_start, t_end))
                elif start_hour > end_hour:
                    # Overnight: e.g. 22:00-06:00 = [22:00-24:00) + [00:00-06:00)
                    t1_start = (day_start + datetime.timedelta(hours=start_hour)).timestamp()
                    t1_end = (day_start + datetime.timedelta(hours=24)).timestamp()
                    t2_start = day_start.timestamp()
                    t2_end = (day_start + datetime.timedelta(hours=end_hour)).timestamp()
                    for ts, te in [(t1_start, t1_end), (t2_start, t2_end)]:
                        rows = conn.execute(
                            "SELECT image_path FROM detections WHERE timestamp >= ? AND timestamp < ?",
                            (ts, te)).fetchall()
                        all_rows.extend(rows)
                        conn.execute("DELETE FROM detections WHERE timestamp >= ? AND timestamp < ?",
                                     (ts, te))
                # else: same hour = zero width, skip
                current += datetime.timedelta(days=1)

            conn.commit()
            conn.close()

            # Delete evidence images
            deleted_images = 0
            for (img_path,) in all_rows:
                if img_path and os.path.exists(img_path):
                    try:
                        os.remove(img_path)
                        deleted_images += 1
                    except OSError:
                        pass

            return len(all_rows), deleted_images
        except Exception:
            return 0, 0

    def _export_csv(self):
        """Export all detections to CSV file."""
        try:
            export_path = filedialog.asksaveasfilename(
                title="Export Detection Log",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")],
                initialfile="detection_log.csv"
            )
            if not export_path:
                return

            db_path = resolve_path(DB_FILE)
            conn = sqlite3.connect(db_path)
            rows = conn.execute(
                "SELECT timestamp, confidence, image_path, telegram_sent, class_name, camera_source FROM detections ORDER BY timestamp DESC"
            ).fetchall()
            conn.close()

            with open(export_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Date", "Time", "Confidence", "Image Path", "Telegram Sent", "Class", "Camera Source"])
                for row in rows:
                    dt = time.strftime("%Y-%m-%d", time.localtime(row[0]))
                    tm = time.strftime("%H:%M:%S", time.localtime(row[0]))
                    writer.writerow([dt, tm, f"{row[1]:.2%}", row[2], "Yes" if row[3] else "No", row[4], row[5]])
            return True
        except Exception:
            return False

    # =========================================================================
    # UI CONSTRUCTION
    # =========================================================================

    def _build_ui(self):
        # Grid weights
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_video_panel()
        self._build_sidebar()
        self._build_controls()
        self._build_stat_cards()

    # -- HEADER --
    def _build_header(self):
        header = customtkinter.CTkFrame(self, fg_color=COLORS["bg_panel"],
                                         corner_radius=0, height=60)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=0, pady=0)
        header.grid_columnconfigure(2, weight=1)
        header.grid_columnconfigure(3, weight=1)

        # Header icon
        header_icon_path = resolve_path("general/header_icon.png")
        if os.path.exists(header_icon_path):
            pil_hicon = Image.open(header_icon_path).resize((72, 72), Image.LANCZOS)
            self._header_icon = CTkImage(light_image=pil_hicon, dark_image=pil_hicon, size=(64, 64))
            hicon_label = customtkinter.CTkLabel(header, image=self._header_icon, text="")
            hicon_label.grid(row=0, column=0, padx=(20, 0), pady=15, sticky="w")

        # Logo text
        logo = customtkinter.CTkLabel(header, text=" Jumbo Informer",
                                       font=("Consolas", 26, "bold"),
                                       text_color=COLORS["text_primary"])
        logo.grid(row=0, column=1, padx=(0, 0), pady=15, sticky="w")

        # Subtitle
        sub = customtkinter.CTkLabel(header, text="AI Elephant Detection System",
                                      font=("Segoe UI", 11),
                                      text_color=COLORS["text_secondary"])
        sub.grid(row=0, column=2, padx=(10, 0), pady=15, sticky="w")

        # Watermark
        watermark = customtkinter.CTkLabel(
            header, text="Created for : Felda Bukit Kuantan",
            font=("Segoe UI", 11, "italic"),
            text_color=COLORS["text_secondary"]
        )
        watermark.grid(row=0, column=3, padx=(10, 0), pady=15, sticky="e")

        # Status badge
        self.status_badge = customtkinter.CTkLabel(
            header, text="  STOPPED",
            font=("Consolas", 13, "bold"),
            text_color=COLORS["accent_red"],
            fg_color=COLORS["bg_card"],
            corner_radius=20,
            width=180, height=32
        )
        self.status_badge.grid(row=0, column=3, padx=(10, 5), pady=15, sticky="e")

        # Help button
        help_btn = customtkinter.CTkButton(
            header, text="?", width=32, height=32,
            font=("Consolas", 15, "bold"),
            fg_color=COLORS["bg_card"],
            hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["accent_blue"],
            corner_radius=16,
            command=self._show_guide
        )
        help_btn.grid(row=0, column=4, padx=(5, 3), pady=15, sticky="e")

        # History button
        history_btn = customtkinter.CTkButton(
            header, text="History", width=80, height=32,
            font=("Segoe UI", 11),
            fg_color=COLORS["bg_card"],
            hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["accent_amber"],
            corner_radius=20,
            command=self._show_history
        )
        history_btn.grid(row=0, column=5, padx=(3, 3), pady=15, sticky="e")

        # Logout button
        logout_btn = customtkinter.CTkButton(
            header, text="Logout", width=80, height=32,
            font=("Segoe UI", 11),
            fg_color=COLORS["bg_card"],
            hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["text_secondary"],
            corner_radius=20,
            command=self._do_logout
        )
        logout_btn.grid(row=0, column=6, padx=(3, 20), pady=15, sticky="e")

    # -- VIDEO PANEL --
    def _build_video_panel(self):
        video_frame = customtkinter.CTkFrame(self, fg_color=COLORS["bg_panel"],
                                              corner_radius=12)
        video_frame.grid(row=1, column=0, sticky="nsew", padx=(15, 8), pady=(10, 5))
        video_frame.grid_rowconfigure(0, weight=1)
        video_frame.grid_columnconfigure(0, weight=1)

        # Placeholder
        self.video_label = customtkinter.CTkLabel(
            video_frame, text="NO SIGNAL\n\nEnter camera source and press START",
            font=("Consolas", 16),
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["bg_dark"],
            corner_radius=8,
            width=VIDEO_W, height=VIDEO_H
        )
        self.video_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

    # -- SIDEBAR (Alert Log) --
    def _build_sidebar(self):
        sidebar = customtkinter.CTkFrame(self, fg_color=COLORS["bg_panel"],
                                          corner_radius=12)
        sidebar.grid(row=1, column=1, rowspan=2, sticky="nsew",
                     padx=(8, 15), pady=(10, 5))
        sidebar.grid_rowconfigure(1, weight=1)
        sidebar.grid_columnconfigure(0, weight=1)

        # Title
        title = customtkinter.CTkLabel(sidebar, text="ALERT LOG",
                                        font=("Consolas", 14, "bold"),
                                        text_color=COLORS["accent_amber"])
        title.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="w")

        # Scrollable alert list
        self.alerts_scroll = customtkinter.CTkScrollableFrame(
            sidebar, fg_color=COLORS["bg_panel"],
            scrollbar_button_color=COLORS["bg_card"],
            scrollbar_button_hover_color=COLORS["bg_card_hover"]
        )
        self.alerts_scroll.grid(row=1, column=0, sticky="nsew", padx=5, pady=(5, 10))
        self.alerts_scroll.grid_columnconfigure(0, weight=1)

        # Empty state
        self.alert_empty_label = customtkinter.CTkLabel(
            self.alerts_scroll, text="No alerts yet",
            font=("Segoe UI", 11),
            text_color=COLORS["text_secondary"]
        )
        self.alert_empty_label.pack(pady=30)

    # -- CONTROLS --
    def _build_controls(self):
        ctrl = customtkinter.CTkFrame(self, fg_color=COLORS["bg_panel"],
                                       corner_radius=12, height=90)
        ctrl.grid(row=2, column=0, sticky="ew", padx=(15, 8), pady=(5, 5))
        ctrl.grid_columnconfigure(1, weight=1)

        # Row 1: Camera source
        src_label = customtkinter.CTkLabel(ctrl, text="Camera Source:",
                                            font=("Segoe UI", 12, "bold"),
                                            text_color=COLORS["text_primary"])
        src_label.grid(row=0, column=0, padx=(15, 8), pady=(12, 5), sticky="w")

        self.source_entry = customtkinter.CTkEntry(
            ctrl, placeholder_text="rtsp://... or video file path",
            font=("Consolas", 12),
            fg_color=COLORS["bg_card"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=36
        )
        self.source_entry.grid(row=0, column=1, columnspan=3, padx=5,
                               pady=(12, 5), sticky="ew")

        browse_btn = customtkinter.CTkButton(
            ctrl, text="Browse", width=80, height=36,
            font=("Segoe UI", 11),
            fg_color=COLORS["bg_card"],
            hover_color=COLORS["bg_card_hover"],
            text_color=COLORS["text_primary"],
            command=self._browse_file
        )
        browse_btn.grid(row=0, column=4, padx=(5, 15), pady=(12, 5))

        # Row 1: Buttons + Slider
        self.start_btn = customtkinter.CTkButton(
            ctrl, text="  START", width=140, height=40,
            font=("Segoe UI", 14, "bold"),
            fg_color="#0d6e3f",
            hover_color="#0a5c34",
            text_color=COLORS["accent_green"],
            corner_radius=10,
            command=self._start_surveillance
        )
        self.start_btn.grid(row=1, column=0, padx=(15, 5), pady=(5, 12))

        self.stop_btn = customtkinter.CTkButton(
            ctrl, text="  STOP", width=120, height=40,
            font=("Segoe UI", 14, "bold"),
            fg_color="#5c1a1a",
            hover_color="#4a1515",
            text_color=COLORS["accent_red"],
            corner_radius=10,
            state="disabled",
            command=self._stop_surveillance
        )
        self.stop_btn.grid(row=1, column=1, padx=5, pady=(5, 12), sticky="w")

        # Confidence slider
        conf_label = customtkinter.CTkLabel(ctrl, text="Confidence:",
                                             font=("Segoe UI", 11),
                                             text_color=COLORS["text_secondary"])
        conf_label.grid(row=1, column=2, padx=(20, 5), pady=(5, 12), sticky="e")

        self.confidence_slider = customtkinter.CTkSlider(
            ctrl, from_=0.1, to=0.95, number_of_steps=17,
            width=180,
            fg_color=COLORS["bg_card"],
            progress_color=COLORS["accent_blue"],
            button_color=COLORS["accent_blue"],
            button_hover_color="#5b9cfc",
            command=self._update_confidence_label
        )
        self.confidence_slider.set(0.85)
        self.confidence_slider.grid(row=1, column=3, padx=5, pady=(5, 12))

        self.conf_value_label = customtkinter.CTkLabel(
            ctrl, text="0.50",
            font=("Consolas", 13, "bold"),
            text_color=COLORS["accent_blue"], width=45
        )
        self.conf_value_label.grid(row=1, column=4, padx=(0, 15), pady=(5, 12))

    # -- STAT CARDS --
    def _build_stat_cards(self):
        stats = customtkinter.CTkFrame(self, fg_color="transparent", height=100)
        stats.grid(row=3, column=0, columnspan=2, sticky="ew",
                   padx=15, pady=(5, 15))
        for i in range(4):
            stats.grid_columnconfigure(i, weight=1)

        cards_data = [
            ("DETECTIONS TODAY", "0", COLORS["accent_red"]),
            ("UPTIME", "00:00:00", COLORS["accent_green"]),
            ("CAMERA STATUS", "Disconnected", COLORS["accent_amber"]),
            ("CONFIDENCE", "0.50", COLORS["accent_blue"]),
        ]

        self._stat_value_labels = []
        for i, (title, default_val, accent) in enumerate(cards_data):
            card = customtkinter.CTkFrame(stats, fg_color=COLORS["bg_card"],
                                           corner_radius=12, height=90)
            card.grid(row=0, column=i, padx=6, pady=0, sticky="nsew")
            card.grid_propagate(False)
            card.grid_columnconfigure(0, weight=1)

            t = customtkinter.CTkLabel(card, text=title,
                                        font=("Segoe UI", 10),
                                        text_color=COLORS["text_secondary"])
            t.grid(row=0, column=0, pady=(15, 0))

            v = customtkinter.CTkLabel(card, text=default_val,
                                        font=("Consolas", 22, "bold"),
                                        text_color=accent)
            v.grid(row=1, column=0, pady=(2, 15))

            self._stat_value_labels.append(v)

    # =========================================================================
    # UI HELPERS
    # =========================================================================

    def _update_confidence_label(self, value):
        val = round(float(value), 2)
        self.conf_value_label.configure(text=f"{val:.2f}")
        self._stat_value_labels[3].configure(text=f"{val:.2f}")

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov"),
                       ("All files", "*.*")]
        )
        if path:
            self.source_entry.delete(0, "end")
            self.source_entry.insert(0, path)

    def _set_status(self, status: str):
        color_map = {
            "Monitoring": COLORS["accent_green"],
            "Reconnecting": COLORS["accent_amber"],
            "Stopped": COLORS["accent_red"],
        }
        color = COLORS["accent_red"]
        for key, c in color_map.items():
            if key.lower() in status.lower():
                color = c
                break
        self.status_badge.configure(text=f"  {status.upper()}", text_color=color)

    def _add_alert_entry(self, record: AlertRecord):
        self._alert_log.appendleft(record)

        # Remove empty state label on first alert
        try:
            if self.alert_empty_label.winfo_exists():
                self.alert_empty_label.destroy()
        except Exception:
            pass

        # Create alert card — newest at bottom (scrollable auto-scrolls)
        card = customtkinter.CTkFrame(self.alerts_scroll, fg_color=COLORS["bg_card"],
                                       corner_radius=8, height=58)
        card.pack(fill="x", padx=4, pady=3)
        card.pack_propagate(False)

        time_str = time.strftime("%H:%M:%S", time.localtime(record.timestamp))
        tg_status = "Sent" if record.telegram_sent else "Failed"
        tg_color = COLORS["accent_green"] if record.telegram_sent else COLORS["accent_red"]

        line1 = customtkinter.CTkLabel(card, text=f"  {time_str}   Conf: {record.confidence:.0%}",
                                        font=("Consolas", 11, "bold"),
                                        text_color=COLORS["accent_red"])
        line1.pack(anchor="w", padx=8, pady=(6, 0))

        line2 = customtkinter.CTkLabel(card, text=f"    Telegram: {tg_status}",
                                        font=("Consolas", 9),
                                        text_color=tg_color)
        line2.pack(anchor="w", padx=8, pady=(0, 4))

        # Cap visible cards
        children = self.alerts_scroll.winfo_children()
        if len(children) > 50:
            children[-1].destroy()

    def _cv_to_ctkimage(self, frame_rgb: np.ndarray, size: tuple) -> CTkImage:
        frame_resized = cv2.resize(frame_rgb, size, interpolation=cv2.INTER_LINEAR)
        pil_image = Image.fromarray(frame_resized)
        return CTkImage(light_image=pil_image, dark_image=pil_image, size=size)

    # =========================================================================
    # SURVEILLANCE CONTROL
    # =========================================================================

    def _start_surveillance(self):
        source = self.source_entry.get().strip()
        if not source:
            self.source_entry.configure(border_color=COLORS["accent_red"])
            self.after(2000, lambda: self.source_entry.configure(
                border_color=COLORS["border"]))
            return

        # Load model
        model_path = resolve_path("best.pt")
        if not os.path.exists(model_path):
            # Try fallback path
            model_path = resolve_path("runs/detect/elephant_v2_small/weights/best.pt")
            if not os.path.exists(model_path):
                self._set_status("Error: best.pt not found")
                return

        self._save_config()
        if source.isdigit():
            source = int(source)
        self._camera_source = source
        self._confidence = self.confidence_slider.get()
        self._detections_today = 0
        self._start_time = time.time()
        self._last_alert_time = 0.0
        self._is_running = True

        # Load model once and reuse across start/stop cycles
        if self._model is None:
            self._model = YOLO(model_path)

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._surveillance_worker,
                                                daemon=True)
        self._worker_thread.start()

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_status("Connecting...")
        self._stat_value_labels[0].configure(text="0")

        # Start polling
        self._poll_updates()
        self._update_uptime()

    def _stop_surveillance(self):
        self._stop_event.set()
        self._is_running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("Stopped")
        self._stat_value_labels[2].configure(text="Disconnected",
                                              text_color=COLORS["accent_amber"])
        self.video_label.configure(
            image=None,
            text="NO SIGNAL\n\nEnter camera source and press START"
        )

    def _do_logout(self):
        # Stop surveillance if running
        if self._is_running:
            self._stop_event.set()
            self._is_running = False
            if self._worker_thread and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=10)

        # Destroy all main UI widgets
        for widget in self.winfo_children():
            widget.destroy()

        # Reset state
        self._stop_event = threading.Event()
        self._stop_event.set()
        self._update_queue = queue.Queue(maxsize=10)
        self._alert_queue = queue.Queue()
        self._worker_thread = None
        self._alert_log = deque(maxlen=50)
        self._model = None

        # Resize to login window
        self.resizable(False, False)
        self.geometry("500x550")
        self.minsize(500, 550)
        self._center_window(500, 550)

        # Show login screen
        self._build_login_screen()

    def _on_closing(self):
        self._stop_event.set()
        self._is_running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)
        self.destroy()

    # =========================================================================
    # WORKER THREAD
    # =========================================================================

    def _surveillance_worker(self):
        model = self._model
        # Reduce RTSP lag: tell FFMPEG to skip internal buffering (critical for 4G)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
        reconnect_delay = 3        # Start with 3 seconds
        max_delay = 30             # Cap at 30 seconds
        retry_count = 0
        disconnect_time = None     # Track when disconnection started

        while not self._stop_event.is_set():
            try:
                if retry_count > 0 and disconnect_time:
                    elapsed = int(time.time() - disconnect_time)
                    if elapsed < 60:
                        elapsed_str = f"{elapsed}s"
                    else:
                        elapsed_str = f"{elapsed // 60}m {elapsed % 60}s"
                    self._update_queue.put(("status", f"Reconnecting... ({elapsed_str})"), block=False)
                else:
                    self._update_queue.put(("status", "Connecting..."), block=False)
            except queue.Full:
                pass

            try:
                cap = cv2.VideoCapture(self._camera_source, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    retry_count += 1
                    if disconnect_time is None:
                        disconnect_time = time.time()
                    delay = min(reconnect_delay * (2 ** min(retry_count - 1, 4)), max_delay)
                    before_wait = time.time()
                    self._stop_event.wait(delay)
                    # Detect system sleep: if wait took 60s+ longer than expected
                    if time.time() - before_wait > delay + 60:
                        retry_count = 0
                        try:
                            self._update_queue.put(("status", "Resuming after sleep..."), block=False)
                        except queue.Full:
                            pass
                    continue

                # Connection successful — reset retry counter and disconnect timer
                retry_count = 0
                disconnect_time = None

                try:
                    self._update_queue.put(("status", "Monitoring"), block=False)
                except queue.Full:
                    pass

                prev_gray = None          # Previous frame for motion detection
                motion_cooldown = 0       # Frames to keep YOLO active after motion
                MOTION_THRESHOLD = 5000   # Pixel-change threshold (tune if needed)
                MOTION_COOLDOWN_FRAMES = 30  # Keep YOLO active for 30 frames after motion

                while not self._stop_event.is_set():
                    ret, frame = cap.read()
                    if not ret or frame is None or frame.size == 0:
                        break

                    # --- Motion detection (cheap CPU operation) ---
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray, (21, 21), 0)

                    run_yolo = False
                    if prev_gray is None:
                        run_yolo = True  # First frame — always run YOLO
                    else:
                        diff = cv2.absdiff(prev_gray, gray)
                        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                        motion_pixels = cv2.countNonZero(thresh)
                        if motion_pixels > MOTION_THRESHOLD:
                            run_yolo = True
                            motion_cooldown = MOTION_COOLDOWN_FRAMES

                    if motion_cooldown > 0:
                        run_yolo = True
                        motion_cooldown -= 1

                    prev_gray = gray

                    # --- YOLO inference (only when motion detected) ---
                    elephant_detected = False
                    max_conf = 0.0
                    annotated = frame.copy()

                    if run_yolo:
                        try:
                            confidence = self._confidence
                            results = model(frame, conf=confidence, verbose=False)
                        except Exception:
                            continue

                        for r in results:
                            annotated = r.plot()
                            for box in r.boxes:
                                if int(box.cls[0]) == 0:
                                    elephant_detected = True
                                    max_conf = max(max_conf, float(box.conf[0]))

                    # Handle detection
                    if elephant_detected:
                        current = time.time()
                        if current - self._last_alert_time > self._alert_cooldown:
                            self._last_alert_time = current
                            self._detections_today += 1

                            # Check disk space before saving
                            self._ensure_disk_space()

                            # Save evidence
                            ts = int(current)
                            filename = resolve_path(f"{EVIDENCE_FOLDER}/alert_{ts}.jpg")
                            cv2.imwrite(filename, annotated)

                            # Send Telegram on a separate thread (prevents video freeze)
                            alert_conf = max_conf
                            alert_time = current
                            alert_file = filename
                            def _tg_task(fpath=alert_file, conf=alert_conf, ts=alert_time):
                                tg_ok = self._send_telegram(fpath)
                                record = AlertRecord(
                                    timestamp=ts,
                                    confidence=conf,
                                    image_path=fpath,
                                    telegram_sent=tg_ok
                                )
                                self._alert_queue.put(record)
                                self._log_detection(ts, conf, fpath, tg_ok)
                            threading.Thread(target=_tg_task, daemon=True).start()

                    # Send frame to GUI (drop if queue full)
                    display = cv2.resize(annotated, (VIDEO_W, VIDEO_H))
                    display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

                    try:
                        self._update_queue.put(("frame", display_rgb), block=False)
                    except queue.Full:
                        pass

                    try:
                        self._update_queue.put(("stats", {
                            "detections": self._detections_today,
                            "camera_ok": True,
                        }), block=False)
                    except queue.Full:
                        pass

                cap.release()

            except Exception as e:
                retry_count += 1
                if disconnect_time is None:
                    disconnect_time = time.time()
                try:
                    elapsed = int(time.time() - disconnect_time)
                    if elapsed < 60:
                        elapsed_str = f"{elapsed}s"
                    else:
                        elapsed_str = f"{elapsed // 60}m {elapsed % 60}s"
                    self._update_queue.put(("status", f"Error: {str(e)[:30]} ({elapsed_str})"), block=False)
                except queue.Full:
                    pass
                delay = min(reconnect_delay * (2 ** min(retry_count - 1, 4)), max_delay)
                before_wait = time.time()
                self._stop_event.wait(delay)
                # Detect system sleep: if wait took 60s+ longer than expected
                if time.time() - before_wait > delay + 60:
                    retry_count = 0
                    try:
                        self._update_queue.put(("status", "Resuming after sleep..."), block=False)
                    except queue.Full:
                        pass

        # Worker stopped — update UI
        self._is_running = False
        try:
            self._update_queue.put(("status", "Stopped"), block=False)
        except queue.Full:
            pass

    def _send_telegram(self, image_path: str) -> bool:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        max_retries = 3
        delays = [5, 10, 20]

        for attempt in range(max_retries):
            try:
                with open(image_path, "rb") as f:
                    resp = requests.post(
                        url,
                        data={"chat_id": CHAT_ID,
                              "caption": "DANGER: Elephant Detected!"},
                        files={"photo": f},
                        timeout=15
                    )
                if resp.status_code == 200:
                    return True
            except Exception:
                pass

            # Wait before retrying (unless last attempt)
            if attempt < max_retries - 1:
                time.sleep(delays[attempt])

        return False

    # =========================================================================
    # GUI POLLING (Main Thread)
    # =========================================================================

    def _poll_updates(self):
        if not self._is_running:
            return

        latest_frame = None
        latest_stats = None

        # Drain alert queue first (never dropped)
        while True:
            try:
                record = self._alert_queue.get_nowait()
                self._add_alert_entry(record)
            except queue.Empty:
                break

        # Drain the update queue, keep only the latest frame/stats
        while True:
            try:
                msg_type, payload = self._update_queue.get_nowait()
                if msg_type == "frame":
                    latest_frame = payload
                elif msg_type == "stats":
                    latest_stats = payload
                elif msg_type == "status":
                    self._set_status(payload)
            except queue.Empty:
                break

        # Update video with only the most recent frame
        if latest_frame is not None:
            ctk_img = self._cv_to_ctkimage(latest_frame, (VIDEO_W, VIDEO_H))
            self.video_label.configure(image=ctk_img, text="")
            self.video_label._current_image = ctk_img

        if latest_stats is not None:
            self._stat_value_labels[0].configure(
                text=str(latest_stats["detections"]))
            cam_text = "Connected" if latest_stats["camera_ok"] else "Lost"
            cam_color = (COLORS["accent_green"]
                         if latest_stats["camera_ok"] else COLORS["accent_red"])
            self._stat_value_labels[2].configure(
                text=cam_text, text_color=cam_color)

        if self._is_running:
            self.after(50, self._poll_updates)  # ~20fps is smooth enough

    def _update_uptime(self):
        if not self._is_running:
            return
        elapsed = int(time.time() - self._start_time)
        h = elapsed // 3600
        m = (elapsed % 3600) // 60
        s = elapsed % 60
        self._stat_value_labels[1].configure(text=f"{h:02d}:{m:02d}:{s:02d}")
        if self._is_running:
            self.after(1000, self._update_uptime)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    multiprocessing.freeze_support()
    customtkinter.set_appearance_mode("dark")
    customtkinter.set_default_color_theme("dark-blue")
    app = ElephantGuardApp()
    app.mainloop()
