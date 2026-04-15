import cv2
import logging
import sys
from pathlib import Path
import argparse
import sys
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from config import Config, setup_logging
from fire_detector import Detector
from notification_service import NotificationService
import time
import threading
from typing import Optional

import numpy as np
from PIL import Image, ImageTk


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

PREVIEW_W = 520
PREVIEW_H = 292


def choose_file_dialog(parent: tk.Misc | None = None) -> Path | None:
    """
    Open native file picker. Parent must be the main Tk window so the dialog is modal
    and appears above the app (especially important on Windows).
    Globs: Windows uses ';' between patterns; Unix Tk typically uses space.
    """
    sep = ";" if sys.platform == "win32" else " "
    filetypes = [
        (
            "Media (video & image)",
            sep.join(
                [
                    "*.mp4",
                    "*.avi",
                    "*.mov",
                    "*.mkv",
                    "*.webm",
                    "*.jpg",
                    "*.jpeg",
                    "*.png",
                    "*.bmp",
                    "*.tiff",
                    "*.webp",
                ]
            ),
        ),
        ("Video", sep.join(["*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"])),
        ("Image", sep.join(["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"])),
        ("All files", "*.*"),
    ]
    try:
        if parent is not None:
            try:
                parent.lift()
                parent.attributes("-topmost", True)
                parent.update_idletasks()
                parent.update()
            except tk.TclError:
                pass
        selected_file = filedialog.askopenfilename(
            parent=parent,
            title="Select image or video file",
            filetypes=filetypes,
        )
    finally:
        if parent is not None:
            try:
                parent.attributes("-topmost", False)
            except tk.TclError:
                pass
    if selected_file:
        return Path(selected_file)
    return None


def is_image_source(source: Path | str | int) -> bool:
    if isinstance(source, Path):
        return source.suffix.lower() in IMAGE_EXTENSIONS
    if isinstance(source, str) and not source.startswith("rtsp") and "://" not in source:
        try:
            return Path(source).suffix.lower() in IMAGE_EXTENSIONS
        except OSError:
            return False
    return False


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fire and smoke detection")
    parser.add_argument(
        "--source",
        type=str,
        help="Input source path (image/video). If omitted, opens monitoring UI.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use webcam (index 0) as input source.",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Skip monitoring UI and run directly.",
    )
    return parser.parse_args()


def frame_to_photo(frame_bgr, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        frame_bgr = cv2.resize(
            frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    return ImageTk.PhotoImage(pil_image)


def placeholder_frame(text: str) -> np.ndarray:
    mat = np.zeros((PREVIEW_H, PREVIEW_W, 3), dtype=np.uint8)
    mat[:, :] = (52, 44, 40)
    cv2.putText(
        mat,
        text,
        (24, PREVIEW_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (148, 163, 184),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        mat,
        "Click Select camera",
        (24, PREVIEW_H // 2 + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (100, 116, 139),
        1,
        cv2.LINE_AA,
    )
    return mat


def launch_monitoring_dashboard(
    logger: logging.Logger,
    detector: Detector,
    notification_service: NotificationService,
) -> None:
    # Fire-console palette (dark monitoring UI)
    BG_ROOT = "#05080f"
    BG_CARD = "#0c111d"
    BG_CARD_HEAD = "#080c16"
    BORDER = "#1e3a5f"
    ACCENT = "#ea580c"
    ACCENT_ACTIVE = "#c2410c"
    TEXT = "#e8eef7"
    TEXT_MUTED = "#64748b"
    ONLINE = "#22c55e"
    AMBER_TXT = "#fbbf24"

    root = tk.Tk()
    root.title("Flare Guard — Fire Detection Console")
    root.geometry("1320x900")
    root.minsize(1120, 760)
    root.configure(bg=BG_ROOT)

    detector_lock = threading.Lock()
    alert_cooldown = Config.ALERT_COOLDOWN

    class Slot:
        def __init__(self, index: int):
            self.index = index
            self.stop_event = threading.Event()
            self.thread: Optional[threading.Thread] = None
            self.source: Path | str | int | None = None
            self.photo_holder: list[Optional[ImageTk.PhotoImage]] = [None]
            self.last_alert: dict[str, float] = {"Fire": 0.0, "Smoke": 0.0}

        def stop_worker(self) -> None:
            self.stop_event.set()
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=5.0)
            self.thread = None
            self.stop_event = threading.Event()

    slots: list[Slot] = [Slot(i) for i in range(4)]

    header = tk.Frame(root, bg=BG_ROOT)
    header.pack(fill="x", padx=0, pady=0)
    head_inner = tk.Frame(header, bg=BG_ROOT)
    head_inner.pack(fill="x", padx=22, pady=(18, 10))
    brand = tk.Frame(head_inner, bg=BG_ROOT)
    brand.pack(side="left")
    tk.Label(
        brand,
        text="FLARE GUARD",
        font=("Segoe UI", 22, "bold"),
        bg=BG_ROOT,
        fg=TEXT,
    ).pack(anchor="w")
    tk.Label(
        brand,
        text="Fire & smoke detection · 4-channel monitor",
        font=("Segoe UI", 10),
        bg=BG_ROOT,
        fg=TEXT_MUTED,
    ).pack(anchor="w", pady=(2, 0))

    status_box = tk.Frame(head_inner, bg="#0a1628", highlightbackground=BORDER, highlightthickness=1)
    status_box.pack(side="right", padx=(12, 0))
    tk.Label(
        status_box,
        text="  ● SYSTEM ONLINE  ",
        font=("Segoe UI", 10, "bold"),
        bg="#0a1628",
        fg=ONLINE,
    ).pack(padx=12, pady=8)
    alarm_label = tk.Label(
        status_box,
        text="  ○ FIRE ALARM: IDLE  ",
        font=("Segoe UI", 10, "bold"),
        bg="#0a1628",
        fg=TEXT_MUTED,
    )
    alarm_label.pack(padx=12, pady=(0, 8))

    tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=0, pady=0)

    tk.Label(
        root,
        text="Video channels — assign a recording or clip per camera",
        font=("Segoe UI", 9),
        bg=BG_ROOT,
        fg=TEXT_MUTED,
    ).pack(anchor="w", padx=22, pady=(10, 4))

    grid = tk.Frame(root, bg=BG_ROOT)
    grid.pack(fill="both", expand=True, padx=16, pady=(4, 16))

    ui_refs: dict = {}
    alarm_state = {"active_until": 0.0, "blink": False}

    def mark_fire_alarm(active_seconds: float = 6.0) -> None:
        # Any camera fire detection triggers a global alarm indicator.
        alarm_state["active_until"] = max(alarm_state["active_until"], time.time() + active_seconds)

    def pulse_alarm() -> None:
        now = time.time()
        if now < alarm_state["active_until"]:
            alarm_state["blink"] = not alarm_state["blink"]
            alarm_label.configure(
                text="  ● FIRE ALARM: DETECTED  ",
                fg=("#ef4444" if alarm_state["blink"] else "#f8fafc"),
            )
        else:
            alarm_label.configure(text="  ○ FIRE ALARM: IDLE  ", fg=TEXT_MUTED)
        root.after(350, pulse_alarm)

    pulse_alarm()

    def schedule_preview(slot_idx: int, frame_bgr, status: str) -> None:
        def apply() -> None:
            if not root.winfo_exists():
                return
            try:
                ph = frame_to_photo(frame_bgr, PREVIEW_W, PREVIEW_H)
                slots[slot_idx].photo_holder[0] = ph
                lbl = ui_refs["preview_labels"][slot_idx]
                lbl.configure(image=ph)
                ui_refs["status_vars"][slot_idx].set(status)
            except tk.TclError:
                pass

        root.after(0, apply)

    def slot_worker(slot_idx: int, source: Path | str | int) -> None:
        slot = slots[slot_idx]
        cap = None

        def do_alert(processed_frame, detections: list) -> None:
            for cls in sorted(set(detections)):
                if cls == "Fire":
                    mark_fire_alarm()
                now = time.time()
                if now - slot.last_alert.get(cls, 0.0) > alert_cooldown:
                    logger.warning(
                        f"Cam {slot_idx + 1}: {cls} detected — alerting"
                    )
                    notification_service.send_alert(processed_frame, cls)
                    slot.last_alert[cls] = now

        def is_local_image(src: Path | str | int) -> bool:
            if isinstance(src, int):
                return False
            s = str(src)
            if s.lower().startswith("rtsp") or "://" in s:
                return False
            p = Path(s)
            return p.is_file() and is_image_source(p)

        try:
            if is_local_image(source):
                path = Path(source) if isinstance(source, str) else source
                frame = cv2.imread(str(path))
                if frame is None:
                    schedule_preview(
                        slot_idx,
                        placeholder_frame(f"CAM {slot_idx + 1:02d}"),
                        "Bad image file",
                    )
                    return
                with detector_lock:
                    processed, detections = detector.process_frame(frame)
                do_alert(processed, detections)
                fc = detections.count("Fire")
                sc = detections.count("Smoke")
                schedule_preview(
                    slot_idx,
                    processed,
                    f"Snapshot  |  Fire={fc}  Smoke={sc}",
                )
                return

            if isinstance(source, int):
                cap = cv2.VideoCapture(source)
            else:
                cap = cv2.VideoCapture(str(source))

            if not cap.isOpened():
                blank = placeholder_frame(f"CAM {slot_idx + 1:02d} — OPEN FAILED")
                schedule_preview(slot_idx, blank, "Cannot open source")
                return

            # For file videos, keep playback smoother around source FPS.
            source_str = str(source).lower()
            source_is_video_file = (
                isinstance(source, (Path, str))
                and "://" not in source_str
                and not source_str.startswith("rtsp")
                and not is_local_image(source)
            )
            native_fps = cap.get(cv2.CAP_PROP_FPS) if source_is_video_file else 0.0
            if native_fps <= 1 or native_fps > 240:
                native_fps = 0.0
            frame_interval = (1.0 / native_fps) if native_fps > 0 else 0.0
            next_deadline = time.perf_counter()

            while not slot.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    schedule_preview(
                        slot_idx,
                        placeholder_frame(f"CAM {slot_idx + 1:02d} — END"),
                        "Stream ended",
                    )
                    break
                with detector_lock:
                    processed, detections = detector.process_frame(frame)
                do_alert(processed, detections)
                fc = detections.count("Fire")
                sc = detections.count("Smoke")
                schedule_preview(
                    slot_idx,
                    processed,
                    f"LIVE  |  Fire={fc}  Smoke={sc}",
                )
                if frame_interval > 0:
                    # If we're ahead, sleep a bit; if we're behind, skip only a few frames.
                    next_deadline += frame_interval
                    now = time.perf_counter()
                    if now < next_deadline:
                        time.sleep(min(next_deadline - now, 0.02))
                    else:
                        lag = now - next_deadline
                        if lag > (frame_interval * 1.5):
                            frames_to_skip = min(int(lag / frame_interval), 3)
                            for _ in range(frames_to_skip):
                                if not cap.grab():
                                    break
                            next_deadline = now
        except Exception as exc:
            logger.exception("Detection worker failed for slot %s", slot_idx + 1)
            schedule_preview(
                slot_idx,
                placeholder_frame(f"CAM-{slot_idx + 1:02d}"),
                f"Error: {exc}",
            )
        finally:
            if cap is not None:
                cap.release()

    def start_slot(slot_idx: int) -> None:
        slot = slots[slot_idx]
        slot.stop_worker()
        src = slot.source
        if src is None:
            ui_refs["status_vars"][slot_idx].set("No source — use Select camera")
            return
        slot.stop_event.clear()

        def run() -> None:
            slot_worker(slot_idx, src)

        slot.thread = threading.Thread(
            target=run,
            name=f"cam{slot_idx}",
            daemon=True,
        )
        slot.thread.start()

    def stop_slot(slot_idx: int) -> None:
        slots[slot_idx].stop_worker()
        blank = placeholder_frame(f"CAM {slot_idx + 1:02d}")
        schedule_preview(slot_idx, blank, "Standby — no source")

    def select_camera_and_start(slot_idx: int) -> None:
        """Main UI: open file explorer, then run detection on the selected file."""
        try:
            p = choose_file_dialog(root)
        except Exception as exc:
            logger.exception("File dialog failed")
            messagebox.showerror(
                "File selection",
                f"Could not open file dialog:\n{exc}",
                parent=root,
            )
            return
        if not p:
            return
        slots[slot_idx].source = p
        disp = p.name
        if len(disp) > 40:
            disp = disp[:37] + "..."
        ui_refs["path_vars"][slot_idx].set(disp)
        ui_refs["status_vars"][slot_idx].set("Starting detection…")
        try:
            start_slot(slot_idx)
        except Exception as exc:
            logger.exception("start_slot failed")
            messagebox.showerror(
                "Detection",
                f"Could not start detection:\n{exc}",
                parent=root,
            )

    def pick_file_for(slot_idx: int, dialog_parent: tk.Misc | None = None) -> None:
        parent_win = dialog_parent if dialog_parent is not None else root
        try:
            p = choose_file_dialog(parent_win)
        except Exception as exc:
            logger.exception("File dialog failed")
            messagebox.showerror(
                "File selection",
                f"Could not open file dialog:\n{exc}",
                parent=parent_win,
            )
            return
        if p:
            slots[slot_idx].source = p
            ui_refs["path_vars"][slot_idx].set(str(p.name))
            ui_refs["status_vars"][slot_idx].set("Source selected — press Start detection")

    def set_url_for(slot_idx: int) -> None:
        url = ui_refs["url_vars"][slot_idx].get().strip()
        if not url:
            ui_refs["status_vars"][slot_idx].set("Enter RTSP / HTTP URL")
            return
        slots[slot_idx].source = url
        ui_refs["path_vars"][slot_idx].set(url[:42] + ("…" if len(url) > 42 else ""))
        ui_refs["status_vars"][slot_idx].set("Source selected — press Start detection")

    def use_webcam_for(slot_idx: int) -> None:
        slots[slot_idx].source = slot_idx
        ui_refs["path_vars"][slot_idx].set(f"Webcam index {slot_idx}")
        ui_refs["status_vars"][slot_idx].set("Source selected — press Start detection")

    url_vars = [tk.StringVar() for _ in range(4)]

    def open_camera_settings(slot_idx: int) -> None:
        win = tk.Toplevel(root)
        win.title(f"CAM-{slot_idx + 1:02d} — more options")
        win.configure(bg="#1e293b")
        win.transient(root)
        win.resizable(True, False)
        pad = {"padx": 14, "pady": 8}

        tk.Label(
            win,
            text=f"CAM-{slot_idx + 1:02d} · advanced source",
            font=("Segoe UI", 13, "bold"),
            bg="#1e293b",
            fg="#f8fafc",
        ).pack(anchor="w", **pad)

        tk.Label(
            win,
            text="RTSP / HTTP streams, USB camera, or pick another file.",
            font=("Segoe UI", 9),
            bg="#1e293b",
            fg="#94a3b8",
            anchor="w",
        ).pack(anchor="w", padx=14, pady=(0, 6))

        tk.Label(
            win,
            textvariable=ui_refs["path_vars"][slot_idx],
            font=("Consolas", 9),
            bg="#1e293b",
            fg="#94a3b8",
            wraplength=420,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 4))

        f1 = tk.Frame(win, bg="#1e293b")
        f1.pack(fill="x", **pad)
        tk.Button(
            f1,
            text="Choose file (image / video)",
            command=lambda: pick_file_for(slot_idx, win),
            font=("Segoe UI", 10),
            bg="#2563eb",
            fg="white",
            relief="flat",
            padx=12,
            pady=6,
        ).pack(fill="x")

        f2 = tk.Frame(win, bg="#1e293b")
        f2.pack(fill="x", **pad)
        tk.Button(
            f2,
            text=f"Use webcam (device index {slot_idx})",
            command=lambda: use_webcam_for(slot_idx),
            font=("Segoe UI", 10),
            bg="#475569",
            fg="white",
            relief="flat",
            padx=12,
            pady=6,
        ).pack(fill="x")

        tk.Label(
            win,
            text="Stream URL (RTSP / HTTP)",
            font=("Segoe UI", 9),
            bg="#1e293b",
            fg="#cbd5e1",
            anchor="w",
        ).pack(anchor="w", padx=14, pady=(4, 0))

        url_row = tk.Frame(win, bg="#1e293b")
        url_row.pack(fill="x", padx=14, pady=(4, 8))
        tk.Entry(
            url_row,
            textvariable=url_vars[slot_idx],
            font=("Consolas", 9),
        ).pack(side="left", fill="x", expand=True)
        tk.Button(
            url_row,
            text="Use URL",
            command=lambda: set_url_for(slot_idx),
            font=("Segoe UI", 9),
            bg="#1d4ed8",
            fg="white",
            relief="flat",
            padx=10,
        ).pack(side="left", padx=(8, 0))

        f3 = tk.Frame(win, bg="#1e293b")
        f3.pack(fill="x", **pad)
        tk.Button(
            f3,
            text="Start detection",
            command=lambda: start_slot(slot_idx),
            font=("Segoe UI", 10, "bold"),
            bg="#16a34a",
            fg="white",
            relief="flat",
            padx=16,
            pady=8,
        ).pack(side="left", padx=(0, 10))
        tk.Button(
            f3,
            text="Stop",
            command=lambda: stop_slot(slot_idx),
            font=("Segoe UI", 10),
            bg="#991b1b",
            fg="white",
            relief="flat",
            padx=16,
            pady=8,
        ).pack(side="left")

        tk.Button(
            win,
            text="Close",
            command=win.destroy,
            font=("Segoe UI", 9),
            bg="#334155",
            fg="white",
            relief="flat",
            padx=20,
            pady=6,
        ).pack(pady=(8, 14))

    preview_labels = []
    status_vars = []
    path_vars = []

    for row in range(2):
        for col in range(2):
            idx = row * 2 + col
            cell = tk.Frame(
                grid,
                bg=BG_CARD,
                highlightbackground=BORDER,
                highlightthickness=1,
            )
            cell.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")
            grid.columnconfigure(col, weight=1)
            grid.rowconfigure(row, weight=1)

            title_bar = tk.Frame(cell, bg=BG_CARD_HEAD)
            title_bar.pack(fill="x")
            cam_label = tk.Label(
                title_bar,
                text=f"  CAM-{idx + 1:02d}",
                font=("Segoe UI", 11, "bold"),
                bg=BG_CARD_HEAD,
                fg=AMBER_TXT,
                anchor="w",
                cursor="hand2",
            )
            cam_label.pack(side="left", pady=8)
            cam_label.bind("<Button-1>", lambda _event, i=idx: select_camera_and_start(i))
            title_bar.bind("<Button-1>", lambda _event, i=idx: select_camera_and_start(i))
            tk.Label(
                title_bar,
                text="VIDEO INPUT  ",
                font=("Segoe UI", 8),
                bg=BG_CARD_HEAD,
                fg=TEXT_MUTED,
            ).pack(side="right", pady=8)

            ph = frame_to_photo(placeholder_frame(f"CAM-{idx + 1:02d}"), PREVIEW_W, PREVIEW_H)
            slots[idx].photo_holder[0] = ph
            prev = tk.Label(
                cell,
                image=ph,
                bg="#030712",
                highlightbackground=BORDER,
                highlightthickness=1,
            )
            prev.pack(padx=12, pady=(10, 6))
            preview_labels.append(prev)

            sv = tk.StringVar(value="Standby — awaiting source")
            status_vars.append(sv)
            tk.Label(
                cell,
                textvariable=sv,
                font=("Consolas", 9),
                bg=BG_CARD,
                fg="#86efac",
                anchor="w",
            ).pack(fill="x", padx=14, pady=(0, 2))

            pv = tk.StringVar(value="No file assigned")
            path_vars.append(pv)
            tk.Label(
                cell,
                textvariable=pv,
                font=("Consolas", 8),
                bg=BG_CARD,
                fg=TEXT_MUTED,
                anchor="w",
            ).pack(fill="x", padx=14, pady=(0, 10))

            tk.Button(
                cell,
                text="Select camera",
                command=lambda i=idx: select_camera_and_start(i),
                font=("Segoe UI", 11, "bold"),
                bg=ACCENT,
                fg="white",
                activebackground=ACCENT_ACTIVE,
                activeforeground="white",
                relief="flat",
                cursor="hand2",
                padx=12,
                pady=11,
            ).pack(fill="x", padx=12, pady=(0, 6))

            tk.Button(
                cell,
                text="More options — URL / webcam / stop",
                command=lambda i=idx: open_camera_settings(i),
                font=("Segoe UI", 8),
                bg=BG_CARD,
                fg=TEXT_MUTED,
                activebackground=BG_CARD,
                activeforeground=TEXT,
                relief="flat",
                cursor="hand2",
                padx=4,
                pady=4,
            ).pack(pady=(0, 12))

    ui_refs["preview_labels"] = preview_labels
    ui_refs["status_vars"] = status_vars
    ui_refs["path_vars"] = path_vars
    ui_refs["url_vars"] = url_vars

    def auto_load_default_channels() -> None:
        # Auto-start channels from app folder videos: 1.*, 2.*, 3.*, 4.*
        # Supports common container formats so startup is zero-click.
        video_exts = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        loaded = 0
        # Prefer packaged `data/` folder: data/1.mp4, data/2.mp4, ...
        # (when running from exe, this points to the bundled folder)
        search_roots = [Config.PROJECT_ROOT / "data"]
        found_paths: list[Path] = []
        for idx in range(4):
            candidate = None
            base_name = f"{idx + 1}"
            for root_dir in search_roots:
                for ext in video_exts:
                    path_try = root_dir / f"{base_name}{ext}"
                    if path_try.exists():
                        candidate = path_try
                        break
                if candidate is not None:
                    break
            if candidate is not None:
                slots[idx].source = candidate
                ui_refs["path_vars"][idx].set(candidate.name)
                ui_refs["status_vars"][idx].set("Auto-loaded — starting...")
                start_slot(idx)
                loaded += 1
                found_paths.append(candidate)

        # Fallback: if numbered files are missing, use first 4 videos in data folder.
        if loaded == 0:
            data_dir = Config.PROJECT_ROOT / "data"
            search_dir = data_dir if data_dir.exists() else Config.PROJECT_ROOT
            all_videos = sorted(
                [p for p in search_dir.iterdir() if p.is_file() and p.suffix.lower() in video_exts],
                key=lambda p: p.name.lower(),
            )
            for idx, candidate in enumerate(all_videos[:4]):
                slots[idx].source = candidate
                ui_refs["path_vars"][idx].set(candidate.name)
                ui_refs["status_vars"][idx].set("Auto-loaded — starting...")
                start_slot(idx)
                loaded += 1
                found_paths.append(candidate)

        if loaded:
            logger.info(
                "Auto-loaded %s startup videos from %s: %s",
                loaded,
                Config.PROJECT_ROOT,
                ", ".join(p.name for p in found_paths),
            )
        else:
            logger.warning(
                "No startup videos found in exe folder: %s",
                Config.PROJECT_ROOT,
            )

    foot = tk.Frame(root, bg=BG_ROOT)
    foot.pack(fill="x", padx=22, pady=(0, 14))
    tk.Label(
        foot,
        text="Flare Guard · on-premises fire & smoke analytics",
        font=("Segoe UI", 8),
        bg=BG_ROOT,
        fg=TEXT_MUTED,
    ).pack(side="left")

    def on_close() -> None:
        for s in slots:
            s.stop_worker()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(300, auto_load_default_channels)
    root.mainloop()


def run_detection(source: Path | int, detector: Detector, notification_service: NotificationService, logger: logging.Logger) -> bool:
    if isinstance(source, Path) and not source.exists():
        logger.error(f"Selected source does not exist: {source}")
        sys.exit(1)

    logger.info(f"Processing source: {source}")
    alert_cooldown = Config.ALERT_COOLDOWN
    last_alert_by_class: dict[str, float] = {"Fire": 0.0, "Smoke": 0.0}

    if is_image_source(source):
        frame = cv2.imread(str(source))
        if frame is None:
            logger.error(f"Failed to read image source: {source}")
            sys.exit(1)

        processed_frame, detections = detector.process_frame(frame)
        for detected_class in sorted(set(detections)):
            logger.warning(f"🐦‍🔥 {detected_class} Detected in image! Queueing alert")
            notification_service.send_alert(processed_frame, detected_class)

        window_name = "Fire Detection System"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, processed_frame)
        logger.info("Close window (X) to return UI, or press q to quit run")
        while True:
            key = cv2.waitKey(100) & 0xFF
            try:
                visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if visible < 1:
                logger.info("Detection window closed. Returning to startup UI")
                return True
            if key == ord("q"):
                logger.info("User pressed q. Returning to startup UI")
                return True

    capture_source = source if isinstance(source, int) else str(source)
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        logger.error(f"Failed to open source: {source}")
        sys.exit(1)

    window_name = "Fire Detection System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.info("✅ Video processing completed")
            break

        processed_frame, detections = detector.process_frame(frame)
        unique_detections = sorted(set(detections))
        for detected_class in unique_detections:
            current_time = time.time()
            last_alert_time = last_alert_by_class.get(detected_class, 0.0)
            if (current_time - last_alert_time) > alert_cooldown:
                logger.warning(f"🐦‍🔥 {detected_class} Detected! Queueing alert")
                notification_service.send_alert(processed_frame, detected_class)
                last_alert_by_class[detected_class] = current_time

        cv2.imshow(window_name, processed_frame)
        key = cv2.waitKey(1) & 0xFF
        try:
            visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if visible < 1:
            logger.info("Detection window closed. Returning to startup UI")
            cap.release()
            return True
        if key == ord("q"):
            logger.info("User pressed q. Returning to startup UI")
            cap.release()
            return True

    cap.release()
    logger.info("Video completed. Closing detection window and returning to startup UI")
    try:
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    except cv2.error:
        pass
    return True


def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("🚀 Starting Fire Detection System")

    try:
        logger.debug("Configuration validation successful")

        notification_service = NotificationService(Config)
        logger.info("Initialized notification services")

        detector = Detector(Config.MODEL_PATH, iou_threshold=0.20)
        logger.info(f"Loaded detection model: {Config.MODEL_PATH.name}")

        args = parse_cli_args()
        use_monitor_ui = not args.webcam and not args.source and not args.no_ui

        if use_monitor_ui:
            launch_monitoring_dashboard(logger, detector, notification_service)
        else:
            if args.webcam:
                source = 0
            elif args.source:
                source = Path(args.source)
            else:
                source = Config.VIDEO_SOURCE
            run_detection(source, detector, notification_service, logger)

    except Exception as e:
        logger.critical(f"🚨 Critical system failure: {str(e)}")
        sys.exit(1)
    finally:
        cv2.destroyAllWindows()
        logger.info("🛑 System shutdown complete")


if __name__ == "__main__":
    main()
