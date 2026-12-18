"""Responsive dark Tkinter dashboard for the exam proctoring session."""

import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from camera import CameraWorker


class ExamProctoringDashboard:
    """Render the local camera feed and live detection session status."""

    _BACKGROUND = "#080D12"
    _SURFACE = "#101820"
    _SURFACE_LIGHT = "#18252D"
    _TEXT = "#E8F4F5"
    _MUTED = "#8DA4AA"
    _ACCENT = "#25C6D7"

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("AI Exam Proctoring System")
        self.root.geometry("1240x780")
        self.root.minsize(900, 640)
        self.root.configure(bg=self._BACKGROUND)
        self._camera: CameraWorker | None = None
        self._video_image: ImageTk.PhotoImage | None = None
        self._video_placeholder = ""
        self._last_history: tuple = ()
        self._closing = False
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(60, self._refresh)

    def run(self) -> None:
        """Run the Tk event loop."""
        self.root.mainloop()

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor=self._SURFACE_LIGHT,
            background=self._ACCENT,
            bordercolor=self._SURFACE_LIGHT,
        )

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        header = tk.Frame(self.root, bg=self._BACKGROUND)
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(22, 16))
        header.grid_columnconfigure(0, weight=1)
        tk.Label(
            header,
            text="AI EXAM PROCTORING",
            bg=self._BACKGROUND,
            fg=self._ACCENT,
            font=("Consolas", 20, "bold"),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="LOCAL SESSION  |  CAMERA AND EVENT PHOTOS STAY ON THIS DEVICE",
            bg=self._BACKGROUND,
            fg=self._MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))
        self._header_counts = tk.Label(
            header,
            text="FACES: 0    ALERTS: 0",
            bg=self._BACKGROUND,
            fg=self._TEXT,
            font=("Consolas", 10, "bold"),
        )
        self._header_counts.grid(row=0, column=1, rowspan=2, sticky="e", padx=(12, 16))
        tk.Label(
            header,
            text="LOCAL",
            bg="#12343A",
            fg=self._ACCENT,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=6,
        ).grid(row=0, column=2, rowspan=2, sticky="e")

        content = tk.Frame(self.root, bg=self._BACKGROUND)
        content.grid(row=1, column=0, sticky="nsew", padx=28, pady=(0, 24))
        content.grid_columnconfigure(0, weight=7, uniform="columns")
        content.grid_columnconfigure(1, weight=4, uniform="columns")
        content.grid_rowconfigure(0, weight=1)

        video_card = self._card(content)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        video_card.grid_columnconfigure(0, weight=1)
        video_card.grid_rowconfigure(1, weight=1)
        self._section_heading(video_card, "Live camera", "Face structure tracking")
        self._video_canvas = tk.Canvas(
            video_card,
            bg="#030609",
            bd=0,
            highlightthickness=1,
            highlightbackground=self._ACCENT,
        )
        self._video_canvas.grid(
            row=1, column=0, sticky="nsew", padx=18, pady=(8, 14)
        )
        camera_controls = tk.Frame(video_card, bg=self._SURFACE)
        camera_controls.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 18))
        self._start_button = tk.Button(
            camera_controls,
            text="START CAMERA",
            command=self._start_camera,
            bg=self._ACCENT,
            fg="white",
            activebackground="#43D2E0",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=17,
            pady=10,
        )
        self._start_button.pack(side="left")
        self._stop_button = tk.Button(
            camera_controls,
            text="STOP",
            command=self._stop_camera,
            bg=self._SURFACE_LIGHT,
            fg=self._TEXT,
            activebackground="#26334D",
            activeforeground=self._TEXT,
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=17,
            pady=10,
            state="disabled",
        )
        self._stop_button.pack(side="left", padx=(10, 0))
        self._camera_state_label = tk.Label(
            camera_controls,
            text="READY",
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 9, "bold"),
        )
        self._camera_state_label.pack(side="right", padx=(0, 4))

        side_panel = tk.Frame(content, bg=self._BACKGROUND)
        side_panel.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        side_panel.grid_columnconfigure(0, weight=1)
        side_panel.grid_rowconfigure(3, weight=1)

        status_card = self._card(side_panel)
        status_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        status_card.grid_columnconfigure(0, weight=1)
        self._section_heading(status_card, "Detection status", "Live head orientation")
        self._status_badge = tk.Label(
            status_card,
            text="CAMERA OFF",
            bg="#26334D",
            fg=self._MUTED,
            font=("Segoe UI", 11, "bold"),
            padx=12,
            pady=9,
            anchor="w",
        )
        self._status_badge.grid(
            row=1, column=0, sticky="ew", padx=18, pady=(4, 12)
        )
        self._metric(status_card, "Current direction", "--", row=2)
        self._direction_value = self._last_metric_value
        self._metric(status_card, "Face status", "Waiting", row=3)
        self._face_value = self._last_metric_value
        self._photo_value = tk.Label(
            status_card,
            text="No event photos saved yet",
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 8),
            justify="left",
            wraplength=280,
            anchor="w",
        )
        self._photo_value.grid(
            row=4, column=0, sticky="ew", padx=18, pady=(0, 14)
        )

        stats_card = self._card(side_panel)
        stats_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        tk.Label(
            stats_card,
            text="SESSION",
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(15, 8))
        stats_card.grid_columnconfigure(0, weight=1)
        stats_card.grid_columnconfigure(1, weight=1)
        self._stat_value(stats_card, "Movement events", "0", 1, 0)
        self._events_value = self._last_stat_value
        self._stat_value(stats_card, "Session duration", "00:00", 1, 1)
        self._duration_value = self._last_stat_value

        settings_card = self._card(side_panel)
        settings_card.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        settings_card.grid_columnconfigure(0, weight=1, uniform="thresholds")
        settings_card.grid_columnconfigure(1, weight=1, uniform="thresholds")
        tk.Label(
            settings_card,
            text="MOVEMENT THRESHOLDS",
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=18, pady=(14, 10))
        tk.Label(
            settings_card,
            text="Left / right",
            bg=self._SURFACE,
            fg=self._TEXT,
            font=("Segoe UI", 9),
        ).grid(row=1, column=0, sticky="w", padx=18, pady=(0, 5))
        self._yaw_entry = tk.Spinbox(
            settings_card,
            from_=5,
            to=45,
            width=6,
            increment=1,
            justify="center",
            relief="flat",
            bg="#080D18",
            fg=self._TEXT,
            buttonbackground=self._SURFACE_LIGHT,
            insertbackground=self._TEXT,
        )
        self._yaw_entry.delete(0, "end")
        self._yaw_entry.insert(0, "10")
        self._yaw_entry.grid(row=2, column=0, sticky="ew", padx=(18, 8), pady=(0, 10))
        tk.Label(
            settings_card,
            text="Up / down",
            bg=self._SURFACE,
            fg=self._TEXT,
            font=("Segoe UI", 9),
        ).grid(row=1, column=1, sticky="w", padx=(8, 18), pady=(0, 5))
        self._pitch_entry = tk.Spinbox(
            settings_card,
            from_=5,
            to=45,
            width=6,
            increment=1,
            justify="center",
            relief="flat",
            bg="#080D18",
            fg=self._TEXT,
            buttonbackground=self._SURFACE_LIGHT,
            insertbackground=self._TEXT,
        )
        self._pitch_entry.delete(0, "end")
        self._pitch_entry.insert(0, "8")
        self._pitch_entry.grid(row=2, column=1, sticky="ew", padx=(8, 18), pady=(0, 10))
        tk.Label(
            settings_card,
            text="Yaw 10 deg / pitch 8 deg; hold 0.4 sec",
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 8),
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=18, pady=(0, 10))
        self._settings_button = tk.Button(
            settings_card,
            text="Apply",
            command=self._apply_settings,
            bg=self._SURFACE_LIGHT,
            fg=self._TEXT,
            activebackground="#26334D",
            activeforeground=self._TEXT,
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=5,
        )
        self._settings_button.grid(row=4, column=1, sticky="e", padx=(0, 18), pady=(0, 14))
        self._sound_enabled = True
        self._sound_button = tk.Button(
            settings_card,
            text="Sound: ON",
            command=self._toggle_sound,
            bg="#1D7F5A",
            fg="white",
            activebackground="#25C281",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=5,
        )
        self._sound_button.grid(row=4, column=0, sticky="w", padx=(18, 0), pady=(0, 14))

        history_card = self._card(side_panel)
        history_card.grid(row=3, column=0, sticky="nsew")
        history_card.grid_columnconfigure(0, weight=1)
        history_card.grid_rowconfigure(1, weight=1)
        self._section_heading(history_card, "Detection history", "This session only")
        self._history_list = tk.Listbox(
            history_card,
            bg=self._SURFACE,
            fg=self._TEXT,
            selectbackground=self._SURFACE_LIGHT,
            selectforeground=self._TEXT,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            font=("Segoe UI", 9),
            activestyle="none",
        )
        self._history_list.grid(
            row=1, column=0, sticky="nsew", padx=(18, 0), pady=(4, 14)
        )
        history_scrollbar = ttk.Scrollbar(
            history_card, orient="vertical", command=self._history_list.yview
        )
        history_scrollbar.grid(
            row=1, column=1, sticky="ns", padx=(0, 18), pady=(4, 14)
        )
        self._history_list.configure(yscrollcommand=history_scrollbar.set)
        history_card.grid_columnconfigure(1, weight=0)
        tk.Label(
            self.root,
            text="Head direction is an orientation signal only. Alerts are potential review events, not evidence of misconduct.",
            bg=self._BACKGROUND,
            fg=self._MUTED,
            font=("Segoe UI", 8),
        ).grid(row=2, column=0, sticky="w", padx=28, pady=(0, 12))

    @staticmethod
    def _card(parent: tk.Misc) -> tk.Frame:
        return tk.Frame(parent, bg=ExamProctoringDashboard._SURFACE, bd=0)

    @staticmethod
    def _section_heading(parent: tk.Misc, title: str, subtitle: str) -> None:
        tk.Label(
            parent,
            text=title,
            bg=ExamProctoringDashboard._SURFACE,
            fg=ExamProctoringDashboard._TEXT,
            font=("Segoe UI", 12, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(16, 2))
        tk.Label(
            parent,
            text=subtitle,
            bg=ExamProctoringDashboard._SURFACE,
            fg=ExamProctoringDashboard._MUTED,
            font=("Segoe UI", 9),
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(42, 12))

    def _metric(self, parent: tk.Misc, label: str, value: str, row: int) -> None:
        container = tk.Frame(parent, bg=self._SURFACE)
        container.grid(row=row, column=0, sticky="ew", padx=18, pady=(0, 10))
        tk.Label(
            container,
            text=label,
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")
        self._last_metric_value = tk.Label(
            container,
            text=value,
            bg=self._SURFACE,
            fg=self._TEXT,
            font=("Segoe UI", 12, "bold"),
        )
        self._last_metric_value.pack(anchor="w", pady=(2, 0))

    def _stat_value(
        self, parent: tk.Misc, label: str, value: str, row: int, column: int
    ) -> None:
        cell = tk.Frame(parent, bg=self._SURFACE)
        cell.grid(row=row, column=column, sticky="ew", padx=18, pady=(0, 14))
        tk.Label(
            cell,
            text=label,
            bg=self._SURFACE,
            fg=self._MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w")
        self._last_stat_value = tk.Label(
            cell,
            text=value,
            bg=self._SURFACE,
            fg=self._TEXT,
            font=("Segoe UI", 15, "bold"),
        )
        self._last_stat_value.pack(anchor="w", pady=(3, 0))

    def _start_camera(self) -> None:
        try:
            yaw_threshold = float(self._yaw_entry.get())
            pitch_threshold = float(self._pitch_entry.get())
            worker = CameraWorker(
                yaw_threshold=yaw_threshold, pitch_threshold=pitch_threshold
            )
        except ValueError as exc:
            messagebox.showerror("Invalid threshold", str(exc), parent=self.root)
            return

        self._camera = worker
        worker.set_sound_enabled(self._sound_enabled)
        self._last_history = ()
        self._last_event_count = 0
        self._history_list.delete(0, "end")
        worker.start()
        self._camera_state_label.configure(text="CONNECTING", fg="#FFAA3B")
        self._start_button.configure(state="disabled")
        self._stop_button.configure(state="normal")

    def _stop_camera(self) -> None:
        if self._camera is not None:
            self._camera.stop()
            self._camera_state_label.configure(text="STOPPING", fg="#FFAA3B")
            self._stop_button.configure(state="disabled")

    def _toggle_sound(self) -> None:
        self._sound_enabled = not self._sound_enabled
        if self._camera is not None:
            self._camera.set_sound_enabled(self._sound_enabled)
        if self._sound_enabled:
            self._sound_button.configure(
                text="Sound: ON", bg="#1D7F5A", activebackground="#25C281"
            )
        else:
            self._sound_button.configure(
                text="Sound: OFF", bg="#26334D", activebackground="#26334D"
            )

    def _apply_settings(self) -> None:
        try:
            yaw_threshold = float(self._yaw_entry.get())
            pitch_threshold = float(self._pitch_entry.get())
            if not 5.0 <= yaw_threshold <= 45.0:
                raise ValueError("Yaw threshold must be between 5 and 45 degrees")
            if not 5.0 <= pitch_threshold <= 45.0:
                raise ValueError("Pitch threshold must be between 5 and 45 degrees")
        except ValueError as exc:
            messagebox.showerror("Invalid threshold", str(exc), parent=self.root)
            return
        if self._camera is not None and self._camera.is_running:
            self._camera.update_thresholds(yaw_threshold, pitch_threshold)
        self._settings_button.configure(text="Applied")
        self.root.after(900, lambda: self._settings_button.configure(text="Apply"))

    def _refresh(self) -> None:
        if self._camera is not None:
            snapshot = self._camera.snapshot()
            self._header_counts.configure(
                text=(
                    f"FACES: {len(snapshot.face_boxes)}    "
                    f"ALERTS: {snapshot.movement_count}"
                )
            )
            self._status_badge.configure(
                text=snapshot.status_message,
                bg=snapshot.status_color,
                fg="white",
            )
            self._direction_value.configure(text=snapshot.direction)
            self._face_value.configure(text=snapshot.face_status)
            self._events_value.configure(text=str(snapshot.movement_count))
            if snapshot.movement_count > self._last_event_count:
                self._last_event_count = snapshot.movement_count
            self._duration_value.configure(
                text=self._format_duration(snapshot.duration_seconds)
            )
            if snapshot.connected:
                self._camera_state_label.configure(
                    text="LIVE - LOCAL", fg="#25C281"
                )
            elif self._camera.is_running:
                self._camera_state_label.configure(
                    text="STOPPING"
                    if snapshot.status_message.startswith("Stopping")
                    else "CONNECTING",
                    fg="#FFAA3B",
                )
            elif snapshot.face_status in ("Unavailable", "Disconnected", "Error"):
                self._camera_state_label.configure(
                    text="CAMERA ISSUE", fg="#FF5964"
                )
            else:
                self._camera_state_label.configure(text="READY", fg=self._MUTED)
            if snapshot.capture_error:
                self._photo_value.configure(
                    text=f"Photo save failed: {snapshot.capture_error}",
                    fg="#FF5964",
                )
            elif snapshot.latest_photo_path:
                self._photo_value.configure(
                    text=(
                        "Latest photo: "
                        f"{Path(snapshot.latest_photo_path).name} "
                        "(captures folder)"
                    ),
                    fg=self._MUTED,
                )
            video_placeholder = ""
            if snapshot.frame is None:
                status = snapshot.status_message.lower()
                if status.startswith("connecting"):
                    video_placeholder = "CONNECTING TO CAMERA\n\nPlease wait..."
                elif status.startswith("stopping"):
                    video_placeholder = "STOPPING CAMERA\n\nReleasing camera..."
                elif status == "camera stopped":
                    video_placeholder = (
                        "CAMERA STOPPED\n\nStart the camera when you're ready"
                    )
                elif status.startswith(("camera unavailable", "camera disconnected")):
                    video_placeholder = (
                        f"{snapshot.status_message}\n\nCheck connection and permissions"
                    )
                elif status.startswith("processing error"):
                    video_placeholder = (
                        f"{snapshot.status_message}\n\nRestart the camera to try again"
                    )
                else:
                    video_placeholder = "CAMERA OFF\n\nStart camera to see the live feed"
            self._render_frame(
                snapshot.frame,
                snapshot.face_boxes,
                video_placeholder,
                snapshot.status_message,
                snapshot.face_status,
                snapshot.direction,
                snapshot.status_color,
                snapshot.movement_count,
                snapshot.pose_angles,
            )
            if snapshot.history != self._last_history:
                self._history_list.delete(0, "end")
                for event in snapshot.history[-8:]:
                    self._history_list.insert(
                        "end", f"{event.timestamp}   {event.direction}"
                    )
                self._last_history = snapshot.history
            if not self._camera.is_running:
                self._start_button.configure(state="normal")
                self._stop_button.configure(state="disabled")
        self.root.after(60, self._refresh)

    def _render_frame(
        self,
        frame: cv2.typing.MatLike | None,
        face_boxes: tuple[tuple[int, int, int, int], ...] = (),
        empty_message: str = "CAMERA OFF\n\nStart camera to see the live feed",
        status_message: str = "",
        face_status: str = "",
        direction: str = "--",
        status_color: str = "#25C6D7",
        alert_count: int = 0,
        pose_angles: tuple[float, float] | None = None,
    ) -> None:
        if frame is None:
            if self._video_image is not None or empty_message != self._video_placeholder:
                self._video_image = None
                self._video_placeholder = empty_message
                self._video_canvas.delete("all")
                canvas_width = max(self._video_canvas.winfo_width(), 320)
                canvas_height = max(self._video_canvas.winfo_height(), 240)
                self._video_canvas.create_text(
                    canvas_width / 2,
                    canvas_height / 2,
                    text=empty_message,
                    fill=self._MUTED,
                    font=("Consolas", 12, "bold"),
                    justify="center",
                )
            return
        mirrored = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
        canvas_width = max(self._video_canvas.winfo_width(), 320)
        canvas_height = max(self._video_canvas.winfo_height(), 240)
        display_width = max(canvas_width - 48, 280)
        display_height = max(canvas_height - 92, 200)
        image = Image.fromarray(rgb)
        crop_left = 0
        crop_top = 0
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]
        if face_boxes:
            x1, y1, x2, y2 = face_boxes[0]
            for face_x1, face_y1, face_x2, face_y2 in face_boxes[1:]:
                x1 = min(x1, face_x1)
                y1 = min(y1, face_y1)
                x2 = max(x2, face_x2)
                y2 = max(y2, face_y2)
            padding_x = max(1, int((x2 - x1) * 0.65))
            padding_y = max(1, int((y2 - y1) * 0.65))
            crop_left = max(0, frame_width - x2 - padding_x)
            crop_top = max(0, y1 - padding_y)
            crop_right = min(frame_width, frame_width - x1 + padding_x)
            crop_bottom = min(frame_height, y2 + padding_y)
            image = image.crop((crop_left, crop_top, crop_right, crop_bottom))

        scale = min(display_width / image.width, display_height / image.height)
        resized_width = max(1, int(image.width * scale))
        resized_height = max(1, int(image.height * scale))
        image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        self._video_image = ImageTk.PhotoImage(image=image)
        self._video_placeholder = ""
        offset_x = (canvas_width - resized_width) / 2
        offset_y = (canvas_height - resized_height) / 2
        self._video_canvas.delete("all")
        self._video_canvas.create_image(
            offset_x, offset_y, image=self._video_image, anchor="nw"
        )
        self._draw_hud(
            canvas_width,
            canvas_height,
            status_message,
            face_status,
            direction,
            status_color,
            alert_count,
            len(face_boxes),
            pose_angles,
        )

    def _draw_hud(
        self,
        canvas_width: int,
        canvas_height: int,
        status_message: str,
        face_status: str,
        direction: str,
        status_color: str,
        alert_count: int,
        face_count: int,
        pose_angles: tuple[float, float] | None = None,
    ) -> None:
        self._video_canvas.create_rectangle(
            3,
            3,
            canvas_width - 3,
            canvas_height - 3,
            outline="#29434B",
            width=1,
        )
        self._video_canvas.create_rectangle(
            14,
            14,
            canvas_width - 14,
            52,
            fill="#071116",
            outline="#29434B",
            width=1,
        )
        indicator_color = "#25C281" if face_status == "Detected" else status_color
        self._video_canvas.create_oval(
            25,
            27,
            33,
            35,
            fill=indicator_color,
            outline="",
        )
        self._video_canvas.create_text(
            42,
            31,
            text="LOCAL LIVE FEED",
            fill=self._TEXT,
            anchor="w",
            font=("Segoe UI", 9, "bold"),
        )
        self._video_canvas.create_text(
            canvas_width - 27,
            31,
            text=(
                f"YAW {pose_angles[0]:+.0f}  PITCH {pose_angles[1]:+.0f}   "
                if pose_angles is not None
                else "YAW --  PITCH --   "
            )
            + f"FACES {face_count:02d}   EVENTS {alert_count:02d}",
            fill=self._MUTED,
            anchor="e",
            font=("Consolas", 9, "bold"),
        )

        banner_top = canvas_height - 82
        self._video_canvas.create_rectangle(
            14,
            banner_top,
            canvas_width - 14,
            canvas_height - 14,
            fill="#071116",
            outline="#29434B",
            width=1,
        )
        self._video_canvas.create_text(
            28,
            banner_top + 25,
            text=status_message or "CAMERA ACTIVE",
            fill=status_color,
            anchor="w",
            font=("Segoe UI", 10, "bold"),
            width=max(100, canvas_width - 205),
        )
        self._video_canvas.create_text(
            28,
            banner_top + 54,
            text=f"FACE  {face_status.upper()}",
            fill=self._MUTED,
            anchor="w",
            font=("Segoe UI", 8, "bold"),
        )
        self._video_canvas.create_text(
            canvas_width - 28,
            banner_top + 40,
            text=direction.replace("Looking ", "").upper()
            if direction != "--"
            else "WAITING",
            fill=self._TEXT,
            anchor="e",
            font=("Segoe UI", 12, "bold"),
        )

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = int(seconds)
        return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"

    def _close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._camera is not None and self._camera.is_running:
            self._camera.stop()
            deadline = time.monotonic() + 3.0
            self.root.after(50, lambda: self._finish_close(deadline))
            return
        self.root.destroy()

    def _finish_close(self, deadline: float) -> None:
        if self._camera is not None and self._camera.is_running:
            if time.monotonic() < deadline:
                self.root.after(50, lambda: self._finish_close(deadline))
                return
        self.root.destroy()
