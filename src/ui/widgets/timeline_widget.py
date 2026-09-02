from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QSlider, QLabel, QProgressBar
from PySide6.QtCore import Qt, Signal

class TimelineWidget(QWidget):
    """
    Video player timeline bar with Play/Pause, Step Forward/Back,
    Seek Slider, Frame counter, FPS display, and Progress bar.
    """
    play_toggled = Signal(bool)  # True = playing, False = paused
    seek_requested = Signal(int)  # target frame index
    step_forward = Signal()
    step_backward = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(8)

        # Buttons
        self.btn_backward = QPushButton("⏮")
        self.btn_backward.setFixedWidth(32)
        self.btn_backward.clicked.connect(self.step_backward.emit)

        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedWidth(36)
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._on_play_toggled)

        self.btn_forward = QPushButton("⏭")
        self.btn_forward.setFixedWidth(32)
        self.btn_forward.clicked.connect(self.step_forward.emit)

        # Slider Seekbar
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.sliderMoved.connect(self.seek_requested.emit)

        # Frame Counter Label
        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_frame.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: bold;")

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(100)

        # FPS Label
        self.lbl_fps = QLabel("0.0 FPS")
        self.lbl_fps.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: bold;")

        layout.addWidget(self.btn_backward)
        layout.addWidget(self.btn_play)
        layout.addWidget(self.btn_forward)
        layout.addWidget(self.slider)
        layout.addWidget(self.lbl_frame)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.lbl_fps)

    def _on_play_toggled(self, checked: bool):
        self.btn_play.setText("⏸" if checked else "▶")
        self.play_toggled.emit(checked)

    def update_timeline(self, current_frame: int, total_frames: int, fps: float, progress_percent: float):
        self.slider.setRange(0, max(1, total_frames))
        self.slider.setValue(current_frame)
        self.lbl_frame.setText(f"Frame: {current_frame} / {total_frames}")
        self.progress_bar.setValue(int(progress_percent))
        self.lbl_fps.setText(f"{fps:.1f} FPS")
