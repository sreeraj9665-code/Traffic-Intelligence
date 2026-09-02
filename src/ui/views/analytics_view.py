from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QGridLayout, QGroupBox
from PySide6.QtCore import Qt
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

from src.ui.widgets.metric_card import MetricCard

class AnalyticsView(QWidget):
    """
    Traffic Analytics View rendering interactive charts:
    Vehicle Class Distribution Pie Chart, Traffic Volume Over Time Bar Chart,
    Inference FPS Performance Line Chart, and Key Traffic Metrics.
    """
    def __init__(self, analytics_engine, parent=None):
        super().__init__(parent)
        self.analytics_engine = analytics_engine

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        # Header Title Banner
        lbl_title = QLabel("Traffic Analytics & Insights Dashboard")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 20px; font-weight: bold;")
        main_layout.addWidget(lbl_title)

        # Top Summary Metric Cards Grid
        grid_metrics = QGridLayout()
        grid_metrics.setSpacing(12)

        self.card_total = MetricCard("Total Vehicles", "0", "Unique Tracked Vehicles", "#38BDF8")
        self.card_peak = MetricCard("Peak Traffic Period", "Frame 0", "Max Vehicle Density Frame", "#F59E0B")
        self.card_conf = MetricCard("Average Confidence", "0.0%", "Model Precision Score", "#4ADE80")
        self.card_speed = MetricCard("Avg Processing Speed", "0.0 FPS", "Real-Time Throughput", "#A855F7")

        grid_metrics.addWidget(self.card_total, 0, 0)
        grid_metrics.addWidget(self.card_peak, 0, 1)
        grid_metrics.addWidget(self.card_conf, 0, 2)
        grid_metrics.addWidget(self.card_speed, 0, 3)
        main_layout.addLayout(grid_metrics)

        # Matplotlib Charts Area
        charts_layout = QHBoxLayout()
        charts_layout.setSpacing(16)

        # Chart 1: Vehicle Distribution Pie Chart
        self.fig_pie = Figure(figsize=(5, 4), facecolor='#1E293B')
        self.canvas_pie = FigureCanvas(self.fig_pie)
        group_pie = QGroupBox("Vehicle Class Composition")
        group_pie.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; font-size: 13px; }")
        l_pie = QVBoxLayout(group_pie)
        l_pie.addWidget(self.canvas_pie)
        charts_layout.addWidget(group_pie)

        # Chart 2: Timeline Bar Chart
        self.fig_bar = Figure(figsize=(6, 4), facecolor='#1E293B')
        self.canvas_bar = FigureCanvas(self.fig_bar)
        group_bar = QGroupBox("Traffic Volume Timeline (Vehicles / Frame)")
        group_bar.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; font-size: 13px; }")
        l_bar = QVBoxLayout(group_bar)
        l_bar.addWidget(self.canvas_bar)
        charts_layout.addWidget(group_bar)

        main_layout.addLayout(charts_layout)

        # Refresh Charts Button
        btn_refresh = QPushButton("🔄 Refresh Analytics Data")
        btn_refresh.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 8px;")
        btn_refresh.clicked.connect(self.refresh_analytics)
        main_layout.addWidget(btn_refresh)

    def refresh_analytics(self):
        summary = self.analytics_engine.get_summary_metrics()

        self.card_total.set_value(str(summary.get("total_unique_vehicles", 0)))
        self.card_peak.set_value(f"Frame #{summary.get('peak_traffic_frame', 0)}", f"Count: {summary.get('peak_traffic_count', 0)}")
        self.card_conf.set_value(f"{summary.get('average_confidence', 0.0)}%")
        self.card_speed.set_value(f"{summary.get('average_fps', 0.0)} FPS")

        # 1. Update Pie Chart
        self.fig_pie.clear()
        ax_pie = self.fig_pie.add_subplot(111)
        class_counts = summary.get("class_counts", {})
        if class_counts:
            labels = list(class_counts.keys())
            sizes = list(class_counts.values())
            colors = ['#FF3B30', '#34C759', '#007AFF', '#FF9500', '#AF52DE', '#FFCC00', '#5856D6', '#5AC8FA', '#FF2D55']
            ax_pie.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors[:len(labels)], textprops={'color': '#F8FAFC', 'fontsize': 9})
        else:
            ax_pie.text(0.5, 0.5, "No Detections Yet", color="#94A3B8", ha="center", va="center")
        ax_pie.set_facecolor('#1E293B')
        self.canvas_pie.draw()

        # 2. Update Timeline Bar Chart
        self.fig_bar.clear()
        ax_bar = self.fig_bar.add_subplot(111)
        timeline = self.analytics_engine.timeline_data
        if timeline:
            frames = [t["frame_index"] for t in timeline]
            counts = [t["count"] for t in timeline]
            ax_bar.bar(frames, counts, color='#38BDF8', width=0.8)
            ax_bar.set_xlabel("Frame Index", color="#94A3B8")
            ax_bar.set_ylabel("Vehicle Count", color="#94A3B8")
            ax_bar.tick_params(colors='#CBD5E1')
        else:
            ax_bar.text(0.5, 0.5, "No Timeline Data Available", color="#94A3B8", ha="center", va="center")
        ax_bar.set_facecolor('#1E293B')
        self.canvas_bar.draw()
