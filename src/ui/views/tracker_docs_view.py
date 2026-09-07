from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTextBrowser,
    QListWidget, QListWidgetItem, QSplitter
)
from PySide6.QtCore import Qt

TRACKER_DOCUMENTATION = {
    "Custom Tracker": """
# Custom Tracker (Hand-Crafted Spatial Engine)

### What it is
A lightweight, deterministic centroid and IoU tracking engine built natively into TrafficVision AI without heavy external dependencies.

### How it Works
1. **Centroid Distance Computation:** Extracts the bottom-center point of bounding boxes (representing the physical road contact patch of the vehicle).
2. **Greedy Euclidean Matching:** Associates tracks whose displacement is within `max_distance` (default 85 px).
3. **Strict Lifecycle:**
   - **Candidate Track:** Unconfirmed detection streak (< `min_hits`). Never counted or displayed.
   - **Confirmed Track:** Reached `min_hits`. Rendered with ID and counted when crossing lines.
   - **Lost & Purged:** Deleted after `max_disappeared` frames of absence.
4. **Majority Voting:** Locks the dominant vehicle category to prevent flickering classification labels.

- **Motion Model:** Bottom-center centroid displacement
- **Appearance Model:** None (spatial proximity only)
- **ReID:** Disabled
- **Camera Motion Comp (CMC):** None (assumes stationary roadside camera)
- **Strengths:** Near-zero CPU overhead, predictable behavior on straight roadways.
- **Limitations:** May swap identities in dense multi-vehicle gridlock or rapid lane maneuvers.
""",

    "BoT-SORT": """
# BoT-SORT (Robust Associations Multi-Pedestrian & Vehicle Tracker)

### What it is
BoT-SORT (Aharon et al., 2022) combines Kalman filter tracking with optional Camera Motion Compensation (GMC) and deep appearance ReID feature embeddings.

### How it Works
1. **Kalman State Refinement:** Tracks bounding box width and height directly instead of aspect ratio, improving state estimation under abrupt turns.
2. **Proximity & IoU Fusion:** Combines IoU with Euclidean center distance gating to prevent false associations between vehicles on adjacent lanes.
3. **Optional ReID Appearance:** When `with_reid` is activated, extracts deep cosine embeddings to verify vehicle visual identity across long occlusions.
4. **GMC Module:** Optionally estimates background camera motion (ORB/SIFT/ECC). Can be disabled for fixed roadside poles to preserve compute.

- **Motion Model:** Modified Kalman filter with direct width/height estimation
- **Appearance Model:** Deep ReID embedding (optional)
- **ReID:** Configurable toggle
- **Camera Motion Comp (CMC):** Configurable (ORB, SIFT, ECC, None)
- **Strengths:** Excellent occlusion handling and trajectory stability in heavy traffic.
- **Limitations:** Higher computational cost when ReID or GMC is active.
""",

    "OC-SORT": """
# OC-SORT (Observation-Centric SORT)

### What it is
Observation-Centric SORT (Cao et al., CVPR 2023) fundamentally tackles Kalman filter error accumulation and drift during non-linear turns and extended visual blockages.

### How it Works
1. **Observation-Centric Online Smoothing (OOS):** Re-estimates historical trajectory parameters once a track is re-observed after an occlusion.
2. **Observation-Centric Momentum (OCM):** Calculates historical velocity over `delta_t` frames and adds a direction-consistency term to association. This penalizes associations that require physically impossible turns.
3. **Observation-Centric Recovery (OCR):** Re-associates lost tracks using stop-point projections.
4. **Flexible Association:** Supports IoU, GIoU, DIoU, and CIoU cost matrices.

- **Motion Model:** Momentum-guided Kalman filter with historical trajectory smoothing
- **Appearance Model:** None (geometry and velocity direction)
- **ReID:** None
- **Camera Motion Comp (CMC):** None
- **Strengths:** Eliminates trajectory drift on roundabouts, U-turns, and curvy roads.
- **Limitations:** Requires stable frame-rate to maintain accurate velocity inertia.
""",

    "TrackTrack": """
# TrackTrack (High-Frame-Rate Road Object Tracking)

### What it is
A specialized multi-object tracking architecture focused on high-frame-rate video traffic streams with continuous velocity characterization.

### How it Works
1. **High-Rate Velocity Guidance:** Projects trajectory continuity across dense frame intervals.
2. **Fast Association:** Utilizes optimized cost assignment matrices tailored for road vehicles.
3. **Optional Visual Characterization:** Can integrate FastReID embeddings for identity verification across crossing intersections.

- **Motion Model:** Continuous velocity trajectory guidance
- **Appearance Model:** Optional ReID feature model
- **ReID:** Configurable toggle
- **Camera Motion Comp (CMC):** None
- **Strengths:** Fast processing speeds on 30–60 FPS camera feeds.
- **Limitations:** Performance degrades if video has excessive frame drops or stuttering.
""",

    "BoostTrack++": """
# BoostTrack++ (Boosting Visual and Spatial Similarities)

### What it is
BoostTrack++ introduces confidence-boosted association, vehicle shape similarity constraints, and adaptive thresholding to eliminate identity switches in complex traffic scenes.

### How it Works
1. **Confidence Boosting:** Dynamically scales association scores using track reliability metrics.
2. **Shape Similarity Weighting:** Computes aspect ratio and scale consistency (`shape_similarity`). Enforces that a sedan cannot abruptly match with a two-wheeler or bus even if bounding boxes overlap.
3. **Tracklet Consolidation:** Combines fragmented tracklets through spatial-temporal gating.
4. **Optional CMC & ReID:** Integrates optional appearance boosting for extreme occlusion.

- **Motion Model:** Adaptive boosted IoU matching
- **Appearance Model:** Shape geometry + optional ReID
- **ReID:** Configurable toggle
- **Camera Motion Comp (CMC):** Configurable toggle
- **Strengths:** Exceptional resistance to class/identity swaps between different vehicle types.
- **Limitations:** Matrix calculation adds minor per-frame overhead.
"""
}

class TrackerDocsView(QWidget):
    """
    In-App Tracker Documentation View (Section 38).
    Presents thorough explanations of all five tracking algorithms.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        lbl_header = QLabel("📚 Multi-Tracker Algorithmic Reference & Documentation")
        lbl_header.setStyleSheet("font-size: 18px; font-weight: bold; color: #F8FAFC;")
        layout.addWidget(lbl_header)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left list of trackers
        self.list_trackers = QListWidget()
        self.list_trackers.setFixedWidth(200)
        self.list_trackers.setStyleSheet("""
            QListWidget {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
                font-size: 13px; font-weight: bold;
            }
            QListWidget::item { padding: 10px; border-bottom: 1px solid #334155; }
            QListWidget::item:selected { background-color: #0284C7; color: white; }
        """)
        for name in TRACKER_DOCUMENTATION.keys():
            self.list_trackers.addItem(QListWidgetItem(name))
        self.list_trackers.currentRowChanged.connect(self._on_tracker_selected)
        splitter.addWidget(self.list_trackers)

        # Right Markdown Browser
        self.browser = QTextBrowser()
        self.browser.setStyleSheet("""
            QTextBrowser {
                background-color: #0B1329; color: #E2E8F0; border: 1px solid #334155;
                padding: 16px; font-size: 13px; line-height: 1.5;
            }
        """)
        splitter.addWidget(self.browser)

        splitter.setSizes([200, 800])
        layout.addWidget(splitter)

        self.list_trackers.setCurrentRow(0)

    def _on_tracker_selected(self, row: int):
        item = self.list_trackers.item(row)
        if not item:
            return
        t_name = item.text()
        md_text = TRACKER_DOCUMENTATION.get(t_name, "No documentation found.")
        self.browser.setMarkdown(md_text)
