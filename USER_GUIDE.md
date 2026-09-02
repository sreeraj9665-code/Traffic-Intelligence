# TrafficVision AI — User Guide

> **Intelligent Indian Traffic Analysis Platform**  
> Powered by the UVH-26 Model Suite (`iisc-aim/UVH-26`)

---

## Table of Contents

1. [Launching the App](#1-launching-the-app)
2. [Home Dashboard](#2-home-dashboard)
3. [Image Analysis](#3-image-analysis)
4. [Video Analysis](#4-video-analysis)
5. [Live Camera](#5-live-camera)
6. [ROI & Counting Tools](#6-roi--counting-tools)
7. [Analytics View](#7-analytics-view)
8. [Detection Inspector](#8-detection-inspector)
9. [Model Management](#9-model-management)
10. [Settings](#10-settings)
11. [Exporting Results](#11-exporting-results)
12. [Keyboard & Mouse Controls](#12-keyboard--mouse-controls)
13. [Traffic Classes](#13-traffic-classes)
14. [Common Workflows](#14-common-workflows)

---

## 1. Launching the App

### Option A — Double-click (recommended)
1. Open File Explorer and navigate to your project folder
2. Double-click **`run_app.bat`**
3. A terminal window opens briefly, then the **TrafficVision AI** window appears

### Option B — Command line
```powershell
cd "c:\Users\sreer\Desktop\Jio BP\Traffic Count App"
python main.py
```

### First Run
On first launch, a **Setup Wizard** will automatically:
- Verify Python, PyTorch, CUDA and all dependencies
- Check available model checkpoints
- Download `uvh_classes.txt` from Hugging Face if missing

Click **Next** through each check, then **Finish** to open the main window.

---

## 2. Home Dashboard

The **Home** tab is your central hub.

| Card | What it shows |
|---|---|
| **Active Model** | Which detection model is currently loaded (e.g. YOLOv11-S) |
| **GPU Status** | GPU name, VRAM available, CUDA availability |
| **Traffic Classes** | All 14 Indian vehicle categories with their color assignments |
| **System Health** | Live CPU %, RAM %, Disk % |
| **Quick Launch** | Shortcut buttons to jump to Image / Video / Camera views |

The **status bar at the bottom** always shows live hardware telemetry: `GPU% · VRAM · CPU% · RAM% · FPS`

---

## 3. Image Analysis

### Loading an Image
1. Click **Open Image** button in the sidebar
   — OR —
   **Drag and drop** any image file directly onto the canvas area
2. Supported formats: `.jpg` `.jpeg` `.png` `.bmp` `.tiff`
3. Detection runs automatically once an image loads

### Understanding the Results
- **Bounding Boxes** are drawn over each detected vehicle, color-coded by class
- **Labels** show vehicle type + track ID + confidence score (e.g. `#3 SUV 0.87`)
- The **Object Count Table** on the left lists each detected class and its count
- Click any bounding box on the canvas to open the **Crop Inspector** (right panel)

### Crop Inspector shows:
- Cropped vehicle thumbnail
- Vehicle class & confidence score
- Track ID number
- Bounding box coordinates
- Object area in pixels²

### Display Toggles (left sidebar)
| Toggle | Effect |
|---|---|
| **Show Bounding Boxes** | Show / hide all detection rectangles |
| **Show Labels** | Show / hide class name + track ID text |
| **Show Confidence** | Add / remove confidence % from labels |
| **Filter Inside ROI Only** | Only show detections inside your drawn ROI region |

### Exporting the Annotated Image
Click **Export Annotated Image** to save the canvas view (with all boxes drawn) as a PNG file.

---

## 4. Video Analysis

### Loading a Video
1. Click **Open Video** button
2. Supported formats: `.mp4` `.avi` `.mov` `.mkv` `.flv` `.wmv`
3. The first frame appears on the canvas immediately

### Playback & Processing Controls

| Button | Action |
|---|---|
| **Start Processing** | Begins running detection on every frame |
| **Pause** | Pauses processing mid-video (click again to resume) |
| **Cancel** | Stops processing entirely |

### Timeline Controls (bottom of canvas)
| Control | Function |
|---|---|
| **Seek Slider** | Drag to any position in the video |
| **Frame Step buttons** | Step one frame at a time (left/right arrows) |
| **Frame counter** | Shows current frame index / total frames |
| **FPS indicator** | Shows current processing speed |
| **Progress bar** | Shows how much of the video has been processed |

### Getting Results from Video
Once processing starts:
- Detected vehicles appear with colored bounding boxes and track IDs
- The **Counter Table** on the left updates live with crossing counts
- All detections are logged automatically for export

---

## 5. Live Camera

### Connecting a Camera
1. Navigate to the **Camera** tab
2. Select your source from the dropdown:

| Source | When to use |
|---|---|
| **Webcam (0)** | Built-in laptop camera |
| **USB Camera (1)** | External USB webcam |
| **IP Camera** | Enter IP address, e.g. `192.168.1.100` |
| **RTSP Stream** | Full URL, e.g. `rtsp://user:pass@192.168.1.100:554/stream` |

3. Click **Start Stream**
4. Click **Stop Stream** to disconnect

### Live Telemetry HUD
While streaming, the top-right corner of the canvas shows:
- **Current FPS** — camera capture speed
- **Detection FPS** — inference speed
- **GPU Usage %** — GPU utilisation
- **Latency (ms)** — pipeline delay

The app **auto-reconnects** if an RTSP or IP camera drops connection.

---

## 6. ROI & Counting Tools

ROI (Region of Interest) tools let you restrict detection to a specific area or count vehicles crossing a virtual line.

### Drawing an ROI (Image/Video views)

**Step 1:** Find the **ROI Tools** section in the left sidebar

**Step 2:** Click a drawing tool:

| Button | Shape | How to draw |
|---|---|---|
| **Rect** | Rectangle | Click two opposite corners |
| **Poly** | Polygon | Click multiple points; click near the starting point to close |
| **Circle** | Circle | Click center, then click for radius |
| **Draw Counting Line** | Line | Click two points to define the line |

**Step 3:** The shape appears on the canvas immediately

**Step 4:** Enable **"Filter Inside ROI Only"** in the Display Toggles to restrict detection to inside that region

**Step 5:** Click **Clear** to remove all shapes

### Counting Lines
A counting line is a virtual trip-wire. Each time a tracked vehicle crosses it, the counter increments.

- **Forward count** — vehicles crossing in one direction
- **Reverse count** — vehicles crossing the other direction
- **Total count** — all crossings combined

You can draw **multiple counting lines** on the same video simultaneously.

---

## 7. Analytics View

Navigate to **Analytics** in the sidebar to see aggregated statistics for the current session.

| Chart / Metric | Description |
|---|---|
| **Vehicle Class Distribution** | Pie chart showing breakdown of detected vehicle types |
| **Traffic Volume Over Time** | Bar chart showing detections per time period |
| **Peak Traffic Period** | Frame / timestamp with the highest vehicle count |
| **Average Confidence** | Mean detection confidence across all detections |
| **Total Unique Vehicles** | Distinct tracked vehicles (by Track ID) |
| **Average FPS** | Overall processing speed for the session |

Analytics accumulate across all frames processed in the current session.

---

## 8. Detection Inspector

Navigate to **Inspector** in the sidebar to search and filter all logged detections.

### Filtering Detections
| Filter | What it does |
|---|---|
| **Vehicle Class dropdown** | Show only one type (e.g. "Bus", "Two-wheeler") |
| **Min Confidence slider** | Only show detections above a threshold (0.0–1.0) |
| **Track ID field** | Find a specific tracked vehicle by ID number |
| **Frame range** | Limit to a specific range of frame indices |

Click **Search** to apply. The results table updates instantly.

### Inspecting a Detection
Click any row in the results table to open a **Crop Card** on the right showing the cropped thumbnail, class, confidence, track ID, coordinates, area, and timestamp.

---

## 9. Model Management

Navigate to **Models** in the sidebar.

### Available Models

| Model | Architecture | Size | Best for |
|---|---|---|---|
| **YOLOv11-S** | YOLOv11 Small | 57 MB | Real-time speed |
| **YOLOv11-X** | YOLOv11 Extra-Large | 343 MB | High accuracy |
| **RT-DETRv2-S** | RT-DETRv2 Small | 323 MB | Balanced |
| **RT-DETRv2-X** | RT-DETRv2 Extra-Large | 1.2 GB | Maximum accuracy |
| **DAMO-YOLO-T** | DAMO-YOLO Tiny | 69 MB | Fastest speed |
| **DAMO-YOLO-L** | DAMO-YOLO Large | 348 MB | High accuracy |

### Model Actions
| Button | What it does |
|---|---|
| **Download** | Downloads checkpoint from Hugging Face |
| **Set Active** | Switches the app to use this model for all detection |
| **Delete** | Removes the local checkpoint file |
| **Verify** | Checks file size and integrity |
| **Repair** | Re-downloads a corrupted or incomplete checkpoint |

> **Tip:** For live camera / real-time use, choose **YOLOv11-S** or **DAMO-YOLO-T** for maximum FPS.  
> For offline video processing where accuracy matters more, use **YOLOv11-X** or **RT-DETRv2-X**.

---

## 10. Settings

Navigate to **Settings** in the sidebar.

| Setting | Description |
|---|---|
| **Inference Device** | `GPU (CUDA)` for Nvidia GPU acceleration, `CPU` as fallback |
| **Confidence Threshold** | Minimum confidence to show a detection (0.0 – 1.0) |
| **IoU Threshold** | NMS overlap threshold for filtering duplicate detections |
| **Output Folder** | Where exported files are saved |
| **Theme** | Dark / Light mode |
| **Autosave** | Automatically saves project state periodically |

Click **Save Settings** to apply all changes.

---

## 11. Exporting Results

After running detection on an image or video:

| Format | How to export | Contents |
|---|---|---|
| **CSV** | Click **Export CSV** | Raw detection log: frame, class, confidence, box coordinates |
| **Excel (.xlsx)** | Click **Export Excel** | Multi-sheet: Executive Summary + Class Breakdown + Full Detection Log |
| **JSON** | Click **Export JSON** | Structured JSON with summary metrics and all detection records |
| **PDF Report** | Click **Generate PDF Report** | Branded report with summary tables, metrics, and recommendations |
| **Annotated Image** | Click **Export Annotated Image** (Image view only) | PNG with bounding boxes rendered |

All exports are saved to the **Output Folder** set in Settings.

---

## 12. Keyboard & Mouse Controls

### Canvas Navigation
| Action | Control |
|---|---|
| **Zoom In** | Scroll mouse wheel **up** |
| **Zoom Out** | Scroll mouse wheel **down** |
| **Pan** | Hold **middle mouse button** and drag |
| **Inspect a detection** | Left-click any bounding box on the canvas |

### ROI Drawing
| Action | Control |
|---|---|
| **Start drawing** | Click an ROI tool button, then click on the canvas |
| **Close a polygon** | Click near the first point you placed |
| **Cancel all ROIs** | Click the **Clear** button |

---

## 13. Traffic Classes

TrafficVision AI detects 14 Indian vehicle categories, loaded dynamically from `uvh_classes.txt`:

| # | Class | Examples |
|---|---|---|
| 1 | **Hatchback** | Maruti Swift, Hyundai i20, WagonR |
| 2 | **Sedan** | Honda City, Toyota Camry, Verna |
| 3 | **SUV** | Fortuner, Creta, Scorpio |
| 4 | **MUV** | Innova, Ertiga, Lodgy |
| 5 | **Bus** | KSRTC buses, state transport buses |
| 6 | **Truck** | Heavy goods vehicles |
| 7 | **Three-wheeler** | Auto-rickshaws, e-rickshaws |
| 8 | **Two-wheeler** | Motorcycles, scooters, mopeds |
| 9 | **LCV** | Tata Ace, Bolero pickup, small vans |
| 10 | **Mini-bus** | School vans, smaller buses |
| 11 | **Tempo-traveller** | 12–17 seat passenger vans |
| 12 | **Bicycle** | Pedal cycles |
| 13 | **Van** | Cargo / delivery vans |
| 14 | **Others** | Any vehicle not in the above categories |

Each class is assigned a unique vibrant color that stays consistent across bounding boxes, tables, pie charts and PDF reports.

---

## 14. Common Workflows

### Count vehicles crossing a point in a video

1. Go to **Video Analysis**
2. Click **Open Video** and pick your file
3. Click **Draw Counting Line** and draw a line across the road on the canvas
4. Click **Start Processing**
5. Watch the **Counter Table** update with Forward / Reverse / Total counts in real-time
6. After processing completes, click **Export Excel** for the full multi-sheet report

---

### Classify and count vehicles in a photo

1. Go to **Image Analysis**
2. Drag and drop your traffic photo onto the canvas
3. Review the **Object Count Table** on the left
4. Click any vehicle bounding box to see the crop inspector on the right
5. Click **Export Annotated Image** to save the result with all boxes

---

### Monitor live CCTV traffic

1. Go to **Camera**
2. Select **RTSP Stream** and enter your camera URL (e.g. `rtsp://admin:1234@192.168.1.50:554/stream`)
3. Click **Start Stream**
4. Click **Draw Counting Line** and draw a line over the live feed
5. Counts accumulate in real-time in the Counter Table
6. Navigate to **Analytics** at any time to see the full session breakdown

---

*TrafficVision AI — Built on UVH-26 (iisc-aim/UVH-26) · Python 3.10 · PySide6 · PyTorch · OpenCV*
