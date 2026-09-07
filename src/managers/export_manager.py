import json
import csv
import os
import cv2
from typing import List, Dict, Any, Optional
from src.utils.logger import app_logger

class ExportManager:
    """
    Exports traffic analysis results to CSV, Excel, JSON, and text logs.
    """

    @staticmethod
    def export_csv(detections_log: List[Dict[str, Any]], output_path: str) -> bool:
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            fieldnames = ["frame_index", "timestamp", "track_id", "class_id", "class_name", "confidence", "box", "area"]
            
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in detections_log:
                    writer.writerow({
                        "frame_index": row.get("frame_index"),
                        "timestamp": f"{row.get('timestamp', 0):.2f}",
                        "track_id": row.get("track_id", ""),
                        "class_id": row.get("class_id"),
                        "class_name": row.get("class_name"),
                        "confidence": f"{row.get('confidence', 0):.4f}",
                        "box": str(row.get("box")),
                        "area": f"{row.get('area', 0):.1f}"
                    })
            app_logger.info(f"Exported CSV report to {output_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to export CSV: {e}")
            return False

    @staticmethod
    def export_excel(summary_metrics: Dict[str, Any], detections_log: List[Dict[str, Any]], output_path: str) -> bool:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        try:
            import pandas as pd
            import openpyxl
            with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
                line_crossings = summary_metrics.get("total_line_crossings", 0)
                line_summary = summary_metrics.get("line_summary", [])
                line_class_counts = summary_metrics.get("line_class_counts", {})
                fwd_class_counts = summary_metrics.get("forward_class_counts", {})
                rev_class_counts = summary_metrics.get("reverse_class_counts", {})

                summary_rows = [
                    {"Metric": "Total Frames Processed", "Value": summary_metrics.get("total_frames")},
                    {"Metric": "Processing Time (seconds)", "Value": summary_metrics.get("elapsed_seconds")},
                    {"Metric": "Total Detections", "Value": summary_metrics.get("total_detections")},
                    {"Metric": "Counting Line Crossings (Actual Traffic)", "Value": line_crossings},
                    {"Metric": "Forward Direction Crossings", "Value": summary_metrics.get("total_forward_crossings", 0)},
                    {"Metric": "Reverse Direction Crossings", "Value": summary_metrics.get("total_reverse_crossings", 0)},
                    {"Metric": "Total Unique Vehicles (Full Frame)", "Value": summary_metrics.get("total_unique_vehicles")},
                    {"Metric": "Average Confidence (%)", "Value": summary_metrics.get("average_confidence")},
                    {"Metric": "Average FPS", "Value": summary_metrics.get("average_fps")},
                    {"Metric": "Peak Traffic Frame", "Value": summary_metrics.get("peak_traffic_frame")},
                    {"Metric": "Peak Traffic Count", "Value": summary_metrics.get("peak_traffic_count")},
                ]
                df_summary = pd.DataFrame(summary_rows)
                df_summary.to_excel(writer, sheet_name="Executive Summary", index=False)

                # Sheet 2: Combined Vehicle Class Breakdown
                unique_classes = summary_metrics.get("unique_vehicles_by_class", {})
                raw_classes = summary_metrics.get("class_counts", {})
                all_cls = sorted(list(set(list(unique_classes.keys()) + list(raw_classes.keys()) + list(line_class_counts.keys()))))
                class_rows = []
                for cls_name in all_cls:
                    class_rows.append({
                        "Vehicle Class": cls_name,
                        "Line Crossing Count (Combined)": line_class_counts.get(cls_name, 0),
                        "Forward Crossings": fwd_class_counts.get(cls_name, 0),
                        "Reverse Crossings": rev_class_counts.get(cls_name, 0),
                        "Unique Vehicles Count (Full Frame)": unique_classes.get(cls_name, 0),
                        "Total Box Occurrences": raw_classes.get(cls_name, 0)
                    })
                df_classes = pd.DataFrame(class_rows)
                df_classes.to_excel(writer, sheet_name="Combined Class Distribution", index=False)

                # Sheet 3: Forward Direction Breakdown
                if fwd_class_counts:
                    fwd_rows = [{"Vehicle Class": k, "Forward Crossing Count": v} for k, v in fwd_class_counts.items()]
                    df_fwd = pd.DataFrame(fwd_rows)
                    df_fwd.to_excel(writer, sheet_name="Forward Traffic", index=False)

                # Sheet 4: Reverse Direction Breakdown
                if rev_class_counts:
                    rev_rows = [{"Vehicle Class": k, "Reverse Crossing Count": v} for k, v in rev_class_counts.items()]
                    df_rev = pd.DataFrame(rev_rows)
                    df_rev.to_excel(writer, sheet_name="Reverse Traffic", index=False)

                # Sheet 5: Counting Lines Summary
                if line_summary:
                    df_lines = pd.DataFrame(line_summary)
                    df_lines.to_excel(writer, sheet_name="Counting Lines", index=False)

                # Sheet 6: Raw Detections Log
                if detections_log:
                    df_raw = pd.DataFrame(detections_log)
                    df_raw.to_excel(writer, sheet_name="Detection Log", index=False)

                # Sheet 7: RBML Specific Summary (Car, Bus, 2W, 3W, LCV, Truck, Others; excludes bicycle)
                from src.core.accuracy_engine import AccuracyEngine
                rbml_cats = AccuracyEngine.RBML_CLASSES
                rbml_rows = []
                for cat in rbml_cats:
                    l_cnt = sum(v for k, v in line_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    f_cnt = sum(v for k, v in fwd_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    r_cnt = sum(v for k, v in rev_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    u_cnt = sum(v for k, v in unique_classes.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    rbml_rows.append({
                        "RBML Category": cat,
                        "Line Crossings (Combined)": l_cnt,
                        "Forward Direction": f_cnt,
                        "Reverse Direction": r_cnt,
                        "Unique Vehicles Tracked": u_cnt
                    })
                df_rbml = pd.DataFrame(rbml_rows)
                df_rbml.to_excel(writer, sheet_name="RBML Specific Summary", index=False)

            app_logger.info(f"Exported Excel report to {output_path}")
            return True

        except Exception as e:
            app_logger.warning(f"Excel export via openpyxl failed ({e}). Generating CSV summary fallback.")
            # Fallback to CSV format report
            csv_path = output_path.replace(".xlsx", ".csv")
            return ExportManager.export_csv(detections_log, csv_path)

    @staticmethod
    def export_json(summary_metrics: Dict[str, Any], detections_log: List[Dict[str, Any]], output_path: str) -> bool:
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            payload = {
                "summary": summary_metrics,
                "detections": detections_log
            }
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            app_logger.info(f"Exported JSON data to {output_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to export JSON: {e}")
            return False

    @staticmethod
    def export_rbml_json(summary_metrics: Dict[str, Any], output_path: str) -> bool:
        """
        Exports an RBML specific summary JSON file.
        """
        try:
            from src.core.accuracy_engine import AccuracyEngine
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            line_class_counts = summary_metrics.get("line_class_counts", {})
            fwd_class_counts = summary_metrics.get("forward_class_counts", {})
            rev_class_counts = summary_metrics.get("reverse_class_counts", {})

            rbml_summary = {
                "profile_name": "RBML Specific Report",
                "rules": "Car=(Hatchback/Sedan/SUV/Van/MUV), Bus=(Bus/Mini-bus/tempo-traveller), Excluded=bicycle, Retained=2W/3W/LCV/Truck/Others",
                "categories": AccuracyEngine.RBML_CLASSES,
                "combined_crossings": {
                    cat: sum(v for k, v in line_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    for cat in AccuracyEngine.RBML_CLASSES
                },
                "forward_crossings": {
                    cat: sum(v for k, v in fwd_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    for cat in AccuracyEngine.RBML_CLASSES
                },
                "reverse_crossings": {
                    cat: sum(v for k, v in rev_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat)
                    for cat in AccuracyEngine.RBML_CLASSES
                }
            }
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump({"rbml_summary": rbml_summary, "metrics": summary_metrics}, f, indent=2)
            app_logger.info(f"Exported RBML JSON data to {output_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to export RBML JSON: {e}")
            return False

    @staticmethod
    def export_rbml_csv(summary_metrics: Dict[str, Any], output_path: str) -> bool:
        """
        Exports an RBML specific summary CSV file.
        """
        try:
            from src.core.accuracy_engine import AccuracyEngine
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            line_class_counts = summary_metrics.get("line_class_counts", {})
            fwd_class_counts = summary_metrics.get("forward_class_counts", {})
            rev_class_counts = summary_metrics.get("reverse_class_counts", {})

            fieldnames = ["rbml_category", "combined_crossings", "forward_crossings", "reverse_crossings"]
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for cat in AccuracyEngine.RBML_CLASSES:
                    writer.writerow({
                        "rbml_category": cat,
                        "combined_crossings": sum(v for k, v in line_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat),
                        "forward_crossings": sum(v for k, v in fwd_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat),
                        "reverse_crossings": sum(v for k, v in rev_class_counts.items() if AccuracyEngine.map_to_rbml_category(k) == cat),
                    })
            app_logger.info(f"Exported RBML CSV to {output_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to export RBML CSV: {e}")
            return False

