import json
import csv
import os
import cv2
from typing import List, Dict, Any, Optional
from src.utils.logger import app_logger

def _sheet_name(name: str) -> str:
    """Excel sheet names are capped at 31 chars and reject [ ] : * ? / and backslash."""
    bad = set('[]:*?/\\')
    clean = "".join(ch for ch in str(name) if ch not in bad).strip()
    return (clean[:31] or "Sheet")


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
                df_rbml.to_excel(writer, sheet_name="RBML Legacy 7-cat", index=False)

                ExportManager._write_detail_sheets(writer, summary_metrics)

            app_logger.info(f"Exported Excel report to {output_path}")
            return True

        except Exception as e:
            app_logger.warning(f"Excel export via openpyxl failed ({e}). Generating CSV summary fallback.")
            # Fallback to CSV format report
            csv_path = output_path.replace(".xlsx", ".csv")
            return ExportManager.export_csv(detections_log, csv_path)

    @staticmethod
    def export_lane_images(lane_detector: Any, out_dir: str) -> Dict[str, str]:
        """
        Write the lane visualisations and return their paths, keyed for the report.

        These are the most legible output the lane pipeline produces - the overlay
        shows discovered lanes against the density field and the per-class heatmaps
        show which lanes each vehicle type actually uses - so they belong in the
        report rather than only as loose files in the output folder.
        """
        import os as _os
        paths: Dict[str, str] = {}
        try:
            _os.makedirs(out_dir, exist_ok=True)
            heat = _os.path.join(out_dir, "lane_occupancy_heatmap.png")
            lane_detector.export_heatmap_image(heat)
            if _os.path.exists(heat):
                paths["occupancy_heatmap"] = heat

            overlay = _os.path.join(out_dir, "lanes_overlay.png")
            lane_detector.export_overlay_image(overlay, heatmap_path=heat)
            if _os.path.exists(overlay):
                paths["lanes_overlay"] = overlay

            per_class = _os.path.join(out_dir, "heatmaps")
            lane_detector.export_heatmaps_folder(per_class)
            if _os.path.isdir(per_class):
                for fn in sorted(_os.listdir(per_class)):
                    if fn.startswith("heatmap_") and fn.endswith(".png"):
                        key = fn[len("heatmap_"):-len(".png")]
                        paths["class_" + key] = _os.path.join(per_class, fn)
        except Exception as ex:
            app_logger.warning(f"Lane image export failed: {ex}")
        return paths

    @staticmethod
    def _write_detail_sheets(writer, summary_metrics: Dict[str, Any]) -> None:
        """
        Per-line, per-lane, cross-tab and raw-crossing sheets.

        These all derive from the crossing rows, which carry one entry per counted
        crossing with its lane. A run produced before that record existed simply
        has no rows here rather than silently empty tables elsewhere.
        """
        import pandas as pd
        from src.core import rbml_classification as RBML
        from src.managers.report_generator import build_tables, UNASSIGNED, NOISE

        T = build_tables(summary_metrics)

        # RBML fuel profile (MS / HSD / clubbed)
        agg, grp = T["rbml"], T["rbml_groups"]
        rows = [{"Fuel Group": g, "RBML Category": c, "Count": agg.get(c, 0),
                 "Split Pending": RBML.PENDING.get(c, "")}
                for g, c in RBML.CATEGORIES]
        rows += [{"Fuel Group": "", "RBML Category": "MS TOTAL", "Count": grp.get(RBML.MS, 0), "Split Pending": ""},
                 {"Fuel Group": "", "RBML Category": "HSD TOTAL", "Count": grp.get(RBML.HSD, 0), "Split Pending": ""},
                 {"Fuel Group": "", "RBML Category": "MS/HSD UNRESOLVED", "Count": grp.get(RBML.CLUBBED, 0), "Split Pending": ""},
                 {"Fuel Group": "", "RBML Category": "TOTAL", "Count": grp.get("Total", 0), "Split Pending": ""},
                 {"Fuel Group": "", "RBML Category": "Excluded (bicycle)", "Count": T["rbml_excluded"], "Split Pending": ""}]
        pd.DataFrame(rows).to_excel(writer, sheet_name="RBML Fuel Profile", index=False)

        # Per-vehicle measured lengths behind the LCV/UCV and HCV/MAV split. The
        # PDF prints only the longest 25 and points here for the rest, so this
        # sheet has to carry every row including the ones that failed to measure -
        # the failures are how a reader judges the split's coverage.
        st = T.get("sub_stats") or {}
        if st:
            meta = [{"Field": "Probe class", "Value": st.get("probe_class", "")},
                    {"Field": "Probe length (m)", "Value": st.get("probe_length_m", "")},
                    {"Field": "Probe tracks", "Value": st.get("probe_tracks", 0)},
                    {"Field": "Probe observations", "Value": st.get("probe_observations", 0)},
                    {"Field": "Tracks considered", "Value": st.get("tracks_considered", 0)},
                    {"Field": "Tracks measured", "Value": st.get("tracks_measured", 0)},
                    {"Field": "Coverage %", "Value": st.get("coverage_pct", 0.0)},
                    {"Field": "Median reference distance (px)",
                     "Value": st.get("median_ref_distance_px", "")},
                    {"Field": "LCV/UCV threshold (measured m)",
                     "Value": st.get("lcv_ucv_threshold_m", "")},
                    {"Field": "HCV/MAV threshold (measured m)",
                     "Value": st.get("hcv_mav_threshold_m", "")},
                    {"Field": "Note", "Value": "Lengths are MEASURED metres - a ratio to "
                                               "two-wheelers passing the same patch of image, "
                                               "not absolute metres."}]
            pd.DataFrame(meta).to_excel(writer, sheet_name="Vehicle Lengths", index=False)
            detail = sorted(T.get("sub_results") or [],
                            key=lambda r: (not r.get("ok"), -r.get("length_m", 0.0)))
            if detail:
                pd.DataFrame([{"Track": r["track_id"], "Detector class": r["class_name"],
                               "Measured m": r["length_m"], "Subclass": r["label"] or "",
                               "Ref distance px": r["ref_distance_px"],
                               "Local spread": r["spread"], "Measured": r["ok"],
                               "Reason": r["reason"]} for r in detail]).to_excel(
                    writer, sheet_name="Vehicle Lengths", index=False,
                    startrow=len(meta) + 2)

        if not T["has_events"]:
            return

        # One sheet per counting line
        for i, line in enumerate(summary_metrics.get("line_summary") or [], start=1):
            cc = line.get("class_counts") or {}
            if not cc:
                continue
            fwd = line.get("forward_class_counts") or {}
            rev = line.get("reverse_class_counts") or {}
            rows = [{"Vehicle Class": k, "Forward": fwd.get(k, 0), "Reverse": rev.get(k, 0),
                     "Total": v,
                     "RBML Category": (RBML.map_class(k) or ("", "excluded"))[1]}
                    for k, v in sorted(cc.items(), key=lambda kv: -kv[1])]
            pd.DataFrame(rows).to_excel(
                writer, sheet_name=_sheet_name("Line %d %s" % (i, line.get("name", ""))),
                index=False)

        # One sheet per lane
        for lane in T["lanes"]:
            rows = [{"Vehicle Class": c,
                     "Count": T["lane_class"].get((lane, c), 0),
                     "RBML Category": (RBML.map_class(c) or ("", "excluded"))[1]}
                    for c in sorted(T["class_counts"], key=lambda k: -T["class_counts"][k])]
            rows = [r for r in rows if r["Count"]]
            if not rows:
                continue
            pd.DataFrame(rows).to_excel(
                writer, sheet_name=_sheet_name("Lane %s" % lane), index=False)

        # Cross-tabs
        lanes = T["lanes"]
        for name, keys, counter in (
            ("Lane x Line", T["lines"], T["lane_line"]),
            ("Lane x Class", sorted(T["class_counts"], key=lambda k: -T["class_counts"][k]), T["lane_class"]),
            ("Lane x RBML", [c for _, c in RBML.CATEGORIES], T["lane_rbml"]),
        ):
            rows = []
            for k in keys:
                row = {"Row": k}
                row.update({ln: counter.get((ln, k), 0) for ln in lanes})
                row["Total"] = sum(counter.get((ln, k), 0) for ln in lanes)
                rows.append(row)
            pd.DataFrame(rows).to_excel(writer, sheet_name=_sheet_name(name), index=False)

        # Lane metadata as discovered
        if summary_metrics.get("lanes"):
            pd.DataFrame([{k: v for k, v in l.items()
                           if not isinstance(v, (list, dict))}
                          for l in summary_metrics["lanes"]]).to_excel(
                writer, sheet_name="Lane Geometry", index=False)

        # Raw crossing rows - the audit trail every other sheet is derived from
        ev = summary_metrics.get("crossing_events") or []
        if ev:
            pd.DataFrame([{k: v for k, v in e.items() if k != "point"} for e in ev]).to_excel(
                writer, sheet_name="Crossing Events", index=False)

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

