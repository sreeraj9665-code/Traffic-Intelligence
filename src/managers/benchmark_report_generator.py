import os
import json
from typing import Dict, Any, List, Optional
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from src.utils.logger import app_logger

class BenchmarkReportGenerator:
    """
    Generates high-resolution publication-quality benchmark PDF reports using ReportLab.
    Produces:
    1. SOURCE_accuracy.pdf for each individual tracker (Section 21)
    2. SOURCE_comparison_summary.pdf comparing all selected trackers (Section 22, 23)
    """

    @classmethod
    def generate_tracker_accuracy_pdf(
        cls,
        output_pdf_path: str,
        tracker_name: str,
        tracker_metadata: Dict[str, Any],
        tracker_config: Dict[str, Any],
        detector_config: Dict[str, Any],
        video_metadata: Dict[str, Any],
        accuracy_eval: Dict[str, Any],
        perf_metrics: Dict[str, Any]
    ) -> bool:
        """
        Builds the comprehensive 24-section individual tracker accuracy PDF.
        """
        try:
            os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
            doc = SimpleDocTemplate(output_pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()

            title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=20, leading=24, textColor=colors.HexColor('#0F172A'))
            sub_style = ParagraphStyle('Sub', parent=styles['Normal'], fontSize=10, leading=14, textColor=colors.HexColor('#475569'))
            h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=12, leading=16, textColor=colors.HexColor('#1E293B'), spaceBefore=10, spaceAfter=6)
            body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=9, leading=12, textColor=colors.HexColor('#334155'))
            alert_style = ParagraphStyle('Alert', parent=styles['Normal'], fontSize=8.5, leading=12, textColor=colors.HexColor('#0369A1'))

            story = []

            # 1. Header Banner
            is_rbml = bool(accuracy_eval.get("is_rbml", False))
            if is_rbml:
                story.append(Paragraph(f"<b>TrafficVision AI — Tracker Accuracy Evaluation (RBML Specific Report)</b>", title_style))
                story.append(Paragraph(f"Algorithm: <b>{tracker_name}</b> (v{tracker_metadata.get('version', '1.0')}) | Profile Mix: <b>RBML Specific (7 Classes)</b> | Source: <b>{video_metadata.get('filename', 'Source Video')}</b>", sub_style))
                story.append(Paragraph("<b>RBML Vehicle Profile Rules:</b> Car = (Hatchback + Sedan + SUV + Van + MUV) | Bus = (Bus + tempo-traveller + Mini-bus) | Excluded = bicycle | Retained = Two-wheeler, Three-wheeler, LCV, Truck, Others", alert_style))
            else:
                story.append(Paragraph(f"<b>TrafficVision AI — Tracker Accuracy Evaluation</b>", title_style))
                story.append(Paragraph(f"Algorithm: <b>{tracker_name}</b> (v{tracker_metadata.get('version', '1.0')}) | Source: <b>{video_metadata.get('filename', 'Source Video')}</b>", sub_style))
            story.append(Spacer(1, 10))


            # 2. Executive Scorecard
            overall = accuracy_eval.get("overall", {})
            score_data = [
                ["Overall Count Accuracy", "Count Error", "Macro Average Acc", "Weighted Average Acc", "Average FPS"],
                [
                    f"{overall.get('accuracy', 0.0):.1f}%",
                    f"{overall.get('absolute_error', 0)} ({overall.get('percentage_error', 0.0):.1f}%)",
                    f"{accuracy_eval.get('macro_average_accuracy', 0.0):.1f}%",
                    f"{accuracy_eval.get('weighted_average_accuracy', 0.0):.1f}%",
                    f"{perf_metrics.get('average_fps', 0.0):.1f} FPS"
                ]
            ]
            score_table = Table(score_data, colWidths=[108, 108, 108, 108, 108])
            score_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8.5),
                ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#F1F5F9')),
                ('TEXTCOLOR', (0, 1), (-1, 1), colors.HexColor('#0F172A')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(score_table)
            story.append(Spacer(1, 12))

            # 3. Controlled Experimental Configuration
            story.append(Paragraph("<b>1. Experimental Setup & Detector Baseline (Frozen)</b>", h2_style))
            conf_gap_val = detector_config.get('nested_box_confidence_gap', 0.05)
            conf_gap_pct = conf_gap_val * 100.0 if conf_gap_val <= 1.0 else conf_gap_val
            nested_str = (
                f"Area ≥ {detector_config.get('nested_box_area_ratio', 4.0):.1f}× | "
                f"Dim > {detector_config.get('nested_box_dimension_ratio', 3.0):.1f}× | "
                f"Gap > {conf_gap_pct:.0f}%"
            )
            rect_val = detector_config.get("rect", True)
            rect_str = "Enabled (rect=True)" if rect_val else "Disabled"
            meta_rows = [
                ["Video Resolution", f"{video_metadata.get('width', 0)}x{video_metadata.get('height', 0)}", "Video Framerate", f"{video_metadata.get('fps', 0):.1f} FPS"],
                ["Total Frames", str(video_metadata.get('frame_count', 0)), "Duration", f"{video_metadata.get('duration_sec', 0):.1f}s"],
                ["YOLO Model", str(detector_config.get('model', 'YOLOv11-S')), "Confidence Threshold", str(detector_config.get('conf_thresh', 0.50))],
                ["NMS IoU Threshold", str(detector_config.get('iou_thresh', 0.45)), "Input Size (imgsz)", f"{detector_config.get('imgsz', 1280)} px"],
                ["Batch Size", str(detector_config.get('batch_size', 1)), "Rectangular Inference", rect_str],
                ["Motion Model", str(tracker_metadata.get('motion_model', 'N/A')), "Appearance ReID", str(tracker_metadata.get('appearance_model', 'None'))],
                ["Nested Box Suppression", nested_str, "Suppression Filter", "100% Contained Same-Class"]
            ]
            meta_table = Table(meta_rows, colWidths=[120, 150, 120, 150])
            meta_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8FAFC')),
                ('BACKGROUND', (2, 0), (2, -1), colors.HexColor('#F8FAFC')),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(meta_table)
            story.append(Spacer(1, 10))

            # 4. Tracker Parameter Settings
            story.append(Paragraph("<b>2. Active Tracker Parameter Configuration</b>", h2_style))
            param_rows = [["Parameter", "Configured Value", "Parameter", "Configured Value"]]
            items = list(tracker_config.items())
            for i in range(0, len(items), 2):
                k1, v1 = items[i]
                k2, v2 = items[i + 1] if i + 1 < len(items) else ("", "")
                param_rows.append([str(k1), str(v1), str(k2), str(v2)])
            param_table = Table(param_rows, colWidths=[135, 135, 135, 135])
            param_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#334155')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(param_table)
            story.append(Spacer(1, 10))

            # 5. Class-Wise Accuracy Table (Section 18)
            story.append(Paragraph("<b>3. Vehicle Class-Wise Counting Accuracy</b>", h2_style))
            class_eval = accuracy_eval.get("class_evaluations", {})
            class_table_data = [["Vehicle Class", "Human GT", "AI Count", "Abs Error", "Pct Error", "Accuracy", "Overcount", "Undercount"]]
            for c_name, c_data in class_eval.items():
                class_table_data.append([
                    c_name,
                    str(c_data.get("human", 0)),
                    str(c_data.get("ai", 0)),
                    str(c_data.get("absolute_error", 0)),
                    f"{c_data.get('percentage_error', 0.0):.1f}%",
                    f"{c_data.get('accuracy', 0.0):.1f}%",
                    str(c_data.get("overcount", 0)),
                    str(c_data.get("undercount", 0))
                ])
            # Total row
            class_table_data.append([
                "Overall Traffic",
                str(overall.get("human", 0)),
                str(overall.get("ai", 0)),
                str(overall.get("absolute_error", 0)),
                f"{overall.get('percentage_error', 0.0):.1f}%",
                f"{overall.get('accuracy', 0.0):.1f}%",
                str(overall.get("overcount", 0)),
                str(overall.get("undercount", 0))
            ])
            c_table = Table(class_table_data, colWidths=[90, 60, 60, 60, 65, 65, 70, 70])
            c_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#E2E8F0')),
                ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(c_table)
            story.append(Spacer(1, 10))

            # 6. Direction-wise and Line breakdown
            story.append(Paragraph("<b>4. Direction & Counting-Line Verification</b>", h2_style))
            line_eval = accuracy_eval.get("line_evaluations", {})
            line_table_data = [["Counting Line", "Direction", "Human GT", "AI Count", "Abs Error", "Accuracy"]]
            for l_name, l_info in line_eval.items():
                fwd_tot = l_info.get("forward_totals", {})
                rev_tot = l_info.get("reverse_totals", {})
                line_table_data.append([l_name, "FORWARD (A➜B)", str(fwd_tot.get("human", 0)), str(fwd_tot.get("ai", 0)), str(fwd_tot.get("absolute_error", 0)), f"{fwd_tot.get('accuracy', 0.0):.1f}%"])
                line_table_data.append([l_name, "REVERSE (B➜A)", str(rev_tot.get("human", 0)), str(rev_tot.get("ai", 0)), str(rev_tot.get("absolute_error", 0)), f"{rev_tot.get('accuracy', 0.0):.1f}%"])
            l_table = Table(line_table_data, colWidths=[140, 110, 70, 70, 70, 80])
            l_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#334155')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ALIGN', (2, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(l_table)
            story.append(Spacer(1, 10))

            # 7. Operational Performance & MOT Evaluation
            story.append(Paragraph("<b>5. Execution Latency & MOT Quality Metrics</b>", h2_style))
            perf_data = [
                ["Metric", "Value", "Metric", "Value"],
                ["Total Processing Time", f"{perf_metrics.get('processing_time_sec', 0.0):.2f}s", "Average FPS", f"{perf_metrics.get('average_fps', 0.0):.1f}"],
                ["Peak GPU VRAM Usage", str(perf_metrics.get('peak_vram_mb', 'N/A')), "CPU / Host RAM", str(perf_metrics.get('host_ram_mb', 'N/A'))],
                ["Frame-Level MOT Tracking", "Status:", "HOTA / IDF1 / MOTA", "Trajectory GT Not Provided"]
            ]
            p_table = Table(perf_data, colWidths=[135, 135, 135, 135])
            p_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#475569')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(p_table)
            story.append(Spacer(1, 6))

            # MOT Disclaimer Alert Box (Section 19 & 20)
            story.append(Paragraph(
                f"ℹ <i>{accuracy_eval.get('mot_disclaimer')}</i>",
                alert_style
            ))
            story.append(Spacer(1, 10))

            # 8. Automated Narrative Interpretation (Section 21)
            story.append(Paragraph("<b>6. Automated Data-Driven Interpretation</b>", h2_style))
            best_class = max(class_eval.items(), key=lambda x: x[1].get("accuracy", 0.0)) if class_eval else ("N/A", {})
            worst_class = min(class_eval.items(), key=lambda x: x[1].get("accuracy", 0.0)) if class_eval else ("N/A", {})
            narrative = (
                f"<b>{tracker_name}</b> achieved an overall traffic counting accuracy of <b>{overall.get('accuracy', 0.0):.1f}%</b> "
                f"with a net signed error of <b>{overall.get('signed_error', 0):+d}</b> vehicles (Overcount: {overall.get('overcount', 0)}, "
                f"Undercount: {overall.get('undercount', 0)}). Highest classification fidelity was recorded on <b>{best_class[0]}</b> "
                f"({best_class[1].get('accuracy', 0.0):.1f}% accuracy), while largest relative deviations occurred on <b>{worst_class[0]}</b> "
                f"({worst_class[1].get('accuracy', 0.0):.1f}% accuracy). The tracker ran at an average throughput of "
                f"<b>{perf_metrics.get('average_fps', 0.0):.1f} FPS</b>."
            )
            story.append(Paragraph(narrative, body_style))

            doc.build(story)
            app_logger.info(f"Generated tracker accuracy PDF at {output_pdf_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to generate tracker accuracy PDF: {e}")
            return False

    @classmethod
    def generate_comparison_summary_pdf(
        cls,
        output_pdf_path: str,
        comparison_summary: Dict[str, Any]
    ) -> bool:
        """
        Builds the comprehensive multi-tracker comparison summary PDF (Sections 22 & 23).
        Ranks all trackers and highlights the empirical winner.
        """
        try:
            os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
            doc = SimpleDocTemplate(output_pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()

            title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=20, leading=24, textColor=colors.HexColor('#0F172A'))
            sub_style = ParagraphStyle('Sub', parent=styles['Normal'], fontSize=10, leading=14, textColor=colors.HexColor('#475569'))
            h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=12, leading=16, textColor=colors.HexColor('#1E293B'), spaceBefore=12, spaceAfter=6)
            body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=9, leading=12, textColor=colors.HexColor('#334155'))

            story = []

            # 1. Header Banner
            is_rbml = bool(comparison_summary.get("is_rbml", False))
            v_meta = comparison_summary.get("video_metadata", {})
            if is_rbml:
                story.append(Paragraph("<b>TrafficVision AI — Multi-Tracker Benchmark (RBML Specific Report)</b>", title_style))
                story.append(Paragraph(f"Empirical Evaluation Report (RBML Specific Categories) | Source: <b>{v_meta.get('filename', 'Traffic Video')}</b>", sub_style))
                alert_style = ParagraphStyle('Alert', parent=styles['Normal'], fontSize=8.5, leading=12, textColor=colors.HexColor('#0369A1'))
                story.append(Paragraph("<b>RBML Category Rules:</b> Car = (Hatchback + Sedan + SUV + Van + MUV) | Bus = (Bus + tempo-traveller + Mini-bus) | Excluded = bicycle | Retained = Two-wheeler, Three-wheeler, LCV, Truck, Others", alert_style))
            else:
                story.append(Paragraph("<b>TrafficVision AI — Multi-Tracker Benchmark & Comparison</b>", title_style))
                story.append(Paragraph(f"Empirical Evaluation Report | Source: <b>{v_meta.get('filename', 'Traffic Video')}</b> | Common Frozen YOLOv11 Detector", sub_style))
            story.append(Spacer(1, 10))

            # Model & Video Configuration Block
            det_cfg = comparison_summary.get("detector_config", {})
            rect_val = det_cfg.get("rect", True)
            rect_str = "Enabled (rect=True)" if rect_val else "Disabled"
            cfg_rows = [
                ["Video File", str(v_meta.get('filename', 'Traffic Video')), "Resolution / FPS", f"{v_meta.get('width', 0)}x{v_meta.get('height', 0)} @ {v_meta.get('fps', 0):.1f} FPS"],
                ["YOLO Model", str(det_cfg.get('model', 'YOLOv11-S')), "Confidence Threshold", str(det_cfg.get('conf_thresh', 0.55))],
                ["NMS IoU Threshold", str(det_cfg.get('iou_thresh', 0.45)), "Input Size (imgsz)", f"{det_cfg.get('imgsz', 1280)} px"],
                ["Batch Size", str(det_cfg.get('batch_size', 1)), "Rectangular Inference", rect_str]
            ]
            cfg_table = Table(cfg_rows, colWidths=[135, 135, 135, 135])
            cfg_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8FAFC')),
                ('BACKGROUND', (2, 0), (2, -1), colors.HexColor('#F8FAFC')),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(cfg_table)
            story.append(Spacer(1, 10))

            # 2. Executive Winner Podium
            winner = comparison_summary.get("winner", {})
            runner_up = comparison_summary.get("runner_up", {})
            fastest = comparison_summary.get("fastest", {})

            podium_data = [
                ["🏆 EMPIRICAL WINNER", "🥈 RUNNER-UP", "⚡ FASTEST THROUGHPUT"],
                [
                    Paragraph(f"<b>{winner.get('tracker_name', 'N/A')}</b><br/>Overall Acc: <b>{winner.get('overall_accuracy', 0.0):.1f}%</b><br/>Count Error: {winner.get('count_error', 0)} ({winner.get('count_error_pct', 0.0):.1f}%)<br/>Speed: {winner.get('fps', 0.0)} FPS", body_style),
                    Paragraph(f"<b>{runner_up.get('tracker_name', 'N/A') if runner_up else 'None'}</b><br/>Overall Acc: <b>{runner_up.get('overall_accuracy', 0.0):.1f}%</b><br/>Count Error: {runner_up.get('count_error', 0)}<br/>Speed: {runner_up.get('fps', 0.0)} FPS" if runner_up else "N/A", body_style),
                    Paragraph(f"<b>{fastest.get('tracker_name', 'N/A')}</b><br/>Speed: <b>{fastest.get('fps', 0.0)} FPS</b><br/>Overall Acc: {fastest.get('overall_accuracy', 0.0):.1f}%", body_style)
                ]
            ]
            podium_table = Table(podium_data, colWidths=[180, 180, 180])
            podium_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
                ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#F8FAFC')),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 8),
            ]))
            story.append(podium_table)
            story.append(Spacer(1, 12))

            # 3. Overall Tracker Leaderboard (Section 22)
            story.append(Paragraph("<b>1. Comprehensive Algorithm Leaderboard</b>", h2_style))
            leaderboard = comparison_summary.get("leaderboard", [])
            lb_data = [["Rank", "Tracking Algorithm", "Count Accuracy", "Abs Error", "Macro Acc", "Weighted Acc", "Overcount", "Undercount", "FPS"]]
            for row in leaderboard:
                lb_data.append([
                    str(row.get("rank", "-")),
                    row.get("tracker_name", ""),
                    f"{row.get('overall_accuracy', 0.0):.1f}%",
                    str(row.get("count_error", 0)),
                    f"{row.get('macro_accuracy', 0.0):.1f}%",
                    f"{row.get('weighted_accuracy', 0.0):.1f}%",
                    str(row.get("overcount", 0)),
                    str(row.get("undercount", 0)),
                    f"{row.get('fps', 0.0):.1f}"
                ])
            lb_table = Table(lb_data, colWidths=[35, 110, 75, 55, 65, 70, 55, 55, 45])
            lb_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(lb_table)
            story.append(Spacer(1, 10))

            # 4. Vehicle Profile Level Analysis (Tracker Scores vs Ground Truth)
            profile_analysis = comparison_summary.get("vehicle_profile_analysis", [])
            evaluated_trackers = comparison_summary.get("evaluated_trackers", [])
            if not evaluated_trackers and profile_analysis:
                evaluated_trackers = list(profile_analysis[0].get("model_scores", {}).keys())

            if profile_analysis and evaluated_trackers:
                story.append(Paragraph("<b>2. Vehicle Profile Level Analysis (Model Scores vs. Ground Truth)</b>", h2_style))
                story.append(Paragraph(
                    "Empirical comparison across vehicle profiles showing human ground-truth counts alongside individual tracker counts and accuracy scores.",
                    sub_style
                ))
                story.append(Spacer(1, 4))

                header_row = ["Vehicle Profile", "Human GT"] + [f"{t}\n(Cnt / Acc)" for t in evaluated_trackers] + ["Top Model"]
                profile_table_data = [header_row]

                n_tr = len(evaluated_trackers)
                col_cls = 95
                col_gt = 45
                col_top = 80
                remain_w = max(180, 540 - (col_cls + col_gt + col_top))
                col_tracker = max(45, remain_w / max(1, n_tr))
                col_widths = [col_cls, col_gt] + [col_tracker] * n_tr + [col_top]

                for p_item in profile_analysis:
                    c_name = p_item.get("class_name", "")
                    gt_cnt = str(p_item.get("ground_truth", 0))
                    scores = p_item.get("model_scores", {})

                    row = [c_name, gt_cnt]
                    for t in evaluated_trackers:
                        t_data = scores.get(t, {})
                        cnt = t_data.get("count", 0)
                        acc = t_data.get("accuracy", 0.0)
                        row.append(f"{cnt} ({acc:.0f}%)")

                    top_m = p_item.get("best_model", "N/A")
                    top_acc = p_item.get("best_accuracy", 0.0)
                    row.append(f"{top_m} ({top_acc:.0f}%)" if top_m != "N/A" else "N/A")
                    profile_table_data.append(row)

                p_table = Table(profile_table_data, colWidths=col_widths)
                p_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 7.5),
                    ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                    ('PADDING', (0, 0), (-1, -1), 3),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')])
                ]))
                story.append(p_table)
                story.append(Spacer(1, 10))

            # 5. Failure Mode & Error Analysis (Section 27)
            story.append(Paragraph("<b>3. Failure Mode & Trajectory Stability Analysis</b>", h2_style))
            failure_dict = comparison_summary.get("failure_analysis", {})
            f_data = [["Tracker", "Unique Tracks Created", "Overcount", "Undercount", "Fragmentation Risk", "Primary Observed Error Mode"]]
            for t_name, f_info in failure_dict.items():
                f_data.append([
                    t_name,
                    str(f_info.get("unique_track_ids_generated", 0)),
                    str(f_info.get("overcount_vehicles", 0)),
                    str(f_info.get("undercount_vehicles", 0)),
                    f_info.get("fragmentation_risk", "Low"),
                    f_info.get("primary_failure_mode", "None")
                ])
            f_table = Table(f_data, colWidths=[90, 95, 65, 65, 85, 140])
            f_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#334155')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(f_table)
            story.append(Spacer(1, 10))

            # 6. Ranking Methodology & Recommendations (Section 23 & 24)
            story.append(Paragraph("<b>4. Ranking Methodology & Architectural Recommendations</b>", h2_style))

            story.append(Paragraph(
                f"<b>Methodology:</b> {comparison_summary.get('methodology')}",
                body_style
            ))
            story.append(Spacer(1, 6))
            rec_text = (
                f"<b>Survey Recommendation:</b> For production highway deployment on <b>{v_meta.get('filename', 'this video')}</b>, "
                f"<b>{winner.get('tracker_name', 'The top-ranked tracker')}</b> offers the best balance of traffic counting accuracy "
                f"({winner.get('overall_accuracy', 0.0):.1f}%) and throughput ({winner.get('fps', 0.0):.1f} FPS). "
                f"If computational resource constraints require higher throughput, consider <b>{fastest.get('tracker_name', 'the fastest tracker')}</b> "
                f"operating at {fastest.get('fps', 0.0):.1f} FPS."
            )
            story.append(Paragraph(rec_text, body_style))

            doc.build(story)
            app_logger.info(f"Generated comparison summary PDF at {output_pdf_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to generate comparison summary PDF: {e}")
            return False
