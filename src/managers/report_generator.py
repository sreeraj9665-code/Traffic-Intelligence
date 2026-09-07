import os
from typing import Dict, Any, List, Optional
from src.utils.logger import app_logger

class ReportGenerator:
    """
    Generates professional PDF traffic analysis reports using ReportLab.
    """
    @staticmethod
    def generate_pdf_report(
        project_name: str,
        input_name: str,
        model_name: str,
        summary_metrics: Dict[str, Any],
        output_pdf_path: str
    ) -> bool:
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

            os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
            doc = SimpleDocTemplate(output_pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()

            # Custom styles
            title_style = ParagraphStyle(
                'TitleStyle',
                parent=styles['Heading1'],
                fontSize=22,
                leading=26,
                textColor=colors.HexColor('#1E293B'),
                alignment=0,
                spaceAfter=12
            )

            subtitle_style = ParagraphStyle(
                'SubTitleStyle',
                parent=styles['Normal'],
                fontSize=11,
                leading=14,
                textColor=colors.HexColor('#64748B'),
                spaceAfter=20
            )

            heading_style = ParagraphStyle(
                'HeadingStyle',
                parent=styles['Heading2'],
                fontSize=14,
                leading=18,
                textColor=colors.HexColor('#0F172A'),
                spaceBefore=14,
                spaceAfter=8
            )

            story = []

            # Header / Title Banner
            story.append(Paragraph("<b>TrafficVision AI - Traffic Analysis Report</b>", title_style))
            story.append(Paragraph(f"Project: <b>{project_name}</b> | Generated on: {summary_metrics.get('elapsed_seconds')}s analysis period", subtitle_style))
            story.append(Spacer(1, 10))

            # Section 1: Executive Summary Table
            story.append(Paragraph("1. Executive Summary & Input Metadata", heading_style))
            
            line_crossings = summary_metrics.get("total_line_crossings", 0)
            line_summary = summary_metrics.get("line_summary", [])
            
            meta_data = [
                ["Input Media Source", str(input_name)],
                ["Active UVH-26 Model", str(model_name)],
                ["Total Frames Analyzed", str(summary_metrics.get("total_frames", 0))],
                ["Total Vehicle Detections", str(summary_metrics.get("total_detections", 0))],
            ]

            if line_summary:
                meta_data.append(["Counting Line Crossings (Actual Traffic)", f"<b>{line_crossings}</b>"])
            
            meta_data.extend([
                ["Total Unique Tracked Vehicles (Full Frame)", str(summary_metrics.get("total_unique_vehicles", 0))],
                ["Average Model Confidence", f"{summary_metrics.get('average_confidence', 0.0)}%"],
                ["Average Inference Speed", f"{summary_metrics.get('average_fps', 0.0)} FPS"],
                ["Peak Traffic Frame Index", str(summary_metrics.get("peak_traffic_frame", 0))]
            ])

            t_meta = Table(meta_data, colWidths=[240, 260])
            t_meta.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8FAFC')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#334155')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(t_meta)
            story.append(Spacer(1, 15))

            # Section 2: Overall Vehicle Class Breakdown Table
            line_class_counts = summary_metrics.get("line_class_counts", {})
            fwd_class_counts = summary_metrics.get("forward_class_counts", {})
            rev_class_counts = summary_metrics.get("reverse_class_counts", {})
            total_fwd = summary_metrics.get("total_forward_crossings", sum(fwd_class_counts.values()))
            total_rev = summary_metrics.get("total_reverse_crossings", sum(rev_class_counts.values()))

            if line_class_counts and line_crossings > 0:
                story.append(Paragraph("2. Traffic Composition by Vehicle Class (Combined Line Crossings)", heading_style))
                class_counts = line_class_counts
                total_base = line_crossings
                count_col_label = "Line Crossing Count"
            else:
                story.append(Paragraph("2. Traffic Composition by Vehicle Class (Unique Vehicles)", heading_style))
                class_counts = summary_metrics.get("unique_vehicles_by_class", {}) or summary_metrics.get("class_counts", {})
                total_base = max(1, summary_metrics.get("total_unique_vehicles", sum(class_counts.values()) or 1))
                count_col_label = "Unique Vehicles Count"

            class_data = [["Vehicle Class", count_col_label, "Percentage (%)"]]
            for cls_name, count in class_counts.items():
                pct = round((count / max(1, total_base)) * 100.0, 1)
                class_data.append([cls_name, str(count), f"{pct}%"])

            t_class = Table(class_data, colWidths=[180, 160, 160])
            t_class.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
                ('PADDING', (0, 0), (-1, -1), 6),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')])
            ]))
            story.append(t_class)
            story.append(Spacer(1, 15))

            # Section 3: Directional Distribution Tables (Forward vs Reverse)
            if line_summary:
                if fwd_class_counts:
                    story.append(Paragraph("3. Forward Direction Traffic Distribution", heading_style))
                    fwd_data = [["Vehicle Class", "Forward Crossings", "Directional Share (%)"]]
                    for cls_name, count in fwd_class_counts.items():
                        pct = round((count / max(1, total_fwd)) * 100.0, 1)
                        fwd_data.append([cls_name, str(count), f"{pct}%"])
                    t_fwd = Table(fwd_data, colWidths=[180, 160, 160])
                    t_fwd.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#047857')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#A7F3D0')),
                        ('PADDING', (0, 0), (-1, -1), 6),
                        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#ECFDF5')])
                    ]))
                    story.append(t_fwd)
                    story.append(Spacer(1, 15))

                if rev_class_counts:
                    story.append(Paragraph("4. Reverse Direction Traffic Distribution", heading_style))
                    rev_data = [["Vehicle Class", "Reverse Crossings", "Directional Share (%)"]]
                    for cls_name, count in rev_class_counts.items():
                        pct = round((count / max(1, total_rev)) * 100.0, 1)
                        rev_data.append([cls_name, str(count), f"{pct}%"])
                    t_rev = Table(rev_data, colWidths=[180, 160, 160])
                    t_rev.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#B91C1C')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#FCA5A5')),
                        ('PADDING', (0, 0), (-1, -1), 6),
                        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#FEF2F2')])
                    ]))
                    story.append(t_rev)
                    story.append(Spacer(1, 15))

                # Section 5: Per-Line Breakdown
                story.append(Paragraph("5. Detailed Counting Line Summary", heading_style))
                line_table_data = [["Line Name", "Direction", "Forward", "Reverse", "Total Crossings"]]
                for l_item in line_summary:
                    line_table_data.append([
                        l_item["name"],
                        l_item["direction"].capitalize(),
                        str(l_item["forward_count"]),
                        str(l_item["reverse_count"]),
                        str(l_item["total_count"])
                    ])
                t_lines = Table(line_table_data, colWidths=[140, 90, 90, 90, 90])
                t_lines.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                    ('PADDING', (0, 0), (-1, -1), 6),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F1F5F9')])
                ]))
                story.append(t_lines)
                story.append(Spacer(1, 15))



            doc.build(story)
            app_logger.info(f"Successfully generated PDF report at {output_pdf_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to generate PDF report: {e}")
            return False

    @classmethod
    def generate_rbml_pdf_report(
        cls,
        project_name: str,
        input_name: str,
        model_name: str,
        summary_metrics: Dict[str, Any],
        output_pdf_path: str
    ) -> bool:
        """
        Generates an RBML Specific PDF Traffic Analysis Report with aggregated vehicle profiles:
        - Car: Hatchback, Sedan, SUV, Van, MUV
        - Bus: Bus, tempo-traveller, Mini-bus
        - Excluded: bicycle
        - Retained: Two-wheeler, Three-wheeler, LCV, Truck, Others
        """
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from src.core.accuracy_engine import AccuracyEngine

            os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
            doc = SimpleDocTemplate(output_pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                'TitleStyle', parent=styles['Heading1'], fontSize=20, leading=24,
                textColor=colors.HexColor('#1E293B'), alignment=0, spaceAfter=8
            )
            subtitle_style = ParagraphStyle(
                'SubTitleStyle', parent=styles['Normal'], fontSize=10, leading=14,
                textColor=colors.HexColor('#64748B'), spaceAfter=14
            )
            heading_style = ParagraphStyle(
                'HeadingStyle', parent=styles['Heading2'], fontSize=13, leading=16,
                textColor=colors.HexColor('#0F172A'), spaceBefore=12, spaceAfter=8
            )
            alert_style = ParagraphStyle(
                'AlertStyle', parent=styles['Normal'], fontSize=9, leading=13,
                textColor=colors.HexColor('#0369A1'), spaceAfter=14
            )

            story = []

            # Header
            story.append(Paragraph("<b>TrafficVision AI — RBML Specific Traffic Analysis Report</b>", title_style))
            story.append(Paragraph(
                f"Project: <b>{project_name}</b> | Media: <b>{input_name}</b> | Model: <b>{model_name}</b>",
                subtitle_style
            ))
            story.append(Paragraph(
                "<b>RBML Vehicle Profile Mix:</b> "
                "<b>Car</b> = (Hatchback + Sedan + SUV + Van + MUV) | "
                "<b>Bus</b> = (Bus + tempo-traveller + Mini-bus) | "
                "<b>Excluded</b> = bicycle | "
                "<b>Retained</b> = Two-wheeler, Three-wheeler, LCV, Truck, Others",
                alert_style
            ))

            # Helper for RBML aggregation
            rbml_categories = AccuracyEngine.RBML_CLASSES

            def to_rbml_dict(raw: Dict[str, int]) -> Dict[str, int]:
                agg = {c: 0 for c in rbml_categories}
                for k, v in raw.items():
                    mapped = AccuracyEngine.map_to_rbml_category(k)
                    if mapped:
                        agg[mapped] += v
                return agg

            line_class_counts = to_rbml_dict(summary_metrics.get("line_class_counts", {}))
            fwd_class_counts = to_rbml_dict(summary_metrics.get("forward_class_counts", {}))
            rev_class_counts = to_rbml_dict(summary_metrics.get("reverse_class_counts", {}))
            total_rbml_crossings = sum(line_class_counts.values())

            # 1. Executive Summary Table
            story.append(Paragraph("1. Executive Summary & Operational Metrics", heading_style))
            meta_data = [
                ["Input Media Source", str(input_name)],
                ["Vehicle Classification Standard", "RBML Profile Mix (7 Categories)"],
                ["Total Frames Analyzed", str(summary_metrics.get("total_frames", 0))],
                ["Total Vehicle Crossings (RBML)", f"<b>{total_rbml_crossings}</b>"],
                ["Forward Crossings (A➜B)", str(sum(fwd_class_counts.values()))],
                ["Reverse Crossings (B➜A)", str(sum(rev_class_counts.values()))],
                ["Average Model Confidence", f"{summary_metrics.get('average_confidence', 0.0)}%"],
                ["Average Processing Speed", f"{summary_metrics.get('average_fps', 0.0)} FPS"]
            ]
            t_meta = Table(meta_data, colWidths=[240, 260])
            t_meta.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8FAFC')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#334155')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
                ('PADDING', (0, 0), (-1, -1), 5),
            ]))
            story.append(t_meta)
            story.append(Spacer(1, 14))

            # 2. RBML Category Breakdown Table
            story.append(Paragraph("2. Traffic Volume by RBML Vehicle Profile", heading_style))
            class_data = [["RBML Category", "Constituent Vehicle Types", "Volume", "Share (%)"]]
            rules_desc = {
                "Car": "Hatchback, Sedan, SUV, Van, MUV",
                "Bus": "Standard Bus, Mini-bus, Tempo-traveller",
                "Two-wheeler": "Motorcycles, Scooters, Mopeds",
                "Three-wheeler": "Auto-rickshaws, E-rickshaws",
                "LCV": "Light Commercial Vehicles (Tata Ace, Dost)",
                "Truck": "Medium & Heavy Commercial Trucks",
                "Others": "Tractors, Machinery, Special Vehicles"
            }
            base = max(1, total_rbml_crossings)
            for cat in rbml_categories:
                cnt = line_class_counts.get(cat, 0)
                pct = round((cnt / base) * 100.0, 1)
                class_data.append([cat, rules_desc.get(cat, ""), str(cnt), f"{pct}%"])

            t_class = Table(class_data, colWidths=[110, 230, 80, 80])
            t_class.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 5),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')])
            ]))
            story.append(t_class)
            story.append(Spacer(1, 14))

            # 3. Directional Flow
            story.append(Paragraph("3. Directional Distribution (Forward vs Reverse)", heading_style))
            dir_data = [["RBML Category", "Forward (A➜B)", "Reverse (B➜A)", "Total Combined"]]
            for cat in rbml_categories:
                f_cnt = fwd_class_counts.get(cat, 0)
                r_cnt = rev_class_counts.get(cat, 0)
                dir_data.append([cat, str(f_cnt), str(r_cnt), str(f_cnt + r_cnt)])
            t_dir = Table(dir_data, colWidths=[140, 120, 120, 120])
            t_dir.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('PADDING', (0, 0), (-1, -1), 5),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F1F5F9')])
            ]))
            story.append(t_dir)

            doc.build(story)
            app_logger.info(f"Successfully generated RBML PDF report at {output_pdf_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to generate RBML PDF report: {e}")
            return False

