"""
Unified traffic analysis report.

One PDF carries both classification schemes - the 14-class detector taxonomy and
the RBML fuel profile - plus per-line, per-lane and lane x class breakdowns. It
replaces the two separate PDFs that preceded it (standard + RBML), which reported
overlapping numbers in different places and made the reader cross-reference.

Every chart is rendered beside its own table: the validated palette carries a
contrast warning on three slots, and a table view is the documented relief.
"""
import os
from collections import Counter
from typing import Any, Dict, List, Optional

from src.core import rbml_classification as RBML
from src.managers import chart_builder as CB
from src.utils.logger import app_logger

UNASSIGNED = "Unassigned"
NOISE = "Unlaned"


# ----------------------------------------------------------------- aggregation
def _live(events):
    """Counted crossings, excluding provisional counts later withdrawn."""
    return [e for e in (events or []) if not e.get("withdrawn")]


def _lane_label(lane_id):
    if lane_id is None:
        return UNASSIGNED
    if isinstance(lane_id, str) and lane_id.lower() == "noise":
        return NOISE
    return str(lane_id)


def _lane_order(labels):
    """Real lanes first in natural order; catch-all buckets last."""
    real = sorted([l for l in labels if l not in (UNASSIGNED, NOISE)])
    tail = [l for l in (NOISE, UNASSIGNED) if l in labels]
    return real + tail


def build_tables(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the report needs, derived once from the crossing rows."""
    events = _live(summary.get("crossing_events") or [])
    t: Dict[str, Any] = {"has_events": bool(events)}

    cls_total = dict(summary.get("line_class_counts") or {})
    if events and not cls_total:
        cls_total = dict(Counter(e["class_name"] for e in events))
    t["class_counts"] = cls_total

    # Length-based subclassification, if the run produced it. `by_track` keys
    # arrive as strings when the summary has been through JSON, so normalise.
    sub = summary.get("subclassification") or {}
    t["sub_stats"] = sub.get("stats") or {}
    t["sub_results"] = sub.get("results") or []
    by_track: Dict[Any, str] = {}
    for k, v in (sub.get("by_track") or {}).items():
        try:
            by_track[int(k)] = v
        except (TypeError, ValueError):
            by_track[k] = v
    t["sub_by_track"] = by_track

    # Recount subclasses from the crossing rows rather than reusing the track
    # counts: a track that crossed two lines is two crossings, and every other
    # figure in this report is per crossing.
    sub_counts: Dict[str, Dict[str, int]] = {}
    if by_track:
        for e in events:
            lab = by_track.get(e.get("track_id"))
            if not lab:
                continue
            cn = e["class_name"]
            sub_counts.setdefault(cn, {})
            sub_counts[cn][lab] = sub_counts[cn].get(lab, 0) + 1
    t["sub_counts"] = sub_counts

    t["rbml"] = RBML.aggregate(cls_total, sub_counts)
    t["rbml_groups"] = RBML.group_totals(cls_total)
    t["rbml_excluded"] = RBML.excluded_total(cls_total)

    t["fwd"] = dict(summary.get("forward_class_counts") or {})
    t["rev"] = dict(summary.get("reverse_class_counts") or {})

    # Every DISCOVERED lane appears, not only lanes that had a crossing. A lane
    # the counting line never intersects is a real finding - it says the line
    # does not span the full carriageway - and dropping it would hide that.
    seen = {_lane_label(e.get("lane_id")) for e in events}
    seen |= {str(l.get("lane_id")) for l in (summary.get("lanes") or [])
             if l.get("lane_id") is not None}
    t["lanes"] = _lane_order(seen)
    t["lines"] = [l.get("name") for l in (summary.get("line_summary") or [])]
    if events and not t["lines"]:
        t["lines"] = sorted({e["line_name"] for e in events})

    t["lane_line"] = Counter((_lane_label(e.get("lane_id")), e["line_name"]) for e in events)
    t["lane_dir"] = Counter((_lane_label(e.get("lane_id")), e["direction"]) for e in events)
    t["lane_class"] = Counter((_lane_label(e.get("lane_id")), e["class_name"]) for e in events)
    t["lane_rbml"] = Counter()
    for e in events:
        cat = RBML.category_for(e["class_name"], by_track.get(e.get("track_id")))
        if cat:
            t["lane_rbml"][(_lane_label(e.get("lane_id")), cat)] += 1
    t["lane_totals"] = Counter(_lane_label(e.get("lane_id")) for e in events)
    return t


# --------------------------------------------------------------------- styling
def _styles():
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Heading1"], fontSize=20, leading=24,
                                textColor=colors.HexColor("#0F172A"), spaceAfter=4),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9.5, leading=13,
                              textColor=colors.HexColor("#64748B"), spaceAfter=14),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=13, leading=17,
                             textColor=colors.HexColor("#0F172A"),
                             spaceBefore=14, spaceAfter=6),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontSize=10.5, leading=14,
                             textColor=colors.HexColor("#334155"),
                             spaceBefore=9, spaceAfter=4),
        "note": ParagraphStyle("n", parent=base["Normal"], fontSize=8, leading=11,
                               textColor=colors.HexColor("#64748B"), spaceAfter=3),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9, leading=12,
                               textColor=colors.HexColor("#334155"), spaceAfter=6),
    }


def _table(data, widths, head=True, align_right_from=1, size=8.2):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
        ("FONTSIZE", (0, 0), (-1, -1), size),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#334155")),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFAF9")]),
    ]
    if head:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0F172A"))]
    t.setStyle(TableStyle(style))
    return t


def _img(png: Optional[bytes], width=470):
    if not png:
        return None
    import io as _io
    from reportlab.platypus import Image
    from PIL import Image as PILImage
    bio = _io.BytesIO(png)
    w, h = PILImage.open(bio).size
    bio.seek(0)
    return Image(bio, width=width, height=width * h / w)


def _img_file(path: str, width=470):
    """Image from disk, scaled to width, aspect preserved."""
    try:
        from reportlab.platypus import Image
        from PIL import Image as PILImage
        w, h = PILImage.open(path).size
        return Image(path, width=width, height=width * h / w)
    except Exception as ex:
        app_logger.warning("Could not embed %s: %s" % (path, ex))
        return None


def _grid_row(pair):
    """Two image+caption cells side by side, no visible grid."""
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    left, right = pair[0], pair[1]
    data = [[left[0], right[0]], [left[1], right[1]]]
    t = Table(data, colWidths=[250, 250])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#64748B")),
    ]))
    return t


# ---------------------------------------------------------------- the document
class ReportGenerator:
    """Generates the unified PDF traffic analysis report."""

    @staticmethod
    def generate_pdf_report(project_name: str, input_name: str, model_name: str,
                            summary_metrics: Dict[str, Any],
                            output_pdf_path: str) -> bool:
        """
        Unified report: detector classes AND RBML profile, per line, per lane.
        Replaces the former standard + RBML pair.
        """
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph

            os.makedirs(os.path.dirname(output_pdf_path) or ".", exist_ok=True)
            doc = SimpleDocTemplate(output_pdf_path, pagesize=letter,
                                    leftMargin=40, rightMargin=40,
                                    topMargin=38, bottomMargin=38,
                                    title="TrafficVision AI - Traffic Analysis Report")
            S = _styles()
            T = build_tables(summary_metrics)
            story: List[Any] = []

            story.append(Paragraph("TrafficVision AI &mdash; Traffic Analysis Report",
                                   S["title"]))
            story.append(Paragraph(
                "Source: <b>%s</b> &nbsp;|&nbsp; Project: <b>%s</b> &nbsp;|&nbsp; "
                "Detector: <b>%s</b>" % (input_name, project_name, model_name), S["sub"]))

            ReportGenerator._s_summary(story, S, summary_metrics, T)
            ReportGenerator._s_rbml(story, S, T)
            ReportGenerator._s_subclass(story, S, T)
            ReportGenerator._s_classes(story, S, T)
            ReportGenerator._s_direction(story, S, T)
            ReportGenerator._s_lines(story, S, summary_metrics, T)
            ReportGenerator._s_lanes(story, S, summary_metrics, T)
            ReportGenerator._s_matrices(story, S, T)
            ReportGenerator._s_lane_images(story, S, summary_metrics)
            ReportGenerator._s_band(story, S, summary_metrics)
            ReportGenerator._s_notes(story, S, T)

            doc.build(story)
            app_logger.info("Unified report written to %s" % output_pdf_path)
            return True
        except Exception as e:
            app_logger.error("Unified report generation failed: %s" % e)
            return False

    @staticmethod
    def generate_rbml_pdf_report(project_name: str, input_name: str, model_name: str,
                                 summary_metrics: Dict[str, Any],
                                 output_pdf_path: str) -> bool:
        """The RBML report is now a section of the unified report; kept as an alias
        so existing callers keep working and produce the same single document."""
        return ReportGenerator.generate_pdf_report(
            project_name, input_name, model_name, summary_metrics, output_pdf_path)

    # ------------------------------------------------------------- sections
    @staticmethod
    def _s_summary(story, S, sm, T):
        from reportlab.platypus import Paragraph, Spacer
        story.append(Paragraph("1. Executive Summary", S["h2"]))
        g = T["rbml_groups"]
        att = sm.get("lane_attribution") or {}
        n_lanes = len([l for l in T["lanes"] if l not in (UNASSIGNED, NOISE)])
        rows = [
            ["Total counted crossings", "%d" % sm.get("total_line_crossings", 0),
             "Forward", "%d" % sm.get("total_forward_crossings", 0)],
            ["Counting lines", "%d" % len(T["lines"]),
             "Reverse", "%d" % sm.get("total_reverse_crossings", 0)],
            ["Lanes identified", "%d" % n_lanes,
             "Crossings attributed to a lane",
             ("%d of %d" % (att.get("attributed", 0), att.get("total", 0))) if att else "n/a"],
            ["RBML MS total", "%d" % g.get(RBML.MS, 0),
             "RBML HSD total", "%d" % g.get(RBML.HSD, 0)],
            ["RBML MS/HSD unresolved", "%d" % g.get(RBML.CLUBBED, 0),
             "Excluded (bicycle)", "%d" % T["rbml_excluded"]],
            ["Frames processed", "%s" % sm.get("total_frames", 0),
             "Average FPS", "%s" % sm.get("average_fps", 0)],
        ]
        story.append(_table([["Metric", "Value", "Metric", "Value"]] + rows,
                            [150, 85, 160, 90]))
        story.append(Spacer(1, 4))

    @staticmethod
    def _s_rbml(story, S, T):
        from reportlab.platypus import Paragraph, Spacer
        story.append(Paragraph("2. RBML Fuel Profile (MS / HSD)", S["h2"]))
        agg, g = T["rbml"], T["rbml_groups"]
        total = max(1, g.get("Total", 0))
        rows = []
        for grp, cat in RBML.CATEGORIES:
            n = agg.get(cat, 0)
            mark = " *" if cat in RBML.PENDING else ""
            rows.append([grp, cat + mark, "%d" % n, "%.1f%%" % (100.0 * n / total)])
        rows.append(["", "TOTAL", "%d" % g.get("Total", 0), "100.0%"])
        story.append(_table([["Fuel", "Category", "Count", "Share"]] + rows,
                            [60, 200, 90, 90], align_right_from=2))
        story.append(Spacer(1, 6))
        im = _img(CB.bar_h(list(agg.keys()), list(agg.values())))
        if im:
            story.append(im)
        for note in RBML.footnotes(T.get("sub_stats")):
            story.append(Paragraph("* " + note, S["note"]))

    @staticmethod
    def _s_subclass(story, S, T):
        """
        The measured lengths behind the LCV/UCV and HCV/MAV split.

        Printed because the split is the one figure in this report that rests on
        a measurement rather than a count, and a reader has to be able to see
        how well it was measured before trusting the rows above.
        """
        from reportlab.platypus import Paragraph, Spacer
        st = T.get("sub_stats") or {}
        if not st:
            return
        story.append(Paragraph("2a. Vehicle Length Measurement (LCV/UCV, HCV/MAV)", S["h2"]))
        if not st.get("usable"):
            story.append(Paragraph(
                "No usable local scale reference in this footage, so LCV and Truck "
                "are reported unsplit.", S["body"]))
            return

        story.append(_table([
            ["Probe class", st.get("probe_class", "-"),
             "Probe length", "%.1f m" % st.get("probe_length_m", 0.0)],
            ["Probe tracks", "%d" % st.get("probe_tracks", 0),
             "Probe observations", "%d" % st.get("probe_observations", 0)],
            ["Tracks measured", "%d of %d" % (st.get("tracks_measured", 0),
                                              st.get("tracks_considered", 0)),
             "Coverage", "%.0f%%" % st.get("coverage_pct", 0.0)],
            ["Median reference distance", "%.0f px" % st.get("median_ref_distance_px", 0),
             "Thresholds", "%.1f / %.1f measured m" % (st.get("lcv_ucv_threshold_m", 0),
                                                       st.get("hcv_mav_threshold_m", 0))],
        ], [150, 110, 130, 110], head=False, align_right_from=1))
        story.append(Spacer(1, 6))

        rows = [r for r in (T.get("sub_results") or []) if r.get("ok")]
        if rows:
            rows.sort(key=lambda r: -r.get("length_m", 0.0))
            head = [["Track", "Detector class", "Measured m", "Ref dist px", "Subclass"]]
            body = [["%s" % r["track_id"], r["class_name"], "%.2f" % r["length_m"],
                     "%.0f" % r["ref_distance_px"], r["label"]] for r in rows[:25]]
            story.append(_table(head + body, [70, 120, 100, 100, 90]))
            if len(rows) > 25:
                story.append(Paragraph(
                    "Longest 25 of %d measured vehicles shown; the full set is in "
                    "the Excel workbook." % len(rows), S["note"]))
        skips = st.get("skip_reasons") or {}
        if skips:
            story.append(Paragraph(
                "Unmeasured: " + ", ".join("%s %d" % (k.replace("_", " "), v)
                                           for k, v in sorted(skips.items())), S["note"]))

    @staticmethod
    def _s_classes(story, S, T):
        from reportlab.platypus import Paragraph, Spacer
        story.append(Paragraph("3. Detector Vehicle Classes (14-class)", S["h2"]))
        cc = T["class_counts"]
        if not cc:
            story.append(Paragraph("No counted crossings.", S["body"]))
            return
        total = max(1, sum(cc.values()))
        rows = [[k, "%d" % v, "%.1f%%" % (100.0 * v / total),
                 (RBML.map_class(k) or ("-", "excluded"))[1]]
                for k, v in sorted(cc.items(), key=lambda kv: -kv[1])]
        rows.append(["TOTAL", "%d" % sum(cc.values()), "100.0%", ""])
        story.append(_table([["Class", "Count", "Share", "RBML category"]] + rows,
                            [130, 70, 70, 170]))
        story.append(Spacer(1, 6))
        im = _img(CB.bar_h(list(cc.keys()), list(cc.values())))
        if im:
            story.append(im)

    @staticmethod
    def _s_direction(story, S, T):
        from reportlab.platypus import Paragraph, Spacer
        fwd, rev = T["fwd"], T["rev"]
        if not fwd and not rev:
            return
        story.append(Paragraph("4. Directional Distribution", S["h2"]))
        keys = sorted(set(fwd) | set(rev),
                      key=lambda k: -(fwd.get(k, 0) + rev.get(k, 0)))
        rows = [[k, "%d" % fwd.get(k, 0), "%d" % rev.get(k, 0),
                 "%d" % (fwd.get(k, 0) + rev.get(k, 0))] for k in keys]
        rows.append(["TOTAL", "%d" % sum(fwd.values()), "%d" % sum(rev.values()),
                     "%d" % (sum(fwd.values()) + sum(rev.values()))])
        story.append(_table([["Class", "Forward", "Reverse", "Total"]] + rows,
                            [160, 90, 90, 90]))
        story.append(Spacer(1, 6))
        top = keys[:10]
        im = _img(CB.grouped_bar(top, {"Forward": [fwd.get(k, 0) for k in top],
                                       "Reverse": [rev.get(k, 0) for k in top]}))
        if im:
            story.append(im)

    @staticmethod
    def _s_lines(story, S, sm, T):
        from reportlab.platypus import Paragraph, Spacer
        ls = sm.get("line_summary") or []
        if not ls:
            return
        story.append(Paragraph("5. Per Counting Line", S["h2"]))
        rows = [[l.get("name", "?"), l.get("direction", "both"),
                 "%d" % l.get("forward_count", 0), "%d" % l.get("reverse_count", 0),
                 "%d" % l.get("total_count", 0)] for l in ls]
        story.append(_table([["Line", "Direction", "Forward", "Reverse", "Total"]] + rows,
                            [150, 80, 80, 80, 80]))
        story.append(Spacer(1, 8))
        for idx, l in enumerate(ls, start=1):
            cc = l.get("class_counts") or {}
            if not cc:
                continue
            story.append(Paragraph("5.%d &mdash; %s" % (idx, l.get("name")), S["h3"]))
            fwd = l.get("forward_class_counts") or {}
            rev = l.get("reverse_class_counts") or {}
            rows = [[k, "%d" % fwd.get(k, 0), "%d" % rev.get(k, 0), "%d" % v,
                     (RBML.map_class(k) or ("-", "excluded"))[1]]
                    for k, v in sorted(cc.items(), key=lambda kv: -kv[1])]
            story.append(_table([["Class", "Fwd", "Rev", "Total", "RBML"]] + rows,
                                [120, 55, 55, 60, 150], size=7.8))
            story.append(Spacer(1, 6))

    @staticmethod
    def _s_lanes(story, S, sm, T):
        from reportlab.platypus import Paragraph, Spacer
        if not T["has_events"] or not T["lanes"]:
            return
        story.append(Paragraph("6. Per Lane", S["h2"]))
        att = sm.get("lane_attribution") or {}
        if att:
            story.append(Paragraph(
                "Lanes are discovered after the video loop from completed tracks. "
                "%d of %d crossings were attributed to a lane; %d fell in no lane "
                "cluster and %d could not be attributed. Unattributed crossings are "
                "listed separately rather than pooled into a lane."
                % (att.get("attributed", 0), att.get("total", 0),
                   att.get("noise", 0), att.get("unassigned", 0)), S["body"]))
        meta = {str(l.get("lane_id")): l for l in (sm.get("lanes") or [])}
        rows = []
        for ln in T["lanes"]:
            m = meta.get(ln, {})
            conf = m.get("confidence")
            rows.append([ln, "%d" % T["lane_totals"].get(ln, 0),
                         "%d" % T["lane_dir"].get((ln, "forward"), 0),
                         "%d" % T["lane_dir"].get((ln, "reverse"), 0),
                         str(m.get("direction", "-")),
                         ("%.2f" % conf) if isinstance(conf, (int, float)) else "-"])
        story.append(_table(
            [["Lane", "Crossings", "Forward", "Reverse", "Direction", "Confidence"]] + rows,
            [80, 80, 70, 70, 100, 80]))
        story.append(Spacer(1, 6))
        cats = [c for _, c in RBML.CATEGORIES]
        matrix = [[T["lane_rbml"].get((ln, c), 0) for c in cats] for ln in T["lanes"]]
        im = _img(CB.stacked_bar_h(T["lanes"], cats, matrix))
        if im:
            story.append(im)

    @staticmethod
    def _matrix(story, S, title, row_label, row_keys, lanes, counter):
        from reportlab.lib import colors
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Paragraph, Spacer
        story.append(Paragraph(title, S["h3"]))

        # Header cells wrap. The catch-all bucket names are longer than a lane
        # column is wide, and a clipped header that runs into its neighbour is
        # worse than a two-line one.
        hs = ParagraphStyle("mh", fontName="Helvetica-Bold", fontSize=6.8, leading=7.8,
                            alignment=2, textColor=colors.HexColor("#0F172A"))
        header = [Paragraph(row_label, ParagraphStyle(
                      "mh0", parent=hs, alignment=0))]
        header += [Paragraph(str(l), hs) for l in lanes]
        header.append(Paragraph("Total", hs))

        rows = []
        for r in row_keys:
            vals = [counter.get((ln, r), 0) for ln in lanes]
            rows.append([r] + ["%d" % v for v in vals] + ["%d" % sum(vals)])
        # Lane ids are short; the catch-all buckets are not. Give each column the
        # width its own label needs rather than one width for all, so a long
        # bucket name sits on one line instead of breaking mid-word.
        budget = 396.0
        weights = [max(1.0, len(str(l)) / 3.0) for l in lanes]
        unit = budget / sum(weights)
        widths = [max(30.0, min(70.0, unit * w)) for w in weights]
        scale = budget / max(1e-6, sum(widths))
        if scale < 1.0:
            widths = [w * scale for w in widths]
        story.append(_table([header] + rows, [92] + widths + [44], size=7.2))
        story.append(Spacer(1, 8))

    @staticmethod
    def _s_matrices(story, S, T):
        from reportlab.platypus import Paragraph
        if not T["has_events"] or not T["lanes"]:
            return
        story.append(Paragraph("7. Lane Cross-Tabulations", S["h2"]))
        lanes = T["lanes"]
        ReportGenerator._matrix(story, S, "7.1 Lane &times; Counting Line", "Line",
                                T["lines"], lanes, T["lane_line"])
        classes = sorted(T["class_counts"], key=lambda k: -T["class_counts"][k])
        ReportGenerator._matrix(story, S, "7.2 Lane &times; Vehicle Class", "Class",
                                classes, lanes, T["lane_class"])
        cats = [c for _, c in RBML.CATEGORIES]
        ReportGenerator._matrix(story, S, "7.3 Lane &times; RBML Category", "RBML",
                                cats, lanes, T["lane_rbml"])

    # Detector classes feeding each heatmap panel, so a caption can carry the
    # count. An empty panel then reads as "none observed" rather than as a
    # rendering failure.
    CLASS_HEATMAP_MEMBERS = {
        "only_cars": ["Hatchback", "Sedan", "SUV", "MUV", "Van"],
        "only_bikes": ["Two-wheeler", "bicycle"],
        "only_three_wheelers": ["Three-wheeler"],
        "only_heavy_vehicles": ["Truck", "Bus", "Mini-bus"],
        "all_lcvs": ["LCV", "tempo-traveller"],
        "all_trucks": ["Truck"],
        "all_buses": ["Bus", "Mini-bus"],
        "all_vehicles": None,
    }

    CLASS_HEATMAP_LABELS = {
        "all_vehicles": "All vehicles",
        "only_cars": "Cars",
        "only_bikes": "Two-wheelers",
        "only_three_wheelers": "Three-wheelers",
        "only_heavy_vehicles": "Heavy vehicles",
        "all_lcvs": "LCVs",
        "all_trucks": "Trucks",
        "all_buses": "Buses",
    }

    @staticmethod
    def _heatmap_caption(key, class_counts):
        label = ReportGenerator.CLASS_HEATMAP_LABELS.get(key, key.replace("_", " "))
        members = ReportGenerator.CLASS_HEATMAP_MEMBERS.get(key)
        if members is None:
            return label
        n = sum(int(class_counts.get(c, 0)) for c in members)
        return "%s &mdash; %d counted" % (label, n)

    @staticmethod
    def _s_lane_images(story, S, sm):
        """
        Lane visualisations, embedded rather than left loose in the output folder.
        The overlay shows the discovered lanes against the density field; the
        per-class heatmaps show which lanes each vehicle type actually uses.
        """
        import os as _os
        from reportlab.platypus import PageBreak, Paragraph, Spacer
        images = sm.get("lane_images") or {}
        images = {k: v for k, v in images.items() if v and _os.path.exists(v)}
        if not images:
            return

        story.append(PageBreak())
        story.append(Paragraph("9. Lane Identification Visuals", S["h2"]))

        overlay = images.get("lanes_overlay")
        if overlay:
            story.append(Paragraph("9.1 Discovered lanes and grouped trajectories", S["h3"]))
            im = _img_file(overlay, width=500)
            if im:
                story.append(im)
            story.append(Paragraph(
                "Left: discovered lane centrelines over the track density field. "
                "Right: every qualified trajectory coloured by the lane it was "
                "assigned to. Arrows show the direction of travel.", S["note"]))
            story.append(Spacer(1, 8))

        heat = images.get("occupancy_heatmap")
        if heat:
            story.append(Paragraph("9.2 Occupancy density, all vehicles", S["h3"]))
            im = _img_file(heat, width=500)
            if im:
                story.append(im)
            story.append(Spacer(1, 8))

        per_class = [(k[len("class_"):], v) for k, v in sorted(images.items())
                     if k.startswith("class_")]
        per_class = [(k, v) for k, v in per_class if k != "all_vehicles"]
        if per_class:
            story.append(PageBreak())
            story.append(Paragraph("9.3 Occupancy density by vehicle type", S["h3"]))
            story.append(Paragraph(
                "Each panel is the same road surface, so lanes a vehicle type never "
                "uses read as empty. Colour is density within that panel and is not "
                "comparable between panels.", S["note"]))
            story.append(Spacer(1, 4))
            cells, row = [], []
            cc = build_tables(sm)["class_counts"]
            for key, path in per_class:
                label = ReportGenerator._heatmap_caption(key, cc)
                im = _img_file(path, width=238)
                if im is None:
                    continue
                row.append([im, Paragraph(label, S["note"])])
                if len(row) == 2:
                    cells.append(row)
                    row = []
            if row:
                row.append(["", ""])
                cells.append(row)
            for pair in cells:
                story.append(_grid_row(pair))
                story.append(Spacer(1, 6))

    @staticmethod
    def _s_band(story, S, sm):
        from reportlab.platypus import Paragraph
        band = sm.get("band_diagnostics")
        if not band:
            return
        story.append(Paragraph("8. Counting Band Diagnostics", S["h2"]))
        rows = [[str(k).replace("_", " ").title(), str(v)] for k, v in band.items()]
        story.append(_table([["Metric", "Value"]] + rows, [260, 200]))

    @staticmethod
    def _s_notes(story, S, T):
        from reportlab.platypus import Paragraph
        story.append(Paragraph("Method &amp; Caveats", S["h2"]))
        for line in [
            "Counts are line crossings, not unique vehicles in frame. A vehicle "
            "crossing two lines is counted once per line.",
            "Lane identification runs after the video loop over completed tracks. A "
            "crossing takes the lane of the trajectory segment passing nearest the "
            "crossing point, not the track's most frequent lane.",
            "HCV/MAV and LCV/UCV are split by a vehicle length measured against the "
            "two-wheelers passing the same patch of image. It is a ratio to a local "
            "ruler, so lengths are in MEASURED metres, not metres, and are compressed "
            "by viewing angle - more so for longer vehicles. Ordering is preserved; "
            "absolute accuracy is not.",
            "Vehicles with no usable local reference are reported in a separate "
            "'(unmeasured)' row rather than being assigned to either side of a "
            "threshold. Those rows always sum back to the detector class count.",
            "The MS/HSD split for three-wheelers and larger 4-wheelers is a fuel "
            "distinction, not a visual one, and awaits Vahan Sewa registration data.",
        ]:
            story.append(Paragraph("&bull; " + line, S["note"]))
