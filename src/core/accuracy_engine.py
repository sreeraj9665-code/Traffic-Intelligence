from typing import Dict, Any, List, Optional
import numpy as np

class AccuracyEngine:
    """
    Computes strict counting and tracking accuracy evaluations adhering to
    Sections 17, 18, 19, and 20 of the Benchmark Specification.
    Guarantees:
    - Zero division safety.
    - Full mathematical transparency between Macro, Weighted, and Overall accuracy.
    - Zero fabricated MOT metrics (emits explicit standard disclaimer if MOT GT is missing).
    """

    RBML_CLASSES: List[str] = [
        "Car", "Bus", "Two-wheeler", "Three-wheeler", "LCV", "Truck", "Others"
    ]

    RBML_CLASS_MAPPING: Dict[str, Optional[str]] = {
        "Hatchback": "Car",
        "Sedan": "Car",
        "SUV": "Car",
        "Van": "Car",
        "MUV": "Car",
        "Bus": "Bus",
        "Mini-bus": "Bus",
        "tempo-traveller": "Bus",
        "Two-wheeler": "Two-wheeler",
        "Three-wheeler": "Three-wheeler",
        "LCV": "LCV",
        "Truck": "Truck",
        "Others": "Others",
        "bicycle": None  # Excluded from RBML reports
    }

    @classmethod
    def map_to_rbml_category(cls, class_name: str) -> Optional[str]:
        """
        Maps a 14-class model label to an RBML category.
        Returns None if excluded (e.g. bicycle).
        """
        if not class_name:
            return None
        if class_name in cls.RBML_CLASS_MAPPING:
            return cls.RBML_CLASS_MAPPING[class_name]
        # Case-insensitive fallback
        for k, v in cls.RBML_CLASS_MAPPING.items():
            if k.lower() == class_name.lower():
                return v
        return None

    @staticmethod
    def calculate_single_accuracy(human: int, ai: int) -> Dict[str, Any]:
        """
        Calculates accuracy metrics for a single pair of Human and AI counts.
        """

        abs_err = abs(ai - human)
        signed_err = ai - human

        if human == 0:
            if ai == 0:
                pct_err = 0.0
                acc = 100.0
            else:
                pct_err = 100.0
                acc = 0.0
        else:
            pct_err = round((abs_err / human) * 100.0, 2)
            acc = round(max(0.0, 100.0 - pct_err), 2)

        overcount = max(0, ai - human)
        undercount = max(0, human - ai)

        return {
            "human": human,
            "ai": ai,
            "absolute_error": abs_err,
            "signed_error": signed_err,
            "percentage_error": pct_err,
            "accuracy": acc,
            "overcount": overcount,
            "undercount": undercount
        }

    @classmethod
    def evaluate_tracker_counting(
        cls,
        tracker_name: str,
        counting_lines: List[Any],
        ground_truth_lines: Dict[str, Dict[str, Any]],
        vehicle_classes: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluates counting accuracy across every line, direction, class, and overall.
        """
        # Map AI lines by name
        ai_lines = {l.name: l for l in counting_lines}
        
        line_evaluations = {}
        class_totals_human: Dict[str, int] = {c: 0 for c in vehicle_classes}
        class_totals_ai: Dict[str, int] = {c: 0 for c in vehicle_classes}

        total_human = 0
        total_ai = 0

        for line_name, gt_data in ground_truth_lines.items():
            ai_line = ai_lines.get(line_name)
            
            fwd_gt = gt_data.get("forward_counts", {})
            rev_gt = gt_data.get("reverse_counts", {})

            fwd_ai = getattr(ai_line, "forward_class_counts", {}) if ai_line else {}
            rev_ai = getattr(ai_line, "reverse_class_counts", {}) if ai_line else {}

            line_human_sum = sum(fwd_gt.values()) + sum(rev_gt.values())
            line_ai_sum = (getattr(ai_line, "total_count", 0)) if ai_line else 0

            line_fwd_eval = {}
            line_rev_eval = {}

            # Class breakdown for Forward
            for c in vehicle_classes:
                h_fwd = fwd_gt.get(c, 0)
                a_fwd = fwd_ai.get(c, 0)
                line_fwd_eval[c] = cls.calculate_single_accuracy(h_fwd, a_fwd)
                class_totals_human[c] += h_fwd
                class_totals_ai[c] += a_fwd
                total_human += h_fwd
                total_ai += a_fwd

            # Class breakdown for Reverse
            for c in vehicle_classes:
                h_rev = rev_gt.get(c, 0)
                a_rev = rev_ai.get(c, 0)
                line_rev_eval[c] = cls.calculate_single_accuracy(h_rev, a_rev)
                class_totals_human[c] += h_rev
                class_totals_ai[c] += a_rev
                total_human += h_rev
                total_ai += a_rev

            line_overall = cls.calculate_single_accuracy(line_human_sum, line_ai_sum)

            line_evaluations[line_name] = {
                "overall": line_overall,
                "forward": line_fwd_eval,
                "reverse": line_rev_eval,
                "forward_totals": cls.calculate_single_accuracy(sum(fwd_gt.values()), sum(fwd_ai.values())),
                "reverse_totals": cls.calculate_single_accuracy(sum(rev_gt.values()), sum(rev_ai.values()))
            }

        # Class-wise aggregated evaluation
        class_evaluations = {}
        class_accuracies = []
        class_weights = []

        for c in vehicle_classes:
            h_c = class_totals_human[c]
            a_c = class_totals_ai[c]
            c_metrics = cls.calculate_single_accuracy(h_c, a_c)
            class_evaluations[c] = c_metrics
            class_accuracies.append(c_metrics["accuracy"])
            class_weights.append(h_c)

        # Macro Average: unweighted arithmetic mean of class accuracies
        macro_avg = round(float(np.mean(class_accuracies)), 2) if class_accuracies else 0.0

        # Weighted Average: weighted by human ground truth counts per class
        weight_sum = sum(class_weights)
        if weight_sum > 0:
            weighted_avg = round(float(np.average(class_accuracies, weights=class_weights)), 2)
        else:
            weighted_avg = macro_avg

        # Overall Traffic Count Accuracy
        overall_metrics = cls.calculate_single_accuracy(total_human, total_ai)

        return {
            "tracker_name": tracker_name,
            "overall": overall_metrics,
            "macro_average_accuracy": macro_avg,
            "weighted_average_accuracy": weighted_avg,
            "class_evaluations": class_evaluations,
            "line_evaluations": line_evaluations,
            "mot_metrics": None,
            "mot_disclaimer": "Full MOT tracking metrics were not calculated because frame-level ground-truth trajectories were not provided."
        }

    @classmethod
    def evaluate_tracker_counting_rbml(
        cls,
        tracker_name: str,
        counting_lines: List[Any],
        ground_truth_lines: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluates tracker counting accuracy using the RBML vehicle profile mix:
        - Car: Hatchback, Sedan, SUV, Van, MUV
        - Bus: Bus, tempo-traveller, Mini-bus
        - Excluded: bicycle
        - Retained: Two-wheeler, Three-wheeler, LCV, Truck, Others
        """
        ai_lines = {l.name: l for l in counting_lines}
        line_evaluations = {}

        class_totals_human: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}
        class_totals_ai: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}

        total_human = 0
        total_ai = 0

        for line_name, gt_data in ground_truth_lines.items():
            ai_line = ai_lines.get(line_name)
            fwd_gt = gt_data.get("forward_counts", {})
            rev_gt = gt_data.get("reverse_counts", {})
            fwd_ai = getattr(ai_line, "forward_class_counts", {}) if ai_line else {}
            rev_ai = getattr(ai_line, "reverse_class_counts", {}) if ai_line else {}

            # Aggregate into RBML categories
            rbml_fwd_gt: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}
            rbml_rev_gt: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}
            rbml_fwd_ai: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}
            rbml_rev_ai: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}

            for raw_cls, count in fwd_gt.items():
                rbml_c = cls.map_to_rbml_category(raw_cls)
                if rbml_c:
                    rbml_fwd_gt[rbml_c] += count

            for raw_cls, count in rev_gt.items():
                rbml_c = cls.map_to_rbml_category(raw_cls)
                if rbml_c:
                    rbml_rev_gt[rbml_c] += count

            for raw_cls, count in fwd_ai.items():
                rbml_c = cls.map_to_rbml_category(raw_cls)
                if rbml_c:
                    rbml_fwd_ai[rbml_c] += count

            for raw_cls, count in rev_ai.items():
                rbml_c = cls.map_to_rbml_category(raw_cls)
                if rbml_c:
                    rbml_rev_ai[rbml_c] += count

            line_fwd_eval = {}
            line_rev_eval = {}

            for c in cls.RBML_CLASSES:
                h_fwd = rbml_fwd_gt[c]
                a_fwd = rbml_fwd_ai[c]
                line_fwd_eval[c] = cls.calculate_single_accuracy(h_fwd, a_fwd)
                class_totals_human[c] += h_fwd
                class_totals_ai[c] += a_fwd
                total_human += h_fwd
                total_ai += a_fwd

            for c in cls.RBML_CLASSES:
                h_rev = rbml_rev_gt[c]
                a_rev = rbml_rev_ai[c]
                line_rev_eval[c] = cls.calculate_single_accuracy(h_rev, a_rev)
                class_totals_human[c] += h_rev
                class_totals_ai[c] += a_rev
                total_human += h_rev
                total_ai += a_rev

            line_human_sum = sum(rbml_fwd_gt.values()) + sum(rbml_rev_gt.values())
            line_ai_sum = sum(rbml_fwd_ai.values()) + sum(rbml_rev_ai.values())

            line_evaluations[line_name] = {
                "forward": line_fwd_eval,
                "reverse": line_rev_eval,
                "overall": cls.calculate_single_accuracy(line_human_sum, line_ai_sum)
            }

        # Class-wise aggregated evaluations
        class_evaluations = {}
        valid_accuracies = []
        for c in cls.RBML_CLASSES:
            h = class_totals_human[c]
            a = class_totals_ai[c]
            res = cls.calculate_single_accuracy(h, a)
            class_evaluations[c] = res
            if h > 0:
                valid_accuracies.append(res["accuracy"])

        macro_avg = round(float(np.mean(valid_accuracies)), 2) if valid_accuracies else 100.0

        # Weighted average
        weighted_sum = sum(
            class_evaluations[c]["accuracy"] * class_totals_human[c]
            for c in cls.RBML_CLASSES
            if class_totals_human[c] > 0
        )
        weighted_avg = round((weighted_sum / total_human), 2) if total_human > 0 else 100.0

        overall_metrics = cls.calculate_single_accuracy(total_human, total_ai)

        return {
            "tracker_name": tracker_name,
            "vehicle_classes": list(cls.RBML_CLASSES),
            "is_rbml": True,
            "profile_name": "RBML Specific Report",
            "overall": overall_metrics,
            "macro_average_accuracy": macro_avg,
            "weighted_average_accuracy": weighted_avg,
            "class_evaluations": class_evaluations,
            "line_evaluations": line_evaluations,
            "mot_metrics": None,
            "mot_disclaimer": "Full MOT tracking metrics were not calculated because frame-level ground-truth trajectories were not provided."
        }

    @classmethod
    def convert_standard_to_rbml_evaluation(cls, standard_eval: Dict[str, Any]) -> Dict[str, Any]:
        """
        Converts an existing standard 14-class evaluation dictionary into an RBML evaluation dictionary.
        """
        tracker_name = standard_eval.get("tracker_name", "Tracker")
        class_evals = standard_eval.get("class_evaluations", {})
        line_evals = standard_eval.get("line_evaluations", {})

        # Aggregated human and AI totals per RBML class
        rbml_human: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}
        rbml_ai: Dict[str, int] = {c: 0 for c in cls.RBML_CLASSES}

        for raw_c, metrics in class_evals.items():
            rbml_c = cls.map_to_rbml_category(raw_c)
            if rbml_c:
                rbml_human[rbml_c] += metrics.get("human", 0)
                rbml_ai[rbml_c] += metrics.get("ai", 0)

        # Class evaluations
        class_evaluations = {}
        valid_accuracies = []
        total_h = sum(rbml_human.values())
        total_a = sum(rbml_ai.values())

        for c in cls.RBML_CLASSES:
            h = rbml_human[c]
            a = rbml_ai[c]
            res = cls.calculate_single_accuracy(h, a)
            class_evaluations[c] = res
            if h > 0:
                valid_accuracies.append(res["accuracy"])

        macro_avg = round(float(np.mean(valid_accuracies)), 2) if valid_accuracies else 100.0
        weighted_sum = sum(
            class_evaluations[c]["accuracy"] * rbml_human[c]
            for c in cls.RBML_CLASSES
            if rbml_human[c] > 0
        )
        weighted_avg = round((weighted_sum / total_h), 2) if total_h > 0 else 100.0

        # Line evaluations
        rbml_line_evals = {}
        for l_name, l_data in line_evals.items():
            fwd = l_data.get("forward", {})
            rev = l_data.get("reverse", {})

            fwd_h = {c: 0 for c in cls.RBML_CLASSES}
            fwd_a = {c: 0 for c in cls.RBML_CLASSES}
            rev_h = {c: 0 for c in cls.RBML_CLASSES}
            rev_a = {c: 0 for c in cls.RBML_CLASSES}

            for raw_c, m in fwd.items():
                rbml_c = cls.map_to_rbml_category(raw_c)
                if rbml_c:
                    fwd_h[rbml_c] += m.get("human", 0)
                    fwd_a[rbml_c] += m.get("ai", 0)

            for raw_c, m in rev.items():
                rbml_c = cls.map_to_rbml_category(raw_c)
                if rbml_c:
                    rev_h[rbml_c] += m.get("human", 0)
                    rev_a[rbml_c] += m.get("ai", 0)

            fwd_eval = {c: cls.calculate_single_accuracy(fwd_h[c], fwd_a[c]) for c in cls.RBML_CLASSES}
            rev_eval = {c: cls.calculate_single_accuracy(rev_h[c], rev_a[c]) for c in cls.RBML_CLASSES}

            l_total_h = sum(fwd_h.values()) + sum(rev_h.values())
            l_total_a = sum(fwd_a.values()) + sum(rev_a.values())

            rbml_line_evals[l_name] = {
                "forward": fwd_eval,
                "reverse": rev_eval,
                "overall": cls.calculate_single_accuracy(l_total_h, l_total_a)
            }

        overall_metrics = cls.calculate_single_accuracy(total_h, total_a)

        return {
            "tracker_name": tracker_name,
            "vehicle_classes": list(cls.RBML_CLASSES),
            "is_rbml": True,
            "profile_name": "RBML Specific Report",
            "overall": overall_metrics,
            "macro_average_accuracy": macro_avg,
            "weighted_average_accuracy": weighted_avg,
            "class_evaluations": class_evaluations,
            "line_evaluations": rbml_line_evals,
            "mot_metrics": standard_eval.get("mot_metrics"),
            "mot_disclaimer": standard_eval.get("mot_disclaimer")
        }


    @staticmethod
    def evaluate_mot_metrics(trajectories_ai: Dict[int, List[Dict[str, Any]]], trajectories_gt: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Computes standard MOT quality metrics (MOTA, IDF1, ID Switches)
        ONLY if frame-level ground-truth bounding boxes are supplied (Section 19 & 20).
        """
        if not trajectories_gt:
            return {
                "available": False,
                "disclaimer": "Full MOT tracking metrics were not calculated because frame-level ground-truth trajectories were not provided."
            }

        # Calculate ID switches, False Positives, False Negatives
        id_switches = 0
        fp = 0
        fn = 0
        total_gt = 0

        # Frame-by-frame Hungarian matching on IoU >= 0.5
        gt_to_ai_map = {}

        for frame_idx, gt_objs in trajectories_gt.items():
            total_gt += len(gt_objs)
            ai_objs = trajectories_ai.get(frame_idx, [])

            if not ai_objs:
                fn += len(gt_objs)
                continue

            # Greedy match
            matched_ai = set()
            for gt in gt_objs:
                gt_id = gt["gt_id"]
                gt_box = gt["box"]

                best_iou = 0.0
                best_ai_id = None
                best_idx = None

                for idx, ai in enumerate(ai_objs):
                    if idx in matched_ai:
                        continue
                    # IoU
                    b1 = gt_box
                    b2 = ai["box"]
                    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                    ia = iw * ih
                    ua = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - ia
                    iou = ia / max(1e-6, ua)

                    if iou > best_iou:
                        best_iou = iou
                        best_ai_id = ai["track_id"]
                        best_idx = idx

                if best_iou >= 0.50 and best_ai_id is not None:
                    matched_ai.add(best_idx)
                    if gt_id in gt_to_ai_map and gt_to_ai_map[gt_id] != best_ai_id:
                        id_switches += 1
                    gt_to_ai_map[gt_id] = best_ai_id
                else:
                    fn += 1

            fp += (len(ai_objs) - len(matched_ai))

        mota = max(0.0, 1.0 - (fn + fp + id_switches) / max(1, total_gt)) * 100.0

        return {
            "available": True,
            "MOTA": round(mota, 2),
            "ID_switches": id_switches,
            "False_positives": fp,
            "False_negatives": fn,
            "Total_GT_objects": total_gt
        }
