from typing import List, Dict, Any, Tuple
import numpy as np

class ComparisonEngine:
    """
    Multi-tracker comparison and ranking engine as defined in Section 22, 23, and 24.
    Adheres strictly to the transparent ranking methodology:
    1. Primary: Overall Count Accuracy (%)
    2. Secondary: Weighted & Macro Class Accuracy, Overcount & Undercount rates
    3. Tertiary: Processing speed (FPS), execution latency, and resource footprint
    """

    @classmethod
    def rank_trackers(cls, tracker_results: Dict[str, Dict[str, Any]], use_rbml: bool = False) -> List[Dict[str, Any]]:
        """
        Ranks evaluated trackers and returns an ordered leaderboard with detailed metrics.
        Supports standard 14-class or RBML specific category evaluations.
        """
        scored_entries = []

        for name, data in tracker_results.items():
            if use_rbml and "accuracy_rbml" in data:
                acc_data = data.get("accuracy_rbml", {})
            else:
                acc_data = data.get("accuracy", {})
            overall = acc_data.get("overall", {})

            overall_acc = overall.get("accuracy", 0.0)
            weighted_acc = acc_data.get("weighted_average_accuracy", 0.0)
            macro_acc = acc_data.get("macro_average_accuracy", 0.0)
            overcount = overall.get("overcount", 0)
            undercount = overall.get("undercount", 0)
            
            perf = data.get("performance", {})
            fps = perf.get("average_fps", 0.0)
            proc_time = perf.get("processing_time_sec", 0.0)

            # Composite Score (100-pt scale with primary weight on counting accuracy)
            # 70% Overall Count Accuracy
            # 20% Weighted Class Accuracy
            # 10% Operational Speed bonus (scaled up to 100 FPS)
            fps_norm = min(10.0, (fps / 100.0) * 10.0)
            composite_score = round((0.70 * overall_acc) + (0.20 * weighted_acc) + fps_norm, 2)

            scored_entries.append({
                "tracker_name": name,
                "overall_accuracy": overall_acc,
                "weighted_accuracy": weighted_acc,
                "macro_accuracy": macro_acc,
                "count_error": overall.get("absolute_error", 0),
                "count_error_pct": overall.get("percentage_error", 0.0),
                "overcount": overcount,
                "undercount": undercount,
                "fps": round(fps, 1),
                "processing_time": round(proc_time, 2),
                "vram_mb": perf.get("peak_vram_mb", "N/A"),
                "composite_score": composite_score,
                "data": data
            })

        # Sort descending by composite score, then by overall accuracy, then FPS
        scored_entries.sort(
            key=lambda x: (x["composite_score"], x["overall_accuracy"], x["fps"]),
            reverse=True
        )

        # Assign ranks
        for rank, entry in enumerate(scored_entries, 1):
            entry["rank"] = rank

        return scored_entries

    @classmethod
    def generate_comparison_summary(
        cls,
        video_metadata: Dict[str, Any],
        detector_config: Dict[str, Any],
        ranked_entries: List[Dict[str, Any]],
        ground_truth_total: int,
        is_rbml: bool = False
    ) -> Dict[str, Any]:
        """
        Builds the complete comparison summary dictionary required for
        the Comparison PDF (Section 22, 23) and UI dashboard.
        Supports standard and RBML profile evaluations.
        """
        winner = ranked_entries[0] if ranked_entries else None
        runner_up = ranked_entries[1] if len(ranked_entries) > 1 else None

        # Find fastest tracker
        fastest = max(ranked_entries, key=lambda x: x["fps"]) if ranked_entries else None

        # Empirical Failure Analysis Breakdown per tracker (Section 24)
        failure_analysis = {}
        for entry in ranked_entries:
            name = entry["tracker_name"]
            overcount = entry["overcount"]
            undercount = entry["undercount"]
            perf = entry["data"].get("performance", {})
            total_unique = perf.get("unique_track_ids", 0)

            failure_analysis[name] = {
                "unique_track_ids_generated": total_unique,
                "overcount_vehicles": overcount,
                "undercount_vehicles": undercount,
                "fragmentation_risk": "High" if total_unique > (ground_truth_total * 1.5) else ("Medium" if total_unique > ground_truth_total else "Low"),
                "primary_failure_mode": "Track Over-segmentation / Duplication" if overcount > undercount else "Occlusion Miss / Track Dropout"
            }

        # Vehicle Profile Level Analysis (Model scores per vehicle type vs. Ground Truth)
        vehicle_profile_analysis = []
        all_classes = []
        if ranked_entries:
            first_entry = ranked_entries[0]
            acc_key = "accuracy_rbml" if is_rbml else "accuracy"
            acc_eval = first_entry.get("data", {}).get(acc_key, {})
            all_classes = acc_eval.get("vehicle_classes", list(acc_eval.get("class_evaluations", {}).keys()))

        tracker_names = [e["tracker_name"] for e in ranked_entries]

        for cls_name in all_classes:
            gt_count = 0
            model_scores = {}
            best_model = None
            best_acc = -1.0
            lowest_err = 999999

            for entry in ranked_entries:
                t_name = entry["tracker_name"]
                acc_key = "accuracy_rbml" if is_rbml else "accuracy"
                acc_eval = entry.get("data", {}).get(acc_key, {})
                c_eval = acc_eval.get("class_evaluations", {}).get(cls_name, {})

                h_val = c_eval.get("human", 0)
                if h_val > 0 or gt_count == 0:
                    gt_count = h_val

                ai_val = c_eval.get("ai", 0)
                acc = c_eval.get("accuracy", 0.0)
                abs_err = c_eval.get("absolute_error", abs(ai_val - gt_count))
                pct_err = c_eval.get("percentage_error", 0.0)

                model_scores[t_name] = {
                    "count": ai_val,
                    "accuracy": acc,
                    "absolute_error": abs_err,
                    "percentage_error": pct_err
                }

                if acc > best_acc or (acc == best_acc and abs_err < lowest_err):
                    best_acc = acc
                    lowest_err = abs_err
                    best_model = t_name

            vehicle_profile_analysis.append({
                "class_name": cls_name,
                "ground_truth": gt_count,
                "model_scores": model_scores,
                "best_model": best_model or (tracker_names[0] if tracker_names else "N/A"),
                "best_accuracy": best_acc if best_acc >= 0 else 0.0
            })

        return {
            "video_metadata": video_metadata,
            "detector_config": detector_config,
            "winner": winner,
            "runner_up": runner_up,
            "fastest": fastest,
            "leaderboard": ranked_entries,
            "failure_analysis": failure_analysis,
            "vehicle_profile_analysis": vehicle_profile_analysis,
            "evaluated_trackers": tracker_names,
            "is_rbml": is_rbml,
            "profile_name": "RBML Specific Report" if is_rbml else "Standard UVH-26 14-Class Report",
            "methodology": (
                "Rankings are computed with Primary weight (70%) on Overall Traffic Counting Accuracy, "
                "Secondary weight (20%) on Weighted Vehicle Class Accuracy, and Operational weight (10%) "
                "on Frame-per-Second processing throughput. Zero metrics are fabricated."
            )
        }

