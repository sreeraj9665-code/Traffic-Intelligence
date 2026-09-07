import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.inference_engine import Detection, suppress_nested_detections, UnifiedInferenceEngine

def test_area_ratio_check_discards_larger():
    # Small box: w=100, h=100, area=10,000
    det_small = Detection(box=[100, 100, 200, 200], class_id=0, class_name="Car", confidence=0.80)
    # Large box: w=200, h=200, area=40,000 (area ratio = 4.0x)
    det_large = Detection(box=[50, 50, 250, 250], class_id=0, class_name="Car", confidence=0.85)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 1
    assert res[0] == det_small  # Larger box must be discarded

def test_dimension_ratio_width_discards_larger():
    # Small box: w=20, h=100, area=2,000
    det_small = Detection(box=[100, 100, 120, 200], class_id=0, class_name="Car", confidence=0.80)
    # Large box: w=70, h=105, area=7,350 (area ratio = 3.675 < 4.0x, but width ratio = 3.5 > 3.0x)
    det_large = Detection(box=[60, 98, 130, 203], class_id=0, class_name="Car", confidence=0.85)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 1
    assert res[0] == det_small  # Larger box discarded due to width ratio > 3.0x

def test_dimension_ratio_height_discards_larger():
    # Small box: w=100, h=20, area=2,000
    det_small = Detection(box=[100, 100, 200, 120], class_id=0, class_name="Car", confidence=0.80)
    # Large box: w=105, h=70, area=7,350 (area ratio = 3.675 < 4.0x, but height ratio = 3.5 > 3.0x)
    det_large = Detection(box=[98, 60, 203, 130], class_id=0, class_name="Car", confidence=0.85)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 1
    assert res[0] == det_small  # Larger box discarded due to height ratio > 3.0x

def test_confidence_gap_greater_than_threshold_discards_lower():
    # Small box: area ratio < 4x, dim ratio < 3x. Lower confidence (0.60)
    det_small = Detection(box=[100, 100, 150, 150], class_id=0, class_name="Car", confidence=0.60)
    # Large box: Higher confidence (0.85). Diff = 0.25 > 0.05 (5%)
    det_large = Detection(box=[90, 90, 160, 160], class_id=0, class_name="Car", confidence=0.85)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 1
    assert res[0] == det_large  # Lower confidence box (det_small) must be discarded

def test_confidence_gap_greater_than_threshold_discards_larger_if_lower_conf():
    # Small box: Higher confidence (0.90)
    det_small = Detection(box=[100, 100, 150, 150], class_id=0, class_name="Car", confidence=0.90)
    # Large box: Lower confidence (0.70). Diff = 0.20 > 0.05 (5%)
    det_large = Detection(box=[90, 90, 160, 160], class_id=0, class_name="Car", confidence=0.70)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 1
    assert res[0] == det_small  # Lower confidence box (det_large) must be discarded

def test_confidence_gap_within_threshold_keeps_both():
    # Small box: conf = 0.80
    det_small = Detection(box=[100, 100, 150, 150], class_id=0, class_name="Car", confidence=0.80)
    # Large box: conf = 0.83. Diff = 0.03 <= 0.05 (5%)
    det_large = Detection(box=[90, 90, 160, 160], class_id=0, class_name="Car", confidence=0.83)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 2  # Within 5% gap: BOTH are kept

def test_different_classes_are_not_suppressed():
    # Small box: Car (class 0)
    det_small = Detection(box=[100, 100, 200, 200], class_id=0, class_name="Car", confidence=0.80)
    # Large box: Truck (class 1) - 100% containment and 10x area, but DIFFERENT class
    det_large = Detection(box=[0, 0, 400, 400], class_id=1, class_name="Truck", confidence=0.95)

    res = suppress_nested_detections([det_small, det_large], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 2  # Different classes must never be suppressed

def test_partial_overlap_not_100_percent_contained():
    # Two boxes of same class that overlap but neither is 100% inside the other
    det1 = Detection(box=[100, 100, 200, 200], class_id=0, class_name="Car", confidence=0.80)
    det2 = Detection(box=[150, 150, 350, 350], class_id=0, class_name="Car", confidence=0.85)

    res = suppress_nested_detections([det1, det2], area_ratio=4.0, dim_ratio=3.0, conf_gap=0.05)
    assert len(res) == 2  # Neither is 100% inside the other -> both kept

def test_unified_inference_engine_parameter_updating():
    engine = UnifiedInferenceEngine(class_names=["Car", "Bus", "Truck"])
    assert engine.nested_box_area_ratio == 4.0
    assert engine.nested_box_dimension_ratio == 3.0
    assert engine.nested_box_confidence_gap == 0.05

    engine.update_post_processing_params(
        nested_box_area_ratio=5.5,
        nested_box_dimension_ratio=2.5,
        nested_box_confidence_gap=10.0  # 10%
    )
    assert engine.nested_box_area_ratio == 5.5
    assert engine.nested_box_dimension_ratio == 2.5
    assert engine.nested_box_confidence_gap == 10.0

if __name__ == "__main__":
    test_area_ratio_check_discards_larger()
    print("[PASS] test_area_ratio_check_discards_larger passed")
    test_dimension_ratio_width_discards_larger()
    print("[PASS] test_dimension_ratio_width_discards_larger passed")
    test_dimension_ratio_height_discards_larger()
    print("[PASS] test_dimension_ratio_height_discards_larger passed")
    test_confidence_gap_greater_than_threshold_discards_lower()
    print("[PASS] test_confidence_gap_greater_than_threshold_discards_lower passed")
    test_confidence_gap_greater_than_threshold_discards_larger_if_lower_conf()
    print("[PASS] test_confidence_gap_greater_than_threshold_discards_larger_if_lower_conf passed")
    test_confidence_gap_within_threshold_keeps_both()
    print("[PASS] test_confidence_gap_within_threshold_keeps_both passed")
    test_different_classes_are_not_suppressed()
    print("[PASS] test_different_classes_are_not_suppressed passed")
    test_partial_overlap_not_100_percent_contained()
    print("[PASS] test_partial_overlap_not_100_percent_contained passed")
    test_unified_inference_engine_parameter_updating()
    print("[PASS] test_unified_inference_engine_parameter_updating passed")
    print("\nALL 9 UNIT TESTS PASSED SUCCESSFULLY!")
