import pytest
import numpy as np
from lumipet.core.types import Results, BBox, MatchResult

def test_results_plot():
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = Results(orig_img=dummy_img, path="test.jpg")
    res.boxes.append(BBox(x1=50, y1=50, x2=200, y2=200, conf=0.9, cls=15, track_id=1))
    res.match_results.append(MatchResult(cat_id="Nabi", similarity=0.88, is_known=True))

    annotated = res.plot(show_conf=True, show_similarity=True)
    assert isinstance(annotated, np.ndarray)
    assert annotated.shape == (480, 640, 3)
    assert not np.array_equal(annotated, dummy_img)  # Original not mutated
    assert np.array_equal(res.orig_img, dummy_img)  # Ensure non-mutating

def test_results_plot_flags_and_custom_params():
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = Results(orig_img=dummy_img, path="test.jpg")
    res.boxes.append(BBox(x1=5, y1=5, x2=50, y2=50, conf=0.8, cls=15))
    res.match_results.append(MatchResult(cat_id="Unknown", similarity=0.0, is_known=False))

    annotated = res.plot(show_conf=False, show_similarity=False, line_thickness=2, font_scale=0.5)
    assert isinstance(annotated, np.ndarray)
    assert annotated.shape == (480, 640, 3)

def test_results_plot_no_orig_img():
    res = Results(orig_img=None, path="test.jpg")
    with pytest.raises(ValueError, match="Results object has no orig_img to plot"):
        res.plot()

def test_results_plot_empty_boxes():
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = Results(orig_img=dummy_img, path="test.jpg")
    annotated = res.plot()
    assert isinstance(annotated, np.ndarray)
    assert annotated.shape == (480, 640, 3)

def test_results_plot_grayscale_image():
    gray_img = np.zeros((480, 640), dtype=np.uint8)
    res = Results(orig_img=gray_img, path="test.jpg")
    res.boxes.append(BBox(x1=10, y1=10, x2=100, y2=100, conf=0.9, cls=15))
    annotated = res.plot()
    assert annotated.ndim == 3
    assert annotated.shape == (480, 640, 3)
