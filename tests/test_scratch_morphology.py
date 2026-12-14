import cv2
import numpy as np
import pytest

from ar_wordsearch.scratch.components import label_components
from ar_wordsearch.scratch.morphology import closing, dilate, erode, opening
from tests.scratch_data import binary_cells, example


def full_warp_binary():
    _, _, warp = example()
    return cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two label images split the pixels into the same groups (label numbers may differ)."""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


@pytest.mark.parametrize("k", [3, 5])
def test_morphology_is_bit_identical_to_opencv(k):
    kernel = np.ones((k, k), np.uint8)
    for img in binary_cells(10) + [full_warp_binary()]:
        assert np.array_equal(erode(img, kernel), cv2.erode(img, kernel))
        assert np.array_equal(dilate(img, kernel), cv2.dilate(img, kernel))
        assert np.array_equal(opening(img, kernel), cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel))
        assert np.array_equal(closing(img, kernel), cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel))


def test_morphology_with_a_cross_kernel_and_ink_at_the_border():
    img = np.zeros((9, 9), np.uint8)
    img[0:3, 0:3] = 255
    img[4, 4] = 255
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    assert np.array_equal(erode(img, cross), cv2.erode(img, cross))
    assert np.array_equal(dilate(img, cross), cv2.dilate(img, cross))
    assert erode(img, np.ones((3, 3), np.uint8))[0, 0] == 255   # the border does not eat ink


@pytest.mark.parametrize("connectivity", [4, 8])
def test_components_match_opencv_on_cells_and_full_warp(connectivity):
    for img in binary_cells(10) + [full_warp_binary()]:
        count, labels = label_components(img, connectivity)
        count_cv, labels_cv = cv2.connectedComponents(img, connectivity=connectivity)
        assert count == count_cv
        assert labels.shape == img.shape and labels.max() == count - 1
        assert same_partition(labels, labels_cv)


def test_components_merge_a_u_shape_and_split_diagonal_touch_by_connectivity():
    u = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], np.uint8) * 255
    assert label_components(u)[0] == 2                       # background + one component
    diag = np.array([[1, 0], [0, 1]], np.uint8) * 255
    assert label_components(diag, 8)[0] == 2
    assert label_components(diag, 4)[0] == 3
    assert label_components(np.zeros((4, 4), np.uint8))[0] == 1
