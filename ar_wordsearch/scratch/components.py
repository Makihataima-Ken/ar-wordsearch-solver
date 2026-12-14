"""Connected-component labelling: two passes with union-find, on runs of pixels (NumPy only)."""

import numpy as np


def _find(parent: list[int], i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:                 # path compression
        parent[i], i = root, parent[i]
    return root


def _runs(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) columns of each stretch of foreground in a row."""
    edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return edges[0::2], edges[1::2]


def label_components(binary: np.ndarray, connectivity: int = 8) -> tuple[int, np.ndarray]:
    """(number of labels including background 0, int32 label image), as cv2.connectedComponents.

    Pass 1 walks the rows. Each run of foreground pixels gets a provisional label; when it
    touches runs of the row above, their labels are recorded as equivalent (union-find).
    Pass 2 replaces every provisional label by a final number for its equivalence class.
    Working on runs instead of single pixels is the same algorithm with far fewer steps."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    reach = 1 if connectivity == 8 else 0     # diagonal neighbors extend the overlap by one column
    fg = np.asarray(binary) != 0
    parent: list[int] = []
    rows: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
    prev_starts, prev_ends, prev_labels = np.empty(0, int), np.empty(0, int), []
    for y in range(fg.shape[0]):
        starts, ends = _runs(fg[y])
        labels, j = [], 0
        for s, e in zip(starts.tolist(), ends.tolist()):
            while j < len(prev_labels) and prev_ends[j] + reach <= s:
                j += 1                        # runs above that end before this one starts
            label, k = -1, j
            while k < len(prev_labels) and prev_starts[k] < e + reach:
                root = _find(parent, prev_labels[k])
                if label < 0:
                    label = root
                elif root != label:
                    parent[root] = label
                k += 1
            if label < 0:
                label = len(parent)
                parent.append(label)
            labels.append(label)
        rows.append((starts, ends, labels))
        prev_starts, prev_ends, prev_labels = starts, ends, labels
    final: dict[int, int] = {}
    out = np.zeros(fg.shape, np.int32)
    for y, (starts, ends, labels) in enumerate(rows):
        for s, e, label in zip(starts.tolist(), ends.tolist(), labels):
            root = _find(parent, label)
            out[y, s:e] = final.setdefault(root, len(final) + 1)
    return len(final) + 1, out
