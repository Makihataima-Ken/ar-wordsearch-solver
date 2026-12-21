"""Write extra test sheets to data/examples_more/: three English, three Arabic, three free-path.

Every example is a folder with the sheet image, its words.txt and solution/ (answer key drawn
from the ground truth, plus answers.txt). The last word of every list is not on the sheet.
Each sheet is then solved by the program and compared with the ground truth.

Run:  uv run python -m tools.make_more_examples
Then, for example:
      python -m ar_wordsearch --source data/examples_more/en_animals --words data/examples_more/en_animals/words.txt
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.arabic import LETTERS as AR_LETTERS
from ar_wordsearch.arabic import load_arabic_templates, normalize_word
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import load_templates
from tests.synth import place_in_scene, render_sheet

OUT = Path(__file__).parent.parent / "data" / "examples_more"
EN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIRECTIONS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
COLORS = [(60, 60, 230), (60, 170, 60), (230, 120, 40), (40, 170, 230), (200, 60, 200), (180, 180, 40)]


@dataclass(frozen=True)
class Example:
    name: str
    kind: str                  # "en" | "ar" | "path"
    size: tuple[int, int]      # rows, cols
    words: tuple[str, ...]     # as written in words.txt; all on the sheet
    absent: str                # listed but not on the sheet
    font: str = "arialbd.ttf"
    gridlines: bool = False
    scene: tuple[float, float] | None = None   # (rotation, tilt) in degrees: camera view on a desk
    seed: int = 0


EXAMPLES = [
    Example("en_animals", "en", (12, 12), ("TIGER", "ZEBRA", "PANDA", "EAGLE", "HORSE", "MONKEY", "RABBIT",
                                           "DOLPHIN", "GIRAFFE", "WHALE"), "DRAGON", seed=1),
    Example("en_space", "en", (15, 15), ("PLANET", "GALAXY", "COMET", "ORBIT", "ROCKET", "SATURN", "NEBULA",
                                         "ASTEROID", "TELESCOPE", "ECLIPSE", "METEOR"), "UNICORN",
            font="timesbd.ttf", gridlines=True, seed=2),
    Example("en_kitchen_photo", "en", (8, 8), ("BREAD", "APPLE", "MANGO", "PIZZA", "HONEY", "RICE"), "SUSHI",
            font="verdanab.ttf", scene=(12, 25), seed=3),
    Example("ar_animals", "ar", (10, 10), ("أسد", "نمر", "حصان", "جمل", "ذئب", "قرد", "غزال", "صقر", "أرنب",
                                           "بطة"), "زرافة", seed=4),
    Example("ar_food", "ar", (12, 12), ("تفاح", "موز", "عنب", "خبز", "أرز", "تمر", "برتقال", "ليمون", "رمان",
                                        "جبن", "عسل"), "بطيخ", font="tahomabd.ttf", seed=5),
    Example("ar_nature_photo", "ar", (8, 8), ("قمر", "شجرة", "نهر", "جبل", "مطر", "ورد", "غيم", "رمل"), "بركان",
            scene=(-8, 15), seed=6),
    Example("path_sports", "path", (10, 10), ("SOCCER", "TENNIS", "HOCKEY", "BOXING", "RUGBY", "GOLF", "SKIING",
                                              "CRICKET"), "BASEBALL", seed=7),
    Example("path_countries", "path", (12, 12), ("FRANCE", "BRAZIL", "JAPAN", "EGYPT", "CANADA", "MEXICO",
                                                 "NORWAY", "KENYA", "PORTUGAL", "THAILAND"), "ICELAND",
            font="consolab.ttf", seed=18),
    Example("path_music_photo", "path", (8, 8), ("PIANO", "GUITAR", "VIOLIN", "DRUMS", "FLUTE", "HARP"), "TRUMPET",
            scene=(-15, 20), seed=9),
]


def _fits(grid, word, cells) -> bool:
    return all(grid[r][c] in (None, ch) for ch, (r, c) in zip(word, cells))


def _straight(rng, grid, word):
    rows, cols = len(grid), len(grid[0])
    for _ in range(2000):
        dr, dc = DIRECTIONS[rng.integers(8)]
        r, c = int(rng.integers(rows)), int(rng.integers(cols))
        cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
        if all(0 <= a < rows and 0 <= b < cols for a, b in cells) and _fits(grid, word, cells):
            return cells
    raise RuntimeError(f"no room for {word}")


def _bent(rng, grid, word):
    """Random self-avoiding walk over free cells with at least two changes of direction."""
    rows, cols = len(grid), len(grid[0])
    for _ in range(5000):
        cells = [(int(rng.integers(rows)), int(rng.integers(cols)))]
        while len(cells) < len(word):
            r, c = cells[-1]
            steps = [(r + dr, c + dc) for dr, dc in DIRECTIONS
                     if 0 <= r + dr < rows and 0 <= c + dc < cols and (r + dr, c + dc) not in cells]
            if not steps:
                break
            cells.append(steps[rng.integers(len(steps))])
        if len(cells) < len(word) or not _fits(grid, word, cells):
            continue
        moves = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])]
        if sum(m != n for m, n in zip(moves, moves[1:])) >= 2:
            return cells
    raise RuntimeError(f"no room for {word}")


def build(example: Example):
    """Returns (grid rows, [(word as placed, cells)])."""
    rng = np.random.default_rng(example.seed)
    rows, cols = example.size
    alphabet = AR_LETTERS if example.kind == "ar" else EN_LETTERS
    grid = [[None] * cols for _ in range(rows)]
    placed = []
    for word in sorted(example.words, key=len, reverse=True):
        letters = normalize_word(word.upper())
        cells = (_bent if example.kind == "path" else _straight)(rng, grid, letters)
        for ch, (r, c) in zip(letters, cells):
            grid[r][c] = ch
        placed.append((word, cells))
    for row in grid:
        for c, ch in enumerate(row):
            if ch is None:
                row[c] = alphabet[rng.integers(len(alphabet))]
    return ["".join(row) for row in grid], placed


def render(example: Example, grid):
    """Returns (BGR image, grid corners in the image)."""
    sheet, corners = render_sheet(grid, cell_px=90, frame_px=10, font=example.font, gridlines=example.gridlines,
                                  decorations=False, center=example.kind == "ar")
    if example.scene is None:
        return cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), corners
    frame, frame_corners, _ = place_in_scene(sheet, corners, rot_deg=example.scene[0], tilt_deg=example.scene[1],
                                             scale=1.05, seed=example.seed)
    return frame, frame_corners


def draw_solution(image, corners, size, placed):
    rows, cols = size
    unit = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
    hom = cv2.getPerspectiveTransform(unit, corners.astype(np.float32))
    cell = float(np.linalg.norm(corners[1] - corners[0])) / cols
    lines = np.zeros_like(image)
    for i, (_, cells) in enumerate(placed):
        centers = np.array([[c + 0.5, r + 0.5] for r, c in cells], np.float64).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(centers, hom).round().astype(np.int32)
        color = COLORS[i % len(COLORS)]
        cv2.polylines(lines, [pts], False, color, max(2, int(cell * 0.45)), cv2.LINE_AA)
        cv2.circle(lines, tuple(int(v) for v in pts[0, 0]), max(3, int(cell * 0.3)), color, -1, cv2.LINE_AA)
    drawn = lines.any(axis=2, keepdims=True)
    return np.where(drawn, cv2.addWeighted(image, 0.55, lines, 0.45, 0), image)


def check(example: Example, image, grid, folder) -> list[str]:
    """Solve the written image with the program; returns the list of differences from the truth."""
    templates = load_arabic_templates() if example.kind == "ar" else load_templates()
    pipeline = Pipeline(load_words(folder / "words.txt"), templates, free_path=example.kind == "path")
    pipeline.process_still(image)
    problems = []
    if list(pipeline.letters) != grid:
        wrong = sum(a != b for ra, rb in zip(pipeline.letters, grid) for a, b in zip(ra, rb)) \
            if len(pipeline.letters) == len(grid) else "all"
        problems.append(f"letters differ ({wrong} cells)")
    absent = normalize_word(example.absent.upper())
    for result in pipeline.results:
        expected = "missing" if result.word == absent else "found"
        if result.status != expected:
            problems.append(f"{result.word}: {result.status}, expected {expected}")
    return problems


def main() -> int:
    failed = 0
    for example in EXAMPLES:
        folder = OUT / example.name
        (folder / "solution").mkdir(parents=True, exist_ok=True)
        grid, placed = build(example)
        image, corners = render(example, grid)
        name = "photo.jpg" if example.scene else "sheet.png"
        cv2.imwrite(str(folder / name), image)
        (folder / "words.txt").write_text("\n".join(example.words + (example.absent,)) + "\n", encoding="utf-8")
        cv2.imwrite(str(folder / "solution" / "solution.jpg"), draw_solution(image, corners, example.size, placed))
        answers = ["grid (row 0 first):", *grid, "", "word: cells as (row, col), first letter first"]
        answers += [f"{word}: {' '.join(f'({r},{c})' for r, c in cells)}" for word, cells in placed]
        answers.append(f"{example.absent}: not on the sheet")
        (folder / "solution" / "answers.txt").write_text("\n".join(answers) + "\n", encoding="utf-8")
        problems = check(example, cv2.imread(str(folder / name)), grid, folder)
        failed += bool(problems)
        print(example.name, "ok" if not problems else problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
