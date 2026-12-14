"""Word search over the letter grid: exact in 8 directions, then tolerant using read candidates."""

from pathlib import Path

from . import config
from .types import CellRead, Occurrence, WordResult

DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


def load_words(path) -> list[str]:
    """One word per line; upper-cased, blanks and duplicates dropped, file order kept.
    Arabic words are folded to the 28 base letters (see arabic.normalize_word)."""
    from .arabic import normalize_word
    words: list[str] = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        word = normalize_word(line.strip().upper())
        if word and word not in words:
            words.append(word)
    return words


def _run(start: tuple[int, int], direction: tuple[int, int], length: int, rows: int, cols: int):
    """Cells of a straight run, or None when it leaves the grid."""
    (r, c), (dr, dc) = start, direction
    er, ec = r + dr * (length - 1), c + dc * (length - 1)
    if not (0 <= er < rows and 0 <= ec < cols):
        return None
    return tuple((r + dr * i, c + dc * i) for i in range(length))


def find_exact(grid: list[str], word: str) -> list[Occurrence]:
    """All places where `word` is spelled in a straight line. The same set of cells counts once
    (a palindrome reads both ways); the occurrence starting first in row-major order is kept."""
    if not word or "?" in word or not grid:
        return []
    rows, cols = len(grid), len(grid[0])
    found, seen = [], set()
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != word[0]:
                continue
            for direction in DIRECTIONS:
                cells = _run((r, c), direction, len(word), rows, cols)
                if cells is None or any(grid[y][x] != ch for (y, x), ch in zip(cells, word)):
                    continue
                key = frozenset(cells)
                if key not in seen:
                    seen.add(key)
                    found.append(Occurrence((r, c), direction, cells))
    return found


def _uncertain(cell: CellRead) -> bool:
    """A read that may be wrong: low confidence, or a runner-up almost as good."""
    if cell.confidence < config.LOW_CONF:
        return True
    return len(cell.candidates) > 1 and cell.confidence - cell.candidates[1][1] < config.LOW_MARGIN


def _options(reads: list[list[CellRead]]) -> list[list[dict[str, tuple[float, bool]]]]:
    """For every cell: letters it may stand for -> (score, is_substitution).
    The read letter always; the 2nd and 3rd candidates only when the read is uncertain."""
    table = []
    for row in reads:
        out = []
        for cell in row:
            opts = {}
            if cell.letter != "?":
                if _uncertain(cell):
                    opts.update({ch: (score, True) for ch, score in cell.candidates[1:]})
                opts[cell.letter] = (cell.confidence, False)
            out.append(opts)
        table.append(out)
    return table


def find_tolerant(reads: list[list[CellRead]], word: str, options=None) -> Occurrence | None:
    """Best placement of `word` when up to 2 cells (1 for words of 4 letters or fewer) are
    replaced by their 2nd or 3rd candidate. Only uncertain cells may be replaced.
    Fewest substitutions wins, then the highest summed candidate score."""
    if not word or not reads:
        return None
    options = options or _options(reads)
    rows, cols = len(reads), len(reads[0])
    max_subs = 1 if len(word) <= 4 else 2
    best, best_key = None, None
    for r in range(rows):
        for c in range(cols):
            if word[0] not in options[r][c]:
                continue
            for direction in DIRECTIONS:
                cells = _run((r, c), direction, len(word), rows, cols)
                if cells is None:
                    continue
                subs, score = [], 0.0
                for (y, x), ch in zip(cells, word):
                    hit = options[y][x].get(ch)
                    if hit is None or (hit[1] and len(subs) == max_subs):
                        break
                    score += hit[0]
                    if hit[1]:
                        subs.append((y, x))
                else:
                    key = (-len(subs), score)
                    if best_key is None or key > best_key:
                        best, best_key = Occurrence((r, c), direction, cells, tuple(subs)), key
    return best


def solve(reads: list[list[CellRead]], words: list[str]) -> list[WordResult]:
    """Result for every word: "found" (exact), "uncertain" (tolerant match) or "missing"."""
    grid = ["".join(cell.letter for cell in row) for row in reads]
    options = None
    results = []
    for word in words:
        exact = find_exact(grid, word)
        if exact:
            results.append(WordResult(word, "found", tuple(exact)))
            continue
        options = options or _options(reads)
        near = find_tolerant(reads, word, options)
        if near is not None:
            results.append(WordResult(word, "uncertain", (near,)))
        else:
            results.append(WordResult(word, "missing", ()))
    return results
