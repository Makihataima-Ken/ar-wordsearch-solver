"""Free-path word search (bonus B2): a word may turn at every letter.

Each next letter lies in one of the 8 neighbors of the current cell and no cell is used
twice within a word. All words are searched together: the words are stored in a trie and
one depth-first walk from every cell follows only letters that continue some word."""

from .types import CellRead, Occurrence, WordResult

NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_END = ""          # key that marks "a word ends at this node" (no letter is the empty string)


class Trie:
    """Prefix tree of the words. A node is a dict: letter -> child node."""

    def __init__(self, words=()):
        self.root: dict = {}
        for word in words:
            self.insert(word)

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            node = node.setdefault(ch, {})
        node[_END] = word

    def children(self, node: dict) -> dict:
        """Letters that may follow the prefix of `node`, each with its node."""
        return {ch: child for ch, child in node.items() if ch != _END}

    def is_word(self, node: dict) -> bool:
        return _END in node


def _prune(node: dict) -> bool:
    """Remove branches under which no word is left. True when the node itself is now empty."""
    for ch in [k for k in node if k != _END]:
        if _prune(node[ch]):
            del node[ch]
    return not node


def find_paths(grid: list[str], words: list[str], max_paths_per_word: int = 50, max_steps: int = 40000
               ) -> dict[str, list[tuple[tuple[int, int], ...]]]:
    """Every way to trace each word through the grid, as tuples of (row, col) in letter order.

    Backtracking: extend the current path by a neighbor only if its letter is a child of the
    current trie node, so a path dies as soon as no word starts with it. Paths over the same
    set of cells count once (a palindrome traced backwards is not a new answer).

    Two limits keep the time bounded on grids with many repeated letters, where the number of
    paths grows as 8^length: a word that has `max_paths_per_word` paths is taken out of the
    trie, and the whole search ends after `max_steps` visited cells (about one frame time)."""
    found: dict[str, list] = {word: [] for word in words}
    if not grid or not words:
        return found
    rows, cols = len(grid), len(grid[0])
    root = Trie(w for w in words if w and "?" not in w).root   # "?" is the mark of an unreadable cell
    seen: dict[str, set] = {word: set() for word in words}
    path: list[tuple[int, int]] = []
    used = [[False] * cols for _ in range(rows)]
    steps = 0

    def walk(r: int, c: int, node: dict) -> None:
        nonlocal steps
        steps += 1
        used[r][c] = True
        path.append((r, c))
        word = node.get(_END)
        if word is not None:
            cells = frozenset(path)
            if cells not in seen[word]:
                seen[word].add(cells)
                found[word].append(tuple(path))
                if len(found[word]) >= max_paths_per_word:
                    del node[_END]                     # enough paths for this word: stop looking for it
                    _prune(root)
        for dr, dc in NEIGHBORS:
            y, x = r + dr, c + dc
            if 0 <= y < rows and 0 <= x < cols and not used[y][x]:
                child = node.get(grid[y][x])
                if child and steps < max_steps:
                    walk(y, x, child)
        path.pop()
        used[r][c] = False

    for r in range(rows):
        for c in range(cols):
            child = root.get(grid[r][c])
            if child and steps < max_steps:
                walk(r, c, child)
    return found


def solve_paths(reads: list[list[CellRead]], words: list[str], max_paths_per_word: int = 50) -> list[WordResult]:
    """Result per word in free-path mode: "found" with every path as an occurrence, or "missing".
    Only the best-read letter of each cell is used (no tolerant matching: with free paths a
    substituted letter would connect almost any word somewhere)."""
    grid = ["".join(cell.letter for cell in row) for row in reads]
    paths = find_paths(grid, words, max_paths_per_word)
    results = []
    for word in words:
        occurrences = tuple(Occurrence(p[0], (0, 0), p) for p in paths[word])
        results.append(WordResult(word, "found" if occurrences else "missing", occurrences))
    return results
