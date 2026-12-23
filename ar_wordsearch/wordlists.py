"""Word lists that can be switched while the program runs: discovery, cycling, reloading.

`--words` may name files and folders. A folder contributes its own *.txt files and every
words.txt below it (one folder per sheet, as in data/examples_more), so answer files and other
notes in sub-folders are left out. The live window steps through the lists with keys, and a
list edited in a text editor is read again by itself."""

import os
import time
from pathlib import Path

from .search import load_words


class WordListError(Exception):
    """A words file that cannot be used. The message is one line and names the file."""


def read_list(path) -> list[str]:
    """Words of one file (see search.load_words); WordListError when it is unusable."""
    try:
        words = load_words(path)
    except OSError as exc:
        raise WordListError(f"cannot read words file {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise WordListError(f"words file {path} is not UTF-8 text (save it as UTF-8)") from None
    if not words:
        raise WordListError(f"words file {path} contains no words")
    return words


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def discover(paths) -> list[Path]:
    """Words files named by `paths`, in argument order, each file once. A folder gives its
    top-level *.txt files, then the words.txt files below it, each group sorted. A named file
    is kept even when it does not exist: reading it reports the problem."""
    found, seen = [], set()
    for path in map(Path, paths):
        if path.is_dir():
            top = sorted(p for p in path.glob("*.txt") if p.is_file())
            nested = sorted(p for p in path.rglob("words.txt") if p.is_file() and p.parent != path)
            candidates = top + nested
        else:
            candidates = [path]
        for candidate in candidates:
            if _key(candidate) not in seen:
                seen.add(_key(candidate))
                found.append(candidate)
    return found


def script_of(words: list[str]) -> str:
    """'ar' when any word has Arabic letters, else 'en'."""
    return "ar" if any("\u0600" <= ch <= "\u06ff" for word in words for ch in word) else "en"


def _mtime(path: Path) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


class WordLists:
    """The words files of a run and the one in use. `interval` (seconds) limits how often
    reload_if_changed looks at the file."""

    def __init__(self, files, interval: float = 0.5, clock=time.monotonic):
        self.files = [Path(f) for f in files]
        self.index = -1
        self.words: list[str] = []
        self._interval, self._clock = interval, clock
        self._mtime = None
        self._checked = clock()

    @property
    def path(self) -> Path:
        return self.files[self.index]

    @property
    def label(self) -> str:
        """Short name for the screen: the folder of a words.txt, else the file name."""
        path = self.path
        if path.name.lower() == "words.txt" and path.parent.name:
            return path.parent.name
        return path.stem

    def _use(self, index: int, words: list[str]) -> None:
        self.index, self.words = index, words
        self._mtime, self._checked = _mtime(self.files[index]), self._clock()

    def _try(self, order) -> list[str]:
        """Use the first readable file of `order` (indices). Returns the messages of the files
        skipped on the way; raises the first one when none can be read."""
        skipped = []
        for index in order:
            try:
                self._use(index, read_list(self.files[index]))
                return skipped
            except WordListError as exc:
                skipped.append(str(exc))
        raise WordListError(skipped[0])

    def start(self) -> list[str]:
        """Use the first readable list. Returns the messages of unreadable lists before it."""
        if not self.files:
            raise WordListError("no words files found")
        return self._try(range(len(self.files)))

    def step(self, delta: int) -> list[str]:
        """Next (+1) or previous (-1) readable list, wrapping around; unreadable ones are skipped
        and their messages returned. The current list stays when no other one can be read."""
        n = len(self.files)
        if n < 2:
            return []
        return self._try([(self.index + delta * k) % n for k in range(1, n)])

    def load(self, path) -> None:
        """Use any file; one not known yet is added after the current list."""
        path = Path(path)
        words = read_list(path)
        keys = [_key(f) for f in self.files]
        if _key(path) in keys:
            index = keys.index(_key(path))
        else:
            index = self.index + 1
            self.files.insert(index, path)
        self._use(index, words)

    def reload_if_changed(self) -> bool:
        """True when the current file was saved with other words since it was read. A save that
        cannot be read raises WordListError once and keeps the words."""
        now = self._clock()
        if now - self._checked < self._interval:
            return False
        self._checked = now
        mtime = _mtime(self.path)
        if mtime == self._mtime:
            return False
        self._mtime = mtime
        words = read_list(self.path)
        if words == self.words:
            return False
        self.words = words
        return True
