"""Word lists switched while the program runs: discovery, cycling, reloading, language guess."""

import os
from pathlib import Path

import pytest

from ar_wordsearch.wordlists import WordListError, WordLists, discover, read_list, script_of

DATA = Path(__file__).parent.parent / "data"
MORE = DATA / "examples_more"
ESSENTIAL = DATA / "examples_essential"


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


def touch_later(path: Path, seconds: float = 5.0) -> None:
    """Move the modified time forward: two writes in the same instant would look unchanged."""
    stamp = path.stat().st_mtime + seconds
    os.utime(path, (stamp, stamp))


# ---- reading one list ------------------------------------------------------------------------

def test_read_list_upper_cases_and_drops_blanks(tmp_path):
    assert read_list(write(tmp_path / "w.txt", "cat\n\n dog \ncat\n")) == ["CAT", "DOG"]


@pytest.mark.parametrize("content,encoding,needle", [
    (None, None, "cannot read"),
    ("\n  \n", "utf-8", "contains no words"),
    ("كتاب\n", "utf-16", "UTF-8"),
])
def test_read_list_errors_are_one_line_messages(tmp_path, content, encoding, needle):
    path = tmp_path / "w.txt"
    if content is not None:
        write(path, content, encoding)
    with pytest.raises(WordListError) as info:
        read_list(path)
    message = str(info.value)
    assert needle in message and str(path) in message and "\n" not in message


# ---- discovery ----------------------------------------------------------------------------

def test_discover_folder_takes_top_level_txt_and_nested_words_files(tmp_path):
    write(tmp_path / "b_list.txt", "x")
    write(tmp_path / "a_list.txt", "x")
    write(tmp_path / "sheet1" / "words.txt", "x")
    write(tmp_path / "sheet1" / "solution" / "answers.txt", "x")
    write(tmp_path / "sheet2" / "notes.txt", "x")
    found = discover([tmp_path])
    assert found == [tmp_path / "a_list.txt", tmp_path / "b_list.txt", tmp_path / "sheet1" / "words.txt"]


def test_discover_keeps_order_of_arguments_and_drops_duplicates(tmp_path):
    one = write(tmp_path / "one.txt", "x")
    two = write(tmp_path / "sub" / "words.txt", "x")
    assert discover([two, tmp_path, one]) == [two, one]


def test_discover_keeps_a_named_file_even_when_missing(tmp_path):
    missing = tmp_path / "nope.txt"
    assert discover([missing]) == [missing]


def test_discover_finds_the_nine_example_lists_without_answer_files():
    found = discover([MORE])
    assert len(found) == 9 and all(p.name == "words.txt" for p in found)


def test_essential_examples_are_one_folder_per_sheet_with_its_list():
    found = discover([ESSENTIAL])
    assert [p.parent.name for p in found] == ["ar_example", "en_example_1", "en_example_2_photo", "path_example"]
    for words in found:
        images = [p for p in words.parent.iterdir() if p.suffix.lower() in (".png", ".jpg")]
        assert len(images) == 1 and read_list(words), words.parent.name     # one sheet: --source shows only it


# ---- language of a list ----------------------------------------------------------------------

def test_script_of_arabic_and_latin_lists():
    assert script_of(["كتاب", "قلم"]) == "ar"
    assert script_of(["CAT", "DOG"]) == "en"
    assert script_of(["CAT", "قلم"]) == "ar"


# ---- cycling ------------------------------------------------------------------------------

def make_lists(tmp_path, *contents):
    paths = [write(tmp_path / f"list{i}.txt", text) for i, text in enumerate(contents)]
    return WordLists(paths, interval=0.0), paths


def test_start_selects_the_first_list(tmp_path):
    lists, paths = make_lists(tmp_path, "cat\ndog", "sun")
    lists.start()
    assert lists.path == paths[0] and lists.words == ["CAT", "DOG"]


def test_start_skips_unreadable_lists_and_reports_them(tmp_path):
    lists, paths = make_lists(tmp_path, "\n", "sun")
    skipped = lists.start()
    assert lists.path == paths[1] and len(skipped) == 1 and "contains no words" in skipped[0]


def test_start_raises_the_first_error_when_no_list_is_readable(tmp_path):
    lists, _ = make_lists(tmp_path, "\n", "  ")
    with pytest.raises(WordListError, match="list0.txt"):
        lists.start()


def test_start_without_any_file_raises(tmp_path):
    with pytest.raises(WordListError, match="no words files"):
        WordLists([], interval=0.0).start()


def test_step_wraps_around_in_both_directions(tmp_path):
    lists, paths = make_lists(tmp_path, "a", "b", "c")
    lists.start()
    lists.step(-1)
    assert lists.path == paths[2]
    lists.step(1)
    lists.step(1)
    assert lists.path == paths[1] and lists.words == ["B"]


def test_step_skips_a_list_that_became_unreadable(tmp_path):
    lists, paths = make_lists(tmp_path, "a", "b", "c")
    lists.start()
    paths[1].unlink()
    skipped = lists.step(1)
    assert lists.path == paths[2] and len(skipped) == 1 and "list1.txt" in skipped[0]


def test_step_keeps_the_current_list_when_no_other_is_readable(tmp_path):
    lists, paths = make_lists(tmp_path, "a", "b")
    lists.start()
    write(paths[1], "\n")
    with pytest.raises(WordListError):
        lists.step(1)
    assert lists.path == paths[0] and lists.words == ["A"]


def test_load_adds_a_new_file_after_the_current_one(tmp_path):
    lists, paths = make_lists(tmp_path, "a", "b")
    lists.start()
    extra = write(tmp_path / "other" / "words.txt", "zebra")
    lists.load(extra)
    assert lists.path == extra and lists.words == ["ZEBRA"]
    assert lists.files == [paths[0], extra, paths[1]]
    lists.load(paths[1])                                   # a known file is selected, not added again
    assert lists.files == [paths[0], extra, paths[1]] and lists.path == paths[1]


def test_load_of_a_bad_file_keeps_the_current_list(tmp_path):
    lists, paths = make_lists(tmp_path, "a")
    lists.start()
    with pytest.raises(WordListError):
        lists.load(tmp_path / "missing.txt")
    assert lists.path == paths[0] and lists.files == [paths[0]]


def test_label_names_the_folder_of_a_words_file(tmp_path):
    lists = WordLists([write(tmp_path / "en_space" / "words.txt", "a"), write(tmp_path / "fruit.txt", "b")],
                      interval=0.0)
    lists.start()
    assert lists.label == "en_space"
    lists.step(1)
    assert lists.label == "fruit"


# ---- reloading after an edit ---------------------------------------------------------------

def test_reload_picks_up_an_edited_file(tmp_path):
    lists, paths = make_lists(tmp_path, "a")
    lists.start()
    assert not lists.reload_if_changed()
    write(paths[0], "a\nb")
    touch_later(paths[0])
    assert lists.reload_if_changed() and lists.words == ["A", "B"]
    assert not lists.reload_if_changed()                  # reported once


def test_reload_ignores_a_save_that_keeps_the_same_words(tmp_path):
    lists, paths = make_lists(tmp_path, "a")
    lists.start()
    write(paths[0], "a\n\n")
    touch_later(paths[0])
    assert not lists.reload_if_changed() and lists.words == ["A"]


def test_reload_of_a_broken_save_keeps_the_words_and_raises_once(tmp_path):
    lists, paths = make_lists(tmp_path, "a")
    lists.start()
    write(paths[0], "")
    touch_later(paths[0])
    with pytest.raises(WordListError):
        lists.reload_if_changed()
    assert lists.words == ["A"] and not lists.reload_if_changed()


def test_reload_checks_the_file_only_after_the_interval(tmp_path):
    now = [0.0]
    path = write(tmp_path / "w.txt", "a")
    lists = WordLists([path], interval=1.0, clock=lambda: now[0])
    lists.start()
    write(path, "b")
    touch_later(path)
    now[0] = 0.5
    assert not lists.reload_if_changed()
    now[0] = 1.5
    assert lists.reload_if_changed() and lists.words == ["B"]
