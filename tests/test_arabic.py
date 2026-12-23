import json

import cv2
import numpy as np
import pytest

from ar_wordsearch import arabic
from ar_wordsearch.arabic import (DOTS, LETTERS, extract_arabic, load_arabic_templates, normalize_word,
                                  read_cell_arabic, split_body_dots)
from ar_wordsearch.__main__ import main
from ar_wordsearch.grid_layout import make_layout
from ar_wordsearch.overlay import color_for, draw_status_bar
from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of, read_grid
from ar_wordsearch.search import find_exact, load_words
from ar_wordsearch.state_machine import State
from ar_wordsearch.types import WordResult
from tests.helpers import centered_cell
from tests.synth import (ARABIC_WORDS, arabic_rows, more_example, place_in_scene, render_sheet, webcam_cell,
                         webcam_view)

TEMPLATE_FONTS = ["arialbd.ttf", "tahomabd.ttf", "timesbd.ttf", "segoeuib.ttf", "calibrib.ttf", "courbd.ttf"]
OTHER_FONTS = ["arial.ttf", "tahoma.ttf", "segoeui.ttf"]


def test_alphabet_has_28_letters_with_a_dot_signature_each():
    assert len(LETTERS) == len(set(LETTERS)) == 28 and set(DOTS) == set(LETTERS)
    assert sorted(ch for g in arabic.GROUPS for ch in g) == sorted(LETTERS)


def test_arabic_words_load_unchanged(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("كتاب\nقلم\n\nكتاب\n", encoding="utf-8")
    assert load_words(path) == ["كتاب", "قلم"]


def test_word_spelling_variants_are_folded_to_the_28_letters():
    assert normalize_word("مدرسة") == "مدرسه"
    assert normalize_word("أَحْمَد") == "احمد"          # hamza carrier and vowel marks
    assert normalize_word("مستشفى") == "مستشفي"
    assert normalize_word("CAMERA") == "CAMERA"


def test_search_finds_a_word_written_right_to_left():
    grid = ["سسسسس", "سباتك", "سسسسس"]                    # كتاب starts at the right end of row 1
    (found,) = find_exact(grid, "كتاب")
    assert found.start == (1, 4) and found.direction == (0, -1)


@pytest.mark.parametrize("font", TEMPLATE_FONTS)
@pytest.mark.parametrize("letter,dots", list(zip("بتثنيجحخفق", [(0, 1), (2, 0), (3, 0), (1, 0), (0, 2),
                                                               (0, 1), (0, 0), (1, 0), (1, 0), (2, 0)])))
def test_split_body_dots_counts(letter, dots, font):
    mask, bbox, above, below = split_body_dots(centered_cell(letter, font))
    assert (above, below) == dots
    x, y, w, h = bbox
    assert mask.shape == (80, 80) and w > 4 and h > 4               # the cell and a margin of 12 % (8 px) around it
    assert mask[y:y + h, x:x + w].max() > 200


def test_split_body_dots_returns_body_without_the_dots():
    with_dot = split_body_dots(centered_cell("خ"))
    without = split_body_dots(centered_cell("ح"))
    assert abs(with_dot[1][2] - without[1][2]) <= 1 and abs(with_dot[1][3] - without[1][3]) <= 1
    assert split_body_dots(np.full((64, 64), 250, np.uint8)) is None


@pytest.mark.parametrize("font", TEMPLATE_FONTS)
def test_all_28_letters_are_read_on_clean_cells(font):
    templates = load_arabic_templates()
    wrong = [(ch, read_cell_arabic(centered_cell(ch, font), templates).letter) for ch in LETTERS]
    assert [w for w in wrong if w[0] != w[1]] == []


def test_fonts_outside_the_templates_are_mostly_read():
    templates = load_arabic_templates()
    reads = [(ch, read_cell_arabic(centered_cell(ch, font), templates).letter)
             for font in OTHER_FONTS for ch in LETTERS]
    assert np.mean([a == b for a, b in reads]) >= 0.9


def test_candidates_hold_the_same_body_letters_so_a_lost_dot_can_be_recovered():
    templates = load_arabic_templates()
    read = read_cell_arabic(centered_cell("ت"), templates)
    assert read.letter == "ت" and 0.0 < read.confidence <= 1.0
    assert [c[0] for c in read.candidates[:2]] == ["ت", "ث"]     # same body, one dot more
    assert read.candidates[0][1] > read.candidates[1][1]


def test_empty_cell_reads_unknown():
    assert read_cell_arabic(np.full((64, 64), 250, np.uint8), load_arabic_templates()).letter == "?"


@pytest.mark.parametrize("rot,tilt,font", [(0, 0, "arialbd.ttf"), (12, 20, "tahomabd.ttf"), (-8, 30, "timesbd.ttf")])
def test_synthetic_arabic_sheet_is_solved(rot, tilt, font):
    rows = arabic_rows()
    sheet, corners = render_sheet(rows, font=font, center=True)
    frame, _, _ = place_in_scene(sheet, corners, rot_deg=rot, tilt_deg=tilt, scale=1.0, seed=1)
    words = [normalize_word(w) for w in ARABIC_WORDS]
    layout, reads, results = solve_still(frame, words, load_arabic_templates())
    assert letters_of(reads) == rows
    status = {r.word: r.status for r in results}
    assert status.pop("فيل") == "missing"
    assert set(status.values()) == {"found"} and len(status) == 8


def test_read_grid_uses_the_arabic_reader_for_arabic_templates():
    rows = ["ابتث", "جحخد", "ذرزس", "شصضط"]
    sheet, corners = render_sheet(rows, cell_px=64, frame_px=8, decorations=False, center=True)
    x0, y0 = corners[0].astype(int)
    warp = sheet[y0:y0 + 256, x0:x0 + 256]
    from ar_wordsearch.grid_layout import make_layout
    layout = make_layout(corners, 4, 4)
    assert letters_of(read_grid(warp, layout, load_arabic_templates())) == rows


def test_status_bar_draws_arabic_words_from_glyph_images():
    results = [WordResult("كتاب", "found", ()), WordResult("فيل", "missing", ())]
    frame = np.zeros((360, 640, 3), np.uint8)
    top = draw_status_bar(frame, results, State.TRACK, 30.0, glyphs=load_arabic_templates().display)
    bar = frame[top:]
    fill = np.all(bar == np.uint8(color_for(0)), axis=2)          # the found word's chip
    assert fill.sum() > 150
    ys, xs = np.nonzero(fill)
    chip = bar[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    dark = (chip.max(axis=2) < 90).mean()                         # dark letters on the colored fill
    assert 0.03 < dark < 0.6


def test_app_solves_an_arabic_video_with_lang_ar(tmp_path):
    sheet, corners = render_sheet(arabic_rows(), center=True)
    writer = cv2.VideoWriter(str(tmp_path / "ar.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for i in range(60):
        move = max(0, i - 30)
        frame, _, _ = place_in_scene(sheet, corners, scale=1.0, rot_deg=4 + 0.4 * move, tilt_deg=10,
                                     offset=(1.2 * move, 0))
        writer.write(frame)
    writer.release()
    words = tmp_path / "words.txt"
    words.write_text("\n".join(["كتاب", "قلم", "مدرسة", "شمس", "بحر", "نجم", "ثلج", "ظرف", "فيل"]), encoding="utf-8")
    report = tmp_path / "report.json"
    code = main(["--source", str(tmp_path / "ar.avi"), "--words", str(words), "--lang", "ar",
                 "--no-display", "--report", str(report)])
    assert code == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["final_state"] == "TRACK"
    assert data["words"] == {normalize_word(w): ("missing" if w == "فيل" else "found")
                             for w in ["كتاب", "قلم", "مدرسة", "شمس", "بحر", "نجم", "ثلج", "ظرف", "فيل"]}


@pytest.mark.parametrize("letter", "تثجخذزشضظغفقن")
def test_dots_seen_through_a_webcam_are_counted(letter):
    """Tahoma Bold has small dots. In a 36 px webcam cell they come out much lighter than the
    letter body; they must still be found on the right side. (Dots that run into one blob may
    count as one; their amount of ink tells the letters apart.)"""
    cell = webcam_cell(centered_cell(letter, "tahomabd.ttf"), 36, 0.9)
    _, _, above, below = split_body_dots(cell)
    assert (above > 0, below > 0) == tuple(n > 0 for n in DOTS[letter])
    assert read_cell_arabic(cell, load_arabic_templates()).letter == letter


def test_a_speck_in_a_merged_pair_of_dots_is_not_a_third_dot():
    """Two dots of ت run into one light blob. Inside it a webcam leaves one dark core and, next to
    it, a dark speck of two pixels. A speck that small is no dot: the blob is a pair, not a pair
    plus a third dot (ث)."""
    cell = centered_cell("ت", "tahomabd.ttf")
    n, labels, stats, _ = cv2.connectedComponentsWithStats((cell < 128).astype(np.uint8), connectivity=8)
    body = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    dots = [i for i in range(1, n) if i != body]
    x0, y0 = stats[dots, 0].min(), stats[dots, 1].min()
    x1, y1 = (stats[dots, 0] + stats[dots, 2]).max(), (stats[dots, 1] + stats[dots, 3]).max()
    cell[np.isin(labels, dots)] = 250
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    cv2.ellipse(cell, (int(cx), int(cy)), (int(x1 - x0) // 2 + 1, int(y1 - y0) // 2 + 1), 0, 0, 360, 165, -1)
    cell[cy - 1:cy + 1, cx - 5:cx - 1] = 120                   # the core (8 px), just past the full ink level
    cell[cy, cx + 3:cx + 5] = 120                              # the speck (2 px)
    _, _, above, below = split_body_dots(cell)
    assert (above, below) == (2, 0)
    assert read_cell_arabic(cell, load_arabic_templates()).letter == "ت"


def test_wide_letter_reaching_over_its_cell_border_is_read():
    """Wide letters (ش ض س ص) fill almost the whole cell; on a bent sheet the grid warp is a few
    pixels off and the letter reaches into the next cell. It still belongs to its own cell."""
    image = np.full((64, 128), 250, np.uint8)
    image[:, :64] = centered_cell("ش", "tahomabd.ttf")
    image = np.roll(image, 6, axis=1)                         # shifted right: reaches into cell 2
    ink = np.nonzero((image < 128).any(axis=0))[0]
    assert 64 <= ink.max() < 70                                # the setup really crosses the border, a little
    first, second = extract_arabic(image, 1, 2)
    assert first is not None and second is None
    layout = make_layout(np.float32([[0, 0], [128, 0], [128, 64], [0, 64]]), 1, 2)
    assert letters_of(read_grid(image, layout, load_arabic_templates())) == ["ش?"]


def test_tahoma_sheet_seen_through_a_webcam_is_solved():
    """data/examples_more/ar_food (12x12, Tahoma Bold) held so that a cell is 40 px wide."""
    rows, words_file = more_example("ar_food")
    sheet, corners = render_sheet(rows, cell_px=90, frame_px=10, font="tahomabd.ttf", center=True)
    frame = webcam_view(sheet, corners, len(rows[0]), cell_px=40)
    words = load_words(words_file)
    layout, reads, results = solve_still(frame, words, load_arabic_templates())
    got = letters_of(reads)
    right = sum(a == b for g, r in zip(got, rows) for a, b in zip(g, r))
    assert right >= 0.95 * len(rows) * len(rows[0])
    status = {r.word: r.status for r in results}
    assert status.pop(words[-1]) == "missing"
    assert set(status.values()) == {"found"}
