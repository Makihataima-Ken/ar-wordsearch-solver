import pytest

from ar_wordsearch.features import HOLES, count_holes, rerank, shape_features
from ar_wordsearch.templates import crop_glyph, extract_glyph
from ar_wordsearch.types import CellRead
from tests.helpers import cell_image

FONTS = ["arial.ttf", "arialbd.ttf", "verdanab.ttf", "tahomabd.ttf", "consolab.ttf",
         "courbd.ttf", "timesbd.ttf", "calibrib.ttf", "segoeuib.ttf"]


def feats(ch, font="arialbd.ttf"):
    mask, box = extract_glyph(cell_image(ch, font))
    return shape_features(crop_glyph(mask, box), box)


def close_call(first, second, third="X"):
    """A read where `first` narrowly beats `second`."""
    return CellRead(first, 0.81, ((first, 0.81), (second, 0.80), (third, 0.68)))


@pytest.mark.parametrize("font", FONTS)
def test_hole_counts_for_every_font(font):
    expected = {"B": 2, "O": 1, "D": 1, "Q": 1, "A": 1, "P": 1, "R": 1, "C": 0, "I": 0, "L": 0, "U": 0, "V": 0}
    for ch, n in expected.items():
        mask, box = extract_glyph(cell_image(ch, font))
        assert count_holes(crop_glyph(mask, box)) == n, ch
        assert HOLES.get(ch, 0) == n


def test_shape_features_has_documented_keys():
    f = feats("L")
    assert set(f) >= {"holes", "aspect", "bottom_right_ink", "left_edge_straightness",
                      "bottom_width_ratio", "foot_ratio"}
    assert f["holes"] == 0 and f["aspect"] < 1


def test_rerank_q_over_o_from_spec_figure():
    got = rerank(CellRead("O", .81, (("O", .81), ("Q", .80), ("G", .68))), feats("Q"))
    assert got.letter == "Q" and got.confidence == pytest.approx(.81)
    assert [c[0] for c in got.candidates] == ["Q", "O", "G"]
    assert [c[1] for c in got.candidates] == sorted((c[1] for c in got.candidates), reverse=True)


def test_rerank_leaves_clear_reads_untouched():
    clear = CellRead("O", .95, (("O", .95), ("Q", .75), ("G", .68)))
    assert rerank(clear, feats("Q")) is clear


def test_rerank_never_introduces_new_letters():
    for true in "QODILUVEFGBPRCA":
        for a, b in (("O", "Q"), ("I", "L"), ("U", "V"), ("X", "K")):
            got = rerank(close_call(a, b), feats(true))
            assert {c[0] for c in got.candidates} == {a, b, "X"}
            assert got.letter in (a, b)


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize("pair", ["OQ", "OD", "IL", "UV", "EF", "UL", "CG", "TI"])
def test_rerank_settles_look_alike_pairs_both_ways(font, pair):
    a, b = pair
    for true, wrong in ((a, b), (b, a)):
        f = feats(true, font)
        assert rerank(close_call(wrong, true), f).letter == true, (font, true, "was read as", wrong)
        assert rerank(close_call(true, wrong), f).letter == true, (font, true, "must stay")


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize("pair", ["PF", "OG", "BD", "RH", "AH", "BE"])
def test_rerank_uses_a_seen_hole_but_not_a_missing_one(font, pair):
    more, fewer = pair                                   # `more` has more holes than `fewer`
    f_more, f_fewer = feats(more, font), feats(fewer, font)
    assert rerank(close_call(fewer, more), f_more).letter == more      # hole seen: corrected
    assert rerank(close_call(more, fewer), f_more).letter == more
    assert rerank(close_call(fewer, more), f_fewer).letter == fewer
    # the read says `more` but no hole is seen: holes fill in under blur, so the read is kept
    assert rerank(close_call(more, fewer), f_fewer).letter == more


def test_rerank_ignores_unknown_pairs_and_unknown_cells():
    read = close_call("K", "X")
    assert rerank(read, feats("K")) is read
    unknown = CellRead("?", 0.0, ())
    assert rerank(unknown, feats("K")) is unknown
