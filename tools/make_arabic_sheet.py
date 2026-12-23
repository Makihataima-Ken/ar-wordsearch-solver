"""Write a printable Arabic word-search sheet and its word list to data/examples_essential/ar_example/.

Run:  uv run python -m tools.make_arabic_sheet
Then: python -m ar_wordsearch --source data/examples_essential/ar_example --words data/examples_essential/ar_example/words.txt
"""

from pathlib import Path

import cv2

from tests.synth import ARABIC_WORDS, arabic_rows, render_sheet

OUT = Path(__file__).parent.parent / "data" / "examples_essential" / "ar_example"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sheet, _ = render_sheet(arabic_rows(), cell_px=90, frame_px=10, decorations=False, center=True)
    cv2.imwrite(str(OUT / "sheet.png"), sheet)
    (OUT / "words.txt").write_text("\n".join(ARABIC_WORDS) + "\n", encoding="utf-8")
    print("wrote", OUT)
