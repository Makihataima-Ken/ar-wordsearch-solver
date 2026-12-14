"""Write a printable free-path word-search sheet and its word list to data/examples_path/.

Run:  uv run python -m tools.make_path_sheet
Then: python -m ar_wordsearch --source data/examples_path --words data/examples_path/words.txt --free-path
"""

from pathlib import Path

import cv2

from tests.synth import BENT_WORDS, bent_rows, render_sheet

OUT = Path(__file__).parent.parent / "data" / "examples_path"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sheet, _ = render_sheet(bent_rows(), cell_px=90, frame_px=10, decorations=False)
    cv2.imwrite(str(OUT / "sheet_path.png"), sheet)
    (OUT / "words.txt").write_text("\n".join(BENT_WORDS) + "\n", encoding="utf-8")
    print("wrote", OUT)
