"""Entry point: python -m ar_wordsearch --source 0 --words words.txt"""

import argparse
import re
import sys


def frame_size(text: str) -> tuple[int, int]:
    """'1920x1080' -> (1920, 1080)."""
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", text)
    if not match or not all(int(v) > 0 for v in match.groups()):
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT such as 1920x1080, not {text!r}")
    return int(match[1]), int(match[2])


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ar_wordsearch", description="Real-time AR word search solver")
    p.add_argument("--source", default="0", help="camera index, video file or image folder")
    p.add_argument("--words", required=True, action="append",
                   help="text file with one word per line, or a folder of them (its *.txt files and every "
                        "words.txt below it); may be given more than once. Keys [ and ] switch the list")
    p.add_argument("--lang", choices=["auto", "en", "ar"], default="auto",
                   help="alphabet printed on the sheet: en = A-Z, ar = the 28 Arabic letters, auto = from the "
                        "letters of the word list (default). Key l switches it")
    p.add_argument("--free-path", action="store_true",
                   help="words may bend at every letter (8 neighbors, no cell twice); key n shows the next path, "
                        "key f switches the mode")
    p.add_argument("--mirror", action="store_true", help="camera delivers a mirrored image: flip it first")
    p.add_argument("--exposure", type=float, default=None,
                   help="fixed camera exposure instead of automatic (driver units; on Windows usually "
                        "log2 seconds: -6 = 1/64 s). A short exposure avoids motion blur in a dim room")
    p.add_argument("--gain", type=float, default=None,
                   help="fixed camera gain (driver units); raise it together with a short --exposure")
    p.add_argument("--camera-size", type=frame_size, default=None, metavar="WxH",
                   help="ask the camera for this frame size instead of 1280x720, e.g. 1920x1080: more "
                        "pixels per letter read better (small cells, sheet far away), at some cost in speed")
    p.add_argument("--debug", action="store_true", help="start with debug views on")
    p.add_argument("--report", metavar="PATH", help="write timing report (JSON) at exit")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    return p.parse_args(argv)


def main(argv=None) -> int:
    from .app import run
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
