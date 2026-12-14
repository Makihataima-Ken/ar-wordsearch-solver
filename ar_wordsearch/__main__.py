"""Entry point: python -m ar_wordsearch --source 0 --words words.txt"""

import argparse
import sys


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ar_wordsearch", description="Real-time AR word search solver")
    p.add_argument("--source", default="0", help="camera index, video file or image folder")
    p.add_argument("--words", required=True, help="text file with one word per line")
    p.add_argument("--lang", choices=["en", "ar"], default="en",
                   help="alphabet printed on the sheet: en = A-Z, ar = the 28 Arabic letters")
    p.add_argument("--free-path", action="store_true",
                   help="words may bend at every letter (8 neighbors, no cell twice); key n shows the next path")
    p.add_argument("--mirror", action="store_true", help="camera delivers a mirrored image: flip it first")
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
