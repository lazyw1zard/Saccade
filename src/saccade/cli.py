"""saccade <video> [--k 18] [--out folder]: the moments to look at, and a sheet of them."""

from __future__ import annotations

import argparse
import sys

from .scan import scan


def main() -> int:
    parser = argparse.ArgumentParser(prog="saccade", description="Куда смотреть в видео: дешёвый проход по всем кадрам.")
    parser.add_argument("video")
    parser.add_argument("--k", type=int, default=18, help="бюджет: сколько моментов отдать на взгляд")
    parser.add_argument("--out", help="папка для scan.json и sheet.png")
    args = parser.parse_args()
    result = scan(args.video, k=args.k, out_dir=args.out)
    print(f"{result['frames']} кадров, {result['seconds']} с, {result['fps']} к/с")
    for moment in result["moments"]:
        print(f"{moment['t']:8.2f} с  {moment['kind']:5s}  сила {moment['surprise']:5.1f}  "
              f"где {moment['where']}  площадь {moment['area']}")
    if "sheet" in result:
        print(f"лист: {result['sheet']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
