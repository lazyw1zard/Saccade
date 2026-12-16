"""Codex adapter: small inspection budget and explicit local paths for follow-up tools."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from ..review import review


def main() -> int:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="saccade-codex", description="Смена движения, склейки и паузы в локальном видео.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, help="Сохранить scan.json и лист кадров в этот каталог")
    parser.add_argument("--k", type=int, default=8, help="Число событий, по умолчанию до 8")
    parser.add_argument("--uniform", type=int, default=4, help="Число равномерных проб, по умолчанию 4")
    parser.add_argument("--at", type=float, action="append", default=[], help="Дополнительная метка в секундах, повторяемая")
    parser.add_argument("--pairs", action="store_true", help="Добавить кадр перед каждым событием")
    parser.add_argument("--roi", type=float, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Область анализа и просмотра в долях кадра от левого верхнего угла")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Нет видеофайла {args.video}")
    try:
        result = review(str(args.video.resolve()), k=args.k, uniform=args.uniform, times=args.at,
                        roi=tuple(args.roi) if args.roi else None, pairs=args.pairs,
                        out_dir=args.out.resolve() if args.out else None)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.roi:
        print("Координаты событий указаны внутри выбранной области", *args.roi)
    print(result["summary"]["text"])
    if args.out:
        print(args.out.resolve() / "scan.json")
        if "sheet" in result:
            print(result["sheet"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
