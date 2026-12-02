"""Command-line entry point.

    uv run cropbot diagnose leaf1.jpg leaf2.jpg leaf3.jpg
    uv run cropbot recommend            # uses (simulated) sensor values for now
    uv run cropbot ask "your question"
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="cropbot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("diagnose", help="confirm a leaf disease from several photos")
    d.add_argument("images", nargs="+")
    d.add_argument("--min-conf", type=float, default=0.90)
    d.add_argument("--min-agree", type=int, default=3)

    r = sub.add_parser("recommend", help="recommend a crop from sensor readings")
    r.add_argument("--port", help="serial port of the ESP32 (omit to use simulated values)")

    a = sub.add_parser("ask", help="ask the grounded chat assistant")
    a.add_argument("question", nargs="+")

    args = ap.parse_args()

    if args.cmd == "diagnose":
        from PIL import Image

        from cropbot.vision.classifier import confirm, load_model

        model, classes = load_model()
        images = [Image.open(p) for p in args.images]
        res = confirm(model, classes, images, args.min_conf, args.min_agree)
        print(f"{res.status}: {res.label}  confidence={res.confidence:.2f}  {res.message}")

    elif args.cmd == "recommend":
        from cropbot.recommendation.recommend import recommend
        from cropbot.sensors.reader import SensorReader

        reader = SensorReader(args.port)
        readings = reader.read()
        if reader.simulated:
            print("WARNING: simulated sensor values, not real data.")
        print(recommend(readings))

    elif args.cmd == "ask":
        from cropbot.chat.assistant import ask

        print(ask(" ".join(args.question)))


if __name__ == "__main__":
    main()
