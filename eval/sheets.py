"""Contact sheets (grids of timestamped keyframes) used to write the evaluation questions by hand.

  python -m eval.sheets tears_of_steel --step 2
"""
import argparse
import json

from PIL import Image, ImageDraw

from vqa import config

W, COLS, ROWS = 224, 6, 4


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video_id")
    p.add_argument("--step", type=int, default=2, help="seconds between frames on the sheet")
    args = p.parse_args()

    d = config.INDEX_DIR / args.video_id
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    ids = list(range(0, len(meta["frame_times"]), args.step))
    out = config.DATA_DIR / "sheets" / args.video_id
    out.mkdir(parents=True, exist_ok=True)
    per = COLS * ROWS
    for n, i0 in enumerate(range(0, len(ids), per)):
        chunk = ids[i0:i0 + per]
        first = Image.open(d / "frames" / f"{chunk[0]:05d}.jpg")
        h = round(first.height * W / first.width)
        sheet = Image.new("RGB", (COLS * W, ROWS * (h + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, f in enumerate(chunk):
            im = Image.open(d / "frames" / f"{f:05d}.jpg").resize((W, h))
            x, y = (j % COLS) * W, (j // COLS) * (h + 16)
            sheet.paste(im, (x, y + 16))
            t = int(meta["frame_times"][f])
            draw.text((x + 4, y + 2), f"{t}s ({t // 60}:{t % 60:02d})", fill="black")
        sheet.save(out / f"sheet_{n:02d}.jpg", quality=80)
    print(out)


if __name__ == "__main__":
    main()
