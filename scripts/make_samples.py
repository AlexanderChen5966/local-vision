"""產生合成收據圖＋正確答案，給 evaluate.py 量欄位正確率。

    uv run python scripts/make_samples.py [--n 12] [--seed 1]

輸出 samples/receipt_XX.png 與 receipt_XX.json（答案）。店名、品項都是虛構的，圖上印「測試樣本」。
每張隨機變化：日期格式（西元／斜線／民國）、品項數、有沒有折扣、傾斜、模糊、JPEG 壓縮、拍照背景。
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
# （字型檔, 第幾套）：Songti.ttc 預設的第一套是簡體的 Songti SC Black，缺「測、據、鮮」等繁體字，要指定 TC 那套
FONTS = [("/System/Library/Fonts/STHeiti Light.ttc", 0), ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
         ("/System/Library/Fonts/Supplemental/Songti.ttc", 7)]
STORES = ["晴天便利商店 東湖店", "小島咖啡", "老街麵包坊", "藍鯨文具行", "好日子超市 民生店", "山丘早餐屋"]
ITEMS = [("鮮奶茶", 55), ("美式咖啡", 60), ("火腿蛋吐司", 45), ("原子筆", 25), ("筆記本", 80),
         ("洗碗精", 99), ("衛生紙 12 入", 189), ("蘋果 3 顆", 120), ("巧克力餅乾", 39), ("礦泉水", 20),
         ("可頌", 42), ("便當", 95), ("雞蛋 10 入", 75), ("膠帶", 30)]


def date_text(d: datetime.date, style: int) -> str:
    return [f"{d:%Y-%m-%d}", f"{d:%Y/%m/%d}", f"{d.year - 1911}/{d:%m/%d}",
            f"民國{d.year - 1911}年{d.month}月{d.day}日"][style]


def make(rng: random.Random, idx: int) -> tuple[Image.Image, dict, dict]:
    font_path, face = rng.choice(FONTS)
    f = ImageFont.truetype(font_path, 26, index=face)
    big = ImageFont.truetype(font_path, 34, index=face)
    small = ImageFont.truetype(font_path, 20, index=face)
    store = rng.choice(STORES)
    d = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(355))
    dstyle = rng.randrange(4)
    items = []
    for name, price in rng.sample(ITEMS, rng.randint(2, 6)):
        q = rng.choice([1, 1, 1, 2, 3])
        items.append({"name": name, "quantity": q, "amount": price * q})
    subtotal = sum(i["amount"] for i in items)
    discount = rng.choice([0, 0, 0, 10, 20])
    total = subtotal - discount

    lines = [(big, store, "c"), (small, f"統一編號 {rng.randrange(10**7, 10**8)}", "c"),
             (f, f"日期：{date_text(d, dstyle)}  {rng.randrange(8, 22):02d}:{rng.randrange(60):02d}", "l"),
             (f, "-" * 30, "l")]
    for i in items:
        lines.append((f, (f"{i['name']} x{i['quantity']}" if i["quantity"] > 1 else i["name"], f"{i['amount']:,}"), "lr"))
    lines.append((f, "-" * 30, "l"))
    if discount:
        lines += [(f, ("小計", f"{subtotal:,}"), "lr"), (f, ("折扣", f"-{discount}"), "lr")]
    paid = total + rng.choice([0, 0, 5, 50, 100])
    lines += [(big, ("合計", f"${total:,}"), "lr"), (f, ("現金", f"{paid:,}"), "lr"), (f, ("找零", f"{paid - total:,}"), "lr"),
              (small, "※ 測試樣本，非真實收據", "c")]

    W, pad = 460, 24
    H = pad * 2 + sum(int(font.size * 1.5) for font, _, _ in lines)
    img = Image.new("RGB", (W, H), (250, 250, 246))
    dr = ImageDraw.Draw(img)
    y = pad
    for font, text, align in lines:
        if align == "c":
            w = dr.textlength(text, font=font)
            dr.text(((W - w) / 2, y), text, font=font, fill=(20, 20, 20))
        elif align == "l":
            dr.text((pad, y), text, font=font, fill=(20, 20, 20))
        else:
            left, right = text
            dr.text((pad, y), left, font=font, fill=(20, 20, 20))
            dr.text((W - pad - dr.textlength(right, font=font), y), right, font=font, fill=(20, 20, 20))
        y += int(font.size * 1.5)

    # 變化：拍照背景＋傾斜、模糊、JPEG 壓縮
    fx = []
    if rng.random() < 0.5:
        angle = rng.uniform(-6, 6)
        bg = Image.new("RGB", (W + 160, H + 160), rng.choice([(120, 100, 80), (60, 70, 80), (200, 200, 205)]))
        rot = img.rotate(angle, expand=True, fillcolor=bg.getpixel((0, 0)))
        bg.paste(rot, ((bg.width - rot.width) // 2, (bg.height - rot.height) // 2))
        img = bg
        fx.append(f"拍照背景、傾斜 {angle:.1f}°")
    if rng.random() < 0.4:
        r = rng.uniform(0.6, 1.2)
        img = img.filter(ImageFilter.GaussianBlur(r))
        fx.append(f"模糊 {r:.1f}")
    if rng.random() < 0.4:
        q = rng.randint(25, 45)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        fx.append(f"JPEG 品質 {q}")

    answer = {"store": store, "date": d.isoformat(), "items": items, "total": total}
    meta = {"font": Path(font_path).stem, "date_style": ["西元-", "西元/", "民國/", "民國年月日"][dstyle],
            "discount": discount, "effects": fx}
    return img, answer, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="samples", help="輸出資料夾（驗證組用 samples_holdout）")
    args = p.parse_args()
    rng = random.Random(args.seed)
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    for i in range(1, args.n + 1):
        img, answer, meta = make(rng, i)
        img.save(out / f"receipt_{i:02d}.png")
        (out / f"receipt_{i:02d}.json").write_text(
            json.dumps({"answer": answer, "meta": meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"receipt_{i:02d}：{meta['date_style']}、{len(answer['items'])} 項、"
              f"{'折扣 ' + str(meta['discount']) if meta['discount'] else '無折扣'}、{'、'.join(meta['effects']) or '無變化'}")


if __name__ == "__main__":
    main()
