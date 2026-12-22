"""用 characters.json 的答案量角色辨識正確率，同一張圖用三種問法比較。

    uv run python scripts/evaluate_characters.py [--modes open closed absent] [--model ...] [--tag 說明]

open    開放式：不給清單，自己說名字
closed  封閉式：從清單選（清單＝答案檔的所有角色＋「不在清單內」）
absent  清單拿掉正確答案，應該回「不在清單內」（測會不會硬選）
two_stage 先分系列再分角色：第一次開放式問（只取系列），第二次清單只放同系列的角色
清單順序每張圖用固定種子打亂。結果寫在 runs/<時間>_characters[_tag].jsonl。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lv.config import load_config  # noqa: E402
from lv.identify import NOT_LISTED, identify  # noqa: E402
from lv.ollama import VisionClient  # noqa: E402

MODES = {"open": "開放式", "closed": "封閉式", "absent": "答案不在清單", "two_stage": "先分系列"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=MODES, default=["open", "closed", "absent"])
    p.add_argument("--answers", default="characters.json")
    p.add_argument("--images", default="images")
    p.add_argument("--model")
    p.add_argument("--seed", type=int, default=1, help="打亂清單順序的種子")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    cfg = load_config()["vision"]
    if args.model:
        cfg["model"] = args.model
    client = VisionClient(cfg)
    answers = json.loads((ROOT / args.answers).read_text(encoding="utf-8"))
    missing = [f for f in answers if not (ROOT / args.images / f).exists()]
    if missing:
        sys.exit(f"找不到圖片：{'、'.join(missing)}（圖片不進 git，要自己放到 {args.images}/）")
    names = sorted({a["character"] for a in answers.values()})
    series_of = {a["character"]: a["series"] for a in answers.values()}

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out_path = runs / f"{datetime.now():%Y%m%d-%H%M%S}_characters{'_' + args.tag if args.tag else ''}.jsonl"
    ok = {m: {"series": 0, "character": 0} for m in args.modes}
    with out_path.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"type": "meta", "seed": args.seed, "modes": args.modes, **cfg}, ensure_ascii=False) + "\n")
        for file, ans in answers.items():
            print(f"{file}  答案：{ans['character']}", flush=True)
            for m in args.modes:  # 同一張圖連續問，Ollama 可重用圖片的計算結果
                choices, stage1 = None, None
                want = NOT_LISTED if m == "absent" else ans["character"]
                got, seconds, error = None, None, None
                try:
                    if m == "two_stage":
                        c1, r1 = identify(client, ROOT / args.images / file)
                        stage1 = c1.model_dump()
                        # 系列認不出來（其他／不確定）就退回完整清單
                        choices = [n for n in names if series_of[n] == c1.series] or list(names)
                    elif m != "open":
                        choices = [n for n in names if m == "closed" or n != ans["character"]]
                    if choices:
                        random.Random(f"{args.seed}-{file}").shuffle(choices)
                    c, reply = identify(client, ROOT / args.images / file, choices)
                    got, seconds = c.model_dump(), reply.seconds
                    if stage1:
                        got["series"] = stage1["series"]  # 系列以第一次為準
                        seconds = round(r1.seconds + reply.seconds, 2)
                except ValidationError as e:
                    error = str(e)
                right = bool(got) and got["character"].strip() == want
                ok[m]["character"] += right
                ok[m]["series"] += bool(got) and got["series"] == ans["series"]
                print(f"  {'✓' if right else '✗'} {MODES[m]}：{got['series'] + '／' + got['character'] if got else '輸出格式錯誤'}"
                      f"{f'（{seconds}s）' if seconds is not None else ''}", flush=True)
                out.write(json.dumps({"type": "sample", "file": file, "mode": m, "choices": choices, "stage1": stage1,
                                      "got": got, "want": want,
                                      "series": ans["series"], "ok": right, "seconds": seconds, "error": error},
                                     ensure_ascii=False) + "\n")
        out.write(json.dumps({"type": "summary", "samples": len(answers), "ok": ok}, ensure_ascii=False) + "\n")
    print()
    for m, k in ok.items():
        print(f"{MODES[m]}：角色 {k['character']}/{len(answers)}、系列 {k['series']}/{len(answers)}")
    print(f"紀錄：{out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
