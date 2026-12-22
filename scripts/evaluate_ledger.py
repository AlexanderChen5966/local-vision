"""從圖到類別的整體評估：收據圖 → lv-extract → 分類 → 各類別總額，和答案比。

    uv run python scripts/evaluate_ledger.py [--samples samples_holdout] [--laya] [--tag 說明]

答案的類別：合成收據的品項都是 make_samples.py 的 14 項，直接查 item_categories.json 的 tune；
折扣（小計－合計）歸「其他」。每張比「各類別總額全對」，另外統計品項類別（照順序逐列比）。
--laya 用 lv-ledger --laya 的混合分類（要 uv run --extra laya）。結果寫在 runs/<時間>_ledger[_tag].jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lv.categorize import OTHER, Categorizer, load_spec  # noqa: E402
from lv.config import load_config  # noqa: E402
from lv.ledger import category_totals, ledger_rows  # noqa: E402
from lv.ollama import VisionClient  # noqa: E402
from lv.receipt import extract  # noqa: E402


def answer_totals(ans: dict, truth: dict, categories: list[str]) -> dict[str, int]:
    totals = dict.fromkeys(categories, 0)
    for i in ans["items"]:
        totals[truth[i["name"]]] += i["amount"]
    totals[OTHER] += ans["total"] - sum(i["amount"] for i in ans["items"])
    return totals


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default="samples_holdout")
    p.add_argument("--laya", action="store_true", help="混合分類：fit 過的 Laya route＝auto 就用，其餘交給視覺模型")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    cfg = load_config()["vision"]
    client = VisionClient(cfg)
    spec = load_spec()
    cats, truth = list(spec["categories"]), spec["tune"]
    categorizer = Categorizer(client, spec)
    if args.laya:
        from lv.laya_judge import build_hybrid
        categorizer, _ = build_hybrid(categorizer, spec)

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out_path = runs / f"{datetime.now():%Y%m%d-%H%M%S}_ledger{'_' + args.tag if args.tag else ''}.jsonl"
    perfect, n, item_ok, item_n, by_laya, classify_secs = 0, 0, 0, 0, 0, 0.0
    with out_path.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"type": "meta", "samples": args.samples, "laya": args.laya, **cfg},
                             ensure_ascii=False) + "\n")
        for path in sorted((ROOT / args.samples).glob("receipt_*.png")):
            ans = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["answer"]
            want = answer_totals(ans, truth, cats)
            r = extract(client, path)
            got, rows, warnings = None, [], []
            if r.receipt:
                t = time.monotonic()
                rows, warnings = ledger_rows(r.receipt, categorizer)
                classify_secs += time.monotonic() - t
                got = category_totals(rows, cats)
                by_laya += sum(x.source == "laya" for x in rows)
            item_rows = [x for x in rows if x.name != "折扣"]
            hits = sum(g.category == truth[a["name"]] for g, a in zip(item_rows, ans["items"]))
            item_ok, item_n = item_ok + hits, item_n + len(ans["items"])
            ok = got == want
            perfect, n = perfect + ok, n + 1
            bad = [f"{c} {got[c]}≠{want[c]}" for c in cats if got and got[c] != want[c]]
            print(f"{path.stem}  {'✓' if ok else '✗ ' + ('抽取失敗' if got is None else '、'.join(bad))}"
                  f"{'  ⚠ ' + '；'.join(warnings) if warnings else ''}", flush=True)
            out.write(json.dumps({"type": "sample", "name": path.stem, "got": got, "want": want, "ok": ok,
                                  "rows": [x.values() for x in rows], "warnings": warnings,
                                  "extract_seconds": r.seconds}, ensure_ascii=False) + "\n")
        out.write(json.dumps({"type": "summary", "perfect": perfect, "samples": n, "item_category": f"{item_ok}/{item_n}",
                              "by_laya": by_laya, "classify_seconds": round(classify_secs, 2)},
                             ensure_ascii=False) + "\n")
    print(f"\n各類別總額全對 {perfect}/{n} 張；品項類別 {item_ok}/{item_n}；分類共 {classify_secs:.1f}s"
          + (f"；Laya 直接判 {by_laya}/{item_n} 項" if args.laya else ""))
    print(f"紀錄：{out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
