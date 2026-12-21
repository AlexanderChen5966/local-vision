"""指令：
    lv-describe <圖片> [--prompt 問題]     描述圖片（或回答關於圖片的問題）
    lv-extract  <圖片> [<圖片> ...]         收據 → JSON
    lv-identify <圖片> [<圖片> ...] [--choices 甲,乙]   角色辨識 → JSON（給清單就只能從裡面選）
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .ollama import VisionClient

DESCRIBE_SYSTEM = "你是看圖助理。用臺灣用語的繁體中文回答，只講圖片裡看得到的東西，不確定就說不確定。"


def _client(args) -> VisionClient:
    cfg = load_config(args.config) if args.config else load_config()
    if args.model:
        cfg["vision"]["model"] = args.model
    return VisionClient(cfg["vision"])


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", help="覆寫 config 的視覺模型")
    p.add_argument("--config", help="設定檔路徑（預設是專案的 config.yaml）")


def describe_main() -> None:
    p = argparse.ArgumentParser(description="描述圖片")
    p.add_argument("image")
    p.add_argument("--prompt", default="描述這張圖片：有什麼東西、文字寫什麼、大概是什麼場合。")
    _common(p)
    args = p.parse_args()
    reply = _client(args).chat(args.prompt, [args.image], DESCRIBE_SYSTEM)
    print(reply.text.strip())
    print(f"\n（{reply.seconds}s，輸入 {reply.prompt_tokens} token、輸出 {reply.output_tokens} token）",
          file=sys.stderr)


def extract_main() -> None:
    from .receipt import extract, problems
    p = argparse.ArgumentParser(description="收據 → JSON")
    p.add_argument("images", nargs="+")
    _common(p)
    args = p.parse_args()
    client = _client(args)
    for path in args.images:
        r = extract(client, path)
        print(f"== {path}（{r.seconds}s，試了 {r.attempts} 次）", file=sys.stderr)
        if r.receipt is None:
            print(f"失敗：{r.errors[-1]}\n原始輸出：{r.raw}", file=sys.stderr)
            continue
        print(json.dumps(r.receipt.model_dump(), ensure_ascii=False, indent=2))
        for w in problems(r.receipt):
            print(f"⚠ {w}", file=sys.stderr)


def identify_main() -> None:
    from pydantic import ValidationError

    from .identify import identify
    p = argparse.ArgumentParser(description="角色辨識 → JSON")
    p.add_argument("images", nargs="+")
    p.add_argument("--choices", help="角色清單，用逗號分隔；有給就只能從裡面選（或「不在清單內」）")
    _common(p)
    args = p.parse_args()
    client = _client(args)
    choices = [c.strip() for c in args.choices.split(",") if c.strip()] if args.choices else None
    for path in args.images:
        try:
            c, reply = identify(client, path, choices)
        except ValidationError as e:
            print(f"== {path}\n失敗：{e}", file=sys.stderr)
            continue
        print(f"== {path}（{reply.seconds}s，輸出 {reply.output_tokens} token）", file=sys.stderr)
        print(json.dumps(c.model_dump(), ensure_ascii=False))
