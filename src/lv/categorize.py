"""收據品項分類：輸入品名文字，回答 5 類之一。

rule：關鍵字對照表（基準），沒命中歸「其他」。關鍵字只從調整組 14 個品名取，不看驗證組。
llm ：Ollama 模型＋JSON schema 的 enum 限定類別；類別定義與邊界規則讀自 item_categories.json。
      信心＝類別值第一個 token 的機率（Ollama logprobs；五類的第一個字都不同，取第一個 token 就分得開）。
      這是套用 schema 限制之前的機率，可能有一點分給不合格式的 token，只當相對參考。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, create_model

from .config import ROOT
from .ollama import Reply, VisionClient

ANSWERS_PATH = ROOT / "item_categories.json"
OTHER = "其他"

# 依序比對，先命中先用
KEYWORDS: list[tuple[str, str]] = [
    ("奶茶", "餐飲"), ("咖啡", "餐飲"), ("吐司", "餐飲"), ("可頌", "餐飲"), ("便當", "餐飲"),
    ("蘋果", "食品雜貨"), ("餅乾", "食品雜貨"), ("礦泉水", "食品雜貨"), ("雞蛋", "食品雜貨"),
    ("洗碗精", "日用品"), ("衛生紙", "日用品"),
    ("筆記本", "文具"), ("筆", "文具"), ("膠帶", "文具"),
]


def load_spec(path: Path | str = ANSWERS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classify_rule(name: str) -> str:
    return next((cat for kw, cat in KEYWORDS if kw in name), OTHER)


class Categorizer:
    """用 LLM 分類；模型由 client 決定（視覺模型只給文字也能用）。"""

    def __init__(self, client: VisionClient, spec: dict):
        self.client = client
        self.name = client.model  # 記帳 CSV 的「判斷來源」
        cats = tuple(spec["categories"])
        self.model: type[BaseModel] = create_model("ItemCategory", category=(Literal[cats], ...))
        self.system = ("你是記帳助理，替收據上的品項分類。用臺灣用語的繁體中文理解品名。\n類別：\n"
                       + "\n".join(f"- {c}：{d}" for c, d in spec["categories"].items())
                       + "\n邊界規則：\n" + "\n".join(f"- {r}" for r in spec["rules"]))

    def classify(self, name: str) -> tuple[str, float | None, Reply]:
        """回傳（類別, 信心, 原始回覆）。輸出不符合 schema 時丟 pydantic.ValidationError。"""
        reply = self.client.chat(f"品項：{name}\n屬於哪一類？", [], self.system, self.model.model_json_schema(),
                                 logprobs=True)
        category = self.model.model_validate_json(reply.text).category
        return category, confidence(reply, category), reply


def confidence(reply: Reply, value: str) -> float | None:
    """找出輸出裡 value 開頭那個字落在哪個 token，回傳該 token 的機率。"""
    if not reply.logprobs:
        return None
    start = "".join(t["token"] for t in reply.logprobs).find(f'"{value}"') + 1
    if start <= 0:
        return None
    pos = 0
    for t in reply.logprobs:
        pos += len(t["token"])
        if pos > start:
            return round(math.exp(t["logprob"]), 3)
    return None
