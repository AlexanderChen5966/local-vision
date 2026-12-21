"""收據 → 結構化資料：用 JSON schema 限制模型的輸出格式，再用 pydantic 檢查內容。"""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from .ollama import VisionClient


class Item(BaseModel):
    name: str = Field(description="品名，照收據上的字；不含「x2」這種數量標記")
    quantity: int = Field(description="數量：品名後面「x2」的數字，沒寫就是 1（不是金額）")
    amount: int = Field(description="這一列右邊的金額（整數）")

    @field_validator("name")
    @classmethod
    def strip_quantity(cls, v: str) -> str:
        # 模型常把「x2」留在品名裡（提示詞改一條規則就壓不住另一條），固定的清理交給程式
        return QTY_RE.sub("", v).strip()


QTY_RE = re.compile(r"\s*[xX×＊*]\s*\d+\s*$")


class Receipt(BaseModel):
    store: str = Field(description="店名")
    date: str = Field(description="日期，照收據上印的原樣抄（例如 115/12/21、民國115年12月21日、2026/12/21），不要換算")
    items: list[Item] = Field(description="品項，照收據上的順序")
    total: int = Field(description="應付總金額（整數）")

    @field_validator("date")
    @classmethod
    def normalize_date(cls, v: str) -> str:
        return parse_date(v)  # 抄下來的日期由程式換成 YYYY-MM-DD；看不懂會丟 ValueError，變成驗證錯誤而重試


DATE_RE = re.compile(r"(\d{2,4})\s*[年/.\-]\s*(\d{1,2})\s*[月/.\-]\s*(\d{1,2})")


def parse_date(text: str) -> str:
    """收據上的日期 → YYYY-MM-DD。年份小於 1911 當成民國年（模型算術不可靠，換算交給程式）。"""
    m = DATE_RE.search(text)
    if not m:
        raise ValueError(f"看不懂的日期：{text}")
    y, mo, d = map(int, m.groups())
    return datetime.date(y + 1911 if y < 1911 else y, mo, d).isoformat()


SYSTEM = "你是收據資料登打員。只根據圖片上看得到的內容填欄位，看不清楚的不要猜。"
PROMPT = """把這張收據的內容填成 JSON。
- 日期照收據上印的原樣抄，不要換算。
- 品名後面的「x2」是數量：name 只寫品名，quantity 填 2；沒有「x」的品項 quantity 填 1。
- 品名裡的「3 顆」「12 入」是包裝規格，留在 name 裡，不是數量。
- 金額只填整數，不要貨幣符號和千分位逗號。
- total 是應付總金額（合計），不是小計、現金或找零。"""


@dataclass
class Extraction:
    receipt: Receipt | None
    raw: str                       # 模型最後一次的原始輸出
    errors: list[str] = field(default_factory=list)  # 每次驗證失敗的原因
    seconds: float = 0.0
    attempts: int = 0


def problems(receipt: Receipt) -> list[str]:
    """格式對了也可能內容矛盾：品項加總對不上總金額時提醒（不一定是錯，可能有折扣）。"""
    s = sum(i.amount for i in receipt.items)
    return [] if s == receipt.total else [f"品項加總 {s} ≠ 總金額 {receipt.total}"]


def extract(client: VisionClient, image: Path | str, retries: int = 1) -> Extraction:
    """抽取收據欄位；JSON 或驗證失敗時，把錯誤訊息告訴模型再試 retries 次。"""
    schema = Receipt.model_json_schema()
    out = Extraction(None, "")
    prompt = PROMPT
    for _ in range(retries + 1):
        reply = client.chat(prompt, [image], SYSTEM, schema)
        out.raw, out.seconds, out.attempts = reply.text, round(out.seconds + reply.seconds, 2), out.attempts + 1
        try:
            out.receipt = Receipt.model_validate(json.loads(reply.text))
            return out
        except (json.JSONDecodeError, ValidationError) as e:
            msg = str(e).splitlines()[0] if isinstance(e, json.JSONDecodeError) else \
                "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            out.errors.append(msg)
            prompt = f"{PROMPT}\n\n上一次的輸出有問題：{msg}\n請修正後重新輸出完整的 JSON。"
    return out
