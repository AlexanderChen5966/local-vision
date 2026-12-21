"""角色辨識：用 JSON schema 限定只回系列與角色名，避免模型編細節或重複繞圈。

不給 choices 是開放式（自己說名字）；給 choices 是封閉式分類（只能從清單選，或「不在清單內」）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model

from .ollama import Reply, VisionClient

NOT_LISTED = "不在清單內"


class Character(BaseModel):
    series: Literal["寶可夢", "數碼寶貝", "其他", "不確定"] = Field(description="角色所屬的系列")
    character: str = Field(description="角色的繁體中文名字，只寫名字；認不出來填「不確定」")


SYSTEM = "你是看圖助理。用臺灣用語的繁體中文回答，只講圖片裡看得到的東西，不確定就說不確定。"
# 問法保持簡單：寫成一串填寫規則再配上 schema，巴達獸會變成「飛鼠獸」
PROMPT = "這是哪個角色？出自哪部作品？"


def identify(client: VisionClient, image: Path | str, choices: list[str] | None = None) -> tuple[Character, Reply]:
    """輸出不符合 schema 時丟 pydantic.ValidationError（JSON 被截斷也算）。"""
    model, prompt = Character, PROMPT
    if choices:
        options = (*choices, NOT_LISTED)
        # schema 只限制輸出，選項也要寫進提示詞，模型才知道有哪些可以選
        model = create_model("ListedCharacter", __base__=Character, character=(Literal[options], ...))
        prompt = f"{PROMPT}\n從這份清單選一個：{'、'.join(choices)}。\n都不是就選「{NOT_LISTED}」。"
    reply = client.chat(prompt, [image], SYSTEM, model.model_json_schema())
    return model.model_validate_json(reply.text), reply
