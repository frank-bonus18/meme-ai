#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stickers.py —— 表情包目录 + 占位符渲染。

约定：模型只输出一个很短的占位符，例如 `[表情:笑死]`（不需要、也不应该让模型生成图片）；
由这里的代码把占位符换成真正的图片链接。表情包目录见 data/stickers.json。

  from stickers import split_stickers, to_markdown
  clean, items = split_stickers("笑死我了[表情:笑死]")   # → ("笑死我了", [{...url...}])
  to_markdown("笑死我了[表情:笑死]")                      # → "笑死我了\\n![笑死](https://...)"
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG_PATH = ROOT / "data" / "stickers.json"
STICKER_RE = re.compile(r"\[表情[:：]\s*([^\[\]\n]{1,6})\s*\]")


def load_catalog(path=CATALOG_PATH):
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return {it["name"]: it for it in items}


def find_sticker(text, catalog=None):
    """按关键词给一段回复挑一个最贴合的表情包名字（造语料时用），没有合适的返回 None。"""
    catalog = catalog or load_catalog()
    for name, it in catalog.items():
        for kw in it["keywords"]:
            if kw in text:
                return name
    return None


def match_stickers(text, catalog=None):
    """返回所有关键词命中的表情包名字（造语料时在命中的里面随机挑，避免某个梗一家独大）。"""
    catalog = catalog or load_catalog()
    return [name for name, it in catalog.items() if any(kw in text for kw in it["keywords"])]


def split_stickers(text, catalog=None):
    """把 '哈哈哈哈[表情:笑死]' 拆成 ('哈哈哈哈', [sticker_dict, ...])。未知名字只删占位符。"""
    catalog = catalog or load_catalog()
    names = []

    def _sub(m):
        n = m.group(1).strip()
        if n in catalog:
            names.append(n)
        return ""

    clean = STICKER_RE.sub(_sub, text).strip()
    return clean, [catalog[n] for n in names]


def to_markdown(text, catalog=None):
    """替换成聊天客户端可直接显示的 Markdown 图片，方便在支持 Markdown 的地方预览。"""
    catalog = catalog or load_catalog()

    def _sub(m):
        it = catalog.get(m.group(1).strip())
        return f"\n![{it['name']}]({it['url']})" if it else ""

    return STICKER_RE.sub(_sub, text).strip()