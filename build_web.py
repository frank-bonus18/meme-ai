#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_web.py —— 把语料 + 表情包目录打进单页网页（web/template.html → web/index.html），
同一份产物同时给 GitHub Pages（docs/）和安卓 App（android-app/assets/www/）用。

  python3 build_web.py
"""
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WEB = ROOT / "web"
DOCS = ROOT / "docs"
ANDROID_WWW = ROOT / "android-app" / "assets" / "www"

# 界面版本号：改了 template.html 就 +1，App 靠它判断要不要热更新
UI_VERSION = 5


def parse_corpus(text: str):
    dialogs = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        users, answer = [], None
        for line in block.splitlines():
            if line.startswith("用户："):
                users.append(line[3:].strip())
            elif line.startswith("助手："):
                answer = line[3:].strip()
        if users and answer:
            dialogs.append([" ".join(users), answer])
    return dialogs


def main():
    dialogs = parse_corpus((DATA / "corpus.txt").read_text(encoding="utf-8"))
    stickers = json.loads((DATA / "stickers.json").read_text(encoding="utf-8"))
    sticker_brief = [{"name": s["name"], "id": s["id"], "desc": s["desc"]} for s in stickers]

    payload = {"stickers": sticker_brief, "dialogs": dialogs}
    data_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    tpl = (WEB / "template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__MEME_AI_DATA__*/null", data_js)

    (WEB / "index.html").write_text(html, encoding="utf-8")

    # docs/ 和 android assets 都放一份完全一样的产物 + 表情包图片
    for target in (DOCS, ANDROID_WWW):
        target.mkdir(parents=True, exist_ok=True)
        (target / "index.html").write_text(html, encoding="utf-8")
        (target / "stickers").mkdir(exist_ok=True)
        for s in stickers:
            shutil.copyfile(ROOT / s["file"], target / "stickers" / f"{s['id']}.jpg")
    # 热更新清单：Pages 上的 /ui.json，App 启动时对比 version，大了就拉 files 里的文件
    manifest = {"version": UI_VERSION, "files": ["index.html"]}
    (DOCS / "ui.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (ANDROID_WWW / "ui.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    # 安卓 App 用：系统提示词单独落一个文件，MainActivity 读出来传给 native（和训练时一字不差）
    with (DATA / "sft.jsonl").open(encoding="utf-8") as f:
        sys_prompt = json.loads(f.readline())["messages"][0]["content"]
    (ANDROID_WWW / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")

    print(f"dialogs={len(dialogs)} stickers={len(stickers)} html={len(html)/1024:.0f}KB")


if __name__ == "__main__":
    main()