#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_meme_density.py —— 统计任意“用户：/助手：”文本文件里的热梗密度。

  python3 eval_meme_density.py                       # 默认评估 outputs/sample_dialogues.txt
  python3 eval_meme_density.py --file data/corpus.txt
  python3 eval_meme_density.py --file xxx.txt --json outputs/eval_xxx.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from build_corpus import DATA, GENERIC_TAILS, TAGS, count_keywords, load_memes


def keyword_list():
    kws = []
    for m in load_memes(DATA / "memes.json"):
        kws.append(m["meme"])
        kws += [a for a in m.get("aliases", []) if len(a) >= 2]
    kws += [t.rstrip("。！？?") for t in GENERIC_TAILS]
    kws += [t for t in TAGS if t.startswith("（")]
    kws += ["buff", "破防", "社死", "flag", "哈基米", "嘴替", "内耗", "拉满", "翻车", "吃灰"]
    return sorted(set(kws), key=len, reverse=True)


def split_dialogues(text: str):
    blocks = [b.strip() for b in text.replace("\r\n", "\n").split("\n\n") if b.strip()]
    out = []
    for b in blocks:
        if "助手：" not in b:
            continue
        ans = b.split("助手：", 1)[1].strip()
        # 去掉渲染出来的表情包链接行，只统计回复本身的文字
        ans = "\n".join(l for l in ans.splitlines() if not l.startswith("[表情包:"))
        out.append(ans)
    return out


def evaluate(path: Path):
    answers = split_dialogues(path.read_text(encoding="utf-8"))
    kws = keyword_list()
    total_chars = sum(len(a) for a in answers)
    hits = count_keywords(answers, kws)
    total_hits = sum(hits.values())
    with_meme = 0
    for a in answers:
        buf = a
        hit = 0
        for k in kws:
            hit += buf.count(k)
            buf = buf.replace(k, "\x00")
        with_meme += hit > 0
    return {
        "file": str(path),
        "replies": len(answers),
        "total_chars": total_chars,
        "avg_chars_per_reply": round(total_chars / max(1, len(answers)), 1),
        "meme_hits": total_hits,
        "meme_density_per_100_chars": round(total_hits / max(1, total_chars) * 100, 2),
        "avg_memes_per_reply": round(total_hits / max(1, len(answers)), 2),
        "replies_with_meme_pct": round(with_meme / max(1, len(answers)) * 100, 1),
        "top10": hits.most_common(10),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(Path(__file__).resolve().parent / "outputs" / "sample_dialogues.txt"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    r = evaluate(Path(args.file))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()