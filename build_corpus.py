#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_corpus.py —— 把手工种子对话 + 热梗词典，扩写成带大量网络热梗的训练语料。

产物：
  data/corpus.txt     字符级小模型用的纯文本语料（"用户：...\\n助手：...\\n\\n"）
  data/sft.jsonl      LoRA 指令微调用的 messages 格式数据
  outputs/stats.json  热梗密度等统计

用法： python3 build_corpus.py [--seed 42]
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from stickers import STICKER_RE, load_catalog, match_stickers

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SYSTEM_PROMPT = (
    "你是一个说话自然、接地气的中文聊天助手。回复简短口语化，"
    "在合适的地方自然穿插网络热梗，不生硬堆砌。"
    "想活跃气氛时，可以在回复末尾加一个表情包占位符，格式为 [表情:名称]，"
    "名称只能从这些里选：笑死、无语、摸鱼、加油、晚安、震惊、委屈、吃瓜、点赞、栓Q、狗头、破防。"
    "每次最多一个，不加也可以。"
)

# 造语料时，大约多少比例的助手回复会带一个表情包占位符
STICKER_PROB = 0.45

# 通用“接话型”热梗：放在回复末尾几乎任何时候都不违和
GENERIC_TAILS = [
    "真的绝了。", "我直接破防。", "笑不活了。", "谁懂啊。", "家人们谁懂啊。",
    "主打一个真实。", "我真的会谢。", "太city了。", "绝绝子。", "一整个爱住。",
    "我哭死。", "泰裤辣。", "有被硬控到。", "尊嘟假嘟？", "我勒个豆。",
    "蚌埠住了。", "绷不住了。", "直接给我整不会了。", "属于是。", "也是没谁了。",
    "这波血赚。", "我人麻了。", "只能说遥遥领先。", "多少有点抽象了。",
]
PREFIXES = ["哈哈哈哈哈，", "笑死，", "不是，", "害，", "好家伙，", "我跟你讲，", "说真的，", "emmm，"]
TAGS = ["（狗头）", "（bushi）", "（doge）", "（手动狗头）", "（叉腰）", "（认真脸）", "（不是）", "🤣", "😭"]

END_PUNCT = "。！？!?~～…"


# ---------------------------------------------------------------- 读取
def load_seeds(path: Path):
    """解析 U:/A: 交替的种子对话，空行分块。"""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if b.strip()]
    dialogs = []
    for b in blocks:
        turns = []
        for line in b.splitlines():
            line = line.strip()
            if len(line) > 2 and line[1] in ":：" and line[0] in "UA":
                role = "user" if line[0] == "U" else "assistant"
                turns.append([role, line[2:].strip()])
        if not turns:
            continue
        # 允许对话以助手开头，但必须至少有一轮用户发言
        assert any(r == "user" for r, _ in turns), f"对话缺少用户发言：{blocks.index(b)}"
        dialogs.append(turns)
    return dialogs


def load_memes(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 改写动作
def split_end(text: str):
    i = len(text)
    while i > 0 and text[i - 1] in END_PUNCT:
        i -= 1
    return text[:i], text[i:]


def append_tail(turns, tail: str):
    new = [list(t) for t in turns]
    body, _ = split_end(new[-1][1])
    new[-1][1] = f"{body}，{tail}"
    return new


def prepend_prefix(turns, prefix: str):
    new = [list(t) for t in turns]
    for t in new:
        if t[0] == "assistant":
            t[1] = prefix + t[1]
            break
    return new


def append_tag(turns, tag: str):
    new = [list(t) for t in turns]
    new[-1][1] = new[-1][1] + tag
    return new


def add_stickers(dialogs, catalog, rng):
    """给一部分助手回复末尾贴上 [表情:名称]：名称按回复里的关键词挑，保证语义不跑偏。"""
    out, stat = [], Counter()
    for turns, source in dialogs:
        text = turns[-1][1]
        hits = match_stickers(text, catalog) if rng.random() < STICKER_PROB else []
        name = rng.choice(hits) if hits else None
        if name:
            new = [list(t) for t in turns]
            new[-1][1] = f"{text}[表情:{name}]"
            out.append((new, source + "+sticker"))
            stat[name] += 1
        else:
            out.append((turns, source))
    return out, stat


def key(turns):
    return tuple(tuple(t) for t in turns)


def augment(seeds, rng: random.Random):
    """每个种子生成 baseline + 多种热梗注入变体，去重返回。"""
    seen, result = set(), []

    def add(turns, source):
        k = key(turns)
        if k not in seen:
            seen.add(k)
            result.append((turns, source))

    for d in seeds:
        add(d, "seed")
        # 每条种子只抽少量变体，避免“同一句话重复几十遍”导致小模型死记硬背
        for tail in rng.sample(GENERIC_TAILS, 6):
            add(append_tail(d, tail), "augmented")
        for p in rng.sample(PREFIXES, 3):
            add(prepend_prefix(d, p), "augmented")
        for tg in rng.sample(TAGS, 3):
            add(append_tag(d, tg), "augmented")
        for _ in range(4):
            add(append_tag(prepend_prefix(d, rng.choice(PREFIXES)), rng.choice(TAGS)), "augmented")
            add(append_tag(append_tail(d, rng.choice(GENERIC_TAILS)), rng.choice(TAGS)), "augmented")
        # 从热梗词典里挑一句例句当尾巴（梗的覆盖面更广）
        for _ in range(2):
            add(append_tail(d, rng.choice(MEME_TAILS)), "augmented")
    return result


# ---------------------------------------------------------------- 统计
def count_keywords(texts, keywords):
    """长词优先、互不重叠地统计热梗出现次数。"""
    kws = sorted(set(keywords), key=len, reverse=True)
    hits = Counter()
    for text in texts:
        buf = text
        for kw in kws:
            c = buf.count(kw)
            if c:
                hits[kw] += c
                buf = buf.replace(kw, "\x00")
    return hits


def basic_stats(dialog_texts, hits):
    total_chars = sum(len(t) for t in dialog_texts)
    total_hits = sum(hits.values())
    with_meme = sum(1 for t in dialog_texts if any(k in t for k in hits))
    return {
        "dialogues": len(dialog_texts),
        "total_chars": total_chars,
        "avg_chars_per_dialogue": round(total_chars / max(1, len(dialog_texts)), 1),
        "meme_hits": total_hits,
        "meme_density_per_100_chars": round(total_hits / max(1, total_chars) * 100, 2),
        "avg_memes_per_dialogue": round(total_hits / max(1, len(dialog_texts)), 2),
        "dialogues_with_meme_pct": round(with_meme / max(1, len(dialog_texts)) * 100, 1),
    }


# ---------------------------------------------------------------- 输出
def to_text(turns) -> str:
    return "\n".join(("用户：" if r == "user" else "助手：") + t for r, t in turns)


def to_messages(turns):
    return [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": r, "content": t} for r, t in turns
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    seeds = load_seeds(DATA / "seed_dialogues.txt")
    memes = load_memes(DATA / "memes.json")

    global MEME_TAILS
    MEME_TAILS = [ex for m in memes for ex in m["examples"]]

    catalog = load_catalog()
    all_dialogs, sticker_stat = add_stickers(augment(seeds, rng), catalog, rng)
    seed_dialogs = [(d, "seed") for d in seeds]

    # ---- corpus.txt
    texts_all = [to_text(d) for d, _ in all_dialogs]
    (DATA / "corpus.txt").write_text("\n\n".join(texts_all) + "\n", encoding="utf-8")

    # ---- sft.jsonl（打乱顺序）
    order = list(range(len(all_dialogs)))
    rng.shuffle(order)
    with (DATA / "sft.jsonl").open("w", encoding="utf-8") as f:
        for i in order:
            d, src = all_dialogs[i]
            f.write(json.dumps({"messages": to_messages(d), "source": src}, ensure_ascii=False) + "\n")

    # ---- 统计
    meme_keywords = []
    for m in memes:
        meme_keywords.append(m["meme"])
        meme_keywords += [a for a in m.get("aliases", []) if len(a) >= 2]
    meme_keywords += [t.rstrip("。！？?") for t in GENERIC_TAILS]
    meme_keywords += [t for t in TAGS if t.startswith("（")]  # 狗头等也算玩梗标记
    extra = ["buff", "破防", "社死", "flag", "哈基米", "嘴替", "内耗", "拉满", "翻车", "吃灰"]
    meme_keywords += extra

    seed_texts = [to_text(d) for d, _ in seed_dialogs]
    hits_all = count_keywords(texts_all, meme_keywords)
    hits_seed = count_keywords(seed_texts, meme_keywords)

    sticker_tokens = sum(len(STICKER_RE.findall(t)) for t in texts_all)
    sticker_dialogs = sum(1 for t in texts_all if STICKER_RE.search(t))
    chars = Counter("".join(texts_all))
    stats = {
        "sticker_lexicon_size": len(catalog),
        "sticker_dialogues": sticker_dialogs,
        "sticker_dialogue_pct": round(sticker_dialogs / max(1, len(texts_all)) * 100, 1),
        "sticker_hits": sticker_tokens,
        "sticker_hits_per_dialogue": round(sticker_tokens / max(1, len(texts_all)), 2),
        "sticker_by_name": dict(sticker_stat.most_common()),
        "seed_dialogues": len(seeds),
        "total_dialogues": len(all_dialogs),
        "augmented_dialogues": sum(1 for _, s in all_dialogs if s == "augmented"),
        "vocab_chars": len(chars),
        "seed_only": basic_stats(seed_texts, hits_seed),
        "full_corpus": basic_stats(texts_all, hits_all),
        "meme_lexicon_size": len(memes),
        "top20_meme_hits": hits_all.most_common(20),
        "seed_system_prompt": SYSTEM_PROMPT,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in stats.items() if k != "top20_meme_hits"}, ensure_ascii=False, indent=2))
    print("Top20 热梗:", "，".join(f"{k}×{v}" for k, v in stats["top20_meme_hits"]))


if __name__ == "__main__":
    main()