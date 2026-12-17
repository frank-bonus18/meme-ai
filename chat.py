#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chat.py —— 加载 train_tiny_gpt.py 训出来的 checkpoint，和它聊天 / 批量生成样例。

  python3 chat.py                    # 进入交互对话
  python3 chat.py --demo 12          # 用 12 条没见过的提问批量生成，写 outputs/sample_dialogues.txt
  python3 chat.py --demo 12 --temp 0.6 --top_k 20
"""
import argparse
import json
from pathlib import Path

import torch

from stickers import load_catalog, split_stickers
from train_tiny_gpt import TinyGPT

CATALOG = load_catalog()

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

# 没出现在种子语料里的提问，用来测泛化而不是背答案
DEMO_PROMPTS = [
    "今天被老师点名回答问题，我完全不会",
    "明天要早起赶高铁，但我现在睡不着",
    "我刚做完一份PPT，改了十版",
    "朋友借了我的钱半年没还",
    "今天试了一家新开的火锅店",
    "我又胖了三斤",
    "面试官问我有什么缺点",
    "室友半夜打游戏太吵了",
    "今天工资到账了",
    "冬天起床太难了",
    "周末去哪玩比较好",
    "我昨天把手机掉进水里了",
]


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyGPT(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["stoi"], ckpt["itos"]


@torch.no_grad()
def generate(model, stoi, itos, prompt, max_new_tokens=90, temperature=0.8, top_k=40, greedy=False, seed=None):
    ids = [stoi.get(c, 0) for c in prompt]
    block = model.cfg["block_size"]
    ids = ids[-(block - 1):]
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    out = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-block:]], dtype=torch.long)
        logits, _ = model(x)
        logits = logits[0, -1] / max(temperature, 1e-5)
        if greedy:
            nxt = int(torch.argmax(logits))
        else:
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g))
        ch = itos[nxt]
        if ch == "\n":                       # 一轮回复结束
            break
        out.append(ch)
        text = "".join(out)
        if "用户：" in text:                 # 模型想自己开启下一轮，截断
            out = list(text[: text.index("用户：")])
            break
        ids.append(nxt)
    return "".join(out).strip()


def reply(model, stoi, itos, question, **kw):
    prompt = f"用户：{question.strip()}\n助手："
    return generate(model, stoi, itos, prompt, **kw).strip()


def show(question, raw_answer):
    """把 [表情:名称] 占位符换成真正的表情包链接，返回可直接写进文件的文本块。"""
    clean, items = split_stickers(raw_answer, CATALOG)
    block = f"用户：{question}\n助手：{clean}"
    for it in items:
        block += f"\n[表情包:{it['name']}] {it['url']}"
    return block, clean, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "tiny_gpt.pt"))
    ap.add_argument("--demo", type=int, default=0, help="批量生成 N 条样例")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, stoi, itos = load_model(args.ckpt)
    gen_kw = dict(temperature=args.temp, top_k=args.top_k)

    if args.demo:
        prompts = DEMO_PROMPTS[: args.demo]
        lines = []
        for i, q in enumerate(prompts):
            a = reply(model, stoi, itos, q, seed=args.seed + i, **gen_kw)
            block, _, _ = show(q, a)
            lines.append(block)
            print(block + "\n")
        (OUT / "sample_dialogues.txt").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        print(f"已写入 {OUT / 'sample_dialogues.txt'}")
        return

    print("小模型已加载（输入 exit 退出）")
    while True:
        try:
            q = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"exit", "quit", "退出"}:
            break
        if not q:
            continue
        block, _, _ = show(q, reply(model, stoi, itos, q, **gen_kw))
        print(block.split("\n", 1)[1] + "\n")


if __name__ == "__main__":
    main()