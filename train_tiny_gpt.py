#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_tiny_gpt.py —— 从零训练一个字符级 GPT（纯 CPU 可跑，约 100 万参数）。

模型很小，只负责证明整条链路（语料 → 分词 → 训练 → 生成）是通的；
想要真正“正常说话”，请看 finetune_lora.py（用同一份 sft.jsonl 微调 Qwen2.5-0.5B）。

用法： python3 train_tiny_gpt.py --steps 600
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
torch.set_num_threads(max(1, os.cpu_count() or 1))


# ------------------------------------------------------------------ 模型
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg["n_embd"] % cfg["n_head"] == 0
        self.n_head = cfg["n_head"]
        self.qkv = nn.Linear(cfg["n_embd"], 3 * cfg["n_embd"], bias=False)
        self.proj = nn.Linear(cfg["n_embd"], cfg["n_embd"], bias=False)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["n_embd"])
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg["n_embd"])
        self.mlp = nn.Sequential(
            nn.Linear(cfg["n_embd"], 4 * cfg["n_embd"]),
            nn.GELU(),
            nn.Linear(4 * cfg["n_embd"], cfg["n_embd"]),
            nn.Dropout(cfg["dropout"]),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.pos_emb = nn.Embedding(cfg["block_size"], cfg["n_embd"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
        self.head.weight = self.tok_emb.weight  # 权重绑定
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ 数据
class CharData:
    def __init__(self, text: str, block: int):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        n = int(len(self.data) * 0.97)          # 末尾 3% 当验证集
        self.train, self.val = self.data[:n], self.data[n:]
        self.block = block

    def batch(self, split, batch_size, gen):
        src = self.train if split == "train" else self.val
        ix = torch.randint(len(src) - self.block - 1, (batch_size,), generator=gen)
        x = torch.stack([src[i:i + self.block] for i in ix])
        y = torch.stack([src[i + 1:i + 1 + self.block] for i in ix])
        return x, y


@torch.no_grad()
def val_loss(model, d: CharData, gen, iters=8, batch=32):
    model.eval()
    losses = [model(*d.batch("val", batch, gen))[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default=str(OUT / "tiny_gpt.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    text = (DATA / "corpus.txt").read_text(encoding="utf-8")
    d = CharData(text, block=192)
    cfg = dict(vocab_size=len(d.chars), block_size=192, n_layer=4, n_head=4, n_embd=160, dropout=0.15)
    model = TinyGPT(cfg)
    print(f"[model] params={model.num_params()/1e6:.2f}M  vocab={cfg['vocab_size']}  tokens={len(d.data)}  steps={args.steps}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warmup = max(10, args.steps // 10)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    t0, best = time.time(), float("inf")
    history = []
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = d.batch("train", args.batch, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == args.steps - 1:
            vl = val_loss(model, d, gen)
            history.append({"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(vl, 4), "lr": lr_at(step)})
            print(f"step {step:4d} | train {loss.item():.3f} | val {vl:.3f} | ppl {math.exp(min(vl, 20)):7.1f} | lr {lr_at(step):.2e} | {time.time()-t0:.0f}s", flush=True)
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": cfg, "stoi": d.stoi, "itos": d.itos,
                            "step": step, "val_loss": vl}, args.out)
                print(f"  ↳ saved best ({vl:.3f}) → {args.out}", flush=True)

    (OUT / "train_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] best val loss {best:.3f}, ppl {math.exp(min(best, 20)):.1f}, 用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()