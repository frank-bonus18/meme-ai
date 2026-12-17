#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_lora.py —— 用 data/sft.jsonl 对 Qwen2.5-0.5B-Instruct 做 LoRA 微调。
这是真正能“正常说话 + 张口就是梗”的路线：基座模型已经会说话，我们只教它“说梗的语气”。

单卡 8G 显存即可（0.5B，max_len 512，batch 2 × 累积 8）；CPU 上也能跑但很慢。

  # 先验证代码链路没问题（随机初始化的小模型，2 步，不下载权重）
  python3 finetune_lora.py --dry_run

  # 正式训练（国内建议用镜像）
  HF_ENDPOINT=https://hf-mirror.com python3 finetune_lora.py \
      --model Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --batch 2 --grad_accum 8

  # 训练完导出合并权重并对话
  python3 finetune_lora.py --merge_only --adapter outputs/lora_adapter --export outputs/qwen2.5-0.5b-meme
  python3 finetune_lora.py --chat --model outputs/qwen2.5-0.5b-meme
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from stickers import load_catalog, split_stickers

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
IGNORE = -100


# ------------------------------------------------------------------ 数据
class SFTDataset(Dataset):
    """把 messages 样本编码成 (input_ids, labels)，只对助手回复计算 loss。"""

    def __init__(self, path: Path, tokenizer, max_len: int):
        self.samples = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.tok, self.max_len = tokenizer, max_len

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _ids(x):
        # transformers 5.x 返回 BatchEncoding，旧版返回 list[int]
        return list(x["input_ids"]) if hasattr(x, "keys") else list(x)

    def __getitem__(self, i):
        msgs = self.samples[i]["messages"]
        # 留出最后一条助手回复作为要学的部分
        last_assistant = len(msgs) - 1
        while last_assistant >= 0 and msgs[last_assistant]["role"] != "assistant":
            last_assistant -= 1
        prompt_ids = self._ids(self.tok.apply_chat_template(msgs[:last_assistant], tokenize=True, add_generation_prompt=True))
        full_ids = self._ids(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        assert full_ids[:len(prompt_ids)] == prompt_ids, "chat template 前缀不一致，请检查 tokenizer"
        labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
        input_ids = full_ids[: self.max_len]
        labels = labels[: self.max_len]
        # 至少保留 1 个监督 token
        if all(l == IGNORE for l in labels):
            labels[-1] = input_ids[-1]
        return {"input_ids": input_ids, "labels": labels}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    ids, labels, attn = [], [], []
    for b in batch:
        n = maxlen - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * n)
        labels.append(b["labels"] + [IGNORE] * n)
        attn.append([1] * len(b["input_ids"]) + [0] * n)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


# ------------------------------------------------------------------ 模型
def build_model(model_name: str, dry_run: bool):
    from transformers import AutoModelForCausalLM, AutoConfig

    if not dry_run:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map=None)

    cfg = AutoConfig.for_model(
        "qwen2", vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg)


def add_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    m = get_peft_model(model, lcfg)
    m.print_trainable_parameters()
    return m


def train(args, tokenizer):
    ds = SFTDataset(DATA / "sft.jsonl", tokenizer, args.max_len)
    if args.max_samples:
        random.Random(args.seed).shuffle(ds.samples)
        ds.samples = ds.samples[: args.max_samples]
    model = build_model(args.model, args.dry_run)
    model.config.use_cache = False
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    model = add_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)

    steps_per_epoch = math.ceil(len(ds) / (args.batch * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs) if not args.dry_run else 2
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    if args.dry_run:
        steps_per_epoch, total_steps = 2, 2
        args.epochs = 1
        args.grad_accum, args.log_every = 1, 1

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warmup = min(30, total_steps // 10)

    def lr_at(s):
        if s < warmup:
            return args.lr * (s + 1) / max(1, warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    model.train()
    global_step, micro, t0, run_loss = 0, 0, time.time(), 0.0
    stop = args.dry_run
    for ep in range(args.epochs):
        order = list(range(len(ds)))
        random.Random(args.seed + ep).shuffle(order)
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            b = collate([ds[i] for i in idx], tokenizer.pad_token_id)
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
            (out.loss / args.grad_accum).backward()
            run_loss += out.loss.item()
            micro += 1
            if micro % args.grad_accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(global_step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0 or stop:
                    print(f"ep {ep+1}/{args.epochs} | step {global_step}/{total_steps} | loss {run_loss/args.grad_accum:.3f} | lr {lr_at(global_step):.2e} | {time.time()-t0:.0f}s", flush=True)
                run_loss = 0.0
                if args.max_steps and global_step >= args.max_steps:
                    stop = True
                if stop:
                    break
            if micro >= (args.max_micro_steps if args.dry_run else 10**9):
                stop = True
                break
        if stop:
            break

    if args.dry_run:
        print(f"[dry_run] OK：完成 {global_step} 步前向+反向，LoRA 链路正常（不保存权重）")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[saved] LoRA adapter → {out_dir}")


# ------------------------------------------------------------------ 合并 / 对话
def merge(args):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    m = PeftModel.from_pretrained(base, args.adapter)
    m = m.merge_and_unload()
    m.save_pretrained(args.export)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.export)
    print(f"[merged] → {args.export}")


def chat(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    system = json.loads((DATA / "sft.jsonl").open(encoding="utf-8").readline())["messages"][0]["content"]
    demo = [
        "今天加班到十点，人已经麻了",
        "我室友半夜打游戏太吵了怎么办",
        "周末不知道干嘛，给点建议",
        "我又胖了三斤，好难过",
        "面试官问我有什么缺点",
        "明天要汇报，PPT还没做完",
    ]
    lines = []
    for q in demo:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to(device)
        out = model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.8, top_p=0.9)
        ans = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        clean, items = split_stickers(ans)          # [表情:xx] → 真正的表情包链接
        block = f"用户：{q}\n助手：{clean}"
        for it in items:
            block += f"\n[表情包:{it['name']}] {it['url']}"
        print(block + "\n", flush=True)
        lines.append(block)
    Path(args.export_txt).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {args.export_txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default=str(OUT / "lora_adapter"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_checkpoint", action="store_true")
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true", help="用随机初始化的小模型跑 2 步，验证代码可用")
    ap.add_argument("--max_micro_steps", type=int, default=3)
    ap.add_argument("--max_samples", type=int, default=0, help="只用前 N 条样本（CPU 快速跑一小段时用）")
    ap.add_argument("--max_steps", type=int, default=0, help="最多跑 N 个优化步（0 表示按 epochs 跑完）")
    ap.add_argument("--merge_only", action="store_true")
    ap.add_argument("--adapter", default=str(OUT / "lora_adapter"))
    ap.add_argument("--export", default=str(OUT / "qwen2.5-0.5b-meme"))
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--export_txt", default=str(OUT / "lora_samples.txt"))
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    tok_src = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if args.merge_only:
        merge(args)
    elif args.chat:
        chat(args)
    else:
        train(args, tokenizer)


if __name__ == "__main__":
    main()