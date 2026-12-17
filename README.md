# meme-ai：会说网络热梗的中文对话模型（训练工程）

一份「语料 → 训练 → 对话 → 评测」全流程可跑通的工程。训练语料里**掺杂了大量网络热梗**，目标是模型能正常聊天，同时在合适的语境里自然抛梗。

两条路线共用同一份语料：

| 路线 | 模型 | 能否"正常说话" | 本机状态 |
|---|---|---|---|
| A 从零训练 | 字符级 GPT，1.46M 参数 | 不能，只能蹦带梗的碎句 | ✅ CPU 训练 500 步已跑完 |
| B LoRA 微调 | Qwen2.5-0.5B-Instruct + LoRA | 能 | ✅ CPU 上训了 2 个版本（120 步轻量版 / 350 步重梗版），产出 adapter 和合并模型 |

> 结论先说：要从零训练出一个"能正常说话"的模型，需要几十亿参数和大量算力，一台 2 核 CPU 做不了。所以真正能用的路线是 **B（拿开源底座 + 我们的热梗语料做 LoRA）**；路线 A 用来证明语料、分词、训练、生成、评测整条链路是通的。

---

## 1. 目录结构

```
meme-ai/
├── data/
│   ├── memes.json            55 条网络热梗词典（释义 + 别名 + 2 条例句）
│   ├── seed_dialogues.txt    100 段手工种子对话（20+ 个生活场景）
│   ├── stickers.json         12 个表情包目录（名称 / 画面 / 链接 / 关键词）
│   ├── stickers/             12 张表情包本地备份（jpg）
│   ├── corpus.txt            扩写后的训练语料（2290 段，字符级模型用）
│   └── sft.jsonl             messages 格式微调数据（LoRA 用，2290 条）
├── build_corpus.py           种子 + 热梗 + 表情包占位符 → 扩充语料，并统计密度
├── stickers.py               表情包占位符 [表情:名称] → 图片链接 的替换逻辑
├── train_tiny_gpt.py         路线 A：字符级 GPT 从零训练（约 1.46M 参数）
├── chat.py                   路线 A：加载 checkpoint，对话 / 批量生成样例
├── finetune_lora.py          路线 B：Qwen2.5-0.5B-Instruct 的 LoRA 微调、合并、对话
├── eval_meme_density.py      统计任意生成文本的热梗密度（评测）
├── outputs/
│   ├── stats.json            语料统计
│   ├── train_history.json    路线 A 的 loss 曲线
│   ├── tiny_gpt.pt           路线 A 最优 checkpoint（1.46M 参数）
│   ├── sample_dialogues.txt  路线 A 的 12 条生成样例
│   ├── eval_tiny.json        路线 A 样例的热梗密度评测
│   ├── lora_adapter/         重梗版 adapter（350 步，约 35MB）
│   ├── qwen2.5-0.5b-meme/    重梗版合并后的完整模型（约 954MB，可直接被 transformers 加载）
│   ├── lora_adapter_v2/      轻量版 adapter（120 步）
│   ├── qwen2.5-0.5b-meme-v2/ 轻量版合并模型
│   ├── lora_adapter_v3/      带表情包版 adapter（180 步）
│   ├── qwen2.5-0.5b-meme-v3/ 带表情包版合并模型
│   ├── lora_samples_v3.txt   带表情包版的对话样例（含渲染出的表情包链接）
│   ├── lora_samples*.txt     微调后的对话样例（base / v2 / 重梗版）
│   ├── eval_*.json           各路样例的热梗密度评测结果
│   └── lora_train.log / lora_train_v2.log / train.log
├── web/
│   └── template.html         网页版源文件（单页、内联 JS，数据由 build_web.py 注入）
├── build_web.py              template + 语料/表情包 → docs/index.html（Pages 源）& android-app/assets/www/
├── docs/                     GitHub Pages 发布目录（docs/index.html + stickers/）
├── android-app/              安卓 App（离线 WebView 壳，包名 com.memeai.app）
│   ├── AndroidManifest.xml
│   ├── src/com/memeai/app/MainActivity.java
│   ├── res/                  图标 + 应用名
│   ├── assets/www/           内置网页（= docs/index.html + 表情包）
│   ├── build.sh              手动打包脚本（aapt2/javac/d8/zipalign/apksigner，不需要 Gradle）
│   └── memeai.apk            打好的安装包（约 720KB）
├── requirements.txt
└── README.md
```

> 仓库里**不含** `outputs/qwen2.5-0.5b-meme*/` 三个合并模型（各约 954MB，见 `.gitignore`）；LoRA adapter（各约 45MB）已入库。

## 2. 语料是怎么做的

1. `data/memes.json`：**55 条**热梗，覆盖 2023–2025 的常见梗——yyds、绝绝子、破防了、栓Q/我真的会谢、芭比Q了、鼠鼠我啊、显眼包、泰裤辣、遥遥领先、主打一个、尊嘟假嘟、你个老六、我勒个豆、汗流浃背、奥利给、干饭人、内卷/卷王、躺平、摆烂、社恐/社牛、麻了、蚌埠住了、笑不活了、退退退、耗子尾汁、不讲武德、打工人、割韭菜、电子榨菜、搭子、松弛感、质疑理解成为、city不city、抽象、氛围感、硬控、水灵灵地、已读乱回、谁懂啊、夺少、活爹、寄了、小丑竟是我自己、emo、拿捏、泼天的富贵、那很有生活了、没苦硬吃、偷感很重、服了老铁、上头、吃瓜、有点东西、好家伙、真的会谢……每条都有释义和两条例句。
2. `data/seed_dialogues.txt`：**100 段**手工对话，约 9300 字，主题包括打工/加班、学习考试、吃饭减肥、游戏开黑、熬夜失眠、恋爱相亲、追剧冲浪、天气换季、购物剁手、运动健身、社交聚会、情绪内耗、旅游、宠物、AI 与编程、理财、做饭等。
3. `build_corpus.py`：给每段种子生成若干"热梗注入"变体，共四种手法，全部去重、打乱：
   - **句尾接梗**：回复末尾接一句通用热梗（"……，谁懂啊。" "……，主打一个真实。"）
   - **开头加语气**：回复开头加"哈哈哈哈哈，/ 笑死，/ 不是，/ 好家伙，"
   - **句尾加玩梗标记**：`（狗头）` `（bushi）` `（doge）` `（手动狗头）` `🤣` 等
   - **组合** + 从词典例句里抽一句当尾巴
4. **表情包占位符**：804 条（35.1%）的助手回复末尾会被贴上一个 `[表情:名称]`——按回复里命中的关键词在 12 个表情包里挑（多个命中则随机），渲染逻辑见第 3 节。
5. 产出 `data/corpus.txt`（`用户：…\n助手：…` 纯文本）和 `data/sft.jsonl`（带 system prompt 的 messages，供 LoRA 用）。

### 语料统计（`outputs/stats.json`）

| 指标 | 手工种子（100 段） | 完整语料（2290 段） |
|---|---|---|
| 总字数 | 9,298 | 234,182 |
| 热梗出现次数 | 98 | 4,769 |
| 热梗密度（次 / 100 字） | 1.05 | **2.04** |
| 平均每段对话热梗数 | 0.98 | 2.08 |
| 含至少 1 个热梗的对话占比 | 56.0% | **92.1%** |
| 带表情包占位符的对话占比 | — | **35.1%**（804 / 2290） |
| 字符表大小 | — | 1,199 |

## 3. 表情包：模型只发占位符，链接由代码替换

不是让模型生成图片，也不是让模型去背长链接。分两层：

- **模型侧**：只学一个很短的占位符 `[表情:笑死]`。`build_corpus.py` 会按回复里的关键词给一部分助手回复末尾贴上占位符（2290 条里 804 条带表情包，占 35.1%），system prompt 里也列出了 12 个可选名称。
- **代码侧**：`stickers.py` 的 `split_stickers()` 把占位符换成 `data/stickers.json` 里对应的图片链接；`to_markdown()` 可直接输出 Markdown 图片。
- `chat.py`、`finetune_lora.py --chat` 已接好：打印回复文本，下一行打印 `[表情包:名称] 链接`。

| 名称 | 画面 | 链接 |
|---|---|---|
| 笑死 | 熊猫头捂嘴笑：谢谢，有被笑到 | https://aka.doubaocdn.com/l/B8cKgtqQNh |
| 无语 | 熊猫头面无表情：emmm....无语 | https://aka.doubaocdn.com/l/dyVBscLVyS |
| 摸鱼 | 小羊趴在鱼上：摸鱼儿~ | https://aka.doubaocdn.com/l/T3aNr6ZB0w |
| 加油 | 戴草帽的猫举拳：加油打工人 | https://aka.doubaocdn.com/l/KrfEeLgIN7 |
| 晚安 | 蜷成一团睡觉的猫：晚安 | https://aka.doubaocdn.com/l/QUqBvUbczU |
| 震惊 | 张大嘴的猫：震惊 | https://aka.doubaocdn.com/l/UJ7A5W1FwN |
| 委屈 | 橘猫眼含泪水：委屈巴巴 | https://aka.doubaocdn.com/l/htl7CBDYqz |
| 吃瓜 | 蘑菇头坐小板凳吃西瓜：吃瓜看热闹 | https://aka.doubaocdn.com/l/GVvnDHdJqu |
| 点赞 | 橘猫伸出爪子竖大拇指 | https://aka.doubaocdn.com/l/VMEz30KZOL |
| 栓Q | 手绘男孩挠头苦笑：我真的栓Q | https://aka.doubaocdn.com/l/PYvI2k7sKE |
| 狗头 | 女孩举着狗头：手动狗头（开玩笑、别当真） | https://aka.doubaocdn.com/l/6TUGU4edxe |
| 破防 | 猫猫爆哭：破大防了!! | https://aka.doubaocdn.com/l/9GMaDYVxog |

- 12 张图的本地备份在 `data/stickers/`，图片来自网络搜索，仅作演示；正式上线请换成有授权的自有表情包——改 `stickers.json` 里的 `url` 就行，**不用重新训练**。
- 加新表情包：在 `stickers.json` 加一条（`name` / `keywords` / `url` / `desc`），跑 `build_corpus.py` 再训练；只换图不换名的话改 `url` 即可，模型不用动。
- 模型如果输出了不存在的名字（如 `[表情:xxx]`），`split_stickers()` 会把占位符删掉，不会在回复里露出乱码。
- 语料里的表情包分布：笑死 266、狗头 189、加油 92、震惊 48、摸鱼 47、晚安 42、点赞 32、无语 29、破防 24、委屈 21、栓Q 12、吃瓜 2（按回复关键词命中后随机挑，不是平均分配）。

---

## 4. 快速开始

```bash
pip install -r requirements.txt

# 1) 重新生成语料（改完 memes.json / seed_dialogues.txt 后跑一下）
python3 build_corpus.py

# 2) 路线 A：从零训练小模型（2 核 CPU 约 7 分钟）
python3 train_tiny_gpt.py --steps 500
python3 chat.py --demo 12            # 批量生成 12 条样例 → outputs/sample_dialogues.txt
python3 chat.py                      # 交互对话
python3 eval_meme_density.py         # 统计样例的热梗密度

# 3) 路线 B：LoRA 微调（本机 CPU 350 步约 20 分钟；有 GPU 建议跑满 3 个 epoch）
export HF_ENDPOINT=https://hf-mirror.com   # 国内下模型走镜像
python3 finetune_lora.py --dry_run         # 先验证链路（随机小模型，几秒）
python3 finetune_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --epochs 3 --batch 2 --grad_accum 8 --lr 2e-4
python3 finetune_lora.py --merge_only --adapter outputs/lora_adapter --export outputs/qwen2.5-0.5b-meme
python3 finetune_lora.py --chat --model outputs/qwen2.5-0.5b-meme

# 4) 带表情包的版本（输出 [表情:名称] 并自动换成链接）
python3 finetune_lora.py --chat --model outputs/qwen2.5-0.5b-meme-v3
```

本机实际跑路线 B 用的命令（短程验证，2 核 CPU）：

```bash
python3 finetune_lora.py --max_samples 700 --max_steps 350 --batch 1 --grad_accum 1 \
    --lr 2e-4 --log_every 10 --out outputs/lora_adapter
```

## 5. 实测结果

### 路线 A：字符级小模型（1.46M 参数）

- 结构：4 层 Transformer，d_model 160，4 头，block 192，dropout 0.15；词表 1,199 个字符（含 `[表情:…]` 占位符用到的字符）；权重绑定。
- 训练：AdamW，lr 2e-3 余弦退火，batch 32，共 500 步（约 6.6 轮、238,761 个字符），493 秒。
- loss：val loss 从 7.07 降到 **4.16**（step 140 最优，ppl ≈ 64），之后过拟合（step 500 val 5.53 / train 0.59）。

实际样例（`outputs/sample_dialogues.txt`）：

```
用户：今天被老师点名回答问题，我完全不会
助手：哈哈哈哈哈哈哈哈哈哈哈哈哈物车。

用户：我又胖了三斤
助手：哈哈哈哈哈哈哈哈哈哈哈哈哈哈哈哈哈哈合被健身八人麻了，笑死。你已经典操作了。

用户：面试官问我有什么缺点
助手：最近在不是不丢人。（叉腰）
```

评测：12 条回复里 50% 含热梗（"（认真脸）"、"（叉腰）"、"（bushi）"、"笑死"、"麻了"、"破防" 等，外加大量"哈哈哈"复读），平均 36.6 字/条——**梗学到了，但还是不成句，也没有一条能完整发出 `[表情:xx]`**。这是 1.46M 参数 + 100 段种子对话的客观上限，别拿它当可用产品。

### 路线 B：Qwen2.5-0.5B-Instruct + LoRA

本机 CPU 实跑设置：LoRA r=16、alpha=32、dropout 0.05，挂在 7 个投影矩阵上，可训练参数 8.80M（占 1.75%）；bf16 推理/反传，批大小 1，余弦退火，约 3.3 秒/步。试了两档：

| 版本 | 步数 / 学习率 | 训练 loss | 样例热梗密度（次/100 字） | 回复含梗率 | 观感 |
|---|---|---|---|---|---|
| 原版 Qwen2.5-0.5B-Instruct | — | — | 0.0 | 0% | 通顺正常，但完全不带梗 |
| `lora_adapter_v2`（轻量版，推荐） | 120 / 8e-5 | 3.65 → 3.95 | 0.80 | 33.3% | 句子基本正常，偶尔冒"（狗头）""（认真脸）" |
| `lora_adapter`（重梗版） | 350 / 2e-4 | 4.77 → 0.30 | 2.46 | 83.3% | 句句带梗，但开始跑题、滥用狗头 |
| `lora_adapter_v3`（带表情包版，含 `[表情:名称]` 语料） | 180 / 1e-4 | 3.68 → 1.91 | 2.76 | 100% | 6 条里 2 条主动发了表情包占位符，其余照旧带语气梗 |

同 6 个问题、同一 system prompt 的实测对比（完整记录：`outputs/lora_samples_base.txt` / `lora_samples_v2.txt` / `lora_samples.txt`）：

**原版（0 个梗）**

```
用户：今天加班到十点，人已经麻了
助手：哎呀，感觉有点儿心烦意乱呢，不过别担心，休息一下就好了！

用户：明天要汇报，PPT还没做完
助手：哎呀，别着急，赶紧去完成你的PPT，相信你会做得很好的！
```

**轻量版 v2（120 步）**

```
用户：周末不知道干嘛，给点建议
助手：周末可以先去一个新开的餐厅尝一尝当地特色菜，然后逛逛周边，看一下热闹的地方，或者找朋友一起出去走走，放松心情。（哈哈哈）

用户：我又胖了三斤，好难过
助手：哈哈哈哈这是正常现象，别太在意，生活就是这么来的，快去运动一下吧，我今天就给你发张照片，保证你不是真的减下去了。（认真脸）
```

**重梗版（350 步）**

```
用户：明天要汇报，PPT还没做完
助手：那就先在群里分享下进度，多加几帧关键点，我直接烂醉了。（叉腰）

用户：面试官问我有什么缺点
助手：可以多参与一些团队项目，多练沟通技巧，问题的答案会越来越有味道。（狗头）
```

**带表情包版 v3（180 步，语料里 35.1% 的回复带 `[表情:名称]`）**

```
用户：我室友半夜打游戏太吵了怎么办
助手：那你得先找个安静点的时间玩游戏，玩的时候别拿手机闹着睡，不然第二天起床都找不到入口。（叉腰）
[表情包:震惊] https://aka.doubaocdn.com/l/UJ7A5W1FwN

用户：面试官问我有什么缺点
助手：哈哈哈哈优点我也不少，比如说沟通能力一般，不太擅长处理冲突。（叉腰）
[表情包:笑死] https://aka.doubaocdn.com/l/B8cKgtqQNh
```

6 条样例里 2 条带表情包，链路是通的：模型只输出 `[表情:名称]`，`stickers.py` 换成链接。但 0.5B 选的表情有时不贴题（"面试官问缺点"配了"笑死"），这是底座理解力的问题，不是格式问题。

结论：

- **表情包链路已通**：v3 在 6 条回复里有 2 条主动附了 `[表情:震惊]` / `[表情:笑死]` 并渲染成链接；选得准不准要看底座，0.5B 偶尔会配错。
- **梗确实学进去了**：热梗密度从 0 提到 0.80（轻量版）/ 2.46（重梗版），语料端基准是 2.04。
- **0.5B 底座 + 单条批大小扛不住久训**：350 步后 loss 降到 0.30，明显过拟合，回复开始答非所问、句尾滥用"（狗头）"；120 步的轻量版保住了"能正常说话"，但梗偏少，收尾偶尔跑偏。
- 想"正常说话"和"大量热梗"兼得：换 Qwen2.5-1.5B-Instruct / 7B-Instruct，把 `--epochs 3` 跑满并早停，脚本和 `data/sft.jsonl` 一行都不用改（8G 显存跑 0.5B 绰绰有余，1.5B 用 `--grad_checkpoint`）。

## 6. 安卓 App（真模型离线运行）& 在线体验

**安卓 App 「热梗AI」v4.0（当前版：纯原生界面，不用 WebView）**

- 下载：https://github.com/frank-bonus18/meme-ai/releases/download/v4.0/memeai.apk （3.4MB）
- 界面全部是 Android 原生 View（代码生成，无 XML 布局）：顶栏 / 消息 ScrollView / 横向建议问题 / 底部输入框 / 「关于」对话框（数据卡片、训练结果表、表情包墙）。
- 消息气泡 = TextView + 可选的表情包 ImageView（`BitmapFactory` 直接解 `filesDir/www/stickers/*.jpg`）；`[表情:名称]` 由 `MainActivity.renderAssistant()` 用正则拆出来，流式生成时边出字边更新气泡并自动滚到底。
- 模型：`LlamaBridge`（JNI → llama.cpp）照旧；复用 `filesDir/qwen-meme-v3-q4km.gguf`（v2.0/v3.0 已释放过就直接用），全新安装首次启动从 [v3.0 Release](https://github.com/frank-bonus18/meme-ai/releases/download/v3.0/qwen-meme-v3-q4km.gguf) 下载一次。
- 没有网页就没有 HTML 热更新了：改界面要重新装一个 APK（不过包只有 3.4MB）。`assets/www/index.html` 仍保留，给 GitHub Pages 网页版用。
- 权限：`INTERNET` 只用于全新安装时首次下载模型，聊天本身离线。

**旧版 —— v3.0（瘦身壳包 3.4MB + HTML 界面热更新，WebView 套壳，已作废）**

- 下载：https://github.com/frank-bonus18/meme-ai/releases/download/v3.0/memeai.apk （3.4MB）
- **模型不再打进 APK**：装过 v2.0 的手机升级后直接复用应用目录里已有的 `filesDir/qwen-meme-v3-q4km.gguf`，0 下载；全新安装时首次启动自动从同一 Release 下载 `qwen-meme-v3-q4km.gguf`（398MB，只下一次，有进度条）。
- **界面热更新**：`assets/www` 首次启动解到 `filesDir/www` 加载；每次启动去 `https://frank-bonus18.github.io/meme-ai/ui.json` 拉清单 `{"version":N,"files":["index.html"]}`，比本地 `ui_version` 大就下载覆盖并 reload。「关于」面板里也有「检查界面更新」按钮（`AndroidModel.checkUpdate()`）。以后改 UI 只需 `python3 build_web.py` + 把 `UI_VERSION` +1 再 push，不用重装。
- 界面改为 App 式布局：全屏聊天（消息区自适应高度、输入框贴底、建议问题横向一条、不再挤成三行）、「关于」底部弹出面板装数据卡片/训练结果/表情包墙；并修复流式输出时不自动滚到底部的问题。
- 权限：`INTERNET` 只用于「首次下载模型 + 检查界面更新」，聊天本身离线。

**旧版 —— 安卓 App 「热梗AI」v2.0（已作废：内置模型 383MB）**

- 安装包约 383MB，`arm64-v8a`，minSdk 23（Android 6.0+），targetSdk 34，包名 `com.memeai.app`。
- 下载：https://github.com/frank-bonus18/meme-ai/releases/download/v2.0/memeai.apk （>100MB，放不进 git，所以走 Release；仓库里不存 APK）
- 首次启动会把模型释放到应用私有目录（显示进度条），然后加载模型（几秒）；之后**完全离线**，不申请任何权限。
- 推理：**llama.cpp（JNI）+ `Qwen2.5-0.5B-Instruct + lora_adapter_v3` 合并后量化的 Q4_K_M GGUF（398MB）**，就在 APK 的 `assets/models/qwen-meme-v3-q4km.gguf` 里。
- 界面：WebView 加载 `assets/www/index.html`（和网页版同一份），通过 `window.AndroidModel`（`@JavascriptInterface`）把输入交给 native，token 逐个流式回传 `window.__memeChunk`；`[表情:名称]` 占位符照旧由 JS 渲染成表情包图片。
- 生成参数：`n_ctx=4096`、`max_tokens=120`、`temp=0.75`、`top_p=0.9`、线程数 `min(4, CPU 核数)`；支持多轮（历史存在 native 的 Session 里，超长时丢最早的历史）。
- 模型加载失败时自动退回「本地匹配」模式（和网页版一样），不会白屏。
- 已知限制：只带 arm64-v8a；0.5B 在手机 CPU 上大约每秒几个到十几个字；质量与电脑上 `finetune_lora.py --chat` 一致，偶尔答偏/复读。

**网页版（GitHub Pages）**：https://frank-bonus18.github.io/meme-ai/ —— 纯静态单页，浏览器里装不下 0.5B 模型，所以网页版是**本地匹配**（意图关键词 + 语料字面检索 + 兜底句），回答文本和 `[表情:名称]` 都来自训练语料。

### 重新构建

```bash
# 0) 网页产物（Pages + App 的 assets/www）
python3 build_web.py

# 1) 合并模型 → GGUF f16 → Q4_K_M（需要 llama.cpp 的 convert_hf_to_gguf.py 和 llama-quantize）
git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp    # 本次用的是 commit bc1e56f
python3 /tmp/llama.cpp/convert_hf_to_gguf.py outputs/qwen2.5-0.5b-meme-v3 --outfile /tmp/meme-v3-f16.gguf --outtype f16
/tmp/llama.cpp/build-host/bin/llama-quantize /tmp/meme-v3-f16.gguf android-app/assets/models/qwen-meme-v3-q4km.gguf Q4_K_M

# 2) native 库 libmemeai.so（NDK r26d，arm64-v8a；源码在 android-app/jni/）
cmake -S android-app/jni -B /tmp/llama-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_SDK/ndk/26.3.11579264/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-23 -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/tmp/llama.cpp
ninja -C /tmp/llama-android memeai && cp /tmp/llama-android/libmemeai.so android-app/lib/arm64-v8a/
# 仓库已带打好的 libmemeai.so（7MB，已 strip），只改 Java/网页不用重编 native

# 3) 打 APK
cd android-app && ./build.sh      # → android-app/memeai.apk
```

- `android-app/jni/memeai_jni.cpp`：`nativeLoad / nativeReset / nativeBegin / nativeNext / nativeEnd`，一个 Session 持有模型、上下文、对话历史和采样器；只把完整的 UTF-8 字符吐给 Java（BPE 会把一个汉字拆成多个 token）。
- `android-app/src/com/memeai/app/MainActivity.java`：加载页 + WebView + JS 桥；`LlamaBridge.java` 是 native 方法的 Java 门面。
- 验证方式：同一份 GGUF 用 `llama-completion`（同一 commit 的 llama.cpp）配合训练时的 system prompt 实测，能正常输出带梗 + `[表情:xx]` 的回复；**本机没有安卓真机/模拟器，App 端未做真机实测**，如遇闪退请把 `adb logcat -s MemeAI` 的日志发出来。

## 7. 局限与注意事项

- **路线 A 不是"能正常说话的模型"**，它只用来证明链路。要正常说话请用路线 B，或者把数据拿去做更大模型（Qwen2.5-1.5B/7B、Llama 等）的 LoRA。
- **语料是模板扩写的**：真正的人工文本只有 100 段，变体都是"接梗/加语气/加狗头"。所以模型学到的是"句式 + 热梗搭配"，不是真正的聊天知识。想更自然，往 `seed_dialogues.txt` 里持续灌真实对话即可（`U:`/`A:` 交替，空行分段）。
- **热梗有时效性**：词典里的梗集中在 2023–2025，过时了请在 `memes.json` 里增删；烂梗、有争议的梗（带攻击性、低俗、地域黑的）不要往里加。
- **别硬堆砌**：system prompt 已经写了"自然穿插、不生硬堆砌"，但 0.5B 模型控制力有限；正式场合、客服、对外的场景要人工抽检。
- 0.5B 模型本身知识量有限，复杂事实类问题会因为 LoRA 的"梗语气"而答偏，建议重要的任务仍走原版模型。
- 表情包同理：0.5B 在 v3 里 6 条只发了 2 条，还会选偏；想要"该发时发、发得对"，换 1.5B/7B 底座，或把 `build_corpus.py` 里的 `STICKER_PROB` 从 0.45 调高再训。

## 8. 怎么加自己的数据

- 加梗：在 `data/memes.json` 追加 `{"meme": "...", "aliases": [...], "type": "...", "meaning": "...", "examples": ["...", "..."]}`，再跑 `python3 build_corpus.py`。
- 加对话：在 `data/seed_dialogues.txt` 末尾加一段，格式：

```
U: 你的问题
A: 助手的回答
```

  （多轮就继续写 `U:` / `A:`，不同对话之间空一行。`build_corpus.py` 会自动统计密度并重新生成 `corpus.txt` 和 `sft.jsonl`。）
- 只想要 SFT 数据、不训练小模型：跑完 `build_corpus.py` 后直接 `finetune_lora.py` 即可，`corpus.txt` 不用管。