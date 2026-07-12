# 使用 SWIFT 微调 PaliGemma 的课程设计

## Review 结论

当前阶段的目标不是做出最强 VQA 模型，而是建立一套可复用的多模态 fine-tuning 闭环：

```text
读官方文档
-> 选 SWIFT built-in dataset
-> 跑 baseline inference
-> 跑 LoRA smoke run
-> 跑 after-finetune inference
-> 做 before / after 对比
-> 再研究自定义 JSONL
```

因此课程要按“先跑通框架能力，再追求数据集严谨性”的顺序设计。

## 学习目的

你要训练的不是“手写训练框架”的能力，而是科研复现能力：

- 能读懂 SWIFT 官方文档，而不是依赖零散博客。
- 能判断一个内置数据集是否适合当前实验。
- 能用最小样本跑通 `swift infer` 和 `swift sft`。
- 能区分 smoke run、正式训练、可信 evaluation。
- 能在失败时先查参数、数据、路径、版本，而不是盲改代码。

## 最小学习目标

本节通过标准：

```text
1. 能解释 PaliGemma SFT 的 loss 只作用在 suffix / answer tokens。
2. 能解释 LoRA 只训练 adapter matrices，base weights 保持冻结。
3. 能用 SWIFT built-in dataset 跑通 baseline inference。
4. 能用 SWIFT built-in dataset 跑通 LoRA smoke run。
5. 能用同一批样本比较 base model 和 LoRA model 输出。
6. 能说明什么时候需要自定义 JSONL。
```

本节暂时不要求：

- full fine-tuning
- training vision tower
- QLoRA 优先路线
- grounding / detection
- 自制大规模数据集
- 追求 VQAv2 benchmark score

## 官方文档优先

遇到问题的阅读顺序：

```text
1. SWIFT official docs
2. SWIFT Supported Models and Datasets
3. SWIFT Command Line Parameters
4. PaliGemma / PaliGemma2 model card or official blog
5. VQA official docs
6. GitHub issues / community examples
```



本节必读：

- SWIFT GitHub: [modelscope/ms-swift](https://github.com/modelscope/ms-swift)
- SWIFT fine-tuning docs: [Pre-training and Fine-tuning](https://swift.readthedocs.io/en/latest/Instruction/Pre-training-and-Fine-tuning.html)
- SWIFT supported datasets: [Supported Models and Datasets](https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html)
- SWIFT command parameters: [Command Line Parameters](https://swift.readthedocs.io/en/latest/Instruction/Command-line-parameters.html)
- SWIFT custom dataset docs: [Custom Dataset](https://swift.readthedocs.io/en/latest/Customization/Custom-dataset.html)
- Hugging Face PaliGemma 2 blog: [Welcome PaliGemma 2](https://huggingface.co/blog/paligemma2)
- VQA official site: [Visual Question Answering](https://visualqa.org/)

阅读重点：

- `--dataset` 支持 dataset ID / path，并支持 `#sample_size` 抽样。
- multimodal dataset 的标准字段是 `messages` + `images`。
- `swift infer --adapters ...` 用于加载 LoRA adapter 做推理。
- PaliGemma2 是 SigLIP image encoder + Gemma2 decoder，适合 downstream fine-tuning。

## 数据集策略

你的科研规则：

> 有开源数据集就先用开源数据集；SWIFT 有内置数据集就先用内置数据集；没有合适数据集才自制。

当前推荐顺序：

```text
1. SWIFT built-in small / sampled VQA dataset
2. SWIFT built-in larger VQA dataset
3. Hugging Face / official VQA dataset
4. 自定义 JSONL 小数据集
5. 自制领域数据集
```

当前 SWIFT 文档中可关注的数据集：

```text
swift/OK-VQA_train      # 9009 samples, VQA, smaller and suitable for smoke run
swift/OCR-VQA           # 186753 samples, OCR-VQA
swift/A-OKVQA           # 18201 samples, VQA
swift/ScienceQA         # 16967 samples, multimodal science VQA
swift/VQAv2             # huge dataset, not recommended as first smoke run
```

实际可用 ID 以云主机上安装的 `ms-swift` 版本和官方 supported datasets 页面为准。

## 环境约束

本地：

```text
Windows + VSCode + Remote WSL
用于编辑 notes、scripts、JSONL。
```

训练：

```text
cloud Linux host
用于下载模型、下载数据、运行 swift infer / swift sft。
```

课程中的路径默认是云主机 Linux 路径。训练 JSONL 或命令里不要写：

```text
C:\Users\...
```

## 模型与任务

第一轮模型：

```text
AI-ModelScope/paligemma2-3b-pt-224
```

理由：

- 3B 适合 LoRA 学习。
- 224 resolution 显存压力低。
- 当前目标是跑通训练闭环，不是追求最高精度。

第一轮任务：

```text
image + question -> short answer
```

PaliGemma SFT 机制：

```text
image + prompt + answer
-> decoder LM
-> logits
-> cross entropy only on answer / suffix tokens
```

这不是 CLIP / SigLIP contrastive learning。

## 模型下载策略

结论：

> 优先在云主机上用官方 CLI / SWIFT 自动下载模型，不优先用 `rsync` 从本地传模型权重。

原因：

- 云主机通常到 Hugging Face / ModelScope 的带宽更好。
- 官方下载工具会处理 cache、断点续传、文件一致性和 snapshot 结构。
- `rsync` 从本地上传大模型会受本地上行带宽限制。
- Hugging Face / ModelScope cache 里可能有 symlink 或 snapshot 结构，手动传输更容易出错。

推荐顺序：

```text
1. 让 SWIFT 在第一次运行时按 --model 自动下载
2. 或在云主机上用 ModelScope / Hugging Face CLI 预下载
3. 训练命令里继续用 model ID，或改用本地模型路径
4. 只有云主机无法访问外网时，才考虑 rsync 已下载好的完整模型目录
```

如果使用当前课程里的 ModelScope 模型 ID：

```text
AI-ModelScope/paligemma2-3b-pt-224
```

优先走 ModelScope / SWIFT 路线：

```bash
export MODELSCOPE_CACHE=/data/modelscope_cache

# 方式 A：不手动下载，让 swift infer / swift sft 首次运行时自动下载
swift infer \
  --model AI-ModelScope/paligemma2-3b-pt-224 \
  --val_dataset swift/OK-VQA_train#10

# 方式 B：先用 ModelScope CLI 预下载，具体参数以 modelscope download --help 为准
modelscope download \
  --model AI-ModelScope/paligemma2-3b-pt-224 \
  --local_dir /data/models/paligemma2-3b-pt-224
```

如果使用 Hugging Face 上的模型 ID，例如 `google/paligemma2-3b-pt-224`，优先用 Hugging Face CLI：

```bash
pip install -U huggingface_hub
hf auth login

export HF_HOME=/data/hf_cache

hf download google/paligemma2-3b-pt-224 \
  --local-dir /data/models/paligemma2-3b-pt-224
```

注意：Google / Hugging Face 上的 PaliGemma 系列模型可能需要登录、同意 license 或确认访问权限。遇到 403 / gated repo，先去模型页面处理权限，不要改训练代码。

什么时候用 `rsync`：

```text
适合：
- 同步 scripts / notes / JSONL
- 同步小规模自定义数据集
- 从云主机拉回 outputs / checkpoints / logs
- 云主机无法访问 Hugging Face / ModelScope 时，搬运已经完整下载好的模型目录

不适合：
- 默认把大模型从本地传到云主机
- 直接传 Hugging Face cache 内部目录但不理解 snapshot / symlink 结构
```

如果必须 `rsync` 模型目录，使用明确的普通目录，不要随便传半截 cache：

```bash
rsync -avP /local/models/paligemma2-3b-pt-224/ \
  user@cloud:/data/models/paligemma2-3b-pt-224/
```

然后训练时使用本地路径：

```bash
swift sft \
  --model /data/models/paligemma2-3b-pt-224 \
  --dataset swift/OK-VQA_train#200
```

## 最小实验闭环

### 0. 查版本和数据集

先在云主机上确认版本：

```bash
python -c "from importlib.metadata import version; print(version('ms-swift'))"
bash scripts/00_check_env.sh
```

然后打开官方 supported datasets 页面，确认数据集 ID 是否存在。不要假设所有教程里的 ID 都适用于当前版本。

### 1. Baseline inference

先用小样本做推理。这里用 `swift/OK-VQA_train#50`，目的只是建立 baseline，不是正式评测。

```bash
mkdir -p outputs

CUDA_VISIBLE_DEVICES=0 \
swift infer \
  --model AI-ModelScope/paligemma2-3b-pt-224 \
  --val_dataset swift/OK-VQA_train#50 \
  --data_seed 42 \
  --infer_backend pt \
  --temperature 0 \
  --max_new_tokens 32 \
  --max_batch_size 1 \
  --result_path outputs/paligemma2_baseline_okvqa_50.jsonl
```

记录：

```text
prompt
gold answer
base answer
是否格式正确
是否明显答错
```

### 2. LoRA smoke run

只验证训练链路，不判断最终效果。

```bash
CUDA_VISIBLE_DEVICES=0 \
swift sft \
  --model AI-ModelScope/paligemma2-3b-pt-224 \
  --train_type lora \
  --dataset swift/OK-VQA_train#200 \
  --split_dataset_ratio 0.05 \
  --data_seed 42 \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --freeze_llm false \
  --eval_steps 20 \
  --save_steps 20 \
  --logging_steps 5 \
  --output_dir outputs/paligemma2_okvqa_lora_smoke
```

参数意图：

```text
swift/OK-VQA_train#200  -> 小样本，不全量训练
split_dataset_ratio     -> 从训练样本里切验证集
freeze_vit true         -> 不动 SigLIP vision tower
freeze_aligner true     -> 第一轮不动 projector / aligner
freeze_llm false        -> 对 Gemma decoder 加 LoRA
```

### 3. After-finetune inference

用 LoRA adapter 对同类小样本做推理。

```bash
CUDA_VISIBLE_DEVICES=0 \
swift infer \
  --model AI-ModelScope/paligemma2-3b-pt-224 \
  --adapters outputs/paligemma2_okvqa_lora_smoke/checkpoint-xxx \
  --val_dataset swift/OK-VQA_train#50 \
  --data_seed 42 \
  --infer_backend pt \
  --temperature 0 \
  --max_new_tokens 32 \
  --max_batch_size 1 \
  --result_path outputs/paligemma2_lora_okvqa_50.jsonl
```

注意：这个对比仍然是 smoke-level comparison，不是严格评测。严格评测要固定 test set，最好导出或整理一个固定 JSONL。

### 4. Before / after 对比

先手工看 20-50 条：

| Metric | Base | LoRA | 说明 |
| --- | ---: | ---: | --- |
| Format accuracy |  |  | 是否简短回答 |
| Obvious correctness |  |  | 肉眼判断明显对错 |
| Hallucination count |  |  | 编造或答非所问 |

第一轮重点不是分数，而是判断：

```text
pipeline 是否闭合
adapter 是否能加载
输出格式是否更贴合任务
训练是否引入明显退化
```

## 自定义 JSONL 何时出现

不要一开始就自定义 JSONL。只有在以下情况进入自定义数据阶段：

```text
1. built-in dataset smoke run 已跑通
2. 你已经理解 messages + images 格式
3. 需要固定 test set 做严格 before / after
4. built-in dataset 不覆盖目标任务或目标视觉域
```

JSONL 最小格式：

```jsonl
{"messages":[{"role":"user","content":"<image>Question: What color is the car? Answer briefly."},{"role":"assistant","content":"red"}],"images":["/absolute/path/to/your/images/000001.jpg"]}
```

规则：

- `images` 用云主机 Linux 绝对路径。
- 上面的 `/absolute/path/to/...` 是占位符，运行前必须替换为实际存在的文件。
- `<image>` 数量要和 `images` 数量匹配。
- `assistant.content` 只放目标答案。
- 固定 `test.jsonl`，不要参与训练。

## 自主排错顺序

先查官方，再改命令：

```text
1. 当前 ms-swift 版本是否支持该 model / dataset
2. dataset ID 是否拼写正确
3. 是否需要 #sample_size 避免 huge dataset
4. --dataset / --val_dataset 格式是否符合官方参数说明
5. adapter 路径是否存在
6. 是否 OOM
7. 是否需要降低 lora_rank / batch_size / resolution
```

常见处理：

```text
dataset 太大:
使用 swift/OK-VQA_train#200，而不是直接 swift/VQAv2

OOM:
batch_size=1, lora_rank=8, 224 resolution

adapter 加载失败:
检查 checkpoint-xxx 目录和 adapter_model.safetensors

输出格式乱:
检查数据集 prompt / assistant answer 格式
```

## 后续扩展

跑通 smoke run 后再做：

```text
1. 把 sample size 从 200 增加到 1000
2. 换 swift/A-OKVQA 或 swift/ScienceQA
3. 固定一个 JSONL test set
4. lora_rank 8 vs 16
5. learning_rate 1e-4 vs 5e-5
6. freeze_aligner true vs false
7. 224 resolution vs 448 resolution
```

暂时不要做：

- full fine-tuning
- train vision tower
- QLoRA 优先路线
- grounding / detection
- 自制大数据集

## 闭卷自测

1. 为什么第一轮用 `swift/OK-VQA_train#200` 比直接用 `swift/VQAv2` 更合理？
2. `#sample_size` 在 SWIFT dataset 参数里解决什么问题？
3. 为什么 smoke run 的 before / after 不能当严格 benchmark？
4. `freeze_vit true` 和 `freeze_aligner true` 分别保护什么？
5. 什么时候才需要自定义 JSONL？
6. 遇到 SWIFT 参数报错时，应该先查哪三类官方信息？
