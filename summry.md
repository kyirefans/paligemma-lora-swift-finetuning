# PaliGemma2-3B 在 OK-VQA 上的 LoRA 微调实验总结

日期：2026-07-12
项目：`paligemma-finetuning-swift`
基础模型：`AI-ModelScope/paligemma2-3b-pt-224`，revision `master`
训练框架：MS-SWIFT 3.12.6 + PEFT

## 1. 实验目标

本实验研究在固定、无图像泄漏的 OK-VQA 数据划分上，使用 1000 条训练样本对 PaliGemma2-3B 进行 LoRA 微调，能否改善短答案 VQA 能力。

实验同时比较两种 LoRA 注入范围：

- **all-linear**：语言模型每层的 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`；
- **attention-only**：只包含语言模型每层的 `q_proj`、`k_proj`、`v_proj`、`o_proj`。

主要研究问题是：

1. LoRA 是否能在未参与训练的 held-out 数据上超过 base model；
2. all-linear 相对 attention-only 是否带来额外任务收益；
3. 任务指标提升与参数量、训练时间、显存和 adapter 大小之间有什么取舍；
4. 指标变化中有多少来自真正的答案内容变化，而不是 normalization 或单答案评估边界。

## 2. 数据与无泄漏划分

数据源为 `swift/OK-VQA_train`，revision `master`。原始数据包含 9009 条问题、8996 张唯一图片。两条 primary reference 为空的样本及对应图片被排除；另有 5 个 controlled-audit image group 不进入正式 split。

正式划分使用：

```text
sha256(seed:image_id) → 按 image group 确定性排序 → greedy exact fill
```

seed 固定为 42，结果为：

| Split | 样本数 | 唯一图片数 | SHA256 |
|---|---:|---:|---|
| train | 1000 | 998 | `987ec12b53eebe9cd89fb21e99287554671eb689e5a1a12465e785df223c84a8` |
| dev | 200 | 200 | `3452a790e5c75a31c1afaf3b5c238007002000495512c1f830628778affd6a01` |
| test | 300 | 300 | `4f36f4b0efd19994a9e90eef93717ecb163fbb3e425f99b5018f535430ea5c26` |

审计结果：

```text
train/dev image intersection = 0
train/test image intersection = 0
dev/test image intersection = 0
split reproducibility check = PASS
manifest SHA256 = 3a6d694cf88b0829625581532c7330e52ad74f051218d6822ed851cb163205da
```

因此，同一图片上的不同问题不会跨 split；这防止了模型在 train 中见过 test 图片的图像级泄漏。

## 3. 冻结的推理与评估配置

模型输入与推理配置在正式对比前冻结：

| 配置项 | 值 |
|---|---|
| template | `paligemma` |
| image preprocessing | checkpoint 保存的 processor |
| dtype | `bfloat16` |
| inference backend | `pt` |
| temperature | `0.0` |
| max new tokens | `32` |
| inference batch size | `1` |
| data seed | `42` |

评估配置 SHA256：

```text
26cf2921d0960d44af596c1287f0648be464a5b24bcced4cc88c80168d675502
```

指标定义：

- **Primary：normalized exact match**。预测经过固定 normalization 后，与 `answers[0]` 比较，结果为 0 或 1；
- **Secondary：official-style VQA accuracy**。预测与 10 个 annotator answers 比较，反映答案共识程度；
- **Raw exact match**。不做 normalization 的严格字符串匹配，用于判断格式变换的影响。

normalized exact match 与 VQA accuracy 不等价：前者只使用一个 primary reference，后者使用十人答案分布。因此，EM 为 0 不自动意味着语义错误。

## 4. Batch、label mask 与 suffix loss 验证

在训练前对真实样本 `okvqa:3742115` 追踪了完整 batch：

```text
question: What is holding the wooden fence together?
reference: rope
pixel_values: [1, 3, 224, 224]
input_ids / attention_mask / labels / token_type_ids: [1, 268]
image tokens: 256
masked labels: 266
supervised suffix: rope + <eos>, 共 2 tokens
```

causal shift 对齐为：

```text
logits[265] → labels[266] = rope
logits[266] → labels[267] = <eos>
```

冻结模型的真实 forward 验证结果：

```text
model_loss = 2.47116876
manual_shifted_loss = 2.47116876
absolute_difference = 0
wrong_unshifted_loss = 9.30787754
```

这证明训练目标是 shift 后所有 `label != -100` 的答案 suffix tokens 的平均交叉熵。图片和问题 token 不计入 loss，但答案 token 必须通过 attention 使用它们。默认 token-level mean 也意味着长答案在同一 batch 中可能贡献更多 supervised tokens，不能假设每条样本贡献完全相同。

## 5. LoRA 配置与训练设计

两次 formal training 只改变 LoRA target modules，其余核心训练变量保持一致：

| 参数 | 值 |
|---|---|
| rank / alpha / dropout | `8 / 32 / 0.05` |
| LoRA dtype | `float32` |
| base dtype | `bfloat16` |
| physical batch | `1` |
| gradient accumulation | `8` |
| effective batch | `8` |
| optimizer steps | `125` |
| microbatches | `1000`，恰好一轮 train split |
| optimizer | `adamw_torch` |
| peak learning rate | `1e-4` |
| scheduler | linear，5 steps warmup |
| weight decay | `0` |
| max grad norm | `1` |
| eval/save interval | 每 25 steps |
| vision tower / aligner | frozen |
| checkpoint policy | 预先固定 `checkpoint-125`，不按 test 选择 |

Target preflight 结果：

| 配置 | 可训练参数 | 比例 | LoRA tensor 数 |
|---|---:|---:|---:|
| all-linear | 10,383,360 | 0.3413% | 364 |
| attention-only | 3,194,880 | 0.1053% | 208 |

attention-only 的初始尾名匹配曾错误地向 vision tower 注入 LoRA。preflight 在训练前发现该问题；随后改为限定 `language_model` 完整路径的 target regex。最终两种配置的 vision tower、projector 和 aligner 均无可训练参数。

## 6. 训练过程

### 6.1 All-linear

```text
overall trainer train_loss = 1.35700671
runtime = 222.0008 s
peak GPU memory from monitor = 13.42 GiB
```

dev suffix loss：

| Step | Dev loss |
|---:|---:|
| 25 | 1.4573 |
| 50 | 1.2529 |
| 75 | 1.2099 |
| 100 | 1.1770 |
| 125 | 1.1782 |

step 100 到 125 只有约 0.1% 的轻微上升，更符合平台期，而不是清晰的过拟合证据。主 checkpoint 仍使用预先固定的 step 125，而不是事后选择最低 dev-loss step。

### 6.2 Attention-only

```text
overall trainer train_loss = 1.46715295
runtime = 180.1102 s
peak GPU memory from monitor = 13.02 GiB
```

dev suffix loss：

| Step | Dev loss |
|---:|---:|
| 25 | 1.6539 |
| 50 | 1.3949 |
| 75 | 1.3058 |
| 100 | 1.2732 |
| 125 | 1.2680 |

attention-only 在五个同口径检查点上的 dev loss 都高于 all-linear，但曲线仍持续下降。由于实验要求同训练预算，不能在看到结果后单独延长 attention-only；延长训练应作为新的实验。

### 6.3 效率对比

| 指标 | All-linear | Attention-only |
|---|---:|---:|
| trainable parameters | 10.38M | 3.19M |
| adapter 文件大小 | 41.6 MB | 12.8 MB |
| formal training time | 222.0 s | 180.1 s |
| peak GPU memory | 13.42 GiB | 13.02 GiB |

attention-only 的参数与 adapter 大小约减少 69%，训练时间约减少 19%；显存只减少约 0.4 GiB，因为冻结 base model、activation 和其他运行状态仍占据主要显存。

## 7. Dev 结果与模型选择

| 模型 | Raw EM | Normalized EM | VQA accuracy |
|---|---:|---:|---:|
| Base | 0.205 | 0.210 | 0.306 |
| Attention-only LoRA | 0.340 | 0.340 | 0.466 |
| All-linear LoRA | **0.390** | **0.390** | **0.513** |

all-linear 与 attention-only 的逐样本 dev 配对结果：

```text
all-linear correct / attention-only wrong = 15
attention-only correct / all-linear wrong = 5
both correct = 63
both wrong = 117
identical normalized predictions = 156 / 200
```

all-linear 在 primary 与 secondary dev 指标上都更高，因此在查看 LoRA test 结果之前冻结：

```text
selected checkpoint = outputs/a4/lora_formal_all_linear/checkpoint-125
selection criterion = highest frozen-dev normalized EM; VQA as secondary
attention-only role = dev-only efficiency ablation
```

pre-test selection manifest 明确记录 `lora_test_metrics_used_for_selection = false`。

## 8. Frozen test 主结果

最终只对预先选中的 all-linear checkpoint-125 进行 LoRA test inference；attention-only 不追加 test 模型比较。

| 指标 | Base | All-linear LoRA | 绝对提升 |
|---|---:|---:|---:|
| Raw exact match | 0.2367 | 0.4333 | +0.1967 |
| Normalized exact match | 0.2400 | **0.4467** | **+0.2067** |
| VQA accuracy | 0.3480 | **0.5673** | **+0.2193** |

逐样本配对统计：

```text
base wrong → LoRA correct = 71
base correct → LoRA wrong = 9
both correct = 63
both wrong = 157
net normalized-EM gain = 62 samples
predictions changed = 185 / 300
VQA improved / worsened / unchanged = 89 / 12 / 199
```

补充的 paired analysis：

```text
normalized-EM delta paired-bootstrap 95% interval ≈ [0.153, 0.260]
VQA delta paired-bootstrap 95% interval ≈ [0.170, 0.269]
EM McNemar exact p ≈ 4.4e-13
```

Bootstrap 使用固定随机种子 42、20,000 次成对重采样。这些统计支持当前 test split 上的提升，但不能替代跨 seed 与跨数据集复现。

LoRA 的 raw EM 为 130/300，normalized EM 为 134/300，normalization 只额外挽救 4 条。因此主要收益来自答案内容和答案选择变化，而不是标点、冠词或大小写清洗。

## 9. 错误分析

在 9 条 `base correct → LoRA wrong` 的 normalized-EM 回退中，不能把所有 EM=0 都解释为能力退化。

### 较可信或中等可信的语义回退

- `front → engine`：问题询问公交车缺失部位；图片与标注集中于 front、grill、windshield、grate，无标注支持 engine，属于较强语义回退；
- `painted → plastic`：图片更支持白色涂装，8/10 标注为 painted、2/10 为 plastic，属于中等可信回退；
- `legs → back`：6/10 标注 legs、4/10 标注 arms，无标注支持 back，但问题本身带有一定主观性。

### 主要属于评估或答案粒度边界

- `dolphins → dolphin`：单复数差异，LoRA 的 VQA accuracy 仍为 1；
- `tour → tour bus`：LoRA 答案更完整；
- `terrier → jack russell`：更具体的犬种，且部分标注者支持；
- `annuals → annual`：词形变化，语义基本相同；
- `jump → ollie`：图片显示滑板动作，ollie 可能比 jump 更具体；
- `cars → motorcycles`：图片后方是 Honda、前景为摩托车；Honda 同时生产汽车和摩托车，LoRA 答案语义成立，即使十名标注者都使用 cars。

错误审查应遵循：

```text
EM transition
→ 查看十人答案分布
→ 判断同义、词形、上下位和具体程度
→ 查看图片是否支持多个答案
→ 最后判断是否属于真实语义回退
```

## 10. 直接证据、合理推断与尚未证明

### 直接证据

- train/dev/test 按 image group 划分，三组 image ID 两两无交集；
- batch mask、causal shift 和手工 suffix CE 与模型 loss 完全一致；
- LoRA trainable names、数量、dtype 和冻结模块经过 preflight；
- 两种 LoRA 配置的核心训练参数相同，target modules 是唯一科学变量；
- all-linear 在 frozen dev 上优于 attention-only，并在 LoRA test 生成前完成模型冻结；
- all-linear 在 300 条 frozen test 上显著高于 base；
- 主要收益来自逐样本答案改变，不是 normalization。

### 合理推断

- LoRA 改善了当前 OK-VQA split 上的短答案生成和任务相关答案选择；
- 在相同训练预算下，MLP LoRA 对当前任务提供了 attention-only 之外的额外收益；
- all-linear 更适合当前以准确率为主的实验目标，attention-only 则提供更小的 adapter 和更短的训练时间。

### 尚未证明

- 提升能迁移到其他 VQA 数据集或其他多模态任务；
- 模型获得了通用世界知识，而不是学习了 OK-VQA 的答案分布和表达方式；
- 单一 seed、单一 split 的结果具有跨运行稳定性；
- 更长训练、更大数据量或不同 rank/learning rate 下仍保持相同 target-module 排序；
- 每个 exact-match 回退都是真实能力下降。

## 11. 最终结论

在 image-disjoint 的 300 条 frozen OK-VQA test 上，all-linear LoRA 将 base 的 normalized exact match 从 0.2400 提升到 0.4467（+0.2067），VQA accuracy 从 0.3480 提升到 0.5673（+0.2193），raw exact match 从 0.2367 提升到 0.4333。

在 frozen dev 对照中，all-linear 的 normalized EM/VQA 为 0.390/0.513，高于 attention-only 的 0.340/0.466，因此本实验优先选择 all-linear。代价是 all-linear 的参数和 adapter 大约是 attention-only 的 3.25 倍，训练时间更长；但峰值显存只高约 0.4 GiB。

本实验只使用一个 OK-VQA split、一个 seed 和 1000 条训练样本，也没有进行跨数据集 transfer。当前结论应限定为：**LoRA 改善了这个固定 OK-VQA 实验设置中的答案生成能力；尚不能外推为通用多模态知识能力提升。**

## 12. 关键复现入口与产物

环境准备在每个新终端执行一次：

```bash
source .venv/bin/activate
set -a
source .env
set +a
```

关键入口：

| 阶段 | 脚本 |
|---|---|
| split 生成、审计与确定性复现 | `scripts/06_prepare_a2_data.py` |
| base dev/test inference | `scripts/07_a2_base_infer.sh` |
| batch trace | `scripts/08_trace_a3_batch.py` |
| suffix-loss trace | `scripts/09_trace_a3_loss.py` |
| LoRA target preflight | `scripts/10_inspect_a4_lora_targets.py` |
| all-linear formal training | `scripts/13_a4_lora_formal_train.sh` |
| all-linear dev inference | `scripts/16_a4_formal_dev_infer.sh` |
| attention-only training | `scripts/17_a5_attention_lora_train.sh` |
| attention-only dev inference | `scripts/18_a5_attention_dev_infer.sh` |
| selected all-linear test inference | `scripts/19_a6_selected_test_infer.sh` |

这些 formal wrapper 默认拒绝覆盖已有实验产物。不要在原输出路径上直接重跑；复现实验应使用新的输出目录并保留原始 checksum。

关键产物：

| 产物 | 路径 | SHA256 |
|---|---|---|
| A2 manifest | `data/a2/manifest.json` | `3a6d694cf88b0829625581532c7330e52ad74f051218d6822ed851cb163205da` |
| Evaluation config | `data/a2/eval_config.json` | `26cf2921d0960d44af596c1287f0648be464a5b24bcced4cc88c80168d675502` |
| Base dev metrics | `outputs/a2/base_dev_metrics.json` | `77c459eca87e3efa1cedfabd23eef297e66716ae7e068f831b14ea1287d64cd1` |
| Base test metrics | `outputs/a2/base_test_metrics.json` | `0c1283866155a90a210efe9130c42f3184611fe459c0d1db4dc1aa35f9ed839b` |
| All-linear dev metrics | `outputs/a4/formal_all_linear_dev_metrics.json` | `ce111ebf7f846ad7797a19654383381a3abe66fbeffc16ea02c1d58a510f7199` |
| Attention-only dev metrics | `outputs/a5/formal_attention_only_dev_metrics.json` | `7a6fec89991d5b7ea2e5b5496422b0ffcf14226c0813bc1fabd0ae7a166cc008` |
| Pre-test model selection | `outputs/a6/model_selection_pretest.json` | `731c3c71f4099e597b32e7dae95d976bdab1507e7c08de48a3ce23a2cc2288d9` |
| Final test metrics | `outputs/a6/formal_all_linear_test_metrics.json` | `92e8f109a67eada65fc169051fafb32f91188996e90a35f3de87beb46e77fd80` |
| Selected adapter weights | `outputs/a4/lora_formal_all_linear/checkpoint-125/adapter_model.safetensors` | `bbbd9f8c85167849b75711acbad2167a573aadc22120355f28f52b942b929a4b` |

完整逐样本 test 预测位于：

```text
outputs/a6/formal_all_linear_test_predictions.jsonl
```

下一轮研究应作为新实验开始，优先考虑多 seed 稳定性验证和跨数据集 transfer；不能再根据当前 test 结果调整本轮 checkpoint、prompt、decoding、normalization 或 metric。
