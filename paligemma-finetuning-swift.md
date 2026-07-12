
# Phase A — PaliGemma 2 + SWIFT LoRA

> 预算：15–20h
> 当前状态：A2～A6 已完成，最终结果见 `summry.md`
> 阶段结果：完成一次可复现的 `base → LoRA → ablation → memo`

## 1. 这一阶段解决什么问题

Phase A 的目的不是训练最强 VQA 模型，而是建立一套可迁移的 multimodal fine-tuning 能力：

> 能追踪真实训练数据如何变成 loss，能用固定评估比较微调前后，并能用一个受控实验得出不过度解释的结论。

本阶段完成后，你应当拥有：

- 固定的数据划分与评估脚本；
- PaliGemma 2 base 和 LoRA 的可比结果；
- 一份真实 batch / suffix loss trace；
- 一个单变量 LoRA ablation；
- 一页实验结论。

暂时不做：full fine-tuning、训练 vision tower、QLoRA、扩大图像分辨率、自制大数据集或追求 VQAv2 排名。

## 2. 总体路线

```text
官方文档与环境确认
→ 数据审计与 base baseline
→ batch / loss trace
→ LoRA smoke 与 formal run
→ fixed evaluation 与 ablation
→ failure analysis 与 memo
```

是否进入下一步由交付物决定，不由“看完了多少资料”决定。

## 3. 固定实验选择

| 项目 | 本阶段选择 |
| --- | --- |
| Base model | `AI-ModelScope/paligemma2-3b-pt-224` |
| Task | `image + question → short answer` |
| Smoke data | `swift/OK-VQA_train#50` |
| Formal data | 从 OK-VQA 固定约 1000 / 200 / 300 条 train/dev/test |
| Split | 按 image 分组，禁止同一图像跨 split |
| Training | bf16 LoRA，冻结 vision tower 与 aligner |
| Formal LoRA | LLM `all-linear`，`rank=8` |
| Primary metric | normalized exact match |
| Ablation | `all-linear` vs attention-only LoRA |
| Environment | 本地编辑；云端 Linux 下载、训练与评估 |

如果正式数据只保留单个答案，报告 exact match；只有保留每题 10 个 annotator answers 时，才额外报告官方 VQA accuracy。

## 4. 六个里程碑

| 里程碑 | 预算 | 核心任务 | 交付物 |
| --- | ---: | --- | --- |
| A1 | 2h | 官方阅读与环境锁定 | 阅读卡、版本记录 |
| A2 | 3h | 数据审计、固定 split、base baseline | 三个 JSONL、base result |
| A3 | 2.5h | 真实 batch 与 suffix loss trace | 一页 batch trace |
| A4 | 4h | LoRA smoke 与 formal run | 可加载 adapter、训练记录 |
| A5 | 4h | fixed evaluation、ablation、错误分析 | 结果表、错误样本 |
| A6 | 2h | 实验 memo 与闭卷检查 | 一页 memo |

总 active work 约 17.5h。模型下载和训练等待时间单独记录，不用等待时间填充更多理论内容。

### A1 — 官方阅读与环境锁定

阅读范围：

- PaliGemma 2：architecture、PT checkpoint、input/output、suffix loss；
- SWIFT：model/dataset support、multimodal data format、LoRA freeze flags；
- VQA：answer normalization 与官方 accuracy 的适用条件。

跳过：JAX/TPU 实现、完整预训练流程和无关 benchmark 细节。

需要确认：

- 当前云主机上的 `ms-swift`、PyTorch、Transformers、CUDA 版本；
- 当前版本仍支持模型 ID 与 `swift/OK-VQA_train`；
- `target_modules` 和三个 freeze flags 的实际语义。

通过条件：能闭卷解释 PT / FT / mix 的区别，以及为什么 answer 之外的 token 不应进入 loss。

### A2 — 数据与 base baseline

先用 50 条 built-in samples 验证模型、数据和推理链路，再生成 formal split。

formal split 要求：

- train/dev/test 固定且互斥；
- 按 `image_id` 或 image path 分组；
- 保存样本 ID、split seed 和实际数量；
- JSONL 使用云主机 Linux 图像路径；
- test 不参与 prompt、checkpoint 或超参数选择。

在训练前冻结唯一 eval pipeline，并生成正式 base predictions。

通过条件：能够证明没有 image-level leakage，base 的每条预测都能追溯到 test sample。

### A3 — Batch 与 loss trace

必须从真实 collator 取得一个 batch，记录：

```text
pixel_values
input_ids
attention_mask
labels
```

追踪路径：

```text
raw sample
→ processor / tokenizer
→ SigLIP
→ projector
→ Gemma decoder
→ logits
→ shifted suffix loss
```

重点检查：shape、dtype、device、`labels == -100` 的位置，以及 shift 后 logits 与 target 是否对齐。

通过条件：能闭卷画出 batch 到 scalar loss 的路径，并说明每个 tensor 的语义。

### A4 — LoRA smoke 与 formal run

Smoke run 只验证：

```text
forward → backward → optimizer → save → new process load → inference
```

Smoke 通过后，使用固定 train/dev 运行 `all-linear` formal LoRA。记录：

- exact config 与命令；
- trainable parameters；
- train/dev loss；
- peak VRAM 与 wall time；
- base 与 adapter checkpoint identity。

必须实际检查 trainable parameter names，确认 vision tower 与 aligner 没有被训练。

通过条件：adapter 可以在新进程中加载并完成推理，formal run 可由保存的配置重跑。

### A5 — Evaluation、ablation 与错误分析

使用完全相同的 test、prompt、decoding 和 eval script 比较：

1. base；
2. formal `all-linear` LoRA；
3. attention-only LoRA。

Ablation 只改变：

```text
all-linear
vs
q_proj + k_proj + v_proj + o_proj
```

其余数据、rank、alpha、optimizer steps、seed 和 evaluation 全部固定。

除分数外，还要比较 trainable parameters、显存和训练时间。随机检查至少 30 个错误，区分 perception、reasoning、format、language prior、annotation ambiguity 与 preprocessing 问题。

通过条件：三个结果可由同一个 eval entry point 生成，任何指标差异都能回到具体样本。

### A6 — Memo 与阶段退出

一页 memo 只回答：

```text
改变了什么？
为什么可能有效？
证据是什么？
训练成本如何变化？
哪些失败被修复，哪些新错误出现？
这次实验仍不能说明什么？
```

不要把一次小数据实验写成普遍结论。

## 5. 实验纪律

1. Smoke result 不作为正式性能证据。
2. Base 与 LoRA 从同一个 base checkpoint 出发。
3. Test 第一次运行前冻结 prompt、normalization 和 decoding。
4. Test 结果出现后不再调整训练参数。
5. 每次只改变一个实验轴。
6. Loss 用于诊断；held-out metric 与错误案例用于支持结论。
7. 命令在 A1 根据当前版本生成并保存，不在计划中维护大段易过期命令。

## 6. Exit criteria

- [ ] 固定且互斥的 train/dev/test 已保存；
- [ ] base、formal、ablation 使用同一 eval pipeline；
- [ ] 真实 batch 的 suffix mask 与 shift 已验证；
- [ ] vision tower 和 aligner 的 trainable parameters 为 0；
- [ ] adapter 能保存、重新加载并推理；
- [ ] 三组结果包含指标、成本和错误案例；
- [ ] 一页 memo 明确区分 evidence、inference 与 limitation；
- [ ] 能闭卷重建 `sample → batch → loss`。

全部通过后结束 Phase A，进入 Phase B 的 robot observation、state 与 action 数据追踪，不继续扩大 VQA 实验。

## 7. 官方资源

- [PaliGemma 2 model card](https://ai.google.dev/gemma/docs/paligemma/model-card-2)
- [Google PaliGemma fine-tuning guide](https://ai.google.dev/gemma/docs/paligemma/fine-tuning-paligemma)
- [SWIFT supported models and datasets](https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html)
- [SWIFT command-line parameters](https://swift.readthedocs.io/en/latest/Instruction/Command-line-parameters.html)
- [SWIFT custom dataset](https://swift.readthedocs.io/en/latest/Customization/Custom-dataset.html)
- [VQA official evaluation](https://visualqa.org/evaluation.html)

## 8. 当前下一步

先执行 A1，不运行训练。

本次只交付一页阅读卡，回答：

1. `image + question + answer` 如何形成 suffix loss？
2. 哪些 token 应该被设为 `-100`，为什么？
3. 当前 freeze 配置下，LoRA 应该出现和不应该出现在哪些模块？

闭卷回答通过后，再进入 A2。
