# A2 导师执行指南：数据与 Base Evaluation

本阶段约 3 小时 active work。目标不是得到一个高分，而是建立可审查的证据链：

```text
raw OK-VQA row
→ image-grouped split
→ frozen model input
→ raw prediction
→ two distinct normalization/metric paths
→ traceable prediction record
```

50 条既有 smoke baseline 只证明基础设施能运行，不作为正式性能证据，也不整体重跑。

## 0. 进入 A2

在项目根目录执行：

```bash
source scripts/activate_project.sh
```

每个新终端只需执行一次。该入口等价于激活项目 `.venv`，然后在项目根目录以
`allexport` 方式读取 `.env`；它还会打印实际 Python、模型和缓存路径，便于确认
变量已进入当前 shell。必须使用 `source`，不能写成
`bash scripts/activate_project.sh`，因为子 shell 无法修改父 shell 的环境。

固定的科学选择为：

- 数据：`swift/OK-VQA_train`，revision `master`；
- split seed：`42`；
- train/dev/test：精确 `1000/200/300` 条，按 `id_image` 分组；
- primary metric：对 `answers[0]` 的 normalized exact match；
- secondary metric：十标注者 official VQA accuracy；
- controlled replay：从既有 smoke 输出匹配回原始数据的前 5 条，其 image groups 不进入 formal split。

## 1. 生成固定数据并查看五条样本（约 25 分钟）

这是关键命令，由研究者亲自运行并观察完整输出：

```bash
python scripts/06_prepare_a2_data.py prepare \
  --dataset swift/OK-VQA_train \
  --seed 42 \
  --train-size 1000 \
  --dev-size 200 \
  --test-size 300 \
  --output-dir data/a2
```

重点观察：source rows、unique images、三个 split 的实际行数、seed、输出目录，以及是否有图片解码或 smoke/source 匹配错误。不要打开 `test.jsonl`。

然后执行审计：

```bash
python scripts/06_prepare_a2_data.py audit \
  --manifest data/a2/manifest.json
```

应看到：

```text
A2 audit: PASS
train=1000, dev=200, test=300, audit=5
train/dev=0, train/test=0, dev/test=0
```

查看 `data/a2/audit_samples.jsonl` 中五条记录及其 `image_path` 对应图片。对每条先自行说明：

1. `sample_id`、`question_id` 和 `image_id` 分别标识什么；
2. 图片与 question 是否匹配；
3. `reference_answer` 为什么等于 `answers[0]`；
4. 十个答案是否一致，分歧会怎样影响 EM 与 VQA accuracy。

完成后先停下，把你的观察交给导师审查，再进入 controlled replay。

## 2. Controlled Replay（约 20 分钟）

```bash
bash scripts/07_a2_base_infer.sh controlled
```

运行时确认：

- 加载的是 `AI-ModelScope/paligemma2-3b-pt-224@master`；
- 数据量是 5；
- backend、dtype、temperature、max tokens 与日志开头的冻结命令一致；
- raw、enriched、metrics 和 log 四类产物路径明确。

脚本会打印五条预测。你先判断每条的 normalized EM 和 VQA score，再解释至少一个“语义可能接近但 EM=0”的案例。不要只报告总分。

## 3. Split 复现证明（约 45 分钟）

重新执行完全相同的 prepare 参数并增加：

```bash
--verify-existing
```

该模式只在临时目录重建并逐文件比较，不覆盖 `data/a2`。应看到：

```text
A2 reproducibility check: PASS
```

随后闭卷解释：

- 为什么 question-level random split 仍可能泄漏；
- 为什么 11 个双问题 image groups 必须整体移动；
- seed、source fingerprint、artifact checksum 分别证明什么、不证明什么。

## 4. Dev 审查与评估冻结（约 60 分钟）

在运行前检查 `data/a2/eval_config.json`，确认 model、template、preprocessing、decoding 和两套 metric 不再改变。然后运行：

```bash
bash scripts/07_a2_base_infer.sh dev
```

脚本打印前 20 条 dev 预测。至少识别以下类别中的实际案例：明显正确、格式差异、知识错误、标注歧义、normalization 改变判定。先写自己的判断，再由导师寻找反例。

必须能说明：

- EM 只和 `answers[0]` 比较；
- VQA accuracy 使用十答案 leave-one-out consensus；
- 两套 normalizer 独立，不能拿一个指标的 normalized string 计算另一个指标。

## 5. Formal Test（约 30 分钟）

只有 dev 审查通过且配置冻结后运行：

```bash
bash scripts/07_a2_base_infer.sh test
```

test 模式不打印逐样本内容。当前只确认完整性、总指标、checksum 和 prediction→source 可追溯性；不要根据 test 样本修改 prompt、decoding、metric 或后续 LoRA 配置。

## 6. A2 Exit Gate（约 15 分钟）

闭卷回答：

1. smoke score 为什么不是正式证据？
2. 如何证明三个 split 没有 image-level leakage？
3. SWIFT 使用十答案中的哪个作为 label？
4. normalized EM 与 VQA accuracy 为什么可能不同？
5. 怎样从一条 prediction 反查 source sample、image 和十个 references？
6. test 出现后哪些变量不能再调整？

三个 split、manifest、audit、dev 20 条审查、formal base result 和上述回答全部通过后，才进入 A3 batch/suffix loss。
