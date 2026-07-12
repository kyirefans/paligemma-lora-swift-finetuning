# Before / After Review

Use the same sample set for baseline and adapter inference.

| Metric | Base | LoRA | Notes |
| --- | ---: | ---: | --- |
| Format accuracy |  |  | Short answer and valid format |
| Obvious correctness |  |  | Manual check on visible samples |
| Hallucination count |  |  | Fabricated or off-question answers |

## Notes

- This is a smoke-level comparison, not a benchmark.
- Keep a fixed JSONL test set before reporting formal numbers.
- Do not train on the fixed test set.
