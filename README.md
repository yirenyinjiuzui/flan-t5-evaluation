# When should FLAN-T5 decline to answer?

**LoRA got 22 more passage questions right out of 350 than zero-shot prompting.** The model made 18 more correct decisions to decline when the passage lacked an answer. On answerable questions, the net gain was four exact matches. It also declined 19 more answerable questions.

[Open the live demo](https://yirenyinjiuzui.github.io/flan-t5-evaluation/) · [Explore the results](#explore-the-results) · [Compare tasks](#three-tasks-one-test-set) · [Score your own predictions](#score-your-own-predictions)

![The same 350 questions, scored in pairs. LoRA gained 34 exact matches and lost 12 against zero-shot.](preview.png)

## Explore the results

Choose a task, then compare two methods on the same questions. Each square represents one question, grouped by outcome.

For offline use, [download the ZIP](https://codeload.github.com/yirenyinjiuzui/flan-t5-evaluation/zip/refs/heads/main), extract it and open `explore.html` in a browser. Both versions support English and Chinese.

Start with **Zero-shot → LoRA** on the passage task. Of 350 questions, both runs got 174 right and 130 wrong. LoRA fixed 34 errors and introduced 12. Looking at the same questions side by side explains the net change.

| Outcome | Zero-shot | One-shot | LoRA |
| --- | ---: | ---: | ---: |
| Exact answers on 290 answerable questions | 176 | 169 | 180 |
| Correct declines on 60 unsupported questions | 10 | 13 | 28 |
| Wrong declines on 290 answerable questions | 1 | 6 | 20 |
| Total exact matches out of 350 | 186 | 182 | 208 |

**Were all 20 wrong declines lost correct answers?** Five of those questions had been answered correctly by the zero-shot model. On the remaining 15 it had already given 14 incorrect answers and one decline. Wrong declines are a subset of errors, so subtracting them again from the exact-match total would count those errors twice.

## Three tasks, one test set

Our three-person team compared zero-shot prompting, one example per task and a LoRA fine-tune of FLAN-T5-base on the same 1,007 questions. I explained instruction tuning in our presentation. The training runs and original results belong to the team. I used Codex to prepare this separate portfolio analysis and the offline comparison tool.

| Task | Zero-shot | One-shot | LoRA |
| --- | ---: | ---: | ---: |
| Passage QA · 350 | 186 (53.14%) | 182 (52.00%) | 208 (59.43%) |
| Short QA · 330 | 15 (4.55%) | 13 (3.94%) | 17 (5.15%) |
| Math · 327 | 4 (1.22%) | 4 (1.22%) | 5 (1.53%) |

In the passage task the dataset supplied the context. These results measure answer generation and abstention. Document retrieval was outside the experiment. Math remained difficult for all three methods.

### What the comparison can tell us

- The team used 768 training examples, 256 per task, and 96 validation examples. The LoRA adapters targeted query and value projections with rank 8, alpha 16 and dropout 0.05. Training ran for one epoch and 96 optimizer steps.
- Each run used greedy decoding. With the 512-token input limit, 167 one-shot inputs were truncated, compared with 28 for each of the other runs across all three tasks. The one-shot comparison therefore also reflects a change in available context.
- This is one run per method. Results are descriptive. No training rerun or new generation is required to explore them.

## Score your own predictions

Use Python 3.10 or newer. Everything runs locally with the standard library. Start with [six fictional rows](example.csv). Choose fresh output paths each time.

```sh
python evaluate.py example.csv --out private/sample
python build.py --data private/sample --out private/example.html
python -m unittest -v test_evaluation
```

Open `private/example.html` to inspect the sample. Run `python build.py` without arguments to rebuild the published view as `local.html`.

| Input column | What to supply |
| --- | --- |
| `id` | One unique question ID per row |
| `task` | `passage`, `short` or `math` |
| `answers` | A JSON list of accepted strings. Use only `["UNANSWERABLE"]` for an unsupported passage question. |
| `zero`, `one`, `lora` | Aligned model predictions for this question. A blank prediction counts as a miss. |

[The scorer](evaluate.py) applies Unicode NFKC normalization, case folding and whitespace normalization. Punctuation matters. For free text it takes the best token F1 across accepted answers. An unsupported question needs the exact abstention token after normalization. Math accepts numbers or fractions within 0.000001 of a reference.

## What is reproducible

[Grouped outcomes](outcomes.csv) count each combination of task group and prediction states. A `hit` includes a correct decline. A `decline` is a wrong refusal on an answerable passage question. A `miss` covers the remaining errors. [Task metrics](metrics.csv) include correct counts and mean token F1 for text tasks.

The published groups reproduce the paired comparisons. Token F1 needs the original text for independent recalculation. I checked the scorer against all 3,021 archived predictions and reference sets before aggregation. The public files omit original questions, answers, predictions, sample IDs, notebooks, team submissions and weights.
