# LLM Sentiment Evaluation Harness

## What this is

An evaluation harness, not a classifier. It measures how well LLMs label tweet sentiment
(positive / neutral / negative) and asks whether **prompt design or model choice** matters more,
using a controlled 3×2 (three models × two prompts) on the same 200 human-labelled tweets.
Every run is scored per class, and the errors were read and explained.
Short answer: on 200 tweets, neither the prompt nor the model moves accuracy by a statistically
detectable amount. What the model changes is *which* tweets get which answer. DeepSeek disagrees with
the other two models on 43–61 tweets, two to three times what a prompt swap changes (18–25). Qwen and
Nemotron behave almost identically, and each model family has its own stable way of getting "neutral" wrong.

**v2 Part 1** re-ran the same 200 tweets with each model's native reasoning on, and repeated one cell
ten times. Reasoning still doesn't move accuracy, but it makes the models **converge**: DeepSeek and Qwen
stop disagreeing about neutral (58 → 24 different answers on few-shot). Rerunning an identical
temperature-0 run changes about 6 answers, so a quarter to a third of v1's prompt effect was noise,
while the model effect sits well above it. Across their 19 paired significance tests on the 200, none is significant.

**v2 Part 2** tested a fix from v1's failure analysis on 800 fresh tweets in their natural mix (half
neutral), with three hypotheses registered before any call; one held. Defining neutral in the prompt ("an
opinion, a demand, or bad news stated without emotional language is neutral") raised Qwen's neutral recall
from 0.39 to 0.70 and its accuracy by 6.6 points (p < 0.001). That closed a 6-point gap to DeepSeek that comes
from the class mix: on v1's balanced sample Qwen was ahead. The prompt did
nothing significant for DeepSeek, and reasoning cost DeepSeek 4.6 points (p = 0.006, exploratory). Most remaining errors are tweets
the annotators labelled inconsistently: the prompt fixed flatly reported bad news, but for plain-worded
opinions it only moved the errors to the other side of the line.

## Dataset

TweetEval sentiment (`cardiffnlp/tweet_eval`, config `sentiment`), test split: 12,284 tweets.

200 examples sampled with seed 42, **balanced per class**: 67 negative / 67 neutral / 66 positive.
A plain random 200 gave only 32 positive, too few for per-class metrics to mean anything.
The full test split is 3,972 negative (32%) / 5,937 neutral (48%) / 2,375 positive (19%), so
accuracy here is on a balanced set, not the natural distribution.

`id` in `data/sample_200.jsonl` is the row's index in the original test split. Labels are mapped from
integers to strings once, in `src/load_data.py`, from the dataset's own metadata.

## Method

| | Provider | Model | Reasoning off (v1) | Reasoning on (v2 Part 1) |
|---|---|---|---|---|
| **DeepSeek** | DeepSeek API | `deepseek-flash` (DeepSeek-V4.1-Flash) | `thinking: {type: disabled}` | `thinking: {type: enabled}`, `reasoning_effort: high` |
| **Groq** | Groq | `qwen/qwen3.8-27b` | `reasoning_effort: none` | `reasoning_effort: high` |
| **Nemotron** | NVIDIA API | `nvidia/nemotron-3-ultra-550b-a55b` | `enable_thinking: false` | not run (about 20 s per call) |

- **Reasoning.** All three models reason by default. v1 turned it off to measure direct answers; on Groq
  this ruled out `gpt-oss-120b` / `20b`, which can't turn reasoning off. v2 Part 1 turns on the models'
  **native** reasoning (not a "think step by step" prompt): the trace comes back in its own field, so the
  answer is still a bare label and every trace is logged. On Groq's Qwen, `reasoning_effort: default` or
  leaving it out gives *no* reasoning; only `low` / `medium` / `high` do. "High" is DeepSeek's own default level.
- **Same settings everywhere:** temperature 0, one user message per tweet; `max_tokens` 50 with reasoning
  off, 4,000 with it on. The one exception is the self-consistency runs, at temperature 0.7.
  v1 ran in November 2026, Part 1's reasoning runs on 25 November, and its repeat runs on 6 December.
- **Prompts.** [`prompts/zero_shot.txt`](prompts/zero_shot.txt) asks for exactly one word.
  [`prompts/few_shot.txt`](prompts/few_shot.txt) is the same instruction word for word plus three
  examples, one per class, drawn at random (seed 42) from the **train** split (train ids 33445, 8027, 2095)
  and checked not to appear anywhere in the test split. They were not hand-picked.
- **Parsing.** Lowercase the reply; if exactly one of the three label words appears, that's the label,
  otherwise `unparseable`. Unparseable replies are **counted as wrong**. The raw reply is always kept.
  In practice all 4,000 replies, across v1 and v2 Part 1, were a bare lowercase label, so the parser's
  leniency never mattered.
- **Statistics.** 95% confidence intervals use the normal approximation (about ±6 points at n = 200).
  Runs are compared with an exact McNemar test, since every run sees the same tweets. Repeat runs are
  summarised by their accuracy spread and how many tweets change label ([`src/repeats.py`](src/repeats.py)).

## Results

| Accuracy (macro F1) | Zero-shot | Few-shot | Zero-shot + reasoning | Few-shot + reasoning |
|---|---|---|---|---|
| **DeepSeek** | 0.680 (0.683) | 0.700 (0.704) | 0.695 (0.682) | **0.735** (0.727) |
| **Groq** | **0.735** (0.716) | 0.710 (0.684) | 0.725 (0.718) | **0.735** (**0.728**) |
| **Nemotron** | 0.715 (0.689) | 0.730 (0.723) | — | — |

Each accuracy is about ±0.06 (95% CI). Unparseable replies: **0 in every cell**, so on these models
neither the prompt nor reasoning had any visible effect on output format. The reasoning columns are
v2 Part 1, covered in [their own section](#v2-part-1-native-reasoning) below; the rest of this section is v1.

| Run | neg P | neg R | neg F1 | neu P | neu R | neu F1 | pos P | pos R | pos F1 |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek zero | 0.74 | 0.79 | 0.76 | 0.53 | 0.72 | 0.61 | 0.95 | 0.53 | 0.68 |
| DeepSeek few | 0.78 | 0.79 | 0.79 | 0.55 | 0.73 | 0.63 | 0.88 | 0.58 | 0.70 |
| Groq zero | 0.69 | 0.91 | 0.79 | 0.76 | 0.42 | 0.54 | 0.77 | 0.88 | 0.82 |
| Groq few | 0.65 | 0.93 | 0.76 | 0.72 | 0.34 | 0.46 | 0.79 | 0.86 | 0.83 |
| Nemotron zero | 0.67 | 0.94 | 0.78 | 0.73 | 0.36 | 0.48 | 0.77 | 0.85 | 0.81 |
| Nemotron few | 0.68 | 0.91 | 0.78 | 0.68 | 0.51 | 0.58 | 0.85 | 0.77 | 0.81 |

**Paired comparisons** (same 200 tweets):

| What changes | Comparison | Answers that differ | McNemar p |
|---|---|---|---|
| Prompt | DeepSeek zero → few | 25 | 0.54 |
| Prompt | Groq zero → few | 18 | 0.30 |
| Prompt | Nemotron zero → few | 20 | 0.65 |
| Model, zero-shot | DeepSeek vs Groq | 61 | 0.19 |
| Model, zero-shot | DeepSeek vs Nemotron | 60 | 0.43 |
| Model, zero-shot | Groq vs Nemotron | 19 | 0.48 |
| Model, few-shot | DeepSeek vs Groq | 58 | 0.89 |
| Model, few-shot | DeepSeek vs Nemotron | 43 | 0.43 |
| Model, few-shot | Groq vs Nemotron | 24 | 0.52 |

- **No difference is significant.** The smallest p is 0.19; at n = 200 a gap of a few points is noise.
- **Model family matters more than the prompt for which tweets get which answer.** Swapping the prompt
  changes 18–25 answers. Swapping DeepSeek for either other model changes 43–61. Groq and Nemotron
  differ on only 19–24, about the same as a prompt swap.
- **Each family fails on neutral in its own direction, under both prompts.** DeepSeek uses neutral as a
  fallback (neutral recall 0.72–0.73, but positive recall only 0.53–0.58: positive tweets drift to
  neutral). Qwen and Nemotron avoid neutral (recall 0.34–0.51) and push neutral tweets to negative.
- **Size didn't help.** Nemotron (550B total, 55B active) scored about the same as Qwen 27B. Few-shot
  did lift Nemotron's neutral recall (0.36 → 0.51, +10 tweets), but it lost 5 positives to neutral, so
  accuracy rose only 1.5 points. It is the only model whose per-class pattern the prompt visibly moved.

Confusion matrices (rows = gold, columns = predicted):

**DeepSeek, zero-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 53 | 14 | 0 |
| **neutral** | 17 | 48 | 2 |
| **positive** | 2 | 29 | 35 |

**DeepSeek, few-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 53 | 14 | 0 |
| **neutral** | 13 | 49 | 5 |
| **positive** | 2 | 26 | 38 |

**Groq, zero-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 61 | 3 | 3 |
| **neutral** | 25 | 28 | 14 |
| **positive** | 2 | 6 | 58 |

**Groq, few-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 62 | 3 | 2 |
| **neutral** | 31 | 23 | 13 |
| **positive** | 3 | 6 | 57 |

**Nemotron, zero-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 63 | 2 | 2 |
| **neutral** | 28 | 24 | 15 |
| **positive** | 3 | 7 | 56 |

**Nemotron, few-shot**

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 61 | 5 | 1 |
| **neutral** | 25 | 34 | 8 |
| **positive** | 4 | 11 | 51 |

## Failure analysis

Best run by accuracy: Groq `qwen/qwen3.8-27b`, zero-shot, 53 errors out of 200. (Nemotron few-shot has
the best macro F1, 0.723 vs 0.716; that gap is noise.) I read all 53 and put each into one bucket
(every tweet, with all three models' answers: [`results/groq_zeroshot_errors.md`](results/groq_zeroshot_errors.md)).

| Bucket | Errors |
|---|---|
| Takes a side; gold ignores the stance | 16 |
| Factual / promo: unclear neutral vs positive | 10 |
| Bad news in a flat, factual tone | 9 |
| Sarcasm, irony, humour | 8 |
| Missing context, truncated or garbled | 6 |
| Mixed sentiment in one tweet | 4 |

Almost half the errors (24 of 53) are tweets the annotators called neutral that take a side ("Comey Must
be on tRumps payroll", "Stop animal testing #worldwide") or report bad news flatly ("18 Yezidis have fled
ISIS in Tal Afar"): the models label the stance or the topic, while TweetEval's annotators seem to keep
negative and positive for emotion that is actually expressed. The fix that points to is defining neutral
in the instruction ("an opinion, demand or bad news stated without emotional language is neutral"), not
adding examples, which moved accuracy by at most 2.5 points. Another 10 errors sit on a neutral/positive
line the gold labels don't draw consistently ("Random photos from #NBAwards, mostly of poetry judges and
poets" is gold positive; ".@repjohnlewis #NBAwards acceptance speech has been viewed over 1.6 million
times" is gold neutral), so part of the error is a ceiling set by the labels, not the model. The same
kind of tweet (ads, product news, announcements such as "Get $1,000 off a Tesla Model S or X! Use my
promo code") makes up about two-thirds of DeepSeek's 29 positive→neutral misses. Sarcasm, humour and
missing context, the failures people usually expect, are only about a quarter of errors, and some can't
be solved from the text at all: "And Melania trump wrote her own speech" is sarcasm only if you know
about the 2016 plagiarism story.

**Gold labels I disagree with.** All three models gave the same answer, against gold, on each:

- *"Walton family earns more than 130 million Americans - and food stamps and Medicaid funds used to subsidize
  its low wage earners"*: gold **positive**. It's a criticism of the Waltons, so negative.
- *"Yes, including Medicare and social security saving👍"*: gold **neutral**. An explicit yes plus a thumbs-up
  is approval, so positive.
- *"@user @user Comey Must be on tRumps payroll. That would explain a lot!"*: gold **neutral**. An accusation
  with a mocking spelling is negative.

Three models gave the identical wrong answer on 25 of the 53 tweets. Different model families agreeing
against the human label is more likely label noise or genuine ambiguity than a weakness of one model.

## v2 Part 1: native reasoning

Same 200 tweets and prompts as v1, with each model's native reasoning on ([`PLAN_V2.md`](PLAN_V2.md),
Experiment A).

| Run | Reasoning off (v1) | Reasoning on | Answers changed | Fixed / broke | McNemar p |
|---|---|---|---|---|---|
| DeepSeek zero-shot | 0.680 | 0.695 | 55 | 26 / 23 | 0.78 |
| DeepSeek few-shot | 0.700 | 0.735 | 38 | 21 / 14 | 0.31 |
| Groq zero-shot | 0.735 | 0.725 | 30 | 13 / 15 | 0.85 |
| Groq few-shot | 0.710 | 0.735 | 28 | 16 / 11 | 0.44 |

**Reasoning doesn't move accuracy, but it makes the two models converge.**

| | Neutral recall (DeepSeek / Groq) | Neutral predictions (DeepSeek / Groq) | Answers that differ between the two |
|---|---|---|---|
| Zero-shot, reasoning off | 0.72 / 0.42 | 91 / 37 | 61 |
| Zero-shot, reasoning on | 0.43 / 0.52 | 42 / 51 | 34 |
| Few-shot, reasoning off | 0.73 / 0.34 | 89 / 32 | 58 |
| Few-shot, reasoning on | **0.52 / 0.52** | 52 / 50 | **24** |

The traces show why ([`results/reasoning_disagreements.md`](results/reasoning_disagreements.md) has 30 of
them, with the fixes and breaks for every run). With reasoning on, both models deliberate about the
neutral line and settle on the same rule: label the stated emotion, not the topic. DeepSeek's changed
answers almost all leave neutral. It fixes ads and announcements ("Honouring the stories & cultures…
exhibition": "Likely positive") but now reads stance or sarcasm into tweets the annotators called
neutral ("Where were they during the height of Obama's Admin?": "rhetorical question, perhaps
questioning hypocrisy"). Qwen's changes almost all move into neutral. It now calls flatly reported bad news
neutral ("#Daesh has called on its militants…": "neutral reporting"), but also tech news the annotators
called positive. The errors that remain sit on the inconsistent neutral/positive line v1's failure
analysis found, so fixes and breaks nearly cancel.

**Cost.** v1 didn't log tokens, but the repeat runs below give DeepSeek few-shot a reasoning-off baseline:

| Per call | DeepSeek few-shot, off | DeepSeek few-shot, on | Groq few-shot, on |
|---|---|---|---|
| Median latency | 504 ms | 1,274 ms | 628 ms |
| Prompt + output tokens | 160 + 1 | 186 + 110 | 214 + 144 |

For DeepSeek few-shot, reasoning costs 1.8× the tokens (110× the output tokens) and 2.5× the latency, for
3.5 points that aren't significant. On Groq's free tier, the two reasoning runs also hit the per-minute
token limit about 150 times.

## v2 Part 1: variance at temperature 0

Is temperature 0 repeatable? DeepSeek few-shot, reasoning off, run five times unchanged ([`PLAN_V2.md`](PLAN_V2.md),
Experiment B1). DeepSeek was used instead of Groq because Groq's free tier caps at 1,000 requests a day.

| | Result |
|---|---|
| Accuracy per run | 0.695, 0.690, 0.705, 0.695, 0.695 (range 1.5 points, SD 0.005) |
| Tweets whose label changed across the five runs | 12 of 200 (6%), all real label changes, none just formatting |
| Answers that differ between two identical runs | 3–9, average 6 |

- **Rerun noise is small next to sampling noise.** It's about ±1 point, against ±6 from having only 200
  tweets, so v1's conclusions stand.
- **But it eats into the prompt effect.** A prompt swap changed 18–25 answers in v1, and an identical
  rerun changes about 6, so a quarter to a third of v1's "prompt effect" was noise. Model swaps (43–61
  answers) are far above it, which strengthens the finding that model choice matters more than the prompt.
- **No clear drift.** v1's run of this cell (24 November) differs from the new runs on 6–12 answers, against
  3–9 among the new runs themselves. None of those comparisons is significant (p ≥ 0.73).

## v2 Part 1: self-consistency

The same cell, run five times at temperature 0.7 and decided by majority vote ([`PLAN_V2.md`](PLAN_V2.md),
Experiment B2). The tie rule was fixed before running: on a 2-2-1 split, use the temperature-0 run 1 answer.

| | Accuracy |
|---|---|
| Single runs at temperature 0.7 | 0.685–0.730 (SD 0.018, 3.5× the spread at temperature 0) |
| **Majority vote of the five** | **0.720** |
| Single run at temperature 0 | 0.695 |

- **Voting gains 2.5 points, but not significantly** (9 tweets fixed, 4 broken, p = 0.27), and it costs five
  times the calls. There were 0 ties, so the tie rule never applied.
- **Unanimity is a confidence signal.** 79% of tweets got the same answer in all five runs and were right
  77% of the time; the 42 split tweets were right only 49% of the time. At temperature 0 it's 71% vs 43%.
- **Flip-flopping flags ambiguous tweets, not bad labels.** Split tweets are about twice as likely to be
  among v1's 53 analysed errors (43%, against 26% of all tweets), spread across sarcasm, mixed sentiment,
  missing context and the neutral-boundary buckets. But they're barely over-represented among the 25 tweets
  all three models got wrong the same way (17% vs 12%), which is where label noise and the neutral
  convention sit. Self-consistency can't find those.

## v2 Part 2: pre-registered design

Registered on 2026-11-25, **before any API call on the 800-tweet sample and before v2 Part 1's reasoning runs** (Part 1: [`PLAN_V2.md`](PLAN_V2.md)). The git commit that adds
this section is the timestamp. Full plan: the v2 section of [`PLAN.md`](PLAN.md).

**Design.** 800 new TweetEval test tweets ([`data/sample_800.jsonl`](data/sample_800.jsonl): natural
distribution, 242 negative / 399 neutral / 159 positive, none of v1's 200) × DeepSeek and Groq Qwen
(same models as v1) × two prompts × reasoning off/on = 8 runs.

**The new prompt** ([`prompts/neutral_defined.txt`](prompts/neutral_defined.txt)) is v1's zero-shot
prompt plus one paragraph, written from v1's failure analysis:

> Label the emotion the author expresses, not the topic. An opinion, a demand, or bad news stated without emotional language is neutral.

The only check run before freezing it: 5 validation-split tweets per model, to confirm the replies are
still a bare label (10 of 10 were). No v2 tweet has been sent to any model.

**Hypotheses.** The primary tests use reasoning off, matching v1; the reasoning-on cells are exploratory
for H1 and H2. Tests are exact McNemar on paired predictions, p < 0.05.

| | Prediction | Supported if |
|---|---|---|
| **H1** | On Qwen, the neutral-defined prompt raises neutral recall without costing accuracy. | Neutral recall rises with p < 0.05 on the gold-neutral tweets, **and** overall accuracy is not lower. |
| **H2** | On DeepSeek, which already over-uses neutral, the same prompt lowers positive recall further. The fix is model-specific. | Positive recall falls with p < 0.05 on the gold-positive tweets. |
| **H3** | Turning reasoning on changes accuracy less than the prompt does, because most v1 errors were label convention, not reasoning failures. | For both models, the accuracy change from reasoning (zero-shot prompt) is smaller in size than the change from the prompt (reasoning off). This compares sizes, not significance. |

Every other comparison will be reported as exploratory.

## v2 Part 2: results

All eight runs finished between 7 and 12 December 2026, with the settings in [Method](#method)
(temperature 0, reasoning at "high"). All 6,400 replies were a bare label: 0 unparseable, 0 cut off,
and every reasoning-on reply logged a trace.

| Accuracy (macro F1) | Zero-shot | Neutral-defined | Zero-shot + reasoning | Neutral-defined + reasoning |
|---|---|---|---|---|
| **DeepSeek** | 0.693 (0.686) | **0.703** (0.688) | 0.646 (0.653) | 0.684 (0.692) |
| **Groq** | 0.631 (0.638) | 0.698 (**0.699**) | 0.677 (0.684) | 0.688 (0.686) |

Each accuracy is about ±0.03 (95% CI at n = 800).

| Recall: negative / neutral / positive | Zero-shot | Neutral-defined | Zero-shot + reasoning | Neutral-defined + reasoning |
|---|---|---|---|---|
| **DeepSeek** | 0.77 / 0.70 / 0.55 | 0.67 / 0.79 / 0.52 | 0.88 / 0.45 / 0.79 | 0.80 / 0.58 / 0.78 |
| **Groq** | 0.89 / 0.39 / 0.84 | 0.68 / 0.70 / 0.72 | 0.88 / 0.49 / 0.84 | 0.62 / 0.71 / 0.74 |

**Hypotheses** (the primary tests, reasoning off):

| | Result | Verdict |
|---|---|---|
| **H1** | Qwen's neutral recall rose from 0.388 to 0.699: 124 gold-neutral tweets fixed, 0 broken, p < 0.001. Accuracy rose from 0.631 to 0.698. | **Supported** |
| **H2** | DeepSeek's positive recall went from 0.553 to 0.522: 4 fixed, 9 broken, p = 0.27. Right direction, not significant. | **Not supported** |
| **H3** | Qwen: reasoning +4.6 points, prompt +6.6, so it holds. DeepSeek: reasoning −4.6, prompt +1.0, so it fails. It had to hold for both. | **Not supported** |

- **H1 had a cost it didn't test for.** Qwen's negative recall fell from 0.89 to 0.68. The prompt moved
  Qwen from avoiding neutral to splitting the classes almost evenly (0.68 / 0.70 / 0.72), so some tweets
  the annotators called negative now land on neutral. Accuracy still rose because half the sample is neutral.
- **With reasoning on (exploratory), H1's effect holds and H2's still doesn't appear.** Qwen's neutral
  recall 0.491 → 0.709 (89 fixed, 2 broken, p < 0.001); DeepSeek's positive recall 0.786 → 0.780
  (6 fixed, 7 broken, p = 1.0).

**Exploratory paired tests**, on the same 800 tweets. Twelve tests at p < 0.05 give about a 46% chance of
at least one false positive, so the last column adds a Holm correction. It wasn't pre-registered; it's a
check (multiply the k-th smallest p by 13 − k, then take the running maximum).

| What changes | Held fixed | Accuracy change (points) | Only the first right / only the second | Answers that differ | p | Holm p |
|---|---|---|---|---|---|---|
| Prompt: neutral-defined vs zero-shot | DeepSeek, reasoning off | +1.0 | 51 / 43 | 101 | 0.47 | 1.00 |
| | DeepSeek, reasoning on | +3.8 | 72 / 42 | 130 | 0.006 | 0.054 |
| | Groq, reasoning off | **+6.6** | 126 / 73 | 209 | < 0.001 | **< 0.001** |
| | Groq, reasoning on | +1.0 | 93 / 85 | 193 | 0.60 | 1.00 |
| Reasoning: on vs off | DeepSeek, zero-shot | −4.6 | 68 / 105 | 189 | 0.006 | 0.054 |
| | DeepSeek, neutral-defined | −1.9 | 86 / 101 | 197 | 0.31 | 1.00 |
| | Groq, zero-shot | **+4.6** | 59 / 22 | 92 | < 0.001 | **< 0.001** |
| | Groq, neutral-defined | −1.0 | 51 / 59 | 124 | 0.51 | 1.00 |
| Model: Groq vs DeepSeek | zero-shot, reasoning off | **−6.1** | 85 / 134 | 230 | 0.001 | **0.010** |
| | zero-shot, reasoning on | +3.1 | 61 / 36 | 108 | 0.014 | 0.098 |
| | neutral-defined, reasoning off | −0.5 | 72 / 76 | 156 | 0.81 | 1.00 |
| | neutral-defined, reasoning on | +0.4 | 71 / 68 | 150 | 0.87 | 1.00 |

- **The model ranking depends on the class mix.** On v1's balanced 200, Qwen led DeepSeek at zero-shot
  (0.735 vs 0.680, not significant). On the natural mix DeepSeek leads by 6.1 points (p = 0.001, survives
  Holm), because half the tweets are neutral and Qwen avoids neutral. Reweighting v1's per-class recall to
  the natural mix predicts the flip (DeepSeek 0.70, Qwen 0.66). The neutral-defined prompt closes the gap
  (−0.5, p = 0.81).
- **Reasoning hurts DeepSeek through neutral.** On zero-shot it costs 4.6 points (p = 0.006; Holm 0.054,
  just short). Neutral recall falls from 0.70 to 0.45 while positive recall rises from 0.55 to 0.79: with
  reasoning on, DeepSeek reads stance into tweets the annotators called neutral, as Part 1's traces showed.
  Part 1 saw the same shift (neutral recall 0.72 → 0.43), but on a balanced sample it nearly cancelled out.
- **For Qwen, reasoning and the prompt fix the same tweets.** Either one alone helps (+4.6 for reasoning,
  +6.6 for the prompt). Once one is on, the other adds nothing (+1.0, p = 0.60; −1.0, p = 0.51). Both
  work by pulling Qwen toward neutral.
- **DeepSeek's +1.0 from the prompt is within rerun noise** ([below](#v2-part-2-variance)). The prompt does
  change 101 of its answers, against 13–16 for an identical rerun, but the fixes and breaks cancel.

**Cost.** Reasoning raised DeepSeek's median latency from 1.1 s to 1.4–1.5 s and its mean output from 1
token to 81–137; Groq's from 0.2–0.3 s to 0.7–0.8 s and from 2 tokens to 146–190.

## v2 Part 2: variance

DeepSeek zero-shot, reasoning off, run three times unchanged: the main run plus two repeats
([`results/sample_800/repeats/`](results/sample_800/repeats/)).

| | Result |
|---|---|
| Accuracy per run | 0.693, 0.695, 0.685 (range 1.0 point, SD 0.005) |
| Tweets whose label changed across the three runs | 21 of 800 (2.6%) |
| Answers that differ between two identical runs | 13–16 |

About 2% of answers change on an identical rerun, close to Part 1's 3% on the 200. A difference under
about a point, or fewer than about 15 changed answers, can't be told apart from rerunning. The 21 split
tweets were right 51% of the time, against 70% for the rest.

## v2 Part 2: failure analysis

Best run by accuracy: DeepSeek, neutral-defined, reasoning off, 238 errors out of 800 (Qwen with the same
prompt is 4 tweets behind). Every tweet DeepSeek got wrong under *either* prompt (289) went into one bucket,
so the prompt's effect can be read on the same tweets. The buckets are v1's six, widened to cover both
directions, because the neutral-defined prompt produces many errors the other way round from v1's (gold
negative, model neutral). One bucket is new: explicit emotional language that gold and model read
differently. Definitions and the tie-break order are in [`src/buckets.py`](src/buckets.py); every tweet,
with its bucket and four runs' answers, is in [`results/sample_800/failure_buckets.csv`](results/sample_800/failure_buckets.csv).

| Bucket | Errors, zero-shot | Errors, neutral-defined | Share (v1 share) | Fixed by turning reasoning on |
|---|---|---|---|---|
| Takes a side in plain words | 84 | 87 | 37% (30%) | 27 of 87 |
| Flat news | 36 | **20** | 8% (17%) | 8 of 20 |
| Factual / promo: neutral vs positive | 45 | 48 | 20% (19%) | 23 of 48 |
| Sarcasm, irony, humour | 28 | 30 | 13% (15%) | **5 of 30** |
| Mixed sentiment | 16 | 14 | 6% (8%) | 3 of 14 |
| Missing context, truncated, spam | 17 | 20 | 8% (11%) | 8 of 20 |
| Explicit emotion read differently (new) | 20 | 19 | 8% (–) | 12 of 19 |
| **Total** | 246 | 238 | | 86 of 238 |

- **The prompt fixed flat news, but only moved "takes a side".** Flat-news errors fell from 36 to 20: "bad
  news stated without emotional language is neutral" did what it said. Takes-a-side errors didn't fall
  (84 → 87; 21 fixed, 24 broken). Gold-neutral stance tweets called negative fell from 56 to 39, but
  gold-negative stance tweets called neutral rose from 28 to 48. The annotators don't draw this line
  consistently: "Plez fight Putin!" and "Voter registration needs to be purged Country wide" are gold
  negative, while "Romney is part of the swamp" and "It's amateur hour in the Trump transition team" are
  gold neutral. Any single rule for plain-worded stance gets one group wrong, so this part of the error is
  a ceiling set by the labels.
- **Reasoning doesn't fix sarcasm.** Turning reasoning on fixed 36% of this run's errors (86 of 238, while
  breaking 101 others), but only 5 of 30 sarcasm errors. Missing context was about average (8 of 20). It did
  best on explicit emotion (12 of 19) and factual/promo tweets (23 of 48).
- **The positive misses are v1's promo problem again.** 43 of the 48 factual/promo errors are gold-positive
  ads, announcements and fan posts called neutral ("Our biggest sale ever is live now!"). The prompt says
  nothing about that line, and positive→neutral errors didn't move (68 → 70), consistent with H2's null.
  The labels are inconsistent here too: "#GilmoreGirlsTop4 1. Luke 2 Jess 3 Sookie 4 kirk" is gold
  positive, "My #GilmoreGirlsTop4 1. Luke2. Kirk3. Miss Patty4. Sookie" gold neutral.
- **Most errors are shared.** Qwen, with the same prompt, gave the identical wrong answer on 158 of the 238
  (66%). Ten gold labels among them look wrong, e.g. "Giuliani is fucking crazy" and "THAT SANDY HOOK GUN
  CONTROL VIDEO REALLY SHOOK ME UP", both gold neutral.
- **Against v1, flat news halves** (17% → 8% of errors) and the other shares barely move. That comparison is
  rough (a different model, sample mix and bucket width); the same-tweets comparison above is the reliable one.

**Who bucketed.** The first pass was done by an LLM (Claude, the coding assistant used on this project),
reading every tweet. I bucketed the same 238 errors blind, from
[`results/sample_800/blind_buckets.csv`](results/sample_800/blind_buckets.csv) (shuffled, without the first
pass's labels). Agreement, Cohen's kappa: **pending** (`python src/buckets.py --kappa results/sample_800/blind_buckets.csv`).

## Limitations

- **Small sample in v1 and Part 1.** 200 tweets gives about ±6 points of uncertainty per run, and no
  difference there is significant. Part 2's 800 tweets narrow it to about ±3. Differences of a point or two are noise.
- **Possible training contamination.** TweetEval (2020) is public and predates all three models, so part
  of any score may be memorisation rather than capability.
- **Variance comes from one DeepSeek cell per sample** (few-shot on the 200, zero-shot on the 800), and
  self-consistency from one. Groq and the reasoning-on runs may be more or less stable. Every other cell is a single run.
- **Gold labels contain noise.** See the disputed labels above, the inconsistent neutral/positive line for
  factual tweets, and Part 2's plain-worded stance tweets, labelled negative or neutral with no consistent rule.
- **Balanced sample, not real-world mix.** Real TweetEval is 48% neutral, the class where the models
  differ most, so accuracy (and possibly the ranking) on the natural distribution would differ. Part 2
  checked: on the natural mix the zero-shot ranking flips.
- **Reasoning was tested one way.** Native reasoning at one effort level ("high"), on the same 200
  tweets, so it shares the small-sample limit. Prompted chain-of-thought and Nemotron with reasoning
  weren't run.
- **One instruction wording, three random examples.** The few-shot result says nothing about a
  carefully written prompt or well-chosen examples.
- **Hosted models are a snapshot.** Aliases such as `deepseek-flash` can be updated without notice; the
  numbers reflect November–December 2026. A two-week drift check on one DeepSeek cell found no clear change.
- **The failure buckets are judgement calls.** v1's are one person's, with no second annotator. Part 2's
  first pass is an LLM's, checked by a blind second pass (kappa above). Part 2 widened v1's buckets and added
  one, so bucket shares compare only roughly across versions. The neutral-definition fix came from v1's
  test errors, which is why Part 2 tested it on 800 fresh tweets.
- **Only H1–H3 were registered.** The other twelve paired tests are exploratory, and so is the Holm
  check; three of them survive it.

## How to reproduce

```bash
git clone https://github.com/Ritiksh0h/llm-sentiment-eval.git && cd llm-sentiment-eval
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # fill in DEEPSEEK_API_KEY, GROQ_API_KEY and NVIDIA_API_KEY

.venv/bin/python src/load_data.py       # writes data/sample_200.jsonl, prompts/few_shot.txt, data/sample_800.jsonl (deterministic)

.venv/bin/python src/run_eval.py deepseek zero_shot
.venv/bin/python src/run_eval.py deepseek few_shot
.venv/bin/python src/run_eval.py groq zero_shot
.venv/bin/python src/run_eval.py groq few_shot
.venv/bin/python src/run_eval.py nvidia zero_shot
.venv/bin/python src/run_eval.py nvidia few_shot

.venv/bin/python src/score.py results/groq_zeroshot.jsonl                              # one run
.venv/bin/python src/score.py results/deepseek_zeroshot.jsonl results/groq_zeroshot.jsonl  # + paired test

# v2 Part 1, Experiment A: native reasoning on (writes results/<model>_<prompt>_reason.jsonl)
.venv/bin/python src/run_eval.py deepseek zero_shot --reason   # likewise deepseek few_shot, groq zero_shot, groq few_shot
.venv/bin/python src/score.py results/deepseek_zeroshot_reason.jsonl results/deepseek_zeroshot.jsonl

# v2 Part 1, Experiment B: five repeats at temperature 0 and at 0.7 (writes results/repeats/)
for k in 1 2 3 4 5; do
  .venv/bin/python src/run_eval.py deepseek few_shot --temperature 0 --run $k
  .venv/bin/python src/run_eval.py deepseek few_shot --temperature 0.7 --run $k
done
.venv/bin/python src/repeats.py results/repeats/deepseek_fewshot_t0_run*.jsonl            # variance
.venv/bin/python src/repeats.py results/repeats/deepseek_fewshot_t0.7_run*.jsonl \
  --fallback results/repeats/deepseek_fewshot_t0_run1.jsonl \
  --vote-out results/repeats/deepseek_fewshot_t0.7_vote.jsonl                             # majority vote
.venv/bin/python src/score.py results/repeats/deepseek_fewshot_t0.7_vote.jsonl results/repeats/deepseek_fewshot_t0_run1.jsonl

# v2 Part 2: 800 tweets, natural mix (writes results/sample_800/). Groq's free tier allows 1,000 calls a day.
for m in deepseek groq; do for p in zero_shot neutral_defined; do
  .venv/bin/python src/run_eval.py $m $p --sample data/sample_800.jsonl
  .venv/bin/python src/run_eval.py $m $p --sample data/sample_800.jsonl --reason
done; done
for k in 2 3; do .venv/bin/python src/run_eval.py deepseek zero_shot --sample data/sample_800.jsonl --run $k; done
S=results/sample_800
.venv/bin/python src/score.py $S/groq_neutraldefined.jsonl $S/groq_zeroshot.jsonl --only neutral           # H1
.venv/bin/python src/score.py $S/deepseek_neutraldefined.jsonl $S/deepseek_zeroshot.jsonl --only positive  # H2
.venv/bin/python src/score.py $S/groq_zeroshot_reason.jsonl $S/groq_zeroshot.jsonl                        # H3 and the 12 tests: any pair
.venv/bin/python src/repeats.py $S/deepseek_zeroshot.jsonl $S/repeats/deepseek_zeroshot_t0_run*.jsonl     # variance
.venv/bin/python src/buckets.py                                                                            # failure buckets
```

`run_eval.py` writes each row as it goes and skips ids already in the results file, so rerun it after a
crash. Delete the results file to start over. The results are committed, so scoring needs no API keys.
