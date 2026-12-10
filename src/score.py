"""Score a results file, optionally against a second run on the same tweets.

python src/score.py results/deepseek_zeroshot.jsonl
python src/score.py A.jsonl B.jsonl                   # + exact McNemar paired test
python src/score.py A.jsonl B.jsonl --only positive   # gold-positive tweets only: accuracy = positive recall
"""
import argparse
import json
import math
import statistics

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

LABELS = ["negative", "neutral", "positive"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("results")
ap.add_argument("other", nargs="?", help="second run on the same tweets, for the paired test")
ap.add_argument("--only", choices=LABELS, help="keep only tweets with this gold label (the H1/H2 recall tests)")
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.results)]
if args.only:  # on one gold class, accuracy IS that class's recall, and McNemar tests the recall change
    rows = [r for r in rows if r["true_label"] == args.only]
y_true = [r["true_label"] for r in rows]
y_pred = [r["parsed_label"] for r in rows]
acc = accuracy_score(y_true, y_pred)  # "unparseable" never equals a gold label -> counted wrong
ci = 1.96 * math.sqrt(acc * (1 - acc) / len(rows))

print(f"{args.results}: {len(rows)} rows" + (f" (gold {args.only} only, so accuracy = {args.only} recall)" if args.only else ""))
print(f"Accuracy: {acc:.3f}  (95% CI ±{ci:.3f})")
print(f"Unparseable: {y_pred.count('unparseable')} (counted as wrong)")
print(f"Non-exact replies (not a bare lowercase label): "
      f"{sum(r['raw_response'].strip() not in LABELS for r in rows)}")
# Cost and health, only for runs that logged per-call usage (v1's files didn't).
if "latency_ms" in rows[0]:
    tok = lambda k: [r[k] or 0 for r in rows]
    print(f"Per call: median {statistics.median(tok('latency_ms')):.0f} ms, mean "
          f"{statistics.mean(tok('prompt_tokens')):.0f} prompt + {statistics.mean(tok('completion_tokens')):.0f} "
          f"completion tokens; run total {sum(tok('prompt_tokens')) + sum(tok('completion_tokens')):,} tokens")
    print(f"Truncated: {sum(r['finish_reason'] == 'length' for r in rows)}, "
          f"empty reasoning trace: {sum(not r['reasoning'] for r in rows)}")
print()
print(classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0))

# Unparseable gets its own column so each row sums to the class count.
cols = LABELS + ["unparseable"]
cm = confusion_matrix(y_true, y_pred, labels=cols)[: len(LABELS)]
print("| gold \\ pred | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for label, counts in zip(LABELS, cm):
    print(f"| **{label}** | " + " | ".join(map(str, counts)) + " |")

# Optional paired comparison on the same tweets (after --only, on that subset).
# Exact McNemar test: only the tweets where exactly one of the two runs is right carry signal.
if args.other:
    other = {r["id"]: r["parsed_label"] for r in map(json.loads, open(args.other))}
    only_a = sum(r["parsed_label"] == r["true_label"] != other[r["id"]] for r in rows)
    only_b = sum(other[r["id"]] == r["true_label"] != r["parsed_label"] for r in rows)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    differ = sum(r["parsed_label"] != other[r["id"]] for r in rows)
    print(f"\nvs {args.other}: only this right {only_a}, only other right {only_b}, "
          f"exact McNemar p={p:.3f}; answers differ on {differ}/{len(rows)}")
