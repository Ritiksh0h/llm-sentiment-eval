"""v2 failure analysis: bucket counts for DeepSeek's errors, and Cohen's kappa against a blind second labeller.

python src/buckets.py                                            # tables
python src/buckets.py --kappa results/sample_800/blind_buckets.csv   # + agreement with the filled-in blind sheet

Buckets live in results/sample_800/failure_buckets.csv: every tweet DeepSeek got wrong with either prompt
(reasoning off), one bucket each. If more than one fits, the first in the order D, E, F, G, A, B, C wins.

  A  Takes a side in plain words: an opinion, demand, accusation or rhetorical question
  B  News or a report in flat, factual wording (usually bad news)
  C  Factual / promo / fandom: ads, product news, lists, celebrity posts; unclear neutral vs positive
  D  Sarcasm, irony, humour
  E  Mixed sentiment in one tweet
  F  Missing context, truncated, garbled or spam
  G  Explicit emotional language (emoji, swearing, insults, "omg", "giggling") read differently by gold and model

A-F are v1's six buckets, widened to cover both directions (gold neutral and model polar, or the reverse),
because the neutral-defined prompt produces many of the reverse errors. G is new in v2.
"""
import argparse
import csv
import json
from collections import Counter

from sklearn.metrics import cohen_kappa_score

R = "results/sample_800/"
B = "ABCDEFG"
NAMES = dict(zip(B, ["Takes a side", "Flat news", "Factual / promo", "Sarcasm / humour", "Mixed",
                     "Missing context", "Explicit emotion"]))
V1 = dict(zip("ABCDEF", [16, 9, 10, 8, 4, 6]))  # results/groq_zeroshot_errors.md: Groq zero-shot, 53 errors, 200 tweets

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--kappa", help="filled-in blind sheet (n,id,gold,model_said,text,bucket); blank rows are skipped")
args = ap.parse_args()

rows = list(csv.DictReader(open(R + "failure_buckets.csv")))
bucket = {int(r["id"]): r["bucket"] for r in rows}
run = {k: {r["id"]: r for r in map(json.loads, open(f"{R}{k}.jsonl"))}
       for k in ("deepseek_zeroshot", "deepseek_neutraldefined", "deepseek_neutraldefined_reason", "groq_neutraldefined")}
wrong = {k: {i for i, r in v.items() if r["parsed_label"] != r["true_label"]} for k, v in run.items()}
zs, nd = wrong["deepseek_zeroshot"], wrong["deepseek_neutraldefined"]
assert set(bucket) == zs | nd, "failure_buckets.csv must cover exactly the zero-shot + neutral-defined errors"
gold = {i: run["deepseek_neutraldefined"][i]["true_label"] for i in bucket}
said = lambda k, i: run[k][i]["parsed_label"]

print(f"Best v2 run: DeepSeek neutral-defined, reasoning off: {len(nd)} errors / 800")
print(f"{'bucket':22} {'ND errs':>7} {'share':>6} {'gold neu':>8} {'gold pol':>8} {'v1 share':>8}"
      f" {'ZS errs':>7} {'R fixes':>8} {'Groq same':>9}")
for b in B:
    e = [i for i in nd if bucket[i] == b]
    neu = sum(gold[i] == "neutral" for i in e)
    fixed = sum(i not in wrong["deepseek_neutraldefined_reason"] for i in e)
    same = sum(said("groq_neutraldefined", i) == said("deepseek_neutraldefined", i) for i in e)
    v1 = f"{V1[b] / 53:.0%}" if b in V1 else "new"
    print(f"{b} {NAMES[b]:20} {len(e):7} {len(e) / len(nd):6.0%} {neu:8} {len(e) - neu:8} {v1:>8}"
          f" {sum(bucket[i] == b for i in zs):7} {fixed:4}/{len(e):<3} {same:5}/{len(e):<3}")
print("ND errs / ZS errs: same model, same tweets, prompt changed.  gold neu: gold neutral, model said polar;"
      " gold pol: the reverse.\nR fixes: of the ND errors, how many the reasoning-on run got right."
      "  Groq same: Groq (same prompt) gave the identical wrong answer.")
print("Gold labels the first labeller disputes, among the ND errors:",
      sum(int(r["id"]) in nd and r["gold_doubtful"] == "yes" for r in rows))
z = Counter(f"{gold[i][:3]}>{said('deepseek_zeroshot', i)[:3]}" for i in zs)
n = Counter(f"{gold[i][:3]}>{said('deepseek_neutraldefined', i)[:3]}" for i in nd)
print("Errors by direction, ZS -> ND:", ", ".join(f"{k} {z[k]}->{n[k]}" for k in sorted(z | n, key=lambda k: -z[k] - n[k])))

if args.kappa:
    other = {int(r["id"]): r["bucket"].strip().upper() for r in csv.DictReader(open(args.kappa)) if r["bucket"].strip()}
    assert other and set(other) <= nd and set(other.values()) <= set(B), "sheet: ids from the ND errors, buckets A-G"
    ids = sorted(other)
    a, b = [bucket[i] for i in ids], [other[i] for i in ids]
    print(f"\nCohen's kappa on {len(ids)} errors: {cohen_kappa_score(a, b):.2f}"
          f" (raw agreement {sum(x == y for x, y in zip(a, b)) / len(ids):.0%})")
    print("Most common disagreements (first labeller > second):",
          Counter(f"{x}>{y}" for x, y in zip(a, b) if x != y).most_common(5))
