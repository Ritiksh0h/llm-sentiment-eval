"""Variance and self-consistency across repeated runs of the same cell.

Variance:  python src/repeats.py results/repeats/deepseek_fewshot_t0_run*.jsonl
Voting:    python src/repeats.py results/repeats/deepseek_fewshot_t0.7_run*.jsonl \\
               --fallback results/repeats/deepseek_fewshot_t0_run1.jsonl \\
               --vote-out results/repeats/deepseek_fewshot_t0.7_vote.jsonl
The vote file is a normal results file: python src/score.py <vote file> <fallback file>
"""
import argparse
import json
import statistics
from collections import Counter


def vote(labels, fallback):
    """Plurality label; on a tie at the top (e.g. 2-2-1) return the fallback. -> (label, was_tie)"""
    (top, n), *rest = Counter(labels).most_common()
    return (fallback, True) if rest and rest[0][1] == n else (top, False)


assert vote(["neutral"] * 5, "x") == ("neutral", False)
assert vote(["positive"] * 3 + ["neutral"] * 2, "x") == ("positive", False)
assert vote(["positive", "positive", "neutral", "neutral", "negative"], "x") == ("x", True)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+", help="results files from repeated runs of one cell")
ap.add_argument("--fallback", help="results file whose answer breaks ties; turns on voting")
ap.add_argument("--vote-out", help="write the majority-vote result here")
args = ap.parse_args()

runs = [{r["id"]: r for r in map(json.loads, open(f))} for f in args.runs]
ids = list(runs[0])
assert all(set(r) == set(ids) for r in runs), "all runs must cover the same tweets"
gold = {i: runs[0][i]["true_label"] for i in ids}
labels = {i: [r[i]["parsed_label"] for r in runs] for i in ids}

accs = [sum(r[i]["parsed_label"] == gold[i] for i in ids) / len(ids) for r in runs]
print(f"{len(runs)} runs x {len(ids)} tweets")
print("Accuracy per run:", " ".join(f"{a:.3f}" for a in accs))
print(f"Mean {statistics.mean(accs):.3f}, range {min(accs):.3f}–{max(accs):.3f}"
      + (f", SD {statistics.stdev(accs):.3f}" if len(accs) > 1 else ""))

unanimous = [i for i in ids if len(set(labels[i])) == 1]
split = [i for i in ids if i not in set(unanimous)]
format_only = sum(len({r[i]["raw_response"] for r in runs}) > 1 for i in unanimous)
print(f"Same label in every run: {len(unanimous)}/{len(ids)} ({len(unanimous) / len(ids):.0%}); "
      f"label changed on {len(split)}; reply text changed but label didn't on {format_only}")


def mean_acc(sub):  # average over runs of accuracy on a subset of tweets
    return statistics.mean(sum(r[i]["parsed_label"] == gold[i] for i in sub) / len(sub) for r in runs) if sub else float("nan")


print(f"Accuracy on unanimous tweets {mean_acc(unanimous):.3f} vs split tweets {mean_acc(split):.3f}")

if args.fallback:
    fb = {r["id"]: r["parsed_label"] for r in map(json.loads, open(args.fallback))}
    voted = {i: vote(labels[i], fb[i]) for i in ids}
    ties = sum(t for _, t in voted.values())
    print(f"Majority vote accuracy {sum(voted[i][0] == gold[i] for i in ids) / len(ids):.3f}; "
          f"ties {ties} (broken by {args.fallback})")
    if args.vote_out:
        with open(args.vote_out, "w") as f:
            for i in ids:
                lab, tie = voted[i]
                f.write(json.dumps({"id": i, "text": runs[0][i]["text"], "true_label": gold[i],
                                    "raw_response": lab, "parsed_label": lab,
                                    "votes": labels[i], "tie": tie}, ensure_ascii=False) + "\n")
        print(f"Wrote {args.vote_out}")
