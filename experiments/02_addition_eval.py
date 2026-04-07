"""Experiment 02: Evaluate model's addition capability"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import re
from collections import defaultdict
from tqdm import tqdm

from src.model_utils import load_model_and_tokenizer, generate_answer
from src.data_utils import generate_eval_dataset
from src.viz import plot_accuracy_by_category, create_summary_table, RESULTS_DIR

print("=" * 60)
print("EXPERIMENT 02: Addition Evaluation")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()

dataset = generate_eval_dataset(n_per_category=40, digit_range=(2, 5), seed=42)
print(f"Generated {len(dataset)} test examples")

# Count by category
category_counts = defaultdict(int)
for ex in dataset:
    category_counts[f"{ex.num_digits}d_{ex.category}"] += 1
print("\nDataset distribution:")
for k, v in sorted(category_counts.items()):
    print(f"  {k}: {v}")


def extract_number(text: str) -> int | None:
    text = text.strip()
    # model may repeat the prompt: "13 + 45 = 58" — take number after "="
    if "=" in text:
        text = text.split("=")[-1].strip()
    match = re.match(r"(-?\d[\d,]*)", text)
    if match:
        return int(match.group(1).replace(",", ""))
    return None


results_by_digit_cat = defaultdict(lambda: {"correct": 0, "total": 0})
all_results = []

print("\nEvaluating...")
for ex in tqdm(dataset, desc="Evaluating"):
    answer_text = generate_answer(model, tokenizer, ex.prompt, max_new_tokens=15)
    predicted = extract_number(answer_text)
    is_correct = predicted == ex.result

    key = f"{ex.num_digits}d"
    results_by_digit_cat[(key, ex.category)]["correct"] += int(is_correct)
    results_by_digit_cat[(key, ex.category)]["total"] += 1

    all_results.append({
        "a": ex.a, "b": ex.b, "expected": ex.result,
        "predicted": predicted, "raw_answer": answer_text,
        "correct": is_correct, "num_digits": ex.num_digits,
        "category": ex.category, "num_carries": ex.num_carries,
    })

# Compute accuracy
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

digit_groups = sorted(set(k[0] for k in results_by_digit_cat.keys()))
categories = sorted(set(k[1] for k in results_by_digit_cat.keys()))

accuracy_data = {}
for dg in digit_groups:
    accuracy_data[dg] = {}
    for cat in categories:
        stats = results_by_digit_cat.get((dg, cat), {"correct": 0, "total": 0})
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        accuracy_data[dg][cat] = acc
        print(f"  {dg} {cat:15s}: {stats['correct']:3d}/{stats['total']:3d} = {acc:.1%}")

plot_accuracy_by_category(accuracy_data)

# Overall stats
total_correct = sum(1 for r in all_results if r["correct"])
total = len(all_results)
print(f"\nOverall: {total_correct}/{total} = {total_correct/total:.1%}")

# Accuracy by num_carries
carry_acc = defaultdict(lambda: {"correct": 0, "total": 0})
for r in all_results:
    carry_acc[r["num_carries"]]["correct"] += int(r["correct"])
    carry_acc[r["num_carries"]]["total"] += 1

print("\nAccuracy by number of carries:")
carry_table = {"Num Carries": [], "Correct": [], "Total": [], "Accuracy": []}
for nc in sorted(carry_acc.keys()):
    stats = carry_acc[nc]
    acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
    print(f"  {nc} carries: {stats['correct']}/{stats['total']} = {acc:.1%}")
    carry_table["Num Carries"].append(nc)
    carry_table["Correct"].append(stats["correct"])
    carry_table["Total"].append(stats["total"])
    carry_table["Accuracy"].append(f"{acc:.1%}")

create_summary_table(carry_table, "accuracy_by_carries")

# Error analysis
print("\nSample errors (first 10):")
errors = [r for r in all_results if not r["correct"]][:10]
for e in errors:
    print(f"  {e['a']} + {e['b']} = {e['expected']}, got '{e['raw_answer']}' (parsed: {e['predicted']}), carries={e['num_carries']}")

# Save full results
with open(RESULTS_DIR / "addition_eval_results.json", "w") as f:
    json.dump(all_results, f, indent=2)

with open(RESULTS_DIR / "accuracy_data.json", "w") as f:
    json.dump(accuracy_data, f, indent=2)

print("\n[DONE] Experiment 02 complete.")
