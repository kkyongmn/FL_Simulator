import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import matplotlib.pyplot as plt

rounds, val_acc = [], []

with open("results_noniid.csv") as f:
    reader = csv.DictReader(f)
    for r in reader:
        rounds.append(int(r["round"]))
        val_acc.append(float(r["val_acc"]))

plt.figure(figsize=(6, 4))
plt.plot(rounds, val_acc, marker="o", linewidth=2)

plt.xlabel("Round")
plt.ylabel("Validation Accuracy")
plt.title("FL Convergence (non-IID)")

# 🔑 핵심: y축 범위 조정
plt.ylim(0.50, 0.96)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("noniid.png")

print("Saved graph")
