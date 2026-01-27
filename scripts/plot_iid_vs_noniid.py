import csv
import matplotlib.pyplot as plt

def load_results(path):
    rounds, accs = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rounds.append(int(row["round"]))
            accs.append(float(row["val_acc"]))
    return rounds, accs

# IID / Non-IID 로드
iid_rounds, iid_acc = load_results("results/iid/results.csv")
noniid_rounds, noniid_acc = load_results("results/noniid/results_noniid.csv")

# Plot
plt.figure(figsize=(8, 5))
plt.plot(iid_rounds, iid_acc,
         label="IID",
         linewidth=2,
         linestyle="--",
         color="tab:blue")

plt.plot(noniid_rounds, noniid_acc,
         label="Non-IID (Label-skew)",
         linewidth=2,
         linestyle="-",
         color="tab:orange")

plt.xlabel("Round")
plt.ylabel("Validation Accuracy")
plt.title("IID vs Non-IID Federated Learning Convergence")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("figures/iid_vs_noniid.png")
plt.show()
