from __future__ import annotations

import random
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from .train_local import local_train, evaluate_on_loader
from .model import get_lora_state_dict, load_lora_state_dict
from .server import fedavg_lora

import csv
import os


def run_federated_training(
    model: torch.nn.Module,
    client_train_loaders: List[DataLoader],
    val_loader: DataLoader,
    device: torch.device,
    seed: int,
    num_clients: int,
    clients_per_round: int,
    rounds: int,
    local_steps: int,
    lr: float,
    eval_every: int = 1,
) -> Dict[str, List[float]]:
    rng = random.Random(seed)

    # 초기 global LoRA 상태
    global_lora = get_lora_state_dict(model)

    history = {
        "round": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    for r in range(1, rounds + 1):
        selected = rng.sample(range(num_clients), k=clients_per_round)

        client_results = []
        train_losses = []

        for cid in selected:
            updated_lora, n_samples, avg_train_loss = local_train(
                model=model,
                train_loader=client_train_loaders[cid],
                global_lora_state=global_lora,
                device=device,
                lr=lr,
                local_steps=local_steps,
            )
            client_results.append((updated_lora, n_samples))
            train_losses.append(avg_train_loss)

        # FedAvg
        global_lora = fedavg_lora(client_results)
        load_lora_state_dict(model, global_lora)

        # Eval
        val_loss, val_acc = (float("nan"), float("nan"))
        if eval_every > 0 and (r % eval_every == 0):
            val_loss, val_acc = evaluate_on_loader(model, val_loader, device)

        history["round"].append(r)
        history["train_loss"].append(sum(train_losses) / max(len(train_losses), 1))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[Round {r:03d}] "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        file_exists = os.path.exists("results_noniid.csv")
        with open("results_noniid.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["round", "train_loss", "val_loss", "val_acc"])
            writer.writerow([r, history["train_loss"][-1], val_loss, val_acc])
            
    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "train_loss", "val_loss", "val_acc"])
        for i in range(len(history["round"])):
            writer.writerow([
                history["round"][i],
                history["train_loss"][i],
                history["val_loss"][i],
                history["val_acc"][i],
            ])


    return history
