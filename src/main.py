from __future__ import annotations

import argparse

import torch

from .utils import load_yaml, set_seed, get_device
from .data import get_sst2_dataloaders
from .model import build_qwen_4bit_lora
from .simulator import run_federated_training


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    set_seed(int(cfg["seed"]))
    device = get_device(cfg["device"])

    # Data
    client_loaders, val_loader, tokenizer = get_sst2_dataloaders(
        tokenizer_name_or_path=cfg["model_name_or_path"],
        batch_size=int(cfg["batch_size"]),
        num_clients=int(cfg["num_clients"]),
        seed=int(cfg["seed"]),
        max_length=int(cfg["max_length"]),
        iid=bool(cfg.get("iid", True)),
        non_iid_method=str(cfg.get("non_iid_method", "dirichlet")),
        dirichlet_alpha=float(cfg.get("dirichlet_alpha", 0.1)),
        num_val_samples=cfg.get("num_val_samples", 1000),
    )

    # Model
    model = build_qwen_4bit_lora(
        model_name_or_path=cfg["model_name_or_path"],
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
    )

    # model이 device_map="auto"로 올라가므로, 입력을 옮길 device는 "모델 파라미터가 있는 device"로 잡음
    model_device = next(model.parameters()).device
    print("Model device:", model_device)

    # Train
    run_federated_training(
        model=model,
        client_train_loaders=client_loaders,
        val_loader=val_loader,
        device=model_device,
        seed=int(cfg["seed"]),
        num_clients=int(cfg["num_clients"]),
        clients_per_round=int(cfg["clients_per_round"]),
        rounds=int(cfg["rounds"]),
        local_steps=int(cfg["local_steps"]),
        lr=float(cfg["lr"]),
        eval_every=int(cfg.get("eval_every", 1)),
    )


if __name__ == "__main__":
    main()
