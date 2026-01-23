from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from .model import get_lora_state_dict, load_lora_state_dict


def _first_label_positions(labels: torch.Tensor) -> torch.Tensor:
    """
    각 샘플에서 labels != -100인 첫 위치 인덱스 (batch,)
    """
    # labels: (B, L)
    mask = labels.ne(-100)  # True where label exists
    # 각 row에서 첫 True 위치를 찾기 위해 큰 값을 넣고 min
    idx = torch.arange(labels.size(1), device=labels.device).unsqueeze(0).expand_as(labels)
    idx_masked = torch.where(mask, idx, torch.full_like(idx, labels.size(1)))
    first_pos = idx_masked.min(dim=1).values
    return first_pos


@torch.no_grad()
def evaluate_on_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    """
    반환: (avg_loss, accuracy)
    accuracy는 "정답 토큰(assistant 시작 토큰) 1개" 기준으로 측정(간단/빠름)
    """
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item() * input_ids.size(0)

        # accuracy: 첫 정답 토큰 위치의 argmax 비교
        logits = outputs.logits  # (B, L, V)
        first_pos = _first_label_positions(labels)  # (B,)
        # causal LM이므로 t 위치의 logits은 input_ids[t] 예측(시프트 고려)
        # 여기선 labels를 그대로 썼고 HF가 내부적으로 shift하므로,
        # "정답 토큰 위치-1"의 logits을 보는 게 더 자연스럽다.
        pos = torch.clamp(first_pos - 1, min=0)

        pred_token = logits[torch.arange(logits.size(0), device=device), pos].argmax(dim=-1)
        true_token = input_ids[torch.arange(input_ids.size(0), device=device), first_pos]

        correct += (pred_token == true_token).sum().item()
        total += input_ids.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def local_train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    global_lora_state: Dict[str, torch.Tensor],
    device: torch.device,
    lr: float,
    local_steps: int,
) -> Tuple[Dict[str, torch.Tensor], int, float]:
    """
    1 클라이언트 로컬 업데이트
    반환: (updated_lora_state_dict, num_samples_used, avg_train_loss)
    """
    # 시작할 때 글로벌 LoRA로 맞추기
    load_lora_state_dict(model, global_lora_state)

    model.train()

    # LoRA 파라미터만 optimizer 대상(prepare_model_for_kbit_training + get_peft_model이면 자동으로 requires_grad가 LoRA만 True)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    step = 0
    total_loss = 0.0
    total_samples = 0

    # mixed precision
    use_amp = device.type == "cuda"
    autocast_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16

    while step < local_steps:
        for batch in train_loader:
            if step >= local_steps:
                break

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.cuda.amp.autocast(dtype=autocast_dtype):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
            step += 1

    updated_lora = get_lora_state_dict(model)
    avg_loss = total_loss / max(total_samples, 1)
    return updated_lora, total_samples, avg_loss
