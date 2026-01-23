from __future__ import annotations

import random
import numpy as np

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from datasets import load_dataset
from transformers import AutoTokenizer
from collections import Counter


SST2_LABEL = {0: "negative", 1: "positive"}


def build_prompt(sentence: str) -> str:
    # LLM이 답을 딱 한 단어로 내게 유도(수렴 확인에 유리)
    return (
        "You are a sentiment classifier.\n"
        "Classify the sentiment of the given sentence as 'positive' or 'negative'.\n"
        "Answer with exactly one word: positive or negative.\n\n"
        f"Sentence: {sentence}\n"
        "Sentiment:"
    )


@dataclass
class EncodedExample:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class SFTDataset(Dataset):
    """
    (user prompt) + (assistant answer)로 구성된 SFT 형태 데이터.
    loss는 assistant answer 토큰에만 걸리도록 labels를 -100으로 마스킹한다.
    """

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        sentences: List[str],
        labels_int: List[int],
        max_length: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.sentences = sentences
        self.labels_int = labels_int
        self.max_length = max_length

        # pad 토큰 설정(없으면 eos를 pad로 사용)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self) -> int:
        return len(self.sentences)

    def _encode_one(self, sentence: str, label_int: int) -> EncodedExample:
        answer_text = SST2_LABEL[int(label_int)]
        prompt = build_prompt(sentence)

        # 1) 프롬프트만 토큰화(마스킹 경계 계산용)
        prompt_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        prompt_str = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_ids)

        # 2) 정답(assistant)까지 포함한 전체를 토큰화
        full_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer_text},
        ]
        full_str = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        enc = self.tokenizer(
            full_str,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            add_special_tokens=False,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)         # (L,)
        attention_mask = enc["attention_mask"].squeeze(0)

        # 3) labels: 프롬프트 구간은 -100, 정답 구간만 토큰 id를 넣는다
        labels = input_ids.clone()
        labels[:] = -100

        # prompt_len 이후 토큰부터 정답인데, truncation/padding 때문에 범위 조심
        # prompt_len 위치부터 끝까지(패딩 제외)에 라벨 부여
        # (패딩 토큰은 -100 유지)
        for i in range(prompt_len, labels.numel()):
            if attention_mask[i].item() == 0:
                break
            labels[i] = input_ids[i]

        return EncodedExample(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self._encode_one(self.sentences[idx], self.labels_int[idx])
        return {
            "input_ids": ex.input_ids,
            "attention_mask": ex.attention_mask,
            "labels": ex.labels,
        }


def make_iid_splits(
    n_samples: int, num_clients: int, seed: int
) -> List[List[int]]:
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)

    splits: List[List[int]] = [[] for _ in range(num_clients)]
    for i, idx in enumerate(indices):
        splits[i % num_clients].append(idx)
    return splits

#non-iid
def make_dirichlet_label_skew_splits(
    labels: List[int],
    num_clients: int,
    alpha: float,
    seed: int,
) -> List[List[int]]:
    """
    Dirichlet 기반 label-skew Non-IID split.
    - labels: 각 샘플의 클래스(여기선 0/1)
    - alpha: 작을수록 더 치우침(Non-IID 강함)
    """
    rng = np.random.default_rng(seed)

    labels_np = np.array(labels)
    all_indices = np.arange(len(labels_np))

    # 클래스별 인덱스 모으기
    class_indices = []
    for c in sorted(set(labels_np.tolist())):
        idx = all_indices[labels_np == c]
        rng.shuffle(idx)
        class_indices.append(idx)

    splits = [[] for _ in range(num_clients)]

    # 각 클래스별로 Dirichlet로 클라이언트 비율을 샘플링해서 나눠줌
    for idx_c in class_indices:
        # 클라이언트별 비율 (합=1)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))

        # 비율에 따라 자를 경계 계산
        counts = (proportions * len(idx_c)).astype(int)

        # rounding 때문에 총합이 안 맞을 수 있어 보정
        diff = len(idx_c) - counts.sum()
        if diff > 0:
            counts[rng.integers(0, num_clients, size=diff)] += 1
        elif diff < 0:
            # 음수면 조금씩 줄임(0 아래로 내려가지 않도록)
            for _ in range(-diff):
                j = int(rng.integers(0, num_clients))
                if counts[j] > 0:
                    counts[j] -= 1

        start = 0
        for client_id, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            part = idx_c[start : start + cnt].tolist()
            splits[client_id].extend(part)
            start += cnt

    # 각 클라이언트 내부 셔플(학습 편의)
    for c in range(num_clients):
        rng.shuffle(splits[c])

    return splits


def get_sst2_dataloaders(
    tokenizer_name_or_path: str,
    batch_size: int,
    num_clients: int,
    seed: int,
    max_length: int,
    iid: bool = True,
    non_iid_method: str = "dirichlet",
    dirichlet_alpha: float = 0.1,
    num_val_samples: Optional[int] = 1000,
) -> Tuple[List[DataLoader], DataLoader, AutoTokenizer]:
    """
    반환:
      - client_train_loaders: 길이 num_clients
      - val_loader: validation loader
      - tokenizer
    """
    ds = load_dataset("glue", "sst2")

    train_sentences = ds["train"]["sentence"]
    train_labels = ds["train"]["label"]

    val_sentences = ds["validation"]["sentence"]
    val_labels = ds["validation"]["label"]

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)

    train_dataset = SFTDataset(
        tokenizer=tokenizer,
        sentences=list(train_sentences),
        labels_int=list(train_labels),
        max_length=max_length,
    )

    val_dataset_full = SFTDataset(
        tokenizer=tokenizer,
        sentences=list(val_sentences),
        labels_int=list(val_labels),
        max_length=max_length,
    )

    if num_val_samples is not None and num_val_samples > 0:
        n = min(num_val_samples, len(val_dataset_full))
        val_dataset = Subset(val_dataset_full, list(range(n)))
    else:
        val_dataset = val_dataset_full

    if iid:
        splits = make_iid_splits(len(train_dataset), num_clients=num_clients, seed=seed)
    else:
        if non_iid_method == "dirichlet":
            splits = make_dirichlet_label_skew_splits(
                labels=list(train_labels),
                num_clients=num_clients,
                alpha=dirichlet_alpha,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown non_iid_method: {non_iid_method}")

    # ============================
    # DEBUG: Non-IID label distribution check
    # ============================
    from collections import Counter

    print("\n[Non-IID Debug] Label distribution per client (first 5 clients)")
    for c in range(min(5, num_clients)):
        client_labels = [train_labels[i] for i in splits[c]]
        cnt = Counter(client_labels)
        total = sum(cnt.values())
        ratio = {k: round(v / total, 3) for k, v in cnt.items()}
        print(f"Client {c}: {ratio}")
    print("============================\n")

    client_loaders: List[DataLoader] = []
    for c in range(num_clients):
        subset = Subset(train_dataset, splits[c])
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        client_loaders.append(loader)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return client_loaders, val_loader, tokenizer
