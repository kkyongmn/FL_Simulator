from __future__ import annotations

from typing import Dict, List, Tuple

import torch


def fedavg_lora(
    client_states: List[Tuple[Dict[str, torch.Tensor], int]]
) -> Dict[str, torch.Tensor]:
    """
    client_states: [(lora_state_dict, num_samples), ...]
    반환: 가중 평균된 lora_state_dict
    """
    assert len(client_states) > 0, "No client states to aggregate."

    total = sum(n for _, n in client_states)
    total = max(total, 1)

    # 키 집합은 동일하다고 가정
    keys = client_states[0][0].keys()
    agg: Dict[str, torch.Tensor] = {}

    for k in keys:
        # CPU 텐서로 평균(우리는 get_lora_state_dict에서 cpu로 뽑았음)
        s = None
        for state, n in client_states:
            w = n / total
            t = state[k].float() * w
            s = t if s is None else (s + t)
        agg[k] = s.to(client_states[0][0][k].dtype)

    return agg
