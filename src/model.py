from __future__ import annotations

from typing import Dict, Any, Optional

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)


def build_qwen_4bit_lora(
    model_name_or_path: str,
    load_in_4bit: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[list[str]] = None,
) -> torch.nn.Module:
    """
    10GB 환경에서 돌아가도록:
      - 4bit 로드(옵션)
      - LoRA만 학습 가능하게 설정
    """
    if target_modules is None:
        # Qwen 계열에서 보통 잘 먹는 최소 타겟(처음엔 attention만)
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,  # 지원되면 bf16이 안정적
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",     # 단일 GPU면 보통 자동으로 한 장에 올라감
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    # k-bit 학습 준비(gradient checkpointing, layernorm 등 처리)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    # trainable 파라미터 확인
    model.print_trainable_parameters()
    return model


def get_lora_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """
    LoRA adapter 파라미터만 추출
    """
    sd = get_peft_model_state_dict(model)
    # 텐서를 CPU로 옮겨두면 집계/저장 시 GPU 메모리 압박이 줄어듦
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def load_lora_state_dict(model: torch.nn.Module, lora_state: Dict[str, torch.Tensor]) -> None:
    """
    LoRA adapter 파라미터만 로드
    """
    # set_peft_model_state_dict는 텐서 device를 알아서 맞춰줌
    set_peft_model_state_dict(model, lora_state, adapter_name="default")
