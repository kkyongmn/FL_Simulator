import numpy as np
import random
from scipy import stats
import torch
from SparsityPredictor import SparsityPredictor


def _set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)


def _get_all_layers(model_name, model):
    # TinyLLaVA 또는 Llama
    if any(x in model_name.lower() for x in ["llama", "tinyllava"]):
        # LlamaForCausalLM 구조 기준
        return model.model.layers
    elif "opt" in model_name.lower():
        return model.model.decoder.layers
    elif "phi" in model_name.lower():
        return model.layers
    elif "falcon" in model_name.lower():
        return model.transformer.h
    else:
        raise ValueError(f"Model type not supported: {model_name}")


def _get_layer_weight(model_name, layer):
    # FFN의 Gate Projection 가중치를 대표로 사용
    if any(x in model_name.lower() for x in ["llama", "tinyllava"]):
        return layer.mlp.gate_proj.weight.data
    elif "opt" in model_name.lower():
        return layer.fc1.weight.data
    elif "phi" in model_name.lower():
        return layer.mlp.fc1.weight.data
    elif "falcon" in model_name.lower():
        return layer.mlp.dense_h_to_4h.weight.data
    else:
        raise ValueError(f"Model type not supported: {model_name}")


def _get_action_model(model_name, model_config):
    if any(x in model_name.lower() for x in ["llama", "tinyllava", "phi"]):
        return SparsityPredictor(
            model_config.hidden_size,
            model_config.intermediate_size,
        )
    elif "opt" in model_name.lower():
        return SparsityPredictor(
            model_config.hidden_size, model_config.ffn_dim
        )
    elif "falcon" in model_name.lower():
        return SparsityPredictor(
            model_config.hidden_size,
            model_config.ffn_hidden_size,
        )
    else:
        raise ValueError(f"Model type not supported: {model_name}")


def _slicing(model_name, layer, row_indices):
    """
    구조적 프루닝 적용 + FedAPTA용 마스크 생성 (Index Error 철저 방어 버전)
    """
    model_name_lower = model_name.lower()
    
    # [1] 모델별 원본 사이즈 파악
    if any(x in model_name_lower for x in ["llama", "tinyllava"]):
        weight_ptr = layer.mlp.gate_proj.weight.data
    elif "opt" in model_name_lower:
        weight_ptr = layer.fc1.weight.data
    elif "phi" in model_name_lower:
        weight_ptr = layer.mlp.fc1.weight.data
    elif "falcon" in model_name_lower:
        weight_ptr = layer.mlp.dense_h_to_4h.weight.data
    else:
        weight_ptr = _get_layer_weight(model_name, layer)

    orig_size = weight_ptr.shape[0]

    # [2] 인덱스 안전화 (매우 중요!!)
    # Action Model이 혹시라도 범위를 벗어나는 인덱스를 뽑았을 경우를 대비해
    # 모든 인덱스를 [0, orig_size - 1] 범위로 강제 고정합니다.
    row_indices = torch.clamp(row_indices, 0, orig_size - 1)
    # 중복된 인덱스가 생기면 프루닝 시 에러가 나므로 유니크한 값만 남깁니다.
    row_indices = torch.unique(row_indices).sort().values

    # [3] FedAPTA용 이진 마스크 생성
    mask = torch.zeros(orig_size, dtype=torch.uint8)
    mask[row_indices.cpu()] = 1

    # [4] 실제 프루닝 로직
    # CPU/GPU 메모리 정렬을 위해 .contiguous()를 추가해 더 안전하게 만듭니다.
    if any(x in model_name_lower for x in ["llama", "tinyllava"]):
        layer.mlp.gate_proj.weight.data = layer.mlp.gate_proj.weight.data[row_indices, :].clone().contiguous()
        layer.mlp.gate_proj.out_features = len(row_indices)

        layer.mlp.up_proj.weight.data = layer.mlp.up_proj.weight.data[row_indices, :].clone().contiguous()
        layer.mlp.up_proj.out_features = len(row_indices)

        layer.mlp.down_proj.weight.data = layer.mlp.down_proj.weight.data[:, row_indices].clone().contiguous()
        layer.mlp.down_proj.in_features = len(row_indices)

    elif "opt" in model_name_lower:
        layer.fc1.out_features = len(row_indices)
        layer.fc1.weight.data = layer.fc1.weight.data[row_indices, :].clone().contiguous()
        layer.fc1.bias.data = layer.fc1.bias.data[row_indices].clone().contiguous()
        layer.fc2.in_features = len(row_indices)
        layer.fc2.weight.data = layer.fc2.weight.data[:, row_indices].clone().contiguous()


    elif "phi" in model_name.lower():
        # [안전 장치] 혹시 모를 인덱스 초과 방지
        actual_size = layer.mlp.fc1.weight.data.shape[0]
        safe_indices = torch.clamp(row_indices, 0, actual_size - 1)
        safe_indices = torch.unique(safe_indices).sort().values

        # 1. fc1 (중간 차원 확대 레이어)
        layer.mlp.fc1.out_features = len(safe_indices)
        # 중요: .weight.data[행, 열] 순서입니다.
        layer.mlp.fc1.weight.data = layer.mlp.fc1.weight.data[safe_indices, :].clone().contiguous()
        if layer.mlp.fc1.bias is not None:
            layer.mlp.fc1.bias.data = layer.mlp.fc1.bias.data[safe_indices].clone().contiguous()

        # 2. fc2 (다시 원래 차원으로 축소 레이어)
        layer.mlp.fc2.in_features = len(safe_indices)
        # 앞 레이어의 출력을 받으므로 열(Column)을 잘라냅니다.
        layer.mlp.fc2.weight.data = layer.mlp.fc2.weight.data[:, safe_indices].clone().contiguous()

    elif "falcon" in model_name.lower():
        # [안전 장치]
        actual_size = layer.mlp.dense_h_to_4h.weight.data.shape[0]
        safe_indices = torch.clamp(row_indices, 0, actual_size - 1)
        safe_indices = torch.unique(safe_indices).sort().values

        # 1. dense_h_to_4h (확대 레이어)
        layer.mlp.dense_h_to_4h.out_features = len(safe_indices)
        layer.mlp.dense_h_to_4h.weight.data = layer.mlp.dense_h_to_4h.weight.data[safe_indices, :].clone().contiguous()
        
        # 2. dense_4h_to_h (축소 레이어)
        layer.mlp.dense_4h_to_h.in_features = len(safe_indices)
        layer.mlp.dense_4h_to_h.weight.data = layer.mlp.dense_4h_to_h.weight.data[:, safe_indices].clone().contiguous()
    return mask


def _calculate_activation_reward(s1, weight_matrix2):
    # KS Distance 계산 시 FP32 사용
    if weight_matrix2.dtype == torch.float16:
        weight_matrix2 = weight_matrix2.to(torch.float32)

    _, s2, _ = torch.svd(weight_matrix2)

    dist = stats.ks_2samp(
        s1.detach().cpu().numpy(), s2.detach().cpu().numpy()
    ).statistic

    if dist == 0:
        return 99999
    else:
        return 1 / dist


def _discount_rewards(rewards, gamma=0.99):
    r = np.array([gamma**i * rewards[i] for i in range(len(rewards))])
    return r

if __name__ == "__main__":
    print("Importing works")