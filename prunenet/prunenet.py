import argparse
import copy
import logging
import os
import glob
import json
from pathlib import Path
from tqdm import tqdm

import torch
from torch.autograd import Variable
from SparsityPredictor import SparsityPredictor

# safetensors 로드
try:
    from safetensors.torch import load_file
except ImportError:
    os.system('pip install safetensors')
    from safetensors.torch import load_file

from slicegpt import utils
from slicegpt.config import config as slicegpt_config
from transformers import LlamaConfig, LlamaForCausalLM

from prunenet_utils import (
    _set_seed,
    _get_all_layers,
    _get_layer_weight,
    _get_action_model,
    _slicing,
    _calculate_activation_reward,
    _discount_rewards,
)


def prunenet_arg_parser(interactive: bool = True) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="facebook/opt-125m")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression_ratio", type=float, default=0.3)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--learning_rate_action", type=float, default=0.001)
    parser.add_argument("--use_kld", action="store_true")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args() if interactive else parser.parse_args("")


def process_prunenet_args(args):
    if args.device:
        slicegpt_config.device = torch.device(args.device)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)


def _training(prunenet_args, action_model, layer_states, all_svds_main_model, action_model_checkpoint):
    """
    [논문 방식] Decoupled Policy Learning
    모델 전체를 사용하지 않고, 미리 추출된 가중치 상태(States)와 SVD 데이터만 사용합니다.
    """
    action_model.train().float()
    optimizer = torch.optim.AdamW(action_model.parameters(), lr=prunenet_args.learning_rate_action)
    best_reward = -float('inf')

    logging.info(f"🚀 논문 방식 초고속 학습 시작 (Episodes: {prunenet_args.num_episodes})")

    for episode in tqdm(range(prunenet_args.num_episodes)):
        state_pool, action_pool, reward_pool = [], [], []
        total_reward = 0

        # 각 레이어의 가중치 텐서(State)만 순회
        for i, state in enumerate(layer_states):
            o = action_model(state)
            if torch.isnan(o).any():
                o = torch.ones_like(o) / o.shape[0]

            feat_len = state.shape[0]
            num_to_keep = int((1 - prunenet_args.compression_ratio) * feat_len)

            # 정책에 따른 샘플링
            row_indices = torch.multinomial(o, num_to_keep, replacement=False).sort().values

            # 시뮬레이션 보상 계산 (실제 프루닝 없이 인덱싱만 수행)
            selected_weight = state[row_indices, :]
            reward = _calculate_activation_reward(all_svds_main_model[i], selected_weight)
 
            state_pool.append(state)
            action_pool.append(row_indices)
            reward_pool.append(reward)
            total_reward += reward.item()

        # REINFORCE 알고리즘 업데이트
        discounted_rewards = _discount_rewards([r.item() for r in reward_pool])

        for i in range(len(state_pool)):
            o = action_model(state_pool[i])
            o = torch.clamp(o, min=1e-8, max=1.0)
            loss = -1 * torch.gather(torch.log(o), 0, action_pool[i]).sum() * discounted_rewards[i]

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        if total_reward > best_reward:
            best_reward = total_reward
            logging.info(f"🌟 Episode {episode}: New Best Reward {total_reward:.4f}")
            torch.save(action_model.state_dict(), action_model_checkpoint)

    logging.info(f"✅ 학습 완료. 최고 보상: {best_reward:.4f}")


def _prune_model(prunenet_args, model, action_model):
    """
    학습된 정책을 실제 모델에 적용 + FedAPTA 복구에 필요한 이진 마스크 행렬 생성 및 반환
    """
    action_model.eval().float()
    logging.info("✂️ 최종 프루닝 적용 중...")

    all_masks = {}

    layers = _get_all_layers(prunenet_args.model_name, model)
    for i, layer in enumerate(layers):
        weight = _get_layer_weight(prunenet_args.model_name, layer)
        state = weight.detach().clone().float().to(slicegpt_config.device)
        
        orig_feat_len = state.shape[0] # 원본 intermediate_size

        with torch.no_grad():
            o = action_model(state)
            num_to_keep = int((1 - prunenet_args.compression_ratio) * orig_feat_len)
            # 정책에 따라 남길 인덱스 선택
            row_indices = torch.multinomial(o, num_to_keep, replacement=False).sort().values

        mask = _slicing(prunenet_args.model_name, layer, row_indices)
        all_masks[f"layer_{i}"] = mask

    # Config 업데이트
    model.config.intermediate_size = int((1 - prunenet_args.compression_ratio) * model.config.intermediate_size)
    
    return all_masks


if __name__ == "__main__":
    utils.configure_logging(log_to_console=True, log_to_file=False, level=logging.DEBUG)

    prunenet_args = prunenet_arg_parser()
    process_prunenet_args(prunenet_args)
    _set_seed(prunenet_args.seed)

    #action_model_checkpoint = Path(prunenet_args.save_dir) / "action_model.ckpt"
    #compressed_model_checkpoint = Path(prunenet_args.save_dir) / "compressed_model"

    ratio_str = f"ratio_{int(prunenet_args.compression_ratio * 100)}"  # 예: ratio_30
    save_base_path = Path(prunenet_args.save_dir) / ratio_str
    save_base_path.mkdir(parents=True, exist_ok=True)  # 폴더가 없으면 생성

    action_model_checkpoint = save_base_path / "action_model.ckpt"
    compressed_model_checkpoint = save_base_path / "compressed_model"



    # 1. TinyLLaVA -> Llama 수동 로드
    logging.info(f"Loading TinyLLaVA from {prunenet_args.model_name}...")
    with open(os.path.join(prunenet_args.model_name, "config.json"), "r") as f:
        full_cfg = json.load(f)

    text_cfg = full_cfg.get("text_config", full_cfg)
    text_cfg["model_type"] = "llama"
    text_cfg["architectures"] = ["LlamaForCausalLM"]
    config_obj = LlamaConfig(**text_cfg)
    model = LlamaForCausalLM(config=config_obj)

    model_files = sorted(glob.glob(os.path.join(prunenet_args.model_name, "*.safetensors")))
    if not model_files:
        model_files = sorted(glob.glob(os.path.join(prunenet_args.model_name, "*.bin")))

    combined_dict = {}
    for f_path in model_files:
        shard = load_file(f_path) if f_path.endswith(".safetensors") else torch.load(f_path, map_location="cpu")
        for k, v in shard.items():
            combined_dict[k.replace("language_model.", "")] = v

    model.load_state_dict(combined_dict, strict=False)
    model.half().to(slicegpt_config.device)
    model.eval()

    # 2. Action Model 및 Metadata(SVD, States) 준비
    # action_model = _get_action_model(prunenet_args.model_name, model.config).to(slicegpt_config.device)

    sample_layer = _get_all_layers(prunenet_args.model_name, model)[0]
    actual_intermediate_size = _get_layer_weight(prunenet_args.model_name, sample_layer).shape[0]

    # action_model이 실제 사이즈에 딱 맞춰서 생성됨
    action_model = SparsityPredictor(model.config.hidden_size, actual_intermediate_size).to(slicegpt_config.device)


    if action_model_checkpoint.is_file():
        logging.info("🎯 기존 Action Model 로드 및 프루닝...")
        action_model.load_state_dict(torch.load(action_model_checkpoint))
    else:
        # [Step 1] Metadata 추출 (SVD Spectrum & Layer Weights)
        all_svds_main_model = {}
        layer_states = []
        logging.info("📊 레이어별 Metadata(SVD/States) 추출 중...")

        layers = _get_all_layers(prunenet_args.model_name, model)
        for i, layer in enumerate(layers):
            w = _get_layer_weight(prunenet_args.model_name, layer).detach().clone().float()
            # 원본 SVD 계산
            _, s1, _ = torch.svd(w.to(torch.float32))
            all_svds_main_model[i] = s1.to(slicegpt_config.device)
            layer_states.append(w.to(slicegpt_config.device))

        # [Step 2] 논문 방식 고속 학습 (Decoupled)
        _training(prunenet_args, action_model, layer_states, all_svds_main_model, action_model_checkpoint)

    # 3. 최종 프루닝 적용 + 마스크
    # _prune_model(prunenet_args, model, action_model)
    masks = _prune_model(prunenet_args, model, action_model)
    

    # 4. 결과 저장 및 보고서 출력
    logging.info(f"💾 저장 중: {compressed_model_checkpoint}")
    compressed_model_checkpoint.mkdir(parents=True, exist_ok=True)

    # FedAPTA 복구를 위한 마스크 파일 저장 (.pt 형식)
    mask_save_path = os.path.join(compressed_model_checkpoint, "pruning_mask.pt")
    torch.save(masks, mask_save_path)
    logging.info(f"📍 FedAPTA용 마스크 행렬 저장 완료: {mask_save_path}")

    # 파라미터 계산 로직
    orig_inter = text_cfg.get("intermediate_size", 5632)
    curr_inter = model.config.intermediate_size
    h_size = model.config.hidden_size
    n_layers = len(model.model.layers)
    reduction = 3 * h_size * (orig_inter - curr_inter) * n_layers

    print("\n" + "=" * 50)
    print(f"📊 [최종 압축 결과 보고서]")
    print(f"🔹 대상 모델: {prunenet_args.model_name}")
    print(f"🔹 MLP 차원 변화: {orig_inter} ➡️ {curr_inter}")
    print(f"🔹 제거된 파라미터 수: {reduction:,} 개")
    print(f"🔹 예상 실제 압축률: {(reduction / (sum(p.numel() for p in model.parameters()) + reduction)) * 100:.2f}%")
    print("=" * 50 + "\n")

    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(compressed_model_checkpoint, "pytorch_model.bin"))
    model.config.save_pretrained(compressed_model_checkpoint)
    logging.info("✅ 모든 공정 완료!")
    