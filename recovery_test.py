import torch
import os
import glob
from safetensors.torch import load_file

# 1. 경로 설정
original_model_path = "/home/yeeun/PycharmProjects/TinyLLaVA_Factory/TinyLLaVA_1.5B_Local"
compressed_model_dir = "./output_tinyllava/ratio_30/compressed_model"
mask_path = os.path.join(compressed_model_dir, "pruning_mask.pt")

print("🚀 FedAPTA 모델 복구 테스트 시작...")

# 2. 데이터 로드
# Mi: 프루닝 마스크 로드
masks = torch.load(mask_path)
# ŵi: 프루닝된 로컬 모델 로드 (3942 차원)
client_model = torch.load(os.path.join(compressed_model_dir, "pytorch_model.bin"))
# wt: 원본 글로벌 모델 로드 (5632 차원)
model_files = sorted(glob.glob(os.path.join(original_model_path, "*.safetensors")))
global_weights = {}
for f in model_files:
    shard = load_file(f)
    for k, v in shard.items():
        # TinyLLaVA 가중치 이름을 통일하기 위해 language_model. 제거
        global_weights[k.replace("language_model.", "")] = v

# 3. 특정 레이어(Layer 0)를 대상으로 수식 적용 테스트
layer_idx = 0
mask_key = f"layer_{layer_idx}"
weight_key = f"model.layers.{layer_idx}.mlp.gate_proj.weight"

Mi = masks[mask_key].to(torch.device("cpu")) # 프루닝 마스크 (5632,)
wt = global_weights[weight_key].to(torch.float32) # 글로벌 모델 (5632, 2048)
w_hat_i = client_model[weight_key].to(torch.float32) # 로컬 모델 (3942, 2048)

print(f"\n📊 [레이어 {layer_idx} 복구 전 상태]")
print(f"🔹 글로벌 모델(wt) 크기: {wt.shape}")
print(f"🔹 로컬 모델(ŵi) 크기: {w_hat_i.shape}")
print(f"🔹 마스크(Mi) 크기: {Mi.shape} (1의 개수: {Mi.sum()})")

# 4. 수식 구현: wi = ŵi + wt ⊙ (1 - Mi)
# 실전 구현 팁: ŵi는 물리적으로 잘려 있으므로, 
# 먼저 wt의 복사본을 만든 뒤 Mi가 1인 자리에 ŵi를 꽂아넣으면 수식과 동일한 결과가 나옵니다.

wi = wt.clone() # 먼저 서버 모델 전체를 복사 (기본적으로 wt * (1-Mi) 상태를 확보)

# Mi가 1인 위치(보존된 위치)에 클라이언트의 최신 지식(ŵi)을 덮어씀
wi[Mi == 1, :] = w_hat_i 

# 5. 결과 검증
print(f"\n✅ [복구 완료 후 검증]")
print(f"🔹 복구된 모델(wi) 크기: {wi.shape}")

# 검증 1: Mi가 1인 곳은 클라이언트 값과 일치하는가?
is_client_correct = torch.allclose(wi[Mi == 1, :], w_hat_i)
print(f"🔹 검증 1 (로컬 지식 반영): {'성공' if is_client_correct else '실패'}")

# 검증 2: Mi가 0인 곳은 원래 서버 값(wt)과 일치하는가?
is_server_correct = torch.allclose(wi[Mi == 0, :], wt[Mi == 0, :])
print(f"🔹 검증 2 (서버 지식 유지): {'성공' if is_server_correct else '실패'}")

if is_client_correct and is_server_correct:
    print("\n✨ 결과: FedAPTA의 모델 복구 메커니즘이 완벽하게 작동합니다!")