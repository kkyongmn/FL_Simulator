import torch
import os
import glob
import logging
import shutil
from safetensors.torch import load_file

# 로그 설정
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# 1. 경로 설정
original_model_path = "/home/yeeun/PycharmProjects/TinyLLaVA_Factory/TinyLLaVA_1.5B_Local"
compressed_model_dir = "./output_tinyllava/ratio_30/compressed_model"
mask_path = os.path.join(compressed_model_dir, "pruning_mask.pt")
client_model_path = os.path.join(compressed_model_dir, "pytorch_model.bin")

# [중요] eval_ppl.py에서 로드할 최종 모델 폴더 경로
output_dir = "./output_tinyllava/ratio_30/recovered_model"
os.makedirs(output_dir, exist_ok=True)

def run_full_recovery_and_package():
    logging.info("🚀 FedAPTA 전체 모델 복구 및 패키징 시작...")

    # 2. 데이터 로드
    if not os.path.exists(mask_path):
        logging.error("마스크 파일을 찾을 수 없습니다!")
        return

    masks = torch.load(mask_path)
    client_model = torch.load(client_model_path)
    
    # 원본 글로벌 모델(wt) 로드
    model_files = sorted(glob.glob(os.path.join(original_model_path, "*.safetensors")))
    if not model_files:
        model_files = sorted(glob.glob(os.path.join(original_model_path, "*.bin")))
        
    global_weights = {}
    for f in model_files:
        shard = load_file(f) if f.endswith(".safetensors") else torch.load(f, map_location="cpu")
        for k, v in shard.items():
            clean_key = k.replace("language_model.", "")
            global_weights[clean_key] = v

    logging.info(f"📦 로드 완료: 마스크({len(masks)}개), 전체 레이어({len(global_weights)}개)")

    # 3. 전체 복구 프로세스
    recovered_state_dict = {}
    success_count = 0
    target_mlp_layers = 0

    print("\n" + "="*65)
    print(f"{'Target MLP Layer':<50} | {'Status':<10}")
    print("-" * 65)

    for key, wt in global_weights.items():
        # 언어 모델(model.layers)의 MLP 레이어 가중치인 경우에만 복구 수행
        if "model.layers" in key and "mlp" in key and "weight" in key:
            target_mlp_layers += 1
            try:
                layer_idx = key.split(".")[2] # "model.layers.0.mlp..." -> 0
                mask_key = f"layer_{layer_idx}"
                
                if mask_key not in masks:
                    recovered_state_dict[key] = wt
                    continue

                Mi = masks[mask_key]
                w_hat_i = client_model[key].to(torch.float32)
                wt_float = wt.to(torch.float32)
                
                # 수식 적용: wi = ŵi + wt ⊙ (1 - Mi)
                # wt를 복사한 후 마스크가 1인 곳(보존된 곳)만 기기 가중치로 덮어씀
                wi = wt_float.clone()

                if "down_proj" in key:
                    wi[:, Mi == 1] = w_hat_i # Column Pruning 대응
                else:
                    wi[Mi == 1, :] = w_hat_i # Row Pruning 대응

                # 무결성 체크 (선택 사항이지만 안전을 위해 유지)
                check1 = torch.allclose(wi[Mi == 1] if "down_proj" not in key else wi[:, Mi==1], w_hat_i, atol=1e-5)
                if check1:
                    print(f"{key[:50]:<50} | ✅ OK")
                    success_count += 1
                
                recovered_state_dict[key] = wi.half() # 다시 FP16으로 변환

            except Exception as e:
                logging.warning(f"{key} 복구 중 오류 발생: {e}")
                recovered_state_dict[key] = wt
        else:
            # 프루닝 대상이 아닌 레이어(Attention, Vision, Norm 등)는 원본 그대로 유지
            recovered_state_dict[key] = wt

    print("="*65)

    # 4. 가중치 저장 (HuggingFace 표준 이름인 pytorch_model.bin으로 저장)
    save_path = os.path.join(output_dir, "pytorch_model.bin")
    torch.save(recovered_state_dict, save_path)
    logging.info(f"💾 복구된 가중치 저장 완료: {save_path}")

    # 5. 필수 설정 파일 복사 (eval_ppl.py 로드용)
    # 복구된 모델은 원본 규격(5632)이므로 원본 폴더의 설정을 그대로 사용합니다.
    config_files = [
        "config.json", 
        "generation_config.json", 
        "special_tokens_map.json", 
        "tokenizer_config.json", 
        "tokenizer.model", 
        "vocab.json"
    ]
    
    for c_file in config_files:
        src = os.path.join(original_model_path, c_file)
        if os.path.exists(src):
            shutil.copy(src, output_dir)
            logging.info(f"📄 설정 파일 복사 완료: {c_file}")

    logging.info(f"📊 최종 결과: {success_count}/{target_mlp_layers} 레이어 복구 성공")
if __name__ == "__main__":
    run_full_recovery_and_package()