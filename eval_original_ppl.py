import torch
from transformers import LlamaForCausalLM, AutoTokenizer, LlamaConfig
from datasets import load_dataset
from tqdm import tqdm
import json
import os
import glob

# 1. 경로 설정
original_path = "/home/yeeun/PycharmProjects/TinyLLaVA_Factory/TinyLLaVA_1.5B_Local"
device = "cuda"


def get_original_ppl_fixed(model_path):
    print(f"\n🧐 원본 모델 ({model_path}) 정밀 평가 시작...")

    # 1. Config 로드
    with open(os.path.join(model_path, "config.json"), "r") as f:
        full_config = json.load(f)

    text_config = full_config.get("text_config", full_config)
    text_config["model_type"] = "llama"
    config = LlamaConfig(**text_config)

    # 2. 모델 뼈대 생성 (가중치 없는 상태)
    model = LlamaForCausalLM(config)

    # 3. 가중치 수동 로드 및 매핑 (핵심!)
    print("📦 가중치 수동 매핑 중...")
    model_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not model_files:
        model_files = sorted(glob.glob(os.path.join(model_path, "*.bin")))

    combined_dict = {}
    from safetensors.torch import load_file
    for f_path in model_files:
        shard = load_file(f_path) if f_path.endswith(".safetensors") else torch.load(f_path, map_location="cpu")
        for k, v in shard.items():
            # 'language_model.' 접두사를 제거하여 Llama 구조에 맞춤
            new_key = k.replace("language_model.", "")
            combined_dict[new_key] = v

    # 가중치 주입 (strict=False로 비전 레이어 무시)
    msg = model.load_state_dict(combined_dict, strict=False)
    print(f"✅ 가중치 로드 완료")

    model.to(device).half()  # FP16 변환
    model.eval()

    # 4. 토크나이저 및 데이터셋 로드
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-chat-v1.0")
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    # 5. PPL 계산 (수치 안정성을 위해 float32로 loss 계산)
    seqlen = 2048
    nlls = []

    for i in tqdm(range(0, testenc.input_ids.size(1), seqlen)):
        j = min(i + seqlen, testenc.input_ids.size(1))
        inputs = testenc.input_ids[:, i:j].to(device)
        with torch.no_grad():
            out = model(inputs, labels=inputs)
            loss = out.loss.float()  # Loss만이라도 float32로 변환하여 nan 방지
            if torch.isnan(loss):
                print(f"⚠️ {i}번째 배치에서 nan 발생!")
                continue
            nlls.append(loss * (j - i))

    ppl = torch.exp(torch.stack(nlls).sum() / j)
    return ppl.item()


if __name__ == "__main__":
    ppl_val = get_original_ppl_fixed(original_path)
    print(f"\n🏆 [최종 결과] 원본 모델 PPL: {ppl_val:.4f}")