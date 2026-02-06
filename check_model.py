import torch
import os
from transformers import LlamaForCausalLM, AutoTokenizer, LlamaConfig
from safetensors.torch import load_file

model_path = "/home/yeeun/PycharmProjects/TinyLLaVA_Factory/TinyLLaVA_1.5B_Local"

# 1. 모든 safetensors 파일 찾기 (샤딩 대응)
files = sorted([f for f in os.listdir(model_path) if f.endswith(".safetensors")])
if not files:
    raise FileNotFoundError("safetensors 파일을 찾을 수 없습니다.")

print(f"🚀 가중치 파일들 발견: {files}")

# 2. 모든 파일을 로드하여 하나의 state_dict로 합침
combined_state_dict = {}
for f in files:
    print(f"📦 {f} 로드 중...")
    shard = load_file(os.path.join(model_path, f), device="cpu") # 메모리 확보를 위해 일단 cpu로 로드
    combined_state_dict.update(shard)

# 3. 모델 생성
config = LlamaConfig.from_pretrained(model_path)
model = LlamaForCausalLM(config)

# 4. 이름 변환 (TinyLLaVA -> Llama 표준)
new_state_dict = {}
for k, v in combined_state_dict.items():
    # 'language_model.' 접두사 제거
    new_key = k.replace("language_model.model.", "model.").replace("language_model.lm_head", "lm_head")
    new_state_dict[new_key] = v

# 5. 모델에 가중치 주입 (비전 관련 가중치는 strict=False로 무시)
model.load_state_dict(new_state_dict, strict=False)
model.to("cuda").half() # GPU 이동 및 FP16 변환
print("✅ 모든 가중치(샤드 포함) 로드 완료!")

# 6. 테스트 실행
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-chat-v1.0")
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=10)

print("\n[질문]:", prompt)
print("[답변]:", tokenizer.decode(output[0], skip_special_tokens=True))