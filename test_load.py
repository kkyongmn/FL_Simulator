# import torch
# from tinyllava.model.convert_legecy_weights_to_tinyllavafactory import convert_legecy_weights_to_tinyllavafactory
#
# model_path = "bczhou/TinyLLaVA-1.5B"
# save_dir = "./TinyLLaVA_1.5B_Local"
#
# print(f"Loading Legacy Model from {model_path} ...")
#
# model = convert_legecy_weights_to_tinyllavafactory(model_path)
#
# # [중요] 모델을 GPU로 이동
# # 만약 CUDA 메모리 에러가 나면 bfloat16 등으로 정밀도를 낮춰야 할 수도 있습니다.
# if torch.cuda.is_available():
#     model = model.to('cuda')
#
# print("-" * 30)
# print("성공적으로 로드되었습니다!")
# print(f"Model Type: {type(model)}")
# # 이제 cuda:0 등으로 떠야 정상입니다.
# print(f"Model Device: {model.device}")
# print("-" * 30)
#
# print(f"Loading and Saving Model to {save_dir} ...")
# model = convert_legecy_weights_to_tinyllavafactory(model_path)
#
# # 모델 저장 (이 과정이 있어야 QuaRot 명령어를 실행할 수 있습니다)
# model.save_pretrained(save_dir)
# print(f"모델이 {save_dir}에 성공적으로 저장되었습니다.")

import torch
import os
from tinyllava.model.convert_legecy_weights_to_tinyllavafactory import convert_legecy_weights_to_tinyllavafactory

model_path = "bczhou/TinyLLaVA-1.5B"
save_dir = "./TinyLLaVA_1.5B_Local"

# 1. 모델을 CPU로 로드 (GPU 이동 코드인 .to('cuda')를 절대 쓰지 마세요)
print(f"Loading Model to CPU...")
model = convert_legecy_weights_to_tinyllavafactory(model_path)

# 2. 로컬 디렉토리에 저장
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

print(f"Saving Model to {save_dir}...")
model.save_pretrained(save_dir)
print("✅ 저장 완료.")