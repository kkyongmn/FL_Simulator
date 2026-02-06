import torch

# 1. 파일 로드
mask_path = "output_tinyllava/ratio_30/compressed_model/pruning_mask.pt"
masks = torch.load(mask_path)

print(f"✅ 총 {len(masks)}개 레이어의 마스크가 로드되었습니다.")

# 2. 첫 번째 레이어(layer_0) 마스크 상세 확인
first_layer_key = "layer_0"
if first_layer_key in masks:
    m = masks[first_layer_key]
    
    print("-" * 40)
    print(f"📊 [{first_layer_key}] 마스크 정보:")
    print(f"🔹 전체 크기 (원본 차원): {m.shape[0]}") # 5632여야 함
    print(f"🔹 남은 채널 수 (1의 개수): {torch.sum(m).item()}") # 3942여야 함
    print(f"🔹 데이터 타입: {m.dtype}") # torch.uint8
    
    # 3. 마스크 실제 값 살짝 엿보기 (0과 1이 섞여 있는지 확인)
    print(f"🔹 마스크 샘플 (앞 20개): {m[:20].tolist()}")
    print("-" * 40)

# 4. 모든 레이어의 차원이 동일한지 요약 확인
shapes = [val.shape[0] for val in masks.values()]
if len(set(shapes)) == 1:
    print(f"✨ 모든 레이어가 {shapes[0]} 차원으로 동일하게 생성되었습니다.")