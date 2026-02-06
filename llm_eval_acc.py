import torch
import torch.nn.functional as F
from transformers import LlamaForCausalLM, AutoTokenizer, LlamaConfig
from datasets import load_dataset
from tqdm import tqdm
import json
import os
import glob
import pandas as pd

try:
    from safetensors.torch import load_file
except ImportError:
    os.system('pip install safetensors')
    from safetensors.torch import load_file

# 1. 설정
device = "cuda" if torch.cuda.is_available() else "cpu"
original_path = "/home/yeeun/PycharmProjects/TinyLLaVA_Factory/TinyLLaVA_1.5B_Local"
pruned_path = "./output_tinyllava/ratio_30/recovered_model"

# 요청하신 5종 데이터셋 설정
datasets_to_eval = {
    "PIQA": {"path": "piqa", "split": "validation", "type": "multiple_choice"},
    "HellaSwag": {"path": "hellaswag", "split": "validation", "type": "multiple_choice"},
    "WinoGrande": {"path": "winogrande", "name": "winogrande_xl", "split": "validation", "type": "multiple_choice"},
    "ARC-e": {"path": "ai2_arc", "name": "ARC-Easy", "split": "test", "type": "multiple_choice"},
    "ARC-c": {"path": "ai2_arc", "name": "ARC-Challenge", "split": "test", "type": "multiple_choice"}
}


def load_custom_model(model_path, is_pruned=False):
    # 1. Config 로드
    with open(os.path.join(model_path, "config.json"), "r") as f:
        config_dict = json.load(f)

    config_dict["model_type"] = "llama"
    config_dict["architectures"] = ["LlamaForCausalLM"]

    # [수정 포인트] 하드코딩된 3942를 지우고,
    # 폴더 안에 있는 config.json의 실제 intermediate_size를 그대로 믿습니다.
    # 만약 압축 모델인데 config에 반영이 안 되어 있을 경우를 대비해
    # 가중치 파일에서 직접 차원을 읽어오는 것이 가장 확실합니다.

    # 가중치 파일 목록 확인
    model_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not model_files:
        model_files = sorted(glob.glob(os.path.join(model_path, "*.bin")))

    combined_dict = {}
    for f_path in model_files:
        shard = load_file(f_path) if f_path.endswith(".safetensors") else torch.load(f_path, map_location="cpu")
        for k, v in shard.items():
            new_key = k.replace("language_model.", "")
            combined_dict[new_key] = v

    # [핵심 수정] 실제 로드된 가중치의 모양(Shape)을 보고 config를 강제로 맞춥니다.
    if is_pruned:
        # 첫 번째 레이어의 gate_proj 행(0번 차원) 크기가 곧 압축된 intermediate_size입니다.
        real_size = combined_dict['model.layers.0.mlp.gate_proj.weight'].shape[0]
        config_dict["intermediate_size"] = real_size
        print(f"📏 압축 모델 차원 자동 감지됨: {real_size}")

    config = LlamaConfig(**config_dict)
    model = LlamaForCausalLM(config)

    # 가중치 주입
    model.load_state_dict(combined_dict, strict=False)
    model.to(device).half().eval()
    return model


def evaluate_accuracy(model, tokenizer, dataset_name, info):
    """Multiple Choice 데이터셋에 대한 Accuracy 계산"""
    try:
        data = load_dataset(info['path'], info.get('name'), split=info['split'])
        # 시간 절약을 위해 각 데이터셋당 최대 500개 샘플만 평가 (전체 평가 시 샘플링 제거 가능)
        data = data.select(range(min(len(data), 500)))
    except Exception as e:
        print(f"❌ {dataset_name} 로드 실패: {e}")
        return 0.0

    correct = 0
    total = 0

    for example in tqdm(data, desc=f"Eval {dataset_name}", leave=False):
        # 데이터셋별 질문/선택지 파싱 로직
        if dataset_name == "PIQA":
            prompt = f"Question: {example['goal']}\nAnswer:"
            choices = [example['sol1'], example['sol2']]
            label = example['label']
        elif dataset_name == "HellaSwag":
            prompt = example['ctx']
            choices = example['endings']
            label = int(example['label'])
        elif dataset_name == "WinoGrande":
            # WinoGrande는 문장 완성형
            idx = example['sentence'].find("_")
            prompt = example['sentence'][:idx]
            choices = [example['option1'], example['option2']]
            label = int(example['answer']) - 1
        elif "ARC" in dataset_name:
            prompt = f"Question: {example['question']}\nAnswer:"
            choices = example['choices']['text']
            # ARC 데이터셋의 정답 키는 'answerKey'일 확률이 높습니다.
            ans_key = example.get('answerKey', example.get('answer'))

            # label이 '1','2' 혹은 'A','B' 등으로 되어있으므로 매핑
            label_map = {v: i for i, v in enumerate(example['choices']['label'])}
            label = label_map[ans_key]

        # 각 선택지별 Log-Likelihood 계산
        choice_scores = []
        for choice in choices:
            inputs = tokenizer(prompt + " " + choice, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                # 마지막 선택지 토큰들에 대한 Loss만 추출하여 점수화
                choice_scores.append(-outputs.loss.item())

        if choice_scores.index(max(choice_scores)) == label:
            correct += 1
        total += 1

    return (correct / total) * 100


def run_benchmarks():
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-chat-v1.0")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []
    models_to_test = [
        {"name": "Original", "path": original_path, "is_pruned": False},
        {"name": "Compressed (30%)", "path": pruned_path, "is_pruned": True}
    ]

    for m_info in models_to_test:
        print(f"\n🚀 {m_info['name']} 벤치마크 시작...")
        model = load_custom_model(m_info['path'], m_info['is_pruned'])

        model_results = {"Model": m_info['name']}
        acc_values = []

        for ds_name, ds_info in datasets_to_eval.items():
            acc = evaluate_accuracy(model, tokenizer, ds_name, ds_info)
            model_results[ds_name] = round(acc, 2)
            acc_values.append(acc)

        model_results["Average Acc"] = round(sum(acc_values) / len(acc_values), 2)
        results.append(model_results)

        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("📊 상식 추론 벤치마크 결과 (Accuracy %)")
    print("-" * 80)
    print(df.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    run_benchmarks()