import torch
import torch.nn as nn


class SparsityPredictor(nn.Module):
    """
    A neural module that predicts sparsity patterns over MLP weight matrices.
    """

    def __init__(self, hidden_size=768, intermediate_size=3072):
        super(SparsityPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # [수정] forward 함수에서 사용하는 레이어들을 여기서 정의해야 합니다.
        # Attention Mechanism용 가중치
        self.W_Q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_K = nn.Linear(hidden_size, hidden_size, bias=False)

        # 최종 확률 예측용 레이어
        self.pred_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1)
        )

        # KLD 계산용 파라미터 (호환성 유지)
        self.alpha = nn.Parameter(torch.tensor(0.5), requires_grad=False)

    def calculate_total_loss(self):
        # 현재 로직에서는 별도의 KLD Loss를 사용하지 않음 (0 반환)
        return torch.tensor(0.0, device=self.W_Q.weight.device)

    def forward(self, weight_matrix):
        """
        Forward pass to predict the sparsity policy (probabilities per row).
        """
        # 1. 입력 차원 유연성 확보 (TinyLLaVA 호환성)
        # weight_matrix가 FP16일 수 있으므로 모델의 dtype에 맞춤
        x = weight_matrix.to(self.W_Q.weight.dtype)

        # 차원 검사: (Rows, Features) 형태여야 함
        # 만약 (Hidden, Intermediate) 형태로 들어오면 전치(Transpose)
        if x.shape[1] != self.hidden_size and x.shape[0] == self.hidden_size:
            x = x.T

        # 2. Self-Attention으로 특징 추출
        Q = self.W_Q(x)
        K = self.W_K(x)

        # Attention Score 계산
        scores = torch.matmul(Q, K.T) / (self.hidden_size ** 0.5)
        weights = torch.softmax(scores, dim=-1)

        # Context Vector 생성
        context = torch.matmul(weights, x)

        # 3. 중요도 예측 (Logits -> Probabilities)
        logits = self.pred_layer(context).squeeze(-1)

        # 전체 행 중에서 뽑힐 확률 (Softmax)
        probs = torch.softmax(logits, dim=0)

        return probs