import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseNormal(nn.Module):
    def __init__(self, in_features, units):
        super(DenseNormal, self).__init__()
        self.units = int(units)
        self.linear = nn.Linear(in_features, 2 * self.units)

    def forward(self, x):
        output = self.linear(x)
        # tf.split(output, 2, axis=-1) -> torch.split(output, self.units, dim=-1)
        mu, logsigma = torch.split(output, self.units, dim=-1)
        sigma = F.softplus(logsigma) + 1e-6
        return torch.cat([mu, sigma], dim=-1)


class DenseNormalGamma(nn.Module):
    """
    Normal-Inverse-Gamma 분포의 파라미터를 출력하는 레이어
    
    출력: [gamma (mu), v, alpha, beta]
    - gamma: 예측 평균값
    - v: 정밀도 파라미터 (v > 0 보장)
    - alpha: 형태 파라미터 (alpha > 1 보장, 분산이 정의되도록)
    - beta: 비율 파라미터 (beta > 0 보장)
    """
    def __init__(self, in_features, units):
        super(DenseNormalGamma, self).__init__()
        self.units = int(units)
        self.linear = nn.Linear(in_features, 4 * self.units)

    def evidence(self, x):
        """softplus를 사용하여 양수 값 보장"""
        return F.softplus(x)

    def forward(self, x):
        output = self.linear(x)
        mu, logv, logalpha, logbeta = torch.split(output, self.units, dim=-1)
        
        # v > 0 보장: softplus 사용
        v = self.evidence(logv)
        
        # alpha > 1 보장: softplus + 1.1 사용 (분산이 정의되도록)
        # alpha가 1 이하면 분산이 정의되지 않아 불확실성 값이 발산할 수 있음
        alpha = self.evidence(logalpha) + 1.1
        
        # beta > 0 보장: softplus 사용
        beta = self.evidence(logbeta)
        
        return torch.cat([mu, v, alpha, beta], dim=-1)


class DenseDirichlet(nn.Module):
    def __init__(self, in_features, units):
        super(DenseDirichlet, self).__init__()
        self.units = int(units)
        self.linear = nn.Linear(in_features, self.units)

    def forward(self, x):
        output = self.linear(x)
        evidence = torch.exp(output)
        alpha = evidence + 1
        prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
        return torch.cat([alpha, prob], dim=-1)


class DenseSigmoid(nn.Module):
    def __init__(self, in_features, units):
        super(DenseSigmoid, self).__init__()
        self.units = int(units)
        self.linear = nn.Linear(in_features, self.units)

    def forward(self, x):
        logits = self.linear(x)
        prob = torch.sigmoid(logits)
        # Keras 버전처럼 리스트로 반환하거나, 필요에 따라 concat/stack 하세요.
        return logits, prob