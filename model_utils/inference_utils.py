"""
Inference 시 불확실성과 충돌 확률을 고려한 최종 점수 계산 유틸리티
"""

import torch
import torch.nn.functional as F
import numpy as np


def compute_final_scores_with_collision(evidential_output, collision_logit=None, 
                                       uncertainty_weight=0.5, collision_weight=0.5,
                                       eps=1e-8):
    """
    불확실성과 충돌 확률을 고려한 최종 점수 계산
    
    논리적 근거:
    1. 불확실성 기반 보정: 모델이 확신하지 못하는 지점은 점수를 낮춤
    2. 충돌 확률 기반 보정: 충돌 가능성이 높은 지점은 점수를 낮춤
    3. 두 요소를 결합하여 더 안전하고 정확한 최종 점수 생성
    
    Args:
        evidential_output: (B, N, 4) - [gamma, v, alpha, beta]
        collision_logit: (B, N, 1) 또는 None - 충돌 logit (Collision Head 사용 시)
        uncertainty_weight: 불확실성 보정 가중치 (0.0 ~ 1.0)
        collision_weight: 충돌 보정 가중치 (0.0 ~ 1.0)
        eps: 수치 안정성을 위한 작은 값
    
    Returns:
        final_scores: (B, N) - 최종 점수 (불확실성과 충돌 확률이 반영됨)
        uncertainty: (B, N) - 에피스테믹 불확실성
        collision_prob: (B, N) - 충돌 확률 (None일 수 있음)
    """
    # 1. Evidential 출력 파싱
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # gamma는 예측 점수 (평균값)
    pred_scores = gamma.squeeze(-1)  # (B, N)
    
    # 2. 불확실성 계산 (에피스테믹 불확실성)
    # 에피스테믹 불확실성 = beta / (v * (alpha - 1))
    # 모델이 확신하지 못하는 정도를 나타냄
    epistemic = beta / (v * (alpha - 1) + eps)  # (B, N, 1)
    epistemic = epistemic.squeeze(-1)  # (B, N)
    
    # 불확실성 정규화 (0 ~ 1 범위로)
    u_min = epistemic.min(dim=1, keepdim=True)[0]  # (B, 1)
    u_max = epistemic.max(dim=1, keepdim=True)[0]  # (B, 1)
    u_norm = (epistemic - u_min) / (u_max - u_min + eps)  # (B, N)
    
    # 3. 충돌 확률 계산 (Collision Head 사용 시)
    if collision_logit is not None:
        collision_prob = torch.sigmoid(collision_logit).squeeze(-1)  # (B, N)
    else:
        collision_prob = None
    
    # 4. 최종 점수 계산
    # 방법 1: 곱셈 방식 (더 보수적)
    # final_scores = pred_scores * (1.0 - uncertainty_weight * u_norm) * (1.0 - collision_weight * collision_prob)
    
    # 방법 2: 가중 평균 방식 (더 유연함)
    uncertainty_penalty = uncertainty_weight * u_norm
    if collision_prob is not None:
        collision_penalty = collision_weight * collision_prob
        total_penalty = uncertainty_penalty + collision_penalty
        # 두 페널티의 합이 1을 넘지 않도록 제한
        total_penalty = torch.clamp(total_penalty, 0.0, 1.0)
    else:
        total_penalty = uncertainty_penalty
        total_penalty = torch.clamp(total_penalty, 0.0, 1.0)
    
    final_scores = pred_scores * (1.0 - total_penalty)
    
    return final_scores, epistemic, collision_prob


def compute_final_scores_simple(evidential_output, collision_logit=None, eps=1e-8):
    """
    간단한 버전: 불확실성과 충돌 확률을 곱셈으로 결합
    
    Args:
        evidential_output: (B, N, 4) - [gamma, v, alpha, beta]
        collision_logit: (B, N, 1) 또는 None
        eps: 수치 안정성
    
    Returns:
        final_scores: (B, N) - 최종 점수
    """
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    pred_scores = gamma.squeeze(-1)  # (B, N)
    
    # 불확실성 계산
    epistemic = beta / (v * (alpha - 1) + eps)
    epistemic = epistemic.squeeze(-1)
    
    # 정규화
    u_min = epistemic.min(dim=1, keepdim=True)[0]
    u_max = epistemic.max(dim=1, keepdim=True)[0]
    u_norm = (epistemic - u_min) / (u_max - u_min + eps)
    
    # 충돌 확률
    if collision_logit is not None:
        collision_prob = torch.sigmoid(collision_logit).squeeze(-1)
    else:
        collision_prob = torch.zeros_like(pred_scores)
    
    # 최종 점수: (예측 점수) * (1 - 불확실성) * (1 - 충돌 확률)
    final_scores = pred_scores * (1.0 - u_norm) * (1.0 - collision_prob)
    
    return final_scores

