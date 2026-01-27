
import os,sys
sys.path.append('/home/robot/Downloads/UISN-master')
from models.PT3_model import PointTransformerV3

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

class PTCrossATT(nn.Module):
    def __init__(self, hidden_dim=512, nhead=8, dropout=0.1):
        super().__init__()
        
        # 1. Multimodal Scene Encoder (PointTransformerV3)
        # 논문의 'Multimodal Scene Encoder' 역할 [cite: 11]
        self.scene_PT = PointTransformerV3(
            in_channels=6,
            stride=(2, 2, 2, 2),
            enc_depths=(2, 2, 2, 2, 2),
            enc_channels=(32, 64, 128, 256, 256),
            enc_num_head=(2, 4, 8, 16, 32),
            enc_patch_size=(128, 128, 128, 128, 128),
            dec_depths=(2, 2, 2, 2),
            dec_channels=(64, 64, 128, 256),
            dec_num_head=(4, 4, 8, 16),
            dec_patch_size=(128, 128, 128, 128),
            cls_mode=False
        )
        
        # 2. Pick Features Encoder
        # 논문의 'Pick Features Encoder' 역할 (XYZ, Orientation 등) [cite: 17]
        self.pick_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 3. Token Weighting (Cross-Attention)
        # 논문의 'Token Weighting' 블록 [cite: 9, 216]
        # Pick Feature가 Query가 되어 Scene의 특징을 뽑아옴
        # PTv3 decoder의 실제 출력 차원: dec_channels[0] = 64
        self.scene_proj = nn.Linear(64, hidden_dim) # PTv3 출력 64를 hidden_dim으로
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=nhead, 
            dropout=dropout, 
            batch_first=True
        )
        
        # 4. Predict Pick Success (Fusion & Head)
        # 논문의 'Predict Pick Success' 전 단계: Attn 결과 + Pick Feature 결합 [cite: 18, 250]
        self.post_attn_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), # [Attn Output ; Pick Embedding]
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # Fusion & Predict Pick Success [cite: 18, 250]
        # 논문의 도식처럼 Attn 출력과 Pick Feature Encoder 출력을 합칩니다.
        # Regression 사용 시 출력 범위를 [0, 1]로 제한
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()  # 출력값을 0~1 사이의 점수(Success Score)로 제한
        )
        
        # ✅ 2단계: Collision Head 추가
        # Collision Head: 충돌 확률과 Context 추출
        self.collision_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim),  # Collision Context (N-D)
            nn.ReLU()
        )
        
        # Collision Logit 출력 (1-D)
        self.collision_logit = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # ✅ Context Fusion: Collision Context와 원래 특징 융합
        self.context_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # [refined_feat; collision_context]
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # ✅ 최종 Score Head (Collision Context 반영)
        self.final_score_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    
    def forward(self, input_dict, pick_feature):
        """
        input_dict: 'scene' 정보를 담은 딕셔너리 (PTv3 형식)
        pick_feature: (B, N_picks, 6) -> [X, Y, Z, nx, ny, nz]
        """
        # (A) Scene Encoding
        scene_output = self.scene_PT(input_dict['scene'])
        scene_feat = scene_output.feat   # (Total_Points, 64) - PTv3 decoder 출력
        scene_batch = scene_output.batch # (Total_Points,)
        
        # (B) Pick Feature Encoding (Query 생성)
        # 논문의 'Pick Embedding' [cite: 213]
        pick_emb = self.pick_encoder(pick_feature) # (B, N_picks, hidden_dim)

        # (C) Cross-Attention을 위한 Scene Feature 정렬 (Key/Value 생성)
        # PTv3의 Sparse한 구조를 Dense(Batch) 구조로 변경
        batch_size = pick_feature.shape[0]
        scene_list = []
        for b in range(batch_size):
            mask = (scene_batch == b)
            scene_list.append(self.scene_proj(scene_feat[mask]))
        
        # 패딩을 통해 (B, Max_Scene_Points, hidden_dim) 형태로 변환
        scene_dense = pad_sequence(scene_list, batch_first=True)
        
        # 유효하지 않은 패딩 영역 마스킹
        key_padding_mask = torch.zeros(
            batch_size, scene_dense.shape[1], 
            dtype=torch.bool, device=scene_dense.device
        )
        for b in range(batch_size):
            key_padding_mask[b, scene_list[b].shape[0]:] = True

        # (D) Token Weighting (Cross-Attention) 수행 [cite: 12]
        # Query: Pick Features, Key/Value: Scene Tokens
        attn_output, _ = self.cross_attn(
            query=pick_emb,
            key=scene_dense,
            value=scene_dense,
            key_padding_mask=key_padding_mask
        )

        # 5. Fusion & Head (Fig 1 구조 반영) [cite: 7, 250]
        fused_feat = torch.cat([attn_output, pick_emb], dim=-1) 
        refined_feat = self.post_attn_fusion(fused_feat)

        # ✅ 2단계: Collision Head로 충돌 정보 추출
        collision_context = self.collision_head(refined_feat)  # (B, N_picks, hidden_dim)
        collision_logit = self.collision_logit(collision_context)  # (B, N_picks, 1)
        
        # ✅ Gated Fusion: 충돌 확률을 사용하여 점수를 직접 억제
        # Raw score는 기하학적 형상만 보고 낸 점수 (refined_feat 사용)
        raw_score = self.final_score_head(refined_feat)  # (B, N_picks, 1) - 이미 Sigmoid 적용됨
        
        # 충돌 확률 계산
        collision_prob = torch.sigmoid(collision_logit)  # (B, N_picks, 1)
        
        # Gated Fusion: 충돌 확률이 높을수록 최종 점수를 0으로 강제 수렴시킴
        final_score = raw_score * (1.0 - collision_prob)  # (B, N_picks, 1)
        
        # ✅ Collision 정보도 함께 반환 (손실 함수에서 사용)
        return final_score, collision_logit  # (B, N_picks, 1), (B, N_picks, 1)