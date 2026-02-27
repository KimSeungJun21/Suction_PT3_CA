
import os,sys
sys.path.append('/home/seungjun/seungjun_ws')
from pathlib import Path
current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
work_path = str(path.parent.parent)
sys.path.insert(0, work_path)

from models.PT3_model import PointTransformerV3,PointTransformerV3_decoder,PointTransformerV3_encoder
from model_utils.evidence_utils import DenseNormalGamma
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

class PTCrossATT(nn.Module):
    def __init__(self,hidden_dim=512, nhead=4,dropout=0.1):
        super().__init__()
        """
        scene encoder option
        stride=(2, 2),                   # <--- 2개로 줄이세요
        enc_depths=(2, 2, 6),            # <--- 깊이도 3단계로 맞춤
        enc_channels=(64, 128, 512),     # <--- 채널도 3단계 (마지막은 512 유지)
        enc_num_head=(4, 8, 32),         # <--- 헤드 개수 조정
        enc_patch_size=(128, 128, 128),  # <--- 패치 사이즈 조정
        """
        self.local_k = 16

        ptv3_config = {
            'stride': (2, 2, 2, 2),
            'enc_depths': (2, 2, 2, 2, 2),
            'enc_channels': (32, 64, 128, 256, 256),
            'enc_num_head': (2, 4, 8, 16, 32),
            'enc_patch_size': (128, 128, 128, 128, 128),
            'dec_depths': (2, 2, 2, 2),
            'dec_channels': (64, 64, 128, 256), # User code setting
            'dec_num_head': (4, 4, 8, 16),
            'dec_patch_size': (128, 128, 128, 128)
        }

        # self.scene_PT = PointTransformerV3_encoder(in_channels=3,
        #                                     cls_mode=False,
        #                                     **ptv3_config
        #                                    )
        self.scene_PT = PointTransformerV3(
                                            in_channels=3,
                                            cls_mode=False,
                                            **ptv3_config
                                           )


        self.target_PT = PointTransformerV3_encoder(in_channels=3,
                                            cls_mode=True,
                                            **ptv3_config
                                            )
                                            #norm_layer=nn.LayerNorm)

        # self.PT_decoder = PointTransformerV3_decoder(in_channels=3,
        #                                     cls_mode=False,
        #                                     **ptv3_config
        #                                     )


        self.cross_attn = nn.MultiheadAttention(embed_dim=64, num_heads=nhead, batch_first=True)
        
        #self.pick_proj = nn.Linear(6, 256)
        self.pick_proj2 = nn.Linear(6, 64)

        self.query_fusion = nn.Sequential(
            nn.Linear(256+64, 256), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            nn.Linear(256, 64),
            nn.LayerNorm(64)
        )

        self.pick_fusion = nn.Sequential(
            nn.Linear(512, 256), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            nn.Linear(256, 64)    # (선택사항) 한 번 더 섞어주면 더 좋음
        )

        # self.evidential_head = nn.Sequential(
        #     nn.Linear(64, 32), # 공통 특징 추출
        #     nn.ReLU(),
        #     DenseNormalGamma(in_features=32, units=1) # (mu, v, alpha, beta) 출력
        # )
        self.score_head = nn.Sequential(
            nn.Linear(64, 32), # 공통 특징 추출
            nn.ReLU(),
            nn.Linear(32, 1) # (mu, v, alpha, beta) 출력
        )


        self.collision_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2) # [비충돌 증거량, 충돌 증거량]
        )

        self.pos_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        self.scene_context_fusion = nn.Sequential(
            nn.Linear(256+64, 64), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            # nn.Linear(hidden_dim, hidden_dim)    # (선택사항) 한 번 더 섞어주면 더 좋음
        )
        
        self.point_mlp = nn.Sequential(
            nn.Linear(64 + 3, 128),  # 67차원을 받아서 128차원으로 풍부하게 뻥튀기!
            nn.ReLU(),               # 비선형성을 줘서 복잡한 패턴을 학습하게 함
            nn.Linear(128, 256)       # 다시 Attention에 쓰기 좋게 64차원으로 압축!
        )




    def forward(self,input,pick_feature):
        total_pcd = input['scene']
        target_pcd = input['target']
        scene_out = self.scene_PT(total_pcd) #decoder까지 통과한 feature
        target_feat = self.target_PT(target_pcd) #encoder만 통과한 feature
        flat_scene_feat = scene_out.feat

        target_feature = target_feat.feat #타겟 인코더 정보
        target_batch = target_feat.batch
        batch_idx = input['scene']['batch'] 

        target_per_point = target_feature[batch_idx]

        combined_feat = torch.cat([flat_scene_feat, target_per_point], dim=-1) # Shape: [29290, 320]

        updated_flat_scene = self.scene_context_fusion(combined_feat) # [29290, 64]
        ##############################################
        shared_data = {
            'updated_flat_scene': updated_flat_scene,
            'scene_coord_flat': total_pcd['coord'],
            'batch_idx': batch_idx,
            'target_feature': target_feature,
            'flat_scene_feat_device': flat_scene_feat.device
        }
        score_out = self.score_predict(pick_feature, shared_data)
        collision_out = self.collision_predict(pick_feature, shared_data)

        return score_out , collision_out

    def score_predict(self,pick_feature,shared_data):
        """
        Local(k=16) 영역만 탐색하여 Grasp Score를 예측합니다.
        """
        B = pick_feature.shape[0]
        N_pick = pick_feature.shape[1]
        
        updated_flat_scene = shared_data['updated_flat_scene']
        scene_coord_flat = shared_data['scene_coord_flat']
        batch_idx = shared_data['batch_idx']
        target_feature = shared_data['target_feature']

        neighbor_feat_list = []
        relative_pos_list = []

        # 배치별 KNN (k=16)
        for b in range(B):
            mask = (batch_idx == b)
            scene_feat_b = updated_flat_scene[mask]   
            scene_xyz_b = scene_coord_flat[mask]       
            pick_xyz_b = pick_feature[b][:, :3]        

            dist = torch.cdist(pick_xyz_b, scene_xyz_b)
            actual_k = min(self.local_k, scene_xyz_b.shape[0])
            _, indices = torch.topk(dist, k=actual_k, largest=False, dim=-1)

            # Padding (씬 포인트가 16개보다 적을 예외상황 대비)
            if actual_k < self.local_k:
                num_pad = self.local_k - actual_k
                indices = torch.cat([indices, indices[:, -1:].repeat(1, num_pad)], dim=-1)

            neighbor_feat_list.append(scene_feat_b[indices])
            relative_pos_list.append(scene_xyz_b[indices] - pick_xyz_b.unsqueeze(1))

        # Local Context 추출 (PointNet 스타일)
        neighbor_tensor = torch.stack(neighbor_feat_list)  # (B, N_pick, 16, 64)
        relative_tensor = torch.stack(relative_pos_list)   # (B, N_pick, 16, 3)
        neighbor_with_pos = torch.cat([neighbor_tensor, relative_tensor], dim=-1)
        
        enhanced_points = self.point_mlp(neighbor_with_pos)
        area_context = torch.max(enhanced_points, dim=2)[0] # (B, N_pick, 64)

        # 타겟 정보 퓨전 및 스코어 예측
        target_expanded = target_feature.unsqueeze(1).expand(-1, N_pick, -1) # (B, N_pick, 256)
        score_query = torch.cat([area_context, target_expanded], dim=-1)     # (B, N_pick, 320)
        
        score_fused = self.pick_fusion(score_query)                         # (B, N_pick, 64)
        score_output = self.score_head(score_fused)

        return score_output

    def collision_predict(self,pick_feature, shared_data):
        """
        전체 Scene과의 Cross Attention을 통해 충돌 여부를 예측합니다.
        """
        B = pick_feature.shape[0]
        N_pick = pick_feature.shape[1]
        
        updated_flat_scene = shared_data['updated_flat_scene']
        batch_idx = shared_data['batch_idx']
        target_feature = shared_data['target_feature']
        device = shared_data['flat_scene_feat_device']

        # 1. Scene 데이터를 배치별로 분리 및 패딩 (Key/Value 용도)
        scene_feats_list = []
        for b in range(B):
            mask = (batch_idx == b)
            scene_feats_list.append(updated_flat_scene[mask])

        pad_scene_feats = pad_sequence(scene_feats_list, batch_first=True) # (B, Max_N, 64)
        Max_N = pad_scene_feats.shape[1]
        
        # Key Padding Mask
        lengths = torch.tensor([len(f) for f in scene_feats_list], device=device)
        global_key_mask = torch.arange(Max_N, device=device).unsqueeze(0) >= lengths.unsqueeze(1)

        # 2. Query 생성 (Pick 자체의 임베딩 + 타겟 정보)
        pick_emb = self.pick_proj2(pick_feature) # (B, N_pick, 64)
        target_expanded = target_feature.unsqueeze(1).expand(-1, N_pick, -1)
        
        col_query_raw = torch.cat([pick_emb, target_expanded], dim=-1)
        col_query = self.query_fusion(col_query_raw) # (B, N_pick, 64)

        # 3. Global Cross Attention
        attn_output, _ = self.cross_attn(
            query=col_query,               # (B, N_pick, 64)
            key=pad_scene_feats,           # (B, Max_N, 64)
            value=pad_scene_feats,         # (B, Max_N, 64)
            key_padding_mask=global_key_mask
        )

        # 4. 충돌 예측 (Collision Head)
        collision_logit = self.collision_head(attn_output) # (B, N_pick, 1)
        evidence = F.softplus(collision_logit)+1.0
        return evidence