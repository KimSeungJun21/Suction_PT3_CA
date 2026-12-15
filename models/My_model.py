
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
#import Pointcept.pointops
from torch_cluster import fps
from torch.nn.attention import sdpa_kernel, SDPBackend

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
        self.pick_proj = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.LayerNorm(32), # 씬 피처들과 스케일을 맞춰주기 위해 넣으면 좋습니다.
            nn.Linear(32, 64)
        )


        self.query_fusion = nn.Sequential(
            nn.Linear(512+64, 256), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            nn.Linear(256, 64),
            nn.LayerNorm(64)
        )

        self.pick_fusion = nn.Sequential(
            nn.Linear(512+64, 256), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            nn.Linear(256, 64)    # (선택사항) 한 번 더 섞어주면 더 좋음
        )

        self.evidential_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32), # 공통 특징 추출
            nn.ReLU(),
            DenseNormalGamma(in_features=32, units=1) # (mu, v, alpha, beta) 출력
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
        
        self.point_mlp_for_score = nn.Sequential(
            nn.Linear(64 + 3, 128),  # 67차원을 받아서 128차원으로 풍부하게 뻥튀기!
            nn.ReLU(),               # 비선형성을 줘서 복잡한 패턴을 학습하게 함
            nn.Linear(128, 256)       # 다시 Attention에 쓰기 좋게 64차원으로 압축!
        )

        self.point_mlp_for_coll = nn.Sequential(
            nn.Linear(64 + 3, 128),  # 67차원을 받아서 128차원으로 풍부하게 뻥튀기!
            nn.ReLU(),               # 비선형성을 줘서 복잡한 패턴을 학습하게 함
            nn.Linear(128, 256)       # 다시 Attention에 쓰기 좋게 64차원으로 압축!
        )

        self.collision_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # 충돌 여부 (예: BCE Loss 사용을 위한 Logit)
        )


    def forward(self,input,pick_feature):
        total_pcd = input['scene']
        target_pcd = input['target']
        scene_out = self.scene_PT(total_pcd) #decoder까지 통과한 feature
        target_feat = self.target_PT(target_pcd) #encoder만 통과한 feature
        flat_scene_feat = scene_out.feat
        encoded_pick = self.pick_proj(pick_feature)

        target_feature = target_feat.feat #타겟 인코더 정보
        target_batch = target_feat.batch
        batch_idx = input['scene']['batch'] 
    
        target_per_point = target_feature[batch_idx]

        combined_feat = torch.cat([flat_scene_feat, target_per_point], dim=-1) # Shape: [29290, 320]

        updated_flat_scene = self.scene_context_fusion(combined_feat) # [29290, 64]
        ##############################################
        # 무거운 cdist 연산을 여기서 딱 1번만 수행!
        ##############################################
        B = pick_feature.shape[0]
        N_pick = pick_feature.shape[1]
        target_k = 128 # 가장 큰 k값 기준으로 찾음
        scene_coord_flat = total_pcd['coord']
        
        knn_indices_list = []
        
        for b in range(B):
            mask = (batch_idx == b)
            scene_xyz_b = scene_coord_flat[mask]
            pick_xyz_b = pick_feature[b][:, :3]

            # 거리 계산 및 Top-128 추출 (딱 한 번만!)
            dist = torch.cdist(pick_xyz_b, scene_xyz_b)
            actual_k = min(target_k, scene_xyz_b.shape[0])
            _, indices = torch.topk(dist, k=actual_k, largest=False, dim=-1)

            # 패딩 처리
            if actual_k < target_k:
                num_pad = target_k - actual_k
                indices = torch.cat([indices, indices[:, -1:].repeat(1, num_pad)], dim=-1)
                
            knn_indices_list.append(indices)
            
        # (B, N_pick, 128) 크기의 인덱스 텐서 완성
        knn_indices_tensor = torch.stack(knn_indices_list)
        
        ##############################################
        shared_data = {
            'updated_flat_scene': updated_flat_scene,
            'scene_coord_flat': total_pcd['coord'],
            'batch_idx': batch_idx,
            'target_feature': target_feature,
            'flat_scene_feat_device': flat_scene_feat.device,
            'knn_indices': knn_indices_tensor,
            'raw_pick_feature': pick_feature # 🔥 [추가] 거리 계산을 위한 쌩(Raw) xyz 좌표 보존!
        }
        
        # 🔥 [수정] 차원이 64로 맞춰진 encoded_pick을 Query 용도로 넘겨줌!
        score_out = self.score_predict(encoded_pick, shared_data)
        collision_out = self.collision_predict(encoded_pick, shared_data)

        #combined_final_feat = torch.cat([score_out, collision_out], dim=-1)
        final_edl_output = self.evidential_head(score_out)
        final_collision_output = self.collision_head(collision_out)
        return final_edl_output,final_collision_output


    def score_predict(self, encoded_pick, shared_data):
        """
        Local(k=16) 영역만 탐색하여 Grasp Score를 예측합니다.
        """
        pick_feature = shared_data['raw_pick_feature']
        B = pick_feature.shape[0]
        N_pick = pick_feature.shape[1]
        
        updated_flat_scene = shared_data['updated_flat_scene']
        scene_coord_flat = shared_data['scene_coord_flat']
        batch_idx = shared_data['batch_idx']
        target_feature = shared_data['target_feature']
        # [수정됨] forward에서 넘겨준 128개짜리 인덱스 받아오기
        knn_indices = shared_data['knn_indices']

        neighbor_feat_list = []
        relative_pos_list = []

        # 배치별 KNN (k=16)
        for b in range(B):
            mask = (batch_idx == b)
            scene_feat_b = updated_flat_scene[mask]   
            scene_xyz_b = scene_coord_flat[mask]       
            pick_xyz_b = pick_feature[b][:, :3]        
            indices_16 = knn_indices[b][:, :self.local_k]

            neighbor_feat_list.append(scene_feat_b[indices_16])
            relative_pos_list.append(scene_xyz_b[indices_16] - pick_xyz_b.unsqueeze(1))

        # Local Context 추출 (PointNet 스타일)
        neighbor_tensor = torch.stack(neighbor_feat_list)  # (B, N_pick, 16, 64)
        relative_tensor = torch.stack(relative_pos_list)   # (B, N_pick, 16, 3)
        neighbor_with_pos = torch.cat([neighbor_tensor, relative_tensor], dim=-1)
        
        enhanced_points = self.point_mlp_for_score(neighbor_with_pos)
        area_context = torch.max(enhanced_points, dim=2)[0] # (B, N_pick, 64)

        # 타겟 정보 퓨전 및 스코어 예측
        target_expanded = target_feature.unsqueeze(1).expand(-1, N_pick, -1) # (B, N_pick, 256)
        #score_query = torch.cat([area_context, target_expanded], dim=-1)     # (B, N_pick, 512)
        score_query = torch.cat([area_context, target_expanded, encoded_pick], dim=-1)

        score_fused = self.pick_fusion(score_query)                         # (B, N_pick, 64)
        # evidential_output = self.evidential_head(score_fused)

        # return evidential_output
        return score_fused

    def collision_predict(self, encoded_pick, shared_data):
        """
        전체 Scene과의 Cross Attention을 통해 충돌 여부를 예측합니다.
        (안전한 Empty Batch 예외 처리 + FPS 다운샘플링 + Native Flash Attention 적용)
        """
        # 🔥 원본 xyz 좌표 꺼내오기
        raw_pick = shared_data['raw_pick_feature']
        
        B = encoded_pick.shape[0]
        N_pick = encoded_pick.shape[1]
        
        updated_flat_scene = shared_data['updated_flat_scene']
        batch_idx = shared_data['batch_idx']
        target_feature = shared_data['target_feature']
        device = shared_data['flat_scene_feat_device']
        scene_coord_flat = shared_data['scene_coord_flat']
        knn_indices = shared_data['knn_indices']
        
        C = 64 # hidden_dim
        target_k = 128 # 주변 점 개수

        # ---------------------------------------------------------
        # 1. Local Grouping 로직
        # ---------------------------------------------------------
        neighbor_feat_list = []
        relative_pos_list = []

        for b in range(B):
            mask = (batch_idx == b)
            scene_feat_b = updated_flat_scene[mask]   
            scene_xyz_b = scene_coord_flat[mask]       
            # 🔥 상대 위치 계산에는 쌩(raw) xyz 좌표 사용!
            pick_xyz_b = raw_pick[b][:, :3]        

            if scene_feat_b.shape[0] == 0:
                neighbor_feat_list.append(torch.zeros((N_pick, target_k, C), device=device))
                relative_pos_list.append(torch.zeros((N_pick, target_k, 3), device=device))
                continue

            indices_128 = knn_indices[b]

            neighbor_feat_list.append(scene_feat_b[indices_128]) 
            relative_pos_list.append(scene_xyz_b[indices_128] - pick_xyz_b.unsqueeze(1)) 

        neighbor_tensor = torch.stack(neighbor_feat_list)  
        relative_tensor = torch.stack(relative_pos_list)  

        neighbor_with_pos = torch.cat([neighbor_tensor, relative_tensor], dim=-1)
        enhanced_points = self.point_mlp_for_coll(neighbor_with_pos)
        area_context = torch.max(enhanced_points, dim=2)[0] # (B, N_pick, 256)

        # ---------------------------------------------------------
        # 2. Scene 데이터 FPS 다운샘플링 및 패딩 (Key/Value 용도)
        # ---------------------------------------------------------
        down_scene_feats_list = []
        target_K_fps = 6400  # 🔥 CA 연산량을 줄이기 위한 최대 포인트 개수

        for b in range(B):
            mask = (batch_idx == b)
            scene_feat_b = updated_flat_scene[mask]
            scene_xyz_b = scene_coord_flat[mask]
            N_b = scene_feat_b.shape[0]

            if N_b == 0:
                down_scene_feats_list.append(torch.zeros((0, C), device=device))
                continue

            # 실제 씬 포인트가 1024개보다 적을 경우를 대비한 안전장치
            actual_K = min(target_K_fps, N_b)
            ratio = actual_K / N_b
            # 🔥 위에서 정의한 순수 PyTorch FPS 함수 호출!
            fps_idx = fps(scene_xyz_b, ratio=ratio)            
            downsampled_feat = scene_feat_b[fps_idx]
            down_scene_feats_list.append(downsampled_feat)

        # 다운샘플링된 피처들을 패딩
        pad_down_scene_feats = pad_sequence(down_scene_feats_list, batch_first=True) 
        Max_N = pad_down_scene_feats.shape[1]
        
        # Bool 타입의 Key Padding Mask 생성
        lengths = torch.tensor([len(f) for f in down_scene_feats_list], device=device)
        global_key_mask = torch.arange(Max_N, device=device).unsqueeze(0) >= lengths.unsqueeze(1)

        # ---------------------------------------------------------
        # 3. Query 생성
        # ---------------------------------------------------------
        target_expanded = target_feature.unsqueeze(1).expand(-1, N_pick, -1) # (B, N_pick, 256)
        
        # 🔥 그리퍼 피처(encoded_pick)까지 함께 묶어줍니다! (256 + 256 + 64 = 576)
        col_query_raw = torch.cat([area_context, target_expanded, encoded_pick], dim=-1)
        col_query = self.query_fusion(col_query_raw) # (B, N_pick, 64)

        # ---------------------------------------------------------
        # 4. Global Cross Attention (Flash Attention 자동 활성화)
        # ---------------------------------------------------------
        #with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
        
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):            
            attn_output, _ = self.cross_attn(
                query=col_query,               
                key=pad_down_scene_feats,    # 🔥 수만 개 -> 1024개로 다이어트한 피처 삽입!       
                value=pad_down_scene_feats,         
                key_padding_mask=global_key_mask,
                need_weights=False 
            )

        return attn_output

