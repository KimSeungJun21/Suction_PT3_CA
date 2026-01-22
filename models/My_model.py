
import os,sys
sys.path.append('/home/kimseungjun/task/PointTransformer')
from MPT_cross_attention_0119.models.PT3_model import PointTransformerV3,PointTransformerV3_decoder,PointTransformerV3_encoder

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
        # self.scene_PT = PointTransformerV3(in_channels=6,
        #                                    stride=(2, 2),enc_depths=(2, 2, 2),
        #                                    enc_channels=(64, 128, 512), enc_num_head=(4, 8, 32),
        #                                    enc_patch_size=(128, 128, 128),
        #                                    )
        self.scene_PT = PointTransformerV3_encoder(in_channels=3,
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
        # self.target_PT = PointTransformerV3(in_channels=6,
        #                                     stride=(2, 2, 2, 2),enc_depths=(2, 2, 2,6,2),
        #                                     enc_channels=(32, 64, 128, 256, 512), enc_num_head=(2, 4, 8, 16, 32),
        #                                     enc_patch_size=(128, 128, 128,128,128),
        #                                     norm_layer=nn.LayerNorm)
        self.target_PT = PointTransformerV3_encoder(in_channels=3,
                                            stride=(2, 2, 2, 2),
                                            enc_depths=(2, 2, 2, 2, 2),
                                            enc_channels=(32, 64, 128, 256, 256),
                                            enc_num_head=(2, 4, 8, 16, 32),
                                            enc_patch_size=(128, 128, 128, 128, 128),
                                            cls_mode=True)
                                            #norm_layer=nn.LayerNorm)

        self.PT_decoder = PointTransformerV3_decoder(in_channels=3,
                                            stride=(2, 2, 2, 2),
                                            enc_depths=(2, 2, 2, 2, 2),
                                            enc_channels=(32, 64, 128, 256, 256),
                                            enc_num_head=(2, 4, 8, 16, 32),
                                            enc_patch_size=(128, 128, 128, 128, 128),
                                            dec_depths=(2, 2, 2, 2),
                                            dec_channels=(64, 64, 128, 256),
                                            dec_num_head=(4, 4, 8, 16),
                                            dec_patch_size=(128, 128, 128, 128),
                                            cls_mode=False)


        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=nhead, batch_first=True)
        
        self.pick_proj = nn.Linear(6, 256)
        self.pick_proj2 = nn.Linear(6, 64)

        self.query_fusion = nn.Sequential(
            nn.Linear(256 * 2, 256), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            # nn.Linear(hidden_dim, hidden_dim)    # (선택사항) 한 번 더 섞어주면 더 좋음
        )

        self.pick_fusion = nn.Sequential(
            nn.Linear(64 * 2, 64), # 1024 -> 512
            nn.ReLU(),                             # 비선형성 추가 (섞어주는 효과)
            # nn.Linear(hidden_dim, hidden_dim)    # (선택사항) 한 번 더 섞어주면 더 좋음
        )

        # self.score_head = nn.Sequential(
        #     nn.Linear(hidden_dim, 32),
        #     nn.ReLU(),
        #     nn.Linear(32, 1) # scalar output (Grasp Quality)
        # )
        

        self.sigma_head = nn.Sequential(
                    nn.Linear(64, 16),
                    nn.ReLU(),
                    nn.Linear(16, 1) 
                )

        self.score_head = nn.Sequential(
                    nn.Linear(64, 16),
                    nn.ReLU(),
                    # nn.Dropout(dropout),
                    # nn.Linear(256, 64),
                    # nn.ReLU(),
                    nn.Linear(16, 1)  # Output: (-inf, inf) Scalar
                )

        self.collision_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # scalar output (Collision Probability)
        )

    
    def forward(self,input,pick_feature):
        total_pcd = input['scene']
        target_pcd = input['target']
        scene_feat = self.scene_PT(total_pcd)
        target_feat = self.target_PT(target_pcd)
        scene_feature = scene_feat.feat
        #scene_feature = scene_feat.feat.unsqueeze(0)
        target_feature = target_feat.feat #129,512
        target_batch = target_feat.batch

        num_picks = pick_feature.shape[1] #512-> 512개의 점
        batch = pick_feature.shape[0]
        pick_emb = self.pick_proj(pick_feature)
        B, N, C = pick_emb.shape
        

        # (B) Expand (Target 정보를 Pick 점 개수만큼 복사)
        # [B, 512] -> [B, 1, 512] -> [B, num_picks, 512]
        target_expanded = target_feature.unsqueeze(1).expand(-1, num_picks, -1)

        raw_query = torch.cat([pick_emb, target_expanded], dim=-1)
        raw_query =raw_query.to(pick_feature.device)
        query = self.query_fusion(raw_query)

        current_batch_size = pick_feature.shape[0]
        scene_list = []
        batch_idx = scene_feat['batch']

        for b in range(current_batch_size):
            # b번째 배치에 해당하는 점들만 마스킹해서 가져옴
            mask = (batch_idx == b)
            scene_list.append(scene_feature[mask])

        scene_feature = pad_sequence(scene_list, batch_first=True)
        
        key_padding_mask = torch.zeros(
            current_batch_size, query.shape[1], 
            dtype=torch.bool, device=query.device
        )
        
        for b in range(current_batch_size):
            valid_len = query[b].shape[0]
            key_padding_mask[b, valid_len:] = True # 유효 길이 이후는 True(Masking)

        #key_value = self.scene_proj(scene_feature)
        
        # attn_output, attn_weights = self.cross_attn(
        #     query=query, 
        #     key=scene_feature, 
        #     value=scene_feature,
        #     key_padding_mask=key_padding_mask
        # )

        attn_output, attn_weights = self.cross_attn(
            query=scene_feature, 
            key=query, 
            value=query,
            #key_padding_mask=key_padding_mask
        )
        #scene_feat.feat = attn_output

        output_list = []
        
        for b in range(B):
            valid_len = scene_list[b].shape[0] # 아까 저장해둔 실제 길이 사용
            
            # 패딩 제거하고 유효한 부분만 자르기
            valid_feat = attn_output[b, :valid_len, :] 
            output_list.append(valid_feat)

        flattened_feat = torch.cat(output_list, dim=0)
        scene_feat.feat = flattened_feat
        decoder_output = self.PT_decoder(scene_feat)
        #logits = self.classifier(attn_output.squeeze(0)) # (N_scene, 2)
        
        scene_coord_flat = input['scene']['coord'] # (Total_Points, 3) 혹은 input['scene'] 자체가 좌표라면 그것 사용
        batch_idx = input['scene']['batch']        # (Total_Points,)
        pick_coord = pick_feature
        
        final_pick_features = []
        for b in range(current_batch_size):
            # b번째 배치에 해당하는 점들만 마스킹해서 가져옴
            mask = (batch_idx == b)
            scene_feat_b = decoder_output.feat[mask]  # (N_scene_b, C_out) -> 아까 만드신 것
            scene_xyz_b = scene_coord_flat[mask]      # (N_scene_b, 3) -> 좌표도 똑같이 잘라야 함!
            pick_xyz_b = pick_coord[b][:,:3]
            dist = torch.cdist(pick_xyz_b, scene_xyz_b)
            num_scene_points = scene_xyz_b.shape[0]
            actual_k = min(3, num_scene_points)
            _, indices = torch.topk(dist, k=actual_k, largest=False, dim=-1) # (512, 3)
            neighbor_feats = scene_feat_b[indices]
            interpolated_feat = neighbor_feats.mean(dim=1)
            final_pick_features.append(interpolated_feat)

        pick_wise_feature = torch.stack(final_pick_features, dim=0)

        pick_emb2 = self.pick_proj2(pick_feature)
        
        pick_wise_emb = self.pick_fusion(torch.concat((pick_emb2, pick_wise_feature), dim=-1))

        score_logit = self.score_head(pick_wise_emb)         # (B, N_pick, 1)
        sigma_logit = self.sigma_head(pick_wise_emb)
        pred_sigma = F.softplus(sigma_logit)
        #collision_logit = self.collision_head(attn_output) # (B, N_pick, 1)
        return torch.sigmoid(score_logit), pred_sigma #,collision_logit