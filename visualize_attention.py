"""
Cross-Attention 시각화 스크립트
Query 전후 비교 및 Attention Weights 시각화
"""

import os
import sys
import torch
import numpy as np
import open3d as o3d
from pathlib import Path

sys.path.append('/home/robot/Downloads/UISN-master')
sys.path.insert(0, "/home/robot/Downloads/UISN-master/Pointcept-main")
sys.path.insert(0, "/home/robot/Downloads/UISN-master/MPT_cross_attention")

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
from torch.utils.data import DataLoader
from collections.abc import Mapping, Sequence

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def to_device(data, device):
    """Tensor를 device로 이동"""
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, Mapping):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return [to_device(d, device) for d in data]
    else:
        return data


def extract_attention_weights(model, input_dict, pick_feature):
    """
    모델에서 Attention Weights와 중간 결과를 추출
    
    Returns:
        dict: {
            'pick_emb': (B, N_picks, hidden_dim) - Query (Attention 전)
            'attn_output': (B, N_picks, hidden_dim) - Attention 후
            'attn_weights': (B, N_picks, N_scene) - Attention weights
            'scene_coords': (N_scene, 3) - Scene point coordinates
            'pick_coords': (B, N_picks, 3) - Pick point coordinates
            'scores': (B, N_picks, 1) - 최종 예측 점수
        }
    """
    model.eval()
    with torch.no_grad():
        # Scene Encoding
        scene_output = model.scene_PT(input_dict['scene'])
        scene_feat = scene_output.feat
        scene_batch = scene_output.batch
        
        # Scene coordinates 추출 (input_dict에서)
        if 'coord' in input_dict['scene']:
            scene_coords = input_dict['scene']['coord'].cpu().numpy()
        else:
            # Point 객체에서 추출
            scene_coords = None
        
        # Pick Feature Encoding (Query)
        pick_emb = model.pick_encoder(pick_feature)  # (B, N_picks, hidden_dim)
        pick_coords = pick_feature[:, :, :3].cpu().numpy()  # (B, N_picks, 3)
        
        # Scene Feature Projection
        batch_size = pick_feature.shape[0]
        scene_list = []
        scene_coords_list = []
        
        for b in range(batch_size):
            mask = (scene_batch == b)
            scene_list.append(model.scene_proj(scene_feat[mask]))
            
            # Scene coordinates 추출
            if scene_coords is not None:
                scene_coords_list.append(scene_coords[mask.cpu()])
        
        from torch.nn.utils.rnn import pad_sequence
        scene_dense = pad_sequence(scene_list, batch_first=True)
        
        # Key padding mask
        key_padding_mask = torch.zeros(
            batch_size, scene_dense.shape[1],
            dtype=torch.bool, device=scene_dense.device
        )
        for b in range(batch_size):
            key_padding_mask[b, scene_list[b].shape[0]:] = True
        
        # Cross-Attention (weights 반환)
        attn_output, attn_weights = model.cross_attn(
            query=pick_emb,
            key=scene_dense,
            value=scene_dense,
            key_padding_mask=key_padding_mask,
            average_attn_weights=False  # 모든 head의 weights 반환
        )
        
        # Attention weights 평균 (multi-head 평균)
        # attn_weights: (B, N_picks, N_scene) 또는 (num_heads, B, N_picks, N_scene)
        if attn_weights.dim() == 4:  # multi-head
            attn_weights = attn_weights.mean(dim=0)  # (B, N_picks, N_scene)
        
        # 최종 점수 계산
        fused_feat = torch.cat([attn_output, pick_emb], dim=-1)
        refined_feat = model.post_attn_fusion(fused_feat)
        scores = model.score_head(refined_feat)
        
        return {
            'pick_emb': pick_emb.cpu().numpy(),  # Query (before)
            'attn_output': attn_output.cpu().numpy(),  # After attention
            'attn_weights': attn_weights.cpu().numpy(),  # (B, N_picks, N_scene)
            'scene_coords_list': scene_coords_list,  # List of (N, 3)
            'pick_coords': pick_coords,  # (B, N_picks, 3)
            'scores': scores.cpu().numpy(),  # (B, N_picks, 1)
            'scene_dense_shape': scene_dense.shape[1],  # Max scene points
            'valid_lengths': [len(s) for s in scene_list]  # 실제 scene point 수
        }


def visualize_attention_on_scene(attn_info, batch_idx=0, pick_idx=0, save_path=None):
    """
    Scene Point Cloud에 Attention Weights를 색상으로 매핑하여 시각화
    
    Args:
        attn_info: extract_attention_weights의 반환값
        batch_idx: 배치 인덱스
        pick_idx: Pick 인덱스 (어떤 Pick에 대한 attention을 시각화할지)
        save_path: 저장 경로 (None이면 화면에 표시)
    """
    attn_weights = attn_info['attn_weights'][batch_idx, pick_idx]  # (N_scene,)
    scene_coords = attn_info['scene_coords_list'][batch_idx]  # (N_scene, 3)
    pick_coord = attn_info['pick_coords'][batch_idx, pick_idx]  # (3,)
    score = attn_info['scores'][batch_idx, pick_idx, 0]
    
    # Valid length만큼만 사용
    valid_len = attn_info['valid_lengths'][batch_idx]
    attn_weights = attn_weights[:valid_len]
    
    # Attention weights 정규화 (0~1)
    attn_weights = (attn_weights - attn_weights.min()) / (attn_weights.max() - attn_weights.min() + 1e-8)
    
    # 색상 매핑: 빨강 = 높은 attention, 파랑 = 낮은 attention
    colors = np.zeros((len(attn_weights), 3))
    colors[:, 0] = attn_weights  # Red channel
    colors[:, 2] = 1.0 - attn_weights  # Blue channel
    
    # Point Cloud 생성
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene_coords)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Pick point를 구로 표시
    pick_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.01)
    pick_sphere.translate(pick_coord)
    pick_sphere.paint_uniform_color([0, 1, 0])  # 초록색
    
    # 시각화
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Attention Visualization - Pick {pick_idx} (Score: {score:.3f})")
    vis.add_geometry(pcd)
    vis.add_geometry(pick_sphere)
    
    # 렌더링 옵션
    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    
    if save_path:
        vis.capture_screen_image(str(save_path))
        print(f"Saved visualization to {save_path}")
    else:
        vis.run()
    
    vis.destroy_window()


def compare_query_before_after(attn_info, batch_idx=0, pick_idx=0, save_dir=None):
    """
    Query (Pick Embedding) 전후 비교 시각화
    
    Args:
        attn_info: extract_attention_weights의 반환값
        batch_idx: 배치 인덱스
        pick_idx: Pick 인덱스
        save_dir: 저장 디렉토리
    """
    pick_emb = attn_info['pick_emb'][batch_idx, pick_idx]  # (hidden_dim,)
    attn_output = attn_info['attn_output'][batch_idx, pick_idx]  # (hidden_dim,)
    
    # 차원 축소 (PCA 또는 t-SNE 대신 간단히 처음 몇 차원만 시각화)
    # 또는 통계량 비교
    print(f"\n=== Pick {pick_idx} Query 전후 비교 ===")
    print(f"Pick Embedding (Before Attention):")
    print(f"  Shape: {pick_emb.shape}")
    print(f"  Mean: {pick_emb.mean():.4f}, Std: {pick_emb.std():.4f}")
    print(f"  Min: {pick_emb.min():.4f}, Max: {pick_emb.max():.4f}")
    
    print(f"\nAttention Output (After Attention):")
    print(f"  Shape: {attn_output.shape}")
    print(f"  Mean: {attn_output.mean():.4f}, Std: {attn_output.std():.4f}")
    print(f"  Min: {attn_output.min():.4f}, Max: {attn_output.max():.4f}")
    
    # 차이 계산
    diff = np.abs(attn_output - pick_emb)
    print(f"\n차이 (|After - Before|):")
    print(f"  Mean: {diff.mean():.4f}, Max: {diff.max():.4f}")
    print(f"  변화율: {(diff.mean() / (np.abs(pick_emb).mean() + 1e-8) * 100):.2f}%")
    
    # Cosine similarity
    cos_sim = np.dot(pick_emb, attn_output) / (np.linalg.norm(pick_emb) * np.linalg.norm(attn_output) + 1e-8)
    print(f"  Cosine Similarity: {cos_sim:.4f}")
    
    # 최종 점수
    score = attn_info['scores'][batch_idx, pick_idx, 0]
    print(f"\n최종 예측 점수: {score:.4f}")


def visualize_top_attentions(attn_info, batch_idx=0, top_k=5, save_dir=None):
    """
    Attention이 가장 높은 Top-K Pick들을 시각화
    
    Args:
        attn_info: extract_attention_weights의 반환값
        batch_idx: 배치 인덱스
        top_k: 상위 K개 Pick 시각화
        save_dir: 저장 디렉토리
    """
    # 각 Pick의 평균 attention 계산
    attn_weights = attn_info['attn_weights'][batch_idx]  # (N_picks, N_scene)
    valid_len = attn_info['valid_lengths'][batch_idx]
    attn_weights = attn_weights[:, :valid_len]
    
    mean_attn = attn_weights.mean(axis=1)  # (N_picks,)
    top_k_indices = np.argsort(mean_attn)[-top_k:][::-1]  # 상위 K개
    
    print(f"\n=== Top {top_k} Picks by Average Attention ===")
    for rank, idx in enumerate(top_k_indices, 1):
        score = attn_info['scores'][batch_idx, idx, 0]
        mean_attn_val = mean_attn[idx]
        print(f"Rank {rank}: Pick {idx} - Avg Attention: {mean_attn_val:.4f}, Score: {score:.4f}")
        
        # 각 Pick 시각화
        if save_dir:
            save_path = Path(save_dir) / f"attention_top{rank}_pick{idx}_score{score:.3f}.png"
        else:
            save_path = None
        
        visualize_attention_on_scene(attn_info, batch_idx, idx, save_path)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Cross-Attention 시각화')
    parser.add_argument('--model_path', type=str, required=True,
                        help='학습된 모델 경로 (checkpoint)')
    parser.add_argument('--data_path', type=str, 
                        default='/media/robot/72B2379FB23766AF/suctionnet/dataset',
                        help='데이터셋 경로')
    parser.add_argument('--batch_idx', type=int, default=0,
                        help='시각화할 배치 인덱스')
    parser.add_argument('--pick_idx', type=int, default=0,
                        help='시각화할 Pick 인덱스')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Top-K attention 시각화')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='시각화 결과 저장 디렉토리 (None이면 화면에 표시)')
    parser.add_argument('--num_samples', type=int, default=1,
                        help='시각화할 샘플 수')
    
    args = parser.parse_args()
    
    # 모델 로드
    print(f"Loading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)
    model = PTCrossATT()
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # 데이터 로드
    print(f"Loading data from {args.data_path}...")
    dataset = PT_dataset(args.data_path, camera='realsense', use_color=True)
    data_loader = DataLoader(
        dataset,
        batch_size=1,  # 시각화는 batch_size=1
        shuffle=False,
        num_workers=0,
        collate_fn=unified_collate_fn
    )
    
    # 저장 디렉토리 생성
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_dir = None
    
    # 샘플 처리
    for sample_idx, batch in enumerate(data_loader):
        if sample_idx >= args.num_samples:
            break
        
        print(f"\n{'='*60}")
        print(f"Processing Sample {sample_idx + 1}")
        print(f"{'='*60}")
        
        batch = to_device(batch, device)
        label = batch.pop("label")
        pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
        inputs = batch
        
        # Attention 정보 추출
        attn_info = extract_attention_weights(model, inputs, pick_feature)
        
        # Query 전후 비교
        compare_query_before_after(attn_info, batch_idx=0, pick_idx=args.pick_idx, save_dir=save_dir)
        
        # 특정 Pick 시각화
        print(f"\nVisualizing Pick {args.pick_idx}...")
        if save_dir:
            save_path = save_dir / f"sample{sample_idx}_pick{args.pick_idx}.png"
        else:
            save_path = None
        visualize_attention_on_scene(attn_info, batch_idx=0, pick_idx=args.pick_idx, save_path=save_path)
        
        # Top-K Attention 시각화
        print(f"\nVisualizing Top {args.top_k} Attentions...")
        visualize_top_attentions(attn_info, batch_idx=0, top_k=args.top_k, save_dir=save_dir)
        
        print(f"\nSample {sample_idx + 1} completed!")
    
    print(f"\n{'='*60}")
    print("Visualization completed!")
    if save_dir:
        print(f"Results saved to: {save_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

