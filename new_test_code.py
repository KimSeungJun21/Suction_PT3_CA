import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
import random
from tqdm import tqdm
import torch.multiprocessing as mp

mp.set_sharing_strategy('file_system')

# ----------------------------------------------------
# [1] 경로 및 환경 설정
# ----------------------------------------------------
current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
work_path = str(path.parent.parent)
sys.path.insert(0, work_path)

os.environ.pop("BOOST_ROOT", None)

pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")

# 모델 및 데이터 로더 임포트
from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
from collections.abc import Mapping, Sequence

# Eval 관련 모듈 임포트
from suctionnetAPI import SuctionNetEval
from suctionnetAPI.suction import SuctionGroup
from suctionnetAPI.utils.eval_utils import (
    create_table_points, transform_points, voxel_sample_points, eval_suction
)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

# ----------------------------------------------------
# [2] 유틸리티 함수
# ----------------------------------------------------
def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

def to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, Mapping):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return [to_device(d, device) for d in data]
    else:
        return data

# ----------------------------------------------------
# [3] 핵심: End-to-End 처리 파이프라인
# ----------------------------------------------------
def process_scene_end_to_end(scene_idx, valid_data, evaluator, net, device):
    print(f"\n========== Processing Scene {scene_idx:04d} ==========")

    model_list, dense_model_list, _ = evaluator.get_scene_models(scene_idx, ann_id=0)
    table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.01)
    model_sampled_list = [voxel_sample_points(model, 0.005) for model in model_list]

    scene_accuracy = []

    # 🌟 불확실성 3종류를 각각 담을 리스트 준비
    scene_uncertainty_list = []
    scene_aleatoric_list = []
    scene_epistemic_list = []

    pbar = tqdm(range(256), desc=f"Scene {scene_idx} Progress", leave=False)
    for ann_idx in pbar:
        samples, pick_suction_points, pick_normal_points = valid_data.test_inference(scene_idx, ann_idx)

        all_scores, all_collision = [], []

        for chunk in chunk_list(samples, chunk_size=15):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)

            with torch.no_grad():
                pred_score_logit, collision_score = net(batch, pick_feature)

            all_collision.append(collision_score.detach().cpu())
            all_scores.append(pred_score_logit.detach().cpu())

        pred_score_logit = torch.cat(all_scores, dim=0)
        pred_collision_logit = torch.cat(all_collision, dim=0)

        # 🌟 불확실성(Uncertainty) 계산 (원본 유지) 🌟
        units = pred_score_logit.shape[-1] // 4
        gamma, v, alpha, beta = torch.split(pred_score_logit, units, dim=-1)

        aleatoric = (beta / (alpha - 1)).squeeze(-1)
        epistemic = (beta / (v * (alpha - 1))).squeeze(-1)
        total_uncertainty = aleatoric + epistemic

        # 점수 및 충돌 필터링
        scores = pred_score_logit[:, :, 0] / 10.0
        pred_coll = pred_collision_logit.squeeze(-1)

        total_score = scores * (pred_coll <= 0.5).float()

        # 🌟 Top 200 포인트 인덱스 추출
        topk_scores, topk_indices = torch.topk(total_score, k=200, dim=1, largest=True, sorted=True)
        top_suction_indices = topk_indices.detach().cpu().numpy()

        B = scores.shape[0]
        batch_idx = np.arange(B)[:, None]

        # 🌟 선택된 Top 200개의 각 불확실성 추출
        top200_unc = total_uncertainty.detach().cpu().numpy()[batch_idx, top_suction_indices]
        top200_alea = aleatoric.detach().cpu().numpy()[batch_idx, top_suction_indices]
        top200_epis = epistemic.detach().cpu().numpy()[batch_idx, top_suction_indices]

        # 리스트에 추가
        scene_uncertainty_list.extend(top200_unc.flatten())
        scene_aleatoric_list.extend(top200_alea.flatten())
        scene_epistemic_list.extend(top200_epis.flatten())

        if torch.is_tensor(pick_normal_points):
            pick_normal_points = pick_normal_points.numpy()
        if torch.is_tensor(pick_suction_points):
            pick_suction_points = pick_suction_points.numpy()

        suction_arr = np.concatenate([
            scores[batch_idx, top_suction_indices][..., np.newaxis],
            pick_normal_points[batch_idx, top_suction_indices],
            pick_suction_points[batch_idx, top_suction_indices],
        ], axis=-1).reshape(-1, 7)

        # --------------------------------------------------
        # [Phase B: Evaluation]
        # --------------------------------------------------
        if len(suction_arr) == 0:
            continue

        suction_group = SuctionGroup()
        suction_group.suction_group_array = suction_arr

        _, pose_list, camera_pose, align_mat = evaluator.get_model_poses(scene_idx, ann_idx)
        table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))

        suction_list, smoothness_score_list, wrench_score_list, collision_mask_list = eval_suction(
            suction_group, model_sampled_list, dense_model_list, pose_list, align_mat, camera_pose, table=table_trans
        )

        suction_list = [x for x in suction_list if len(x[0]) != 0]
        smoothness_score_list = [x for x in smoothness_score_list if len(x) != 0]
        wrench_score_list = [x for x in wrench_score_list if len(x) != 0]
        collision_mask_list = [x for x in collision_mask_list if len(x) != 0]

        if len(suction_list) == 0:
            continue

        suction_list = np.concatenate(suction_list)
        smoothness_score_list = np.concatenate(smoothness_score_list)
        wrench_score_list = np.concatenate(wrench_score_list)
        collision_mask_list = np.concatenate(collision_mask_list)

        suction_confidence = suction_list[:, 0]
        indices = np.argsort(-suction_confidence)
        smoothness_score_list = smoothness_score_list[indices]
        wrench_score_list = wrench_score_list[indices]

        TOP_K = 50
        threshold_list = [0.2, 0.4, 0.6, 0.8]
        suction_accuracy = np.zeros((TOP_K, len(threshold_list)))

        for threshold_idx, threshold in enumerate(threshold_list):
            for k in range(0, TOP_K):
                if k + 1 > len(wrench_score_list):
                    suction_accuracy[k, threshold_idx] = np.sum(((wrench_score_list * smoothness_score_list) >= threshold).astype(np.float32)) / (k + 1)
                else:
                    suction_accuracy[k, threshold_idx] = np.sum(((wrench_score_list[0:k+1] * smoothness_score_list[0:k+1]) >= threshold).astype(np.float32)) / (k + 1)

        scene_accuracy.append(suction_accuracy)

        current_ap = np.mean(suction_accuracy)
        pbar.set_postfix({'Ann': ann_idx, 'AvgAcc': f'{current_ap:.4f}'})

    # --------------------------------------------------
    # [Phase C: Scene 통계 결과 산출]
    # --------------------------------------------------
    scene_ap = np.mean(scene_accuracy) if len(scene_accuracy) > 0 else 0

    scene_unc_array = np.array(scene_uncertainty_list)
    scene_alea_array = np.array(scene_aleatoric_list)
    scene_epis_array = np.array(scene_epistemic_list)

    unc_mean = np.mean(scene_unc_array) if len(scene_unc_array) > 0 else 0
    alea_mean = np.mean(scene_alea_array) if len(scene_alea_array) > 0 else 0
    epis_mean = np.mean(scene_epis_array) if len(scene_epis_array) > 0 else 0

    unc_std = np.std(scene_unc_array) if len(scene_unc_array) > 0 else 0

    tqdm.write(f"✅ Scene {scene_idx:04d} Finished | AP: {scene_ap:.4f} | Total_Unc: {unc_mean:.4f} | Alea: {alea_mean:.4f} | Epis: {epis_mean:.4f}")

    return {
        'Scene': scene_idx,
        'Calc_AP': scene_ap,
        'Total_Unc': unc_mean,
        'Aleatoric': alea_mean,
        'Epistemic': epis_mean,
        'Total_Std': unc_std,
        'Raw_Accuracy': scene_accuracy,
        'All_Total': scene_unc_array,
        'All_Alea': scene_alea_array,
        'All_Epis': scene_epis_array
    }

# ----------------------------------------------------
# [4] 메인 실행부
# ----------------------------------------------------
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(BASE_DIR, 'runs_PT', 'latest_model.pth')

    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='test_similar', help='dataset split [default: test_similar]')
    parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
    parser.add_argument('--gpu_id', default='0', help='GPU index')
    parser.add_argument('--checkpoint_path', default=default_path, help='path to checkpoint')
    parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/data/graspnet_data/suctionnet', help='where dataset is')
    cfgs, unknown = parser.parse_known_args()

    device = torch.device(f"cuda:{cfgs.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(cfgs)

    # 1. 네트워크 초기화 및 로드
    print(f"Loading model from {cfgs.checkpoint_path}")
    net = PTCrossATT(hidden_dim=512, nhead=4)
    net.to(device)

    if os.path.exists(cfgs.checkpoint_path):
        checkpoint = torch.load(cfgs.checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            net.load_state_dict(checkpoint['state_dict'])
        else:
            net.load_state_dict(checkpoint)
        print("Model loaded successfully")
    else:
        print(f"Warning: Checkpoint not found at {cfgs.checkpoint_path}, using untrained model")

    net.eval()

    # 2. 데이터셋 및 평가 모듈 인스턴스화
    valid_data = PT_dataset(cfgs.dataset_root, split=cfgs.split, camera=cfgs.camera, use_color=False)
    evaluator = SuctionNetEval(root=cfgs.dataset_root, camera=cfgs.camera)

    # 3. Scene 리스트 설정
    scene_list = []
    if cfgs.split == 'test_seen':
        scene_list = list(range(100, 130))
    elif cfgs.split == 'test_similar':
        scene_list = list(range(130, 160))
    elif cfgs.split == 'test_novel':
        scene_list = list(range(160, 190))
    else:
        scene_list = list(range(100, 190))

    # 4. 순차적으로 파이프라인 실행
    results = []
    raw_res_list = []

    # 🌟 3가지 Uncertainty를 모을 리스트
    all_total_list = []
    all_alea_list = []
    all_epis_list = []

    for scene_idx in scene_list:
        res_dict = process_scene_end_to_end(scene_idx, valid_data, evaluator, net, device)

        raw_accuracy = res_dict.pop('Raw_Accuracy')
        raw_res_list.append(raw_accuracy)

        all_total_list.append(res_dict.pop('All_Total'))
        all_alea_list.append(res_dict.pop('All_Alea'))
        all_epis_list.append(res_dict.pop('All_Epis'))

        results.append(res_dict)

    # 5. 기존 코드처럼 .npy 저장 및 AP 계산
    res = np.array(raw_res_list)

    ap_top50 = np.mean(res[:, :, :50, :])
    ap_top1 = np.mean(res[:, :, :1, :])

    print("\n" + "="*50)
    print(f"[{cfgs.camera}] Evaluation Result (End-to-End)")
    print(f"  - AP (Top 50) : {ap_top50:.6f}")
    print(f"  - AP (Top 1)  : {ap_top1:.6f}")
    print("="*50)

    save_dir = os.path.join(BASE_DIR, 'experiment', 'mpt_evidence')
    os.makedirs(save_dir, exist_ok=True)

    # AP 결과 저장
    npy_path = os.path.join(save_dir, f'ap_{cfgs.split}_{cfgs.camera}_end2end.npy')
    np.save(npy_path, res)
    print(f"✅ Raw AP array saved to {npy_path}")

    # 🌟 3가지 Uncertainty 배열 모두 저장 (.npy)
    np.save(os.path.join(save_dir, f'unc_total_{cfgs.split}_{cfgs.camera}.npy'), np.array(all_total_list, dtype=object))
    np.save(os.path.join(save_dir, f'unc_alea_{cfgs.split}_{cfgs.camera}.npy'), np.array(all_alea_list, dtype=object))
    np.save(os.path.join(save_dir, f'unc_epis_{cfgs.split}_{cfgs.camera}.npy'), np.array(all_epis_list, dtype=object))
    print(f"✅ All raw Aleatoric/Epistemic/Total uncertainties saved to {save_dir}")

    # 6. 결과를 DataFrame으로 정리하고 CSV 출력
    df_results = pd.DataFrame(results)

    # 컬럼 순서 보기 좋게 정렬 (Scene, Calc_AP, Total, Alea, Epis 순)
    df_results = df_results[['Scene', 'Calc_AP', 'Total_Unc', 'Aleatoric', 'Epistemic', 'Total_Std']]

    output_csv = f"{cfgs.split}_end_to_end_trend_results_separated.csv"
    df_results.to_csv(output_csv, index=False)
    print(f"✅ Summary CSV saved to {output_csv}")