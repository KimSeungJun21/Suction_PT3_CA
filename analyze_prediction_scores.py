#!/usr/bin/env python3
"""
모델 예측 점수 분포 분석 스크립트
저장된 .npz 파일에서 모델이 예측한 점수를 추출하여 통계를 출력합니다.
"""

import numpy as np
import os
import glob
import argparse
from pathlib import Path

def analyze_prediction_scores(dump_dir, split='test_seen', camera='realsense'):
    """
    저장된 .npz 파일에서 모델 예측 점수를 분석합니다.
    
    Args:
        dump_dir: experiment 디렉토리 내의 dump 디렉토리 이름 (예: 'mpt_cross_attention_crop')
        split: 데이터셋 split (test_seen, test_similar, test_novel)
        camera: 카메라 타입 (realsense, kinect)
    """
    # 경로 구성
    base_path = os.path.join('experiment', dump_dir, split)
    pattern = os.path.join(base_path, f'scene_*/{camera}/suction/*.npz')
    
    print(f"Searching for .npz files in: {base_path}")
    print(f"Pattern: {pattern}")
    
    # 모든 .npz 파일 찾기
    npz_files = glob.glob(pattern)
    
    if len(npz_files) == 0:
        print(f"ERROR: No .npz files found in {base_path}")
        print("Please check:")
        print(f"  1. Inference has been completed")
        print(f"  2. Dump directory: {dump_dir}")
        print(f"  3. Split: {split}")
        print(f"  4. Camera: {camera}")
        return None
    
    print(f"Found {len(npz_files)} .npz files\n")
    
    # 모든 점수 수집
    all_scores = []
    file_stats = []
    
    for npz_file in npz_files:
        try:
            data = np.load(npz_file)
            suction_arr = data['arr_0']  # (N, 7) 형태: [score, nx, ny, nz, x, y, z]
            
            if len(suction_arr.shape) != 2 or suction_arr.shape[1] != 7:
                print(f"Warning: Unexpected shape in {npz_file}: {suction_arr.shape}")
                continue
            
            scores = suction_arr[:, 0]  # 첫 번째 컬럼이 점수
            all_scores.extend(scores)
            
            # 파일별 통계 저장
            file_stats.append({
                'file': os.path.basename(npz_file),
                'count': len(scores),
                'min': scores.min(),
                'max': scores.max(),
                'mean': scores.mean()
            })
            
        except Exception as e:
            print(f"Error loading {npz_file}: {e}")
            continue
    
    if len(all_scores) == 0:
        print("ERROR: No valid scores found")
        return None
    
    all_scores = np.array(all_scores)
    
    # 전체 통계 출력
    print("=" * 80)
    print("MODEL PREDICTION SCORE STATISTICS")
    print("=" * 80)
    print(f"Total predictions: {len(all_scores):,}")
    print(f"\nBasic Statistics:")
    print(f"  Min:    {all_scores.min():.6f}")
    print(f"  Max:    {all_scores.max():.6f}")
    print(f"  Mean:   {all_scores.mean():.6f}")
    print(f"  Std:    {all_scores.std():.6f}")
    print(f"  Median: {np.median(all_scores):.6f}")
    
    print(f"\nPercentiles:")
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    for p in percentiles:
        print(f"  {p:2d}th: {np.percentile(all_scores, p):.6f}")
    
    print(f"\nScore Distribution:")
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(all_scores, bins=bins)
    for i in range(len(bins)-1):
        count = hist[i]
        percentage = (count / len(all_scores)) * 100
        bar = '█' * int(percentage / 2)  # 간단한 바 차트
        print(f"  [{bins[i]:.1f}-{bins[i+1]:.1f}): {count:8,} ({percentage:5.2f}%) {bar}")
    
    # Top-K 점수 분석
    print(f"\nTop-K Score Analysis:")
    sorted_scores = np.sort(all_scores)[::-1]  # 내림차순 정렬
    for k in [1, 10, 50, 100, 200, 500, 1000]:
        if k <= len(sorted_scores):
            print(f"  Top {k:4d}: min={sorted_scores[k-1]:.6f}, "
                  f"mean={sorted_scores[:k].mean():.6f}, "
                  f"max={sorted_scores[0]:.6f}")
    
    # 파일별 통계 요약
    print(f"\nFile Statistics Summary:")
    file_counts = [s['count'] for s in file_stats]
    print(f"  Files processed: {len(file_stats)}")
    print(f"  Predictions per file: min={min(file_counts)}, "
          f"max={max(file_counts)}, mean={np.mean(file_counts):.1f}")
    
    # Threshold별 통계
    print(f"\nThreshold Analysis:")
    thresholds = [0.2, 0.4, 0.6, 0.8, 0.9]
    for threshold in thresholds:
        above_threshold = np.sum(all_scores >= threshold)
        percentage = (above_threshold / len(all_scores)) * 100
        print(f"  Score >= {threshold:.1f}: {above_threshold:8,} ({percentage:5.2f}%)")
    
    print("=" * 80)
    
    return {
        'scores': all_scores,
        'stats': {
            'min': all_scores.min(),
            'max': all_scores.max(),
            'mean': all_scores.mean(),
            'std': all_scores.std(),
            'median': np.median(all_scores)
        },
        'file_stats': file_stats
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze model prediction scores from saved .npz files')
    parser.add_argument('--dump_dir', default='mpt_cross_attention_crop', 
                       help='Dump directory name (default: mpt_cross_attention_crop)')
    parser.add_argument('--split', default='test_seen', 
                       choices=['test_seen', 'test_similar', 'test_novel', 'test'],
                       help='Dataset split (default: test_seen)')
    parser.add_argument('--camera', default='realsense', 
                       choices=['realsense', 'kinect'],
                       help='Camera type (default: realsense)')
    
    args = parser.parse_args()
    
    print(f"Analyzing prediction scores...")
    print(f"  Dump dir: {args.dump_dir}")
    print(f"  Split: {args.split}")
    print(f"  Camera: {args.camera}\n")
    
    result = analyze_prediction_scores(
        dump_dir=args.dump_dir,
        split=args.split,
        camera=args.camera
    )
    
    if result is None:
        print("\nAnalysis failed. Please check the paths and ensure inference has been completed.")
        exit(1)
    
    print("\nAnalysis completed successfully!")



