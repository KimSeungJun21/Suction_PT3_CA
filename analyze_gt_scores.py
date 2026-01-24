#!/usr/bin/env python3
"""
GT 점수 분포 확인 스크립트
학습 데이터의 GT 점수(seal_score * wrench_score) 분포를 분석합니다.
"""

import os
import sys
import numpy as np
import argparse
from pathlib import Path

# 경로 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from model_utils.data_loader_suctionnet_crop import PT_dataset

def analyze_gt_scores(dataset_root, camera='realsense', use_color=True, num_samples=1000):
    """
    GT 점수 분포를 분석합니다.
    
    Args:
        dataset_root: 데이터셋 루트 경로
        camera: 카메라 타입 (realsense, kinect)
        use_color: 색상 사용 여부
        num_samples: 분석할 샘플 개수 (None이면 전체)
    """
    print("=" * 80)
    print("GT SCORE DISTRIBUTION ANALYSIS")
    print("=" * 80)
    print(f"Dataset root: {dataset_root}")
    print(f"Camera: {camera}")
    print(f"Use color: {use_color}")
    print(f"Analyzing samples: {num_samples if num_samples else 'ALL'}\n")
    
    try:
        # 데이터셋 로드
        print("Loading dataset...")
        train_data = PT_dataset(dataset_root, camera=camera, use_color=use_color)
        total_samples = len(train_data)
        print(f"Total samples in dataset: {total_samples}\n")
        
        if num_samples is None:
            num_samples = total_samples
        else:
            num_samples = min(num_samples, total_samples)
        
        # GT 점수 수집
        all_gt_scores = []
        all_seal_scores = []
        all_wrench_scores = []
        sample_count = 0
        error_count = 0
        
        print(f"Collecting GT scores from {num_samples} samples...")
        print("Note: Some samples may be skipped if they don't meet minimum requirements.\n")
        
        consecutive_errors = 0
        max_consecutive_errors = 50  # 연속으로 50개 에러 발생하면 중단
        
        for i in range(num_samples):
            try:
                batch = train_data[i]
                label = batch[1]  # query_data_dict
                
                seal_score = label['seal_score']  # (N,)
                wrench_score = label['wrench_score']  # (N,)
                gt_score = seal_score * wrench_score  # (N,) - GT 점수
                
                # 유효한 점수가 있는지 확인
                if len(gt_score) == 0:
                    error_count += 1
                    consecutive_errors += 1
                    if error_count <= 10:
                        print(f"  Warning: Sample {i} has no valid scores, skipping...")
                    if consecutive_errors >= max_consecutive_errors:
                        print(f"\n  Too many consecutive errors ({consecutive_errors}), stopping...")
                        break
                    continue
                
                all_gt_scores.extend(gt_score.flatten())
                all_seal_scores.extend(seal_score.flatten())
                all_wrench_scores.extend(wrench_score.flatten())
                
                sample_count += 1
                consecutive_errors = 0  # 성공하면 리셋
                
                if (sample_count) % 50 == 0:
                    print(f"  Successfully processed {sample_count} samples (attempted {i+1}/{num_samples})...", end='\r')
                    
            except ValueError as e:
                # ValueError는 재시도 로직에서 발생하는 정상적인 경우 (cloud_sur가 너무 작음 등)
                error_count += 1
                consecutive_errors += 1
                if error_count <= 10:
                    print(f"  Warning: Sample {i} skipped (retry limit reached): {str(e)[:100]}")
                if consecutive_errors >= max_consecutive_errors:
                    print(f"\n  Too many consecutive errors ({consecutive_errors}), stopping...")
                    break
                continue
            except Exception as e:
                error_count += 1
                consecutive_errors += 1
                if error_count <= 10:
                    print(f"\n  Warning: Error processing sample {i}: {type(e).__name__}: {str(e)[:200]}")
                if consecutive_errors >= max_consecutive_errors:
                    print(f"\n  Too many consecutive errors ({consecutive_errors}), stopping...")
                    break
                continue
        
        print(f"\n  Completed: {sample_count} valid samples processed, {error_count} samples skipped")
        if error_count > 0:
            print(f"  Success rate: {sample_count/(sample_count+error_count)*100:.1f}%")
        print()
        
        if len(all_gt_scores) == 0:
            print("ERROR: No GT scores collected!")
            return None
        
        # NumPy 배열로 변환
        all_gt_scores = np.array(all_gt_scores)
        all_seal_scores = np.array(all_seal_scores)
        all_wrench_scores = np.array(all_wrench_scores)
        
        # 통계 출력
        print("=" * 80)
        print("GT SCORE STATISTICS")
        print("=" * 80)
        print(f"Total GT scores collected: {len(all_gt_scores):,}")
        
        print(f"\nCombined GT Score (seal_score * wrench_score):")
        print(f"  Min:    {all_gt_scores.min():.6f}")
        print(f"  Max:    {all_gt_scores.max():.6f}")
        print(f"  Mean:   {all_gt_scores.mean():.6f}")
        print(f"  Std:    {all_gt_scores.std():.6f}")
        print(f"  Median: {np.median(all_gt_scores):.6f}")
        
        print(f"\nPercentiles:")
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        for p in percentiles:
            print(f"  {p:2d}th: {np.percentile(all_gt_scores, p):.6f}")
        
        print(f"\nThreshold Analysis:")
        thresholds = [0.2, 0.4, 0.6, 0.8, 0.9]
        for threshold in thresholds:
            above_threshold = np.sum(all_gt_scores >= threshold)
            percentage = (above_threshold / len(all_gt_scores)) * 100
            print(f"  Score >= {threshold:.1f}: {above_threshold:10,} ({percentage:6.2f}%)")
        
        print(f"\nScore Distribution:")
        bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        hist, _ = np.histogram(all_gt_scores, bins=bins)
        for i in range(len(bins)-1):
            count = hist[i]
            percentage = (count / len(all_gt_scores)) * 100
            bar = '█' * int(percentage / 2)
            print(f"  [{bins[i]:.1f}-{bins[i+1]:.1f}): {count:10,} ({percentage:5.2f}%) {bar}")
        
        # Seal Score 통계
        print(f"\n" + "=" * 80)
        print("SEAL SCORE STATISTICS")
        print("=" * 80)
        print(f"  Min:    {all_seal_scores.min():.6f}")
        print(f"  Max:    {all_seal_scores.max():.6f}")
        print(f"  Mean:   {all_seal_scores.mean():.6f}")
        print(f"  Std:    {all_seal_scores.std():.6f}")
        print(f"  Median: {np.median(all_seal_scores):.6f}")
        
        # Wrench Score 통계
        print(f"\n" + "=" * 80)
        print("WRENCH SCORE STATISTICS")
        print("=" * 80)
        print(f"  Min:    {all_wrench_scores.min():.6f}")
        print(f"  Max:    {all_wrench_scores.max():.6f}")
        print(f"  Mean:   {all_wrench_scores.mean():.6f}")
        print(f"  Std:    {all_wrench_scores.std():.6f}")
        print(f"  Median: {np.median(all_wrench_scores):.6f}")
        
        # 상관관계 분석
        print(f"\n" + "=" * 80)
        print("CORRELATION ANALYSIS")
        print("=" * 80)
        correlation = np.corrcoef(all_seal_scores, all_wrench_scores)[0, 1]
        print(f"  Seal Score vs Wrench Score correlation: {correlation:.4f}")
        
        # 높은 점수 샘플 분석
        print(f"\n" + "=" * 80)
        print("HIGH SCORE SAMPLES ANALYSIS")
        print("=" * 80)
        high_score_mask = all_gt_scores >= 0.8
        if np.sum(high_score_mask) > 0:
            high_scores = all_gt_scores[high_score_mask]
            print(f"  Samples with GT score >= 0.8: {len(high_scores):,}")
            print(f"  Mean seal score (high GT): {all_seal_scores[high_score_mask].mean():.6f}")
            print(f"  Mean wrench score (high GT): {all_wrench_scores[high_score_mask].mean():.6f}")
        else:
            print(f"  No samples with GT score >= 0.8")
        
        medium_score_mask = (all_gt_scores >= 0.6) & (all_gt_scores < 0.8)
        if np.sum(medium_score_mask) > 0:
            medium_scores = all_gt_scores[medium_score_mask]
            print(f"  Samples with 0.6 <= GT score < 0.8: {len(medium_scores):,}")
            print(f"  Mean seal score (medium GT): {all_seal_scores[medium_score_mask].mean():.6f}")
            print(f"  Mean wrench score (medium GT): {all_wrench_scores[medium_score_mask].mean():.6f}")
        
        print("=" * 80)
        
        return {
            'gt_scores': all_gt_scores,
            'seal_scores': all_seal_scores,
            'wrench_scores': all_wrench_scores,
            'stats': {
                'min': all_gt_scores.min(),
                'max': all_gt_scores.max(),
                'mean': all_gt_scores.mean(),
                'std': all_gt_scores.std(),
                'median': np.median(all_gt_scores)
            }
        }
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze GT score distribution in training data')
    parser.add_argument('--dataset_root', 
                       default='/media/robot/72B2379FB23766AF/suctionnet/dataset',
                       help='Dataset root path')
    parser.add_argument('--camera', default='realsense', 
                       choices=['realsense', 'kinect'],
                       help='Camera type (default: realsense)')
    parser.add_argument('--use_color', action='store_true', default=True,
                       help='Use color information')
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of samples to analyze (default: 1000, use None for all)')
    
    args = parser.parse_args()
    
    if args.num_samples == 0:
        args.num_samples = None
    
    result = analyze_gt_scores(
        dataset_root=args.dataset_root,
        camera=args.camera,
        use_color=args.use_color,
        num_samples=args.num_samples
    )
    
    if result is None:
        print("\nAnalysis failed!")
        exit(1)
    
    print("\nAnalysis completed successfully!")

