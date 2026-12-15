"""
모든 점 raw 출력 (inference_mpt_correct_all_points.py --save_raw) 으로 ablation variant 점수 계산

raw 파일: experiment/<dump_dir>/<split>/scene_xxxx/<camera>/raw/xxxx.npz
    points (N,3), normals (N,3), gamma, nu, alpha, beta, coll_logit (N,), obj_len (B,)  ← 물체 순서대로 이어붙임

variant (점수 계산은 기존 1024 샘플링 스크립트와 동일, 정규화는 물체 단위)
    score     (a) gamma/10                                   ← inference_mpt_noncol.py
    collision (b) gamma/10, collision이면 0                    ← inference_mpt.py (아래 주의)
    ale       (c) + collision + aleatoric 보정                ← inference_mpt_correct_Ale.py
    epi       (d) + collision + epistemic 보정                ← inference_mpt_correct_Epi.py
    total     (e) + collision + (aleatoric+epistemic) 보정    ← inference_mpt_correct_all.py
    collision 판정은 기존 inference 코드와 같이 raw logit > 0.5

filtering variant: filt_<unc>_<pct>  (unc = ale | epi | total, pct = 버릴 비율 %, 예: filt_total_10)
    물체별로 collision 예측 점을 빼고, 남은 점 중 불확실성 상위 pct% 를 버린 뒤, 나머지를 gamma/10 순으로 사용
    (곱하기 보정 대신 hard filtering). top_k 와 같이 쓰면 남은 점 중 상위 top_k 개만 (1024 기준 = top 200)

LCB variant: lcb_<unc>_<k>  (unc = ale | epi | total, k = 표준편차 배수, 예: lcb_total_1)
    불확실성(분산)은 학습 스케일(×10) 기준이므로 점수 스케일 분산 = unc / 100, 표준편차 σ = sqrt(unc) / 10
    점수 = gamma/10 − k·σ  (보수적 하한), collision 예측 점은 후보에서 제외 (음수 점수보다 위로 올라가지 않게)

음수 gamma 처리 접미사 (모든 variant 뒤에 붙일 수 있음, 예: total_clip0, total_exneg)
    _clip0 : gamma < 0 을 0 으로 clipping 한 뒤 점수 계산 (불확실성 정규화는 그대로)
    _exneg : gamma < 0 인 점을 후보에서 아예 제외 → 물체별 min-max 정규화도 남은 점들로 다시 계산

주의 (b): inference_mpt.py 는 top-200 선택에만 collision mask를 쓰고, 저장 점수는 mask 전 gamma/10 이었음.
          모든 점을 저장하면 그 방식은 (a)와 완전히 같아지므로, 여기서는 collision 점의 점수를 0으로 둠 ((c)~(e)와 같은 방식).
"""
import os
import numpy as np

VARIANTS = ('score', 'collision', 'ale', 'epi', 'total')
UNC_TYPES = ('ale', 'epi', 'total')
MODIFIERS = ('clip0', 'exneg')
COLL_THR = 0.5
RAW_KEYS = ('points', 'normals', 'gamma', 'nu', 'alpha', 'beta', 'coll_logit', 'obj_len')


def load_raw(path):
    with np.load(path) as f:
        return {k: f[k] for k in RAW_KEYS}


def raw_path_from_suction_path(suction_path):
    """.../<camera>/suction/xxxx.npz → .../<camera>/raw/xxxx.npz"""
    cam_dir = os.path.dirname(os.path.dirname(suction_path))
    return os.path.join(cam_dir, 'raw', os.path.basename(suction_path))


def _object_scores(gamma, nu, alpha, beta, coll_logit, variant):
    """물체 1개 (float32 1D 배열들) → 점수. inference 스크립트의 torch 연산과 같은 순서/정밀도 (float32)"""
    base_scores = gamma / np.float32(10.0)
    if variant == 'score':
        return base_scores
    valid_mask = (coll_logit <= COLL_THR)
    if variant == 'collision':
        return base_scores * valid_mask.astype(np.float32)

    aleatoric = beta / (alpha - np.float32(1))
    epistemic = beta / (nu * (alpha - np.float32(1)))
    total_uncertainty = {'ale': aleatoric, 'epi': epistemic, 'total': aleatoric + epistemic}[variant]

    # Collision이 없는 포인트들 사이에서만 Min/Max 추출
    min_unc = np.where(valid_mask, total_uncertainty, np.float32(np.inf)).min()
    max_unc = np.where(valid_mask, total_uncertainty, np.float32(-np.inf)).max()
    denom = np.maximum(max_unc - min_unc, np.float32(1e-6))
    normalized_uncertainty = np.clip((total_uncertainty - min_unc) / denom, np.float32(0.0), np.float32(1.0))

    # Uncertainty가 높을수록 점수를 깎음 (곱하기 방식), Collision인 곳은 0점 처리
    calibrated_scores = base_scores * (np.float32(1.0) - np.float32(1.0) * normalized_uncertainty)
    return calibrated_scores * valid_mask.astype(np.float32)


def split_modifier(variant):
    """'total_clip0' → ('total', 'clip0'), 'total' → ('total', None)"""
    for m in MODIFIERS:
        if variant.endswith('_' + m):
            return variant[:-len(m) - 1], m
    return variant, None


def parse_variant(variant):
    """'total' → ('total', None, None), 'filt_total_10' → ('filt', 'total', 10.0), 'lcb_total_1' → ('lcb', 'total', 1.0)
    (_clip0 / _exneg 접미사는 split_modifier 로 먼저 분리)"""
    variant, _ = split_modifier(variant)
    if variant in VARIANTS:
        return variant, None, None
    parts = variant.split('_')
    if len(parts) == 3 and parts[0] in ('filt', 'lcb') and parts[1] in UNC_TYPES:
        val = float(parts[2])
        if (parts[0] == 'filt' and 0 <= val < 100) or (parts[0] == 'lcb' and val >= 0):
            return parts[0], parts[1], val
    raise ValueError(f'unknown variant: {variant} (choose from {VARIANTS}, filt_<{"|".join(UNC_TYPES)}>_<pct>, '
                     f'lcb_<{"|".join(UNC_TYPES)}>_<k>)')


def _object_filter(gamma, nu, alpha, beta, coll_logit, unc_type, pct):
    """물체 1개: collision 예측 점 제외 → 남은 점 중 불확실성 상위 pct% 제외. return (점수 gamma/10, 사용할 점 mask)"""
    base_scores = gamma / np.float32(10.0)
    keep = (coll_logit <= COLL_THR)
    aleatoric = beta / (alpha - np.float32(1))
    epistemic = beta / (nu * (alpha - np.float32(1)))
    unc = {'ale': aleatoric, 'epi': epistemic, 'total': aleatoric + epistemic}[unc_type]
    valid_idx = np.where(keep)[0]
    n_drop = int(round(len(valid_idx) * pct / 100.0))
    if n_drop > 0:
        order = valid_idx[np.argsort(-unc[valid_idx], kind='stable')]   # 불확실성 큰 순
        keep[order[:n_drop]] = False
    return base_scores, keep


def _object_lcb(gamma, nu, alpha, beta, coll_logit, unc_type, k):
    """물체 1개: 점수 = gamma/10 − k·sqrt(unc/100), collision 예측 점은 제외"""
    aleatoric = beta / (alpha - np.float32(1))
    epistemic = beta / (nu * (alpha - np.float32(1)))
    unc = {'ale': aleatoric, 'epi': epistemic, 'total': aleatoric + epistemic}[unc_type]
    sigma = np.sqrt(np.maximum(unc, np.float32(0)) / np.float32(100.0))   # 점수 스케일 표준편차
    scores = gamma / np.float32(10.0) - np.float32(k) * sigma
    return scores.astype(np.float32), (coll_logit <= COLL_THR)


def object_scores_and_mask(raw, variant):
    """물체별 (점수, 사용할 점 mask) 리스트. 기존 variant는 모든 점 사용"""
    kind, unc_type, pct = parse_variant(variant)
    _, modifier = split_modifier(variant)

    def compute(gamma, nu, alpha, beta, coll_logit):
        args = (gamma, nu, alpha, beta, coll_logit)
        if kind == 'filt':
            return _object_filter(*args, unc_type, pct)
        if kind == 'lcb':
            return _object_lcb(*args, unc_type, pct)
        return _object_scores(*args, kind), np.ones(len(gamma), dtype=bool)

    out = []
    start = 0
    for n in raw['obj_len']:
        n = int(n)
        sl = slice(start, start + n)
        gamma, nu, alpha, beta, coll = (raw['gamma'][sl], raw['nu'][sl], raw['alpha'][sl], raw['beta'][sl],
                                        raw['coll_logit'][sl])
        if modifier == 'clip0':
            out.append(compute(np.maximum(gamma, np.float32(0)), nu, alpha, beta, coll))
        elif modifier == 'exneg':
            # gamma < 0 인 점은 후보에서 제외, 정규화(min-max)도 남은 점들만으로 계산
            sel = np.where(gamma >= 0)[0]
            scores = np.zeros(n, dtype=np.float32)
            keep = np.zeros(n, dtype=bool)
            if len(sel):
                sc_sub, keep_sub = compute(gamma[sel], nu[sel], alpha[sel], beta[sel], coll[sel])
                scores[sel] = sc_sub
                keep[sel[keep_sub]] = True
            out.append((scores, keep))
        else:
            out.append(compute(gamma, nu, alpha, beta, coll))
        start += n
    return out


def variant_scores(raw, variant):
    """raw dict → 모든 점의 점수 (N,) float32 (filt variant는 버린 점도 점수만 들어있음, mask는 object_scores_and_mask)"""
    return np.concatenate([sc for sc, _ in object_scores_and_mask(raw, variant)]).astype(np.float32)


def suction_array(raw, variant, top_k=-1):
    """eval 입력 포맷 (M, 7) = [score, normal(3), point(3)] float32 (기존 suction npz와 동일)
    top_k > 0 이면 물체별로 (남은 점 중) 점수 상위 top_k 개만 (1024 샘플링 inference 의 top-200 저장과 동일)"""
    rows = []
    start = 0
    for (sc, keep), n in zip(object_scores_and_mask(raw, variant), raw['obj_len']):
        idx = np.where(keep)[0]
        if top_k > 0 and len(idx) > 0:
            # 기존 inference 코드와 같은 torch.topk (점수 0 동점이 많을 때 어떤 점을 고르는지까지 동일하게)
            import torch
            _, order = torch.topk(torch.from_numpy(np.ascontiguousarray(sc[idx])), k=min(top_k, len(idx)), sorted=True)
            idx = idx[order.numpy()]
        g = start + idx
        rows.append(np.concatenate([sc[idx, None], raw['normals'][g], raw['points'][g]], axis=-1))
        start += int(n)
    return np.concatenate(rows, axis=0).astype(np.float32)

