# Trainer 실행 가이드

## 📋 실행 방법

### 기본 실행
```bash
cd /home/robot/Downloads/Suction_PT3_CA-evidence_seung/Suction_PT3_CA-evidence
python trainer/trainer.py
```

### GPU 사용 확인
코드는 기본적으로 `cuda:0`을 사용합니다. 다른 GPU를 사용하려면:
```python
# trainer.py의 30번째 줄 수정
device = torch.device("cuda:0")  # 원하는 GPU 번호로 변경
```

## 🔧 수정해야 할 하드코딩된 경로

### 1. **Pointcept 라이브러리 경로** (trainer.py Line 10)
**현재:** `/home/kimseungjun/task/PointTransformer/Pointcept`

**수정 방법 (선택 1 - 환경 변수 사용, 권장):**
```bash
export POINTCEPT_PATH="/your/path/to/Pointcept"
python trainer/trainer.py
```

**수정 방법 (선택 2 - 코드 직접 수정):**
```python
# trainer.py의 10번째 줄 근처
POINTCEPT_PATH = os.environ.get("POINTCEPT_PATH", "/your/path/to/Pointcept")
```

### 2. **PointTransformer 라이브러리 경로** (My_model.py Line 3)
**현재:** `/home/kimseungjun/task/PointTransformer`

**수정 방법 (선택 1 - 환경 변수 사용, 권장):**
```bash
export POINTTRANSFORMER_PATH="/your/path/to/PointTransformer"
python trainer/trainer.py
```

**수정 방법 (선택 2 - 코드 직접 수정):**
```python
# My_model.py의 3번째 줄 근처
POINTTRANSFORMER_PATH = os.environ.get("POINTTRANSFORMER_PATH", "/your/path/to/PointTransformer")
```

### 3. **SuctionNet 데이터셋 경로** (trainer.py Config 클래스)
**현재:** `/home/kimseungjun/task/PointTransformer/dataset/suctionnet`

**수정 방법 (선택 1 - 환경 변수 사용, 권장):**
```bash
export SUCTIONNET_DATA_DIR="/your/path/to/suctionnet/dataset"
python trainer/trainer.py
```

**수정 방법 (선택 2 - Config 클래스에서 직접 수정):**
```python
# trainer.py의 Config 클래스 (약 47번째 줄)
class Config:
    data_dir: str = os.environ.get("SUCTIONNET_DATA_DIR", "/your/path/to/suctionnet/dataset")
    # ... 나머지 설정
```

## ⚙️ 환경 변수 설정 예시

한 번에 모든 환경 변수를 설정하려면:

```bash
# .bashrc 또는 .zshrc에 추가하거나, 실행 전에 export
export POINTCEPT_PATH="/your/path/to/Pointcept"
export POINTTRANSFORMER_PATH="/your/path/to/PointTransformer"
export SUCTIONNET_DATA_DIR="/your/path/to/suctionnet/dataset"

# 또는 실행 시 한 줄로
export POINTCEPT_PATH="/your/path/to/Pointcept" && \
export POINTTRANSFORMER_PATH="/your/path/to/PointTransformer" && \
export SUCTIONNET_DATA_DIR="/your/path/to/suctionnet/dataset" && \
python trainer/trainer.py
```

## 📁 출력 파일 경로

다음 경로들은 상대 경로로 설정되어 있어 프로젝트 루트 기준으로 생성됩니다:

- **모델 저장 경로:** `./runs_PT/` (Config의 `save_dir`)
  - `latest_model.pth`: 최신 모델
  - `best_model_loss.pth`: 최고 성능 모델

- **로그 파일 경로:** `./log/planning.log`

## 🎛️ 주요 설정 변경

`trainer.py`의 `Config` 클래스에서 다음 설정을 변경할 수 있습니다:

```python
class Config:
    data_dir: str = "..."              # 데이터셋 경로
    batch_size: int = 8                # 배치 크기
    epochs: int = 30                    # 학습 에포크 수
    lr: float = 1e-4                   # 학습률
    save_dir: str = "./runs_PT"        # 모델 저장 디렉토리
    wandb_project: str = "cmes-PT"     # WandB 프로젝트 이름
    # ... 기타 설정
```

## 🔍 실행 전 체크리스트

- [ ] Pointcept 라이브러리 경로가 올바른지 확인
- [ ] PointTransformer 라이브러리 경로가 올바른지 확인
- [ ] SuctionNet 데이터셋 경로가 올바른지 확인
- [ ] CUDA가 사용 가능한지 확인 (`nvidia-smi`)
- [ ] 필요한 Python 패키지가 설치되어 있는지 확인
- [ ] WandB 계정 설정 (선택사항, wandb.init()에서 설정)

## 📦 필요한 패키지

```bash
pip install torch torchvision
pip install wandb  # Weights & Biases (선택사항)
pip install sklearn
pip install numpy
# Pointcept 라이브러리 (별도 설치 필요)
```

## 🐛 문제 해결

### ImportError: No module named 'pointcept'
- `POINTCEPT_PATH` 환경 변수가 올바르게 설정되었는지 확인
- Pointcept 라이브러리가 해당 경로에 설치되어 있는지 확인

### FileNotFoundError: 데이터셋 경로
- `SUCTIONNET_DATA_DIR` 환경 변수가 올바르게 설정되었는지 확인
- 데이터셋이 해당 경로에 존재하는지 확인

### CUDA out of memory
- `batch_size`를 줄이기 (Config 클래스에서 수정)
- GPU 메모리 확인: `nvidia-smi`



