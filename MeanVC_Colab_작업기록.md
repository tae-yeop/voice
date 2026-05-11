# MeanVC Colab T4 노트북 작업 기록

작성일: 2026-05-10
대상 노트북: `c:\workspace\voice\MeanVC_VoiceConversion_Colab_T4.ipynb`
대상 리포: `c:\workspace\voice\MeanVC` ([ASLP-lab/MeanVC](https://github.com/ASLP-lab/MeanVC))

---

## 1. 목표

- **MeanVC**(Zero-shot streaming Voice Conversion) 추론 파이프라인을 Google Colab **T4 (16GB)** 환경에서 동작시키기
- 파이프라인:
  ```
  source wav  ──► fastu2++ ASR  ──► bn (content)
                                              ├─► DiT (dit_kvcache) ──► vocos ──► 16kHz 출력 wav
  reference wav ─► WavLM SV ─► spk_emb        │
                  MelSpectrogramFeatures ─► prompt_mel
  ```
- 최종 산출물: 마이크 녹음 → 타깃 보이스로 변환 → `MyDrive/MeanVC/converted/` 저장
- TTS/LoRA가 아닌 **zero-shot VC**(레퍼런스 wav만 있으면 즉시 변환)

---

## 2. MeanVC `requirements.txt` 분석

```
torch==2.5.1
torchvision==0.20.1
torchaudio==2.5.1
librosa
einops
x-transformers
tqdm
PyYAML
omegaconf
transformers
pyaudio              ← Colab 빌드 불가
accelerate
matplotlib
wandb                ← 학습 전용
ema_pytorch
jiwer==3.1.0
zhon
zhconv
funasr               ← 추론 불필요
encodec
prefigure            ← 학습 전용
```

### Colab 추론용 화이트리스트
| 분류 | 패키지 |
|---|---|
| 설치 | `librosa`, `einops`, `x-transformers`, `omegaconf`, `transformers`, `accelerate`, `safetensors`, `ema-pytorch`, `jiwer==3.1.0`, `zhon`, `zhconv`, `encodec`, `gradio`, `gdown`, `soundfile` |
| 제외(이유) | `torch/torchvision/torchaudio` (Colab 사전 설치), `pyaudio` (빌드 실패), `funasr` (추론 미사용), `wandb` / `prefigure` (학습 전용) |

---

## 3. 발생한 에러와 원인

MeanVC는 **추론 모듈이 학습/평가 모듈을 transitive하게 import** 하기 때문에, requirements 일부만 설치하면 한 번에 한 패키지씩 에러가 줄줄이 터진다.

### Error 1 — `ModuleNotFoundError: No module named 'ema_pytorch'`
- 경로: `src/infer/dit_kvcache.py` → `src/model/prompt_vp.MRTE` → `src/model/trainer.py` → `from ema_pytorch import EMA`
- 원인: 추론에서 `dit_kvcache`만 import해도 `trainer.py`가 끌려옴

### Error 2 — `ModuleNotFoundError: No module named 'modules'`
- 경로: `src/infer/dit_kvcache.py` line 18
  ```python
  from modules import (TimestepEmbedding, ChunkDiTBlock, AdaLayerNorm_Final)
  ```
- 원인: **bare import** — `src/infer/modules.py`를 가리키지만 `src/infer/`가 `sys.path`에 없으면 실패
- `/content/MeanVC` 만 `sys.path`에 추가하면 부족

### Error 3 — `ModuleNotFoundError: No module named 'jiwer'`
- 경로: `src/eval/run_wer.py` 가 transitive import (3단계 깊이)
- 원인: `__init__` 체인을 통해 평가 모듈까지 끌려옴

---

## 4. 적용한 수정

### 4.1 cell-6 (clone & sys.path)
`src/infer`를 `sys.path`에 명시적으로 추가:

```python
import os, sys, subprocess
REPO_DIR = '/content/MeanVC'
if not os.path.isdir(REPO_DIR):
    subprocess.run(['git', 'clone', '--depth=1',
                    'https://github.com/ASLP-lab/MeanVC.git', REPO_DIR], check=True)
# dit_kvcache.py uses bare `from modules import ...` → src/infer/ 도 추가
for p in [REPO_DIR, f'{REPO_DIR}/src/infer']:
    if p not in sys.path:
        sys.path.insert(0, p)
print('repo:', REPO_DIR)
print('sys.path[:4]:', sys.path[:4])
print('files:', os.listdir(REPO_DIR)[:20])
```

### 4.2 cell-8 (pip install) — 최종본
**1개씩 잡지 않고 화이트리스트로 한 번에:**

```python
# requirements.txt から推論に必要なものを一括インストール
# 除外: pyaudio(Colab ビルド不可), funasr(不要), wandb/prefigure(学習専用),
#       torch/torchvision/torchaudio(Colab 既インストール)
%pip install -q \
    librosa einops x-transformers omegaconf \
    transformers accelerate safetensors \
    ema-pytorch "jiwer==3.1.0" zhon zhconv encodec \
    gradio gdown soundfile
print('\n✅ install done')
```

#### 수정 이력
1. 초기: `librosa einops x-transformers omegaconf safetensors gradio gdown soundfile`
2. Error 1 후: `+ ema-pytorch`
3. Error 2 후: cell-6에 `sys.path` 패치
4. Error 3 후: `+ jiwer` → 그래도 또 터질 가능성 인지 → **requirements 기반 화이트리스트 일괄 설치로 전환**

---

## 5. 노트북 셀 구성

| 셀 | 내용 |
|---|---|
| 1-3 | 헤더/설명 (Markdown) |
| 4 | GPU 확인 (`!nvidia-smi`) |
| 5 | Drive 마운트 |
| 6 | **MeanVC clone + sys.path 패치** |
| 7 | (Markdown) Install |
| 8 | **pip install (화이트리스트)** |
| 9 | (Markdown) 모델 다운로드 |
| 10 | HF / gdown으로 체크포인트 다운로드 |
| 11 | (Markdown) Model load |
| 12 | DiT / vocos / WavLM SV / fastu2++ ASR / MelExtractor 로드 (`device='cuda'`) |
| 13+ | 추론(레퍼런스 + 소스 → 변환 wav 저장) / 마이크 녹음 / 배치 변환 |

---

## 6. 다음 단계 (사용자 액션)

1. Colab에서 **[런타임 → 세션 다시 시작]**
2. **셀 4(install)** 부터 재실행
3. 셀 12까지 통과하면 `/MyDrive/MeanVC/refs/`에 레퍼런스 wav, `/MyDrive/MeanVC/sources/`에 소스 wav 두고 추론 실행
4. 새 에러 발생 시 traceback 공유

---

## 7. 학습된 패턴 (다음에도 유용)

- 연구 리포는 `requirements.txt`가 학습/평가/추론 미분리인 경우가 많음 → **추론용 화이트리스트를 먼저 정의**
- transitive import는 `__init__.py` 체인을 따라가므로, **첫 번째 ModuleNotFoundError에서 `requirements.txt` 전체를 보고 일괄 결정**하는 게 빠름
- bare `from modules import ...` 발견 시 → 해당 파일이 들어있는 디렉터리를 `sys.path`에 추가
- Colab 사전 설치(`torch`, `numpy`, etc.) 버전과 충돌 가능 패키지는 제외하거나 명시 핀 없이 설치
