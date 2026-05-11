# VoxCPM2 Voice Cloning — 사전 조사

작성일: 2026-05-10
대상 리포: `c:\workspace\voice\VoxCPM` ([openbmb/VoxCPM](https://github.com/OpenBMB/VoxCPM))
목적: 확보한 보이스 wav를 ref로 두고 같은 보이스로 계속 TTS 합성하는 클로닝 노트북 작성 전 조사.

---

## 1. 결론 (요약)

- **학습/파인튜닝 불필요**. Zero-shot 클로닝이 기본 기능 (5–10분 오디오로 LoRA 파인튜닝도 *가능*하지만 옵션).
- VoxCPM2는 **단일 모델**이 디자인/클로닝 모두 처리. Qwen3처럼 모델이 분리되어 있지 않다.
- `model.generate()` 메서드 하나에 인자만 다르게 넣어 **3가지 모드**가 결정됨.
- 우리 케이스 = "확보한 wav로 같은 보이스 계속 합성" → **Controllable Cloning** 모드가 가장 간단 (transcript 불필요).

---

## 2. VoxCPM2 클로닝 모드 3종

같은 `model.generate()` 호출, 인자만 다름.

| 모드 | 핵심 인자 | transcript | 품질 | 우리 케이스 |
|---|---|---|---|---|
| 🎨 **Voice Design** | `text="(description)Text..."` | — | 매번 다른 보이스 | 이미 함 (디자인 노트북) |
| 🎛️ **Controllable Cloning** | `reference_wav_path` | **불필요** | 표준 클로닝 | ⭐ **권장** |
| 🎙️ **Ultimate Cloning** | `prompt_wav_path` + `prompt_text` (+ optional 동일 `reference_wav_path`) | **필요** | 최고 품질 | 더 정밀 원할 때 |

### 2.1 Controllable Cloning (transcript 없이)
```python
wav = model.generate(
    text="새로 합성할 문장",
    reference_wav_path="my_voice.wav",
    cfg_value=2.0,
    inference_timesteps=10,
)

# 스타일 제어 — text 앞에 괄호 묘사 (Voice Design과 동일 포맷)
wav = model.generate(
    text="(slightly faster, cheerful tone)새로 합성할 문장",
    reference_wav_path="my_voice.wav",
)
```

### 2.2 Ultimate Cloning (transcript 있을 때, 최고 유사도)
```python
wav = model.generate(
    text="새로 합성할 문장",
    prompt_wav_path="my_voice.wav",
    prompt_text="my_voice.wav 의 정확한 transcript",
    reference_wav_path="my_voice.wav",   # optional, similarity 강화
)
```

### 2.3 코드 검증 — `src/voxcpm/core.py`

```python
# line 234-235
if (prompt_wav_path is None) != (prompt_text is None):
    raise ValueError("prompt_wav_path and prompt_text must both be provided or both be None")

# line 238-239
if reference_wav_path is not None and not is_v2:
    raise ValueError("reference_wav_path is only supported with VoxCPM2 models")
```

→ Controllable에는 `reference_wav_path` 만, Ultimate에는 `prompt_wav_path`+`prompt_text` 쌍이 필수. 이 두 인자는 둘 다 주거나 둘 다 안 주거나.

---

## 3. Qwen3-TTS-Base vs VoxCPM2 비교 (클로닝 관점)

| 항목 | Qwen3-TTS-Base | VoxCPM2 |
|---|---|---|
| 모델 분리 | VoiceDesign / Base / CustomVoice 별개 | **단일 모델, 모드만 다름** |
| Ref transcript | 거의 필수 (또는 `x_vector_only_mode=True` 품질↓) | **Controllable은 불필요**, Ultimate에서만 |
| 출력 SR | 24kHz | **48kHz** |
| 언어 | 10개 명시 | 30개 자동 감지 |
| 스타일 제어 | sampling 파라미터 | text 앞에 `"(description)..."` 직접 삽입 |
| 모델 크기 | 1.7B | 2B |
| T4 VRAM (bf16) | ~3.4GB | ~8GB peak |
| RTF (RTX 4090) | — | ~0.30 (nano-vLLM ~0.13) |

**ref wav만 있고 transcript가 없거나 귀찮은 경우 → VoxCPM2 Controllable Cloning이 가장 간단.**

---

## 4. 학습(파인튜닝)은 옵션

리포에 학습 스크립트가 풍부하게 있음:

- `lora_ft_webui.py` — LoRA 파인튜닝 웹 UI
- `scripts/train_voxcpm_finetune.py` — SFT/LoRA 통합 학습 스크립트
- `conf/voxcpm_v2/voxcpm_finetune_lora.yaml` — LoRA 설정
- `conf/voxcpm_v2/voxcpm_finetune_all.yaml` — Full SFT 설정
- `examples/train_data_example.jsonl` — 학습 데이터 예시

README 인용:
> *"5–10분 오디오로 LoRA 파인튜닝 가능"*
> *"VoxCPM2 / VoxCPM1.5 / VoxCPM-0.5B 모두 SFT/LoRA 지원"*

언제 쓰나:
- 특정 화자에 대해 zero-shot 클로닝 품질이 부족할 때
- 도메인 특화 (특정 언어/방언/스타일)

**우리 케이스엔 불필요** — Controllable Cloning만으로 시작 → 부족하면 LoRA 검토.

---

## 5. T4 Colab 환경 메모

- VoxCPM2 2B bf16 ≈ **8GB peak** + 생성 활성 → 16GB VRAM 여유 충분
- `load_denoiser=False` — ZipEnhancer 미로드 (~0.3GB 절약, ref wav 잡음제거 안 할 때)
- `optimize=False` — T4 Turing에서 `torch.compile` OOM/호환성 회피
- 출력 SR: **48kHz** (네 모델 중 최고 품질, AudioVAE V2 super-resolution 내장)
- 의존성: `pip install -q voxcpm` 한 줄로 끝

---

## 6. 만들 노트북 구상 — `VoxCPM2_VoiceClone_Colab_T4.ipynb`

이전 디자인 노트북([`../VoxCPM2_VoiceDesign_Colab_T4.ipynb`](../VoxCPM2_VoiceDesign_Colab_T4.ipynb))에서 `_compose("(desc)text")` 부분을 빼고 `reference_wav_path` / `prompt_*` 인자로 바꾸면 됨.

| 셀 | 내용 |
|---|---|
| 1 | 헤더 (목적: ref wav 클로닝, Controllable vs Ultimate 모드 설명) |
| 2 | `!nvidia-smi` |
| 3 | Drive 마운트 + `MyDrive/VoiceClone/refs/`, `MyDrive/VoiceClone/VoxCPM2/generated/` |
| 4 | `pip install -q voxcpm gradio soundfile` |
| 5 | VoxCPM2 로드 (`load_denoiser=False`, `optimize=False`, `lru_cache`) |
| 6 | `clone_voice(text, ref_path, prompt_text=None, style=None)` 헬퍼 — 두 모드 자동 분기 |
| 7 | 단일 합성 (Controllable / Ultimate 비교) |
| 8 | Gradio UI: ref wav 업로드/Drive 선택 + (선택) prompt_text + 합성 텍스트 + 스타일 |
| 9 | 저장 wav 목록 |

### 헬퍼 자동 분기 로직
```python
def clone_voice(text, ref_path, prompt_text=None, style=None):
    text_full = f"({style}){text}" if style else text
    if prompt_text:  # Ultimate Cloning
        return model.generate(
            text=text_full,
            prompt_wav_path=ref_path,
            prompt_text=prompt_text,
            reference_wav_path=ref_path,  # similarity 강화
        )
    else:            # Controllable Cloning
        return model.generate(
            text=text_full,
            reference_wav_path=ref_path,
        )
```

---

## 7. 명령줄 사용도 가능 (참고)

```bash
# Voice cloning (reference audio)
voxcpm clone --text "..." --reference-audio path/to/voice.wav --output out.wav

# Ultimate cloning (prompt audio + transcript)
voxcpm clone --text "..." \
  --prompt-audio path/to/voice.wav --prompt-text "transcript" \
  --reference-audio path/to/voice.wav \
  --output out.wav
```

---

## 8. 결정 대기 사항

- 노트북에 **Whisper 자동 전사** 셀을 끼워넣을지 (Ultimate Cloning 모드용 transcript 자동 생성)
- 또는 Controllable만 지원하고 단순하게 갈지 (transcript 입력 칸 없음)
