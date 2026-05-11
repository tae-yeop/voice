# Qwen3-TTS Voice Cloning — 사전 조사

작성일: 2026-05-10
대상 리포: `c:\workspace\voice\Qwen3-TTS` ([QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS))
목적: **확보한 보이스 wav를 ref로 두고 같은 보이스로 계속 TTS** 를 뽑는 클로닝 노트북을 만들기 전, Qwen3-TTS 모델 구조 파악.

---

## 1. 결론 (요약)

- **학습/파인튜닝 불필요**. **Zero-shot 클로닝**으로 충분 (3초 wav면 시작 가능, 5–15초 권장).
- Qwen3-TTS는 **3개 변종 모델**이 있고 **기능이 코드 레벨에서 배타적**으로 분리됨.
- 우리 케이스 = "확보한 wav로 같은 보이스 계속 합성" → **`Qwen3-TTS-12Hz-1.7B-Base` 만** 쓰면 됨.

---

## 2. 모델 변종 3종 — 코드가 직접 막아놓은 기능 매트릭스

| 모델 | `generate_voice_design` | `generate_voice_clone` | `generate_custom_voice` |
|---|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | ✅ | ❌ `ValueError` | ❌ `ValueError` |
| **`Qwen3-TTS-12Hz-1.7B-Base`** | ❌ `ValueError` | **✅** | ❌ `ValueError` |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | ❌ `ValueError` | ❌ `ValueError` | ✅ (9 프리셋) |

소스 위치 — `qwen_tts/inference/qwen3_tts_model.py`:

```python
# line 401  — create_voice_clone_prompt
if self.model.tts_model_type != "base":
    raise ValueError("...does not support create_voice_clone_prompt...")

# line 548  — generate_voice_clone
if self.model.tts_model_type != "base":
    raise ValueError("...does not support generate_voice_clone...")

# line 686  — generate_voice_design
if self.model.tts_model_type != "voice_design":
    raise ValueError("...does not support generate_voice_design...")

# line 788  — generate_custom_voice
if self.model.tts_model_type != "custom_voice":
    raise ValueError("...does not support generate_custom_voice...")
```

→ **VoiceDesign 모델은 클로닝을 못 한다.** 호출하면 ValueError.

---

## 3. 자주 헷갈리는 점 — Q&A

### Q1. VoiceDesign 모델로 바로 TTS 가능한가?
**A. 가능하다.** `generate_voice_design(text, language, instruct)` 한 번 호출 = 보이스 1개 + 그 보이스로 합성된 텍스트 wav 1개.

### Q2. VoiceDesign 으로 같은 보이스를 계속 재사용할 수 있는가?
**A. 못 한다.** VoiceDesign은 **매 호출마다 미세하게 다른 보이스**를 샘플링한다. instruction이 같아도 동일한 보이스 보장 안 됨. 클로닝 메서드가 모델 타입 체크에서 `ValueError`로 막힌다.

### Q3. 그럼 같은 보이스를 고정해서 계속 쓰려면?
**A. "Voice Design then Clone" 워크플로** — README 공식 섹션:

```
[VoiceDesign]                                    [Base]
1회 호출 → ref.wav 하나 확보            ─────►   create_voice_clone_prompt(ref.wav, ref_text)
("내가 좋아하는 보이스" 한 개 고정)              generate_voice_clone(text=..., voice_clone_prompt=...)
                                                  × 무한 반복 (같은 보이스 보장)
```

### Q4. VoiceDesign 모델은 Base 기능을 포함하는가?
**A. 아니다.** 두 모델은 별개의 체크포인트이고, 코드에서 `tts_model_type` 으로 호출 가능 메서드를 강제 분리한다.

### Q5. 우리 케이스(이미 보이스 wav 확보)에 VoiceDesign이 필요한가?
**A. 불필요.** 이미 VoxCPM2 / Qwen3-VoiceDesign / MOSS 등으로 만든 ref wav가 있으면 **Base 모델 한 개만 로드**하고 그 wav를 `ref_audio`로 넘기면 끝.

---

## 4. 핵심 API — Base 모델 클로닝

### 4.1 한 번 호출
```python
from qwen_tts import Qwen3TTSModel
import torch

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",   # T4 = no flash-attn 2
)

wavs, sr = tts.generate_voice_clone(
    text="합성할 문장",
    language="Korean",            # Auto / Chinese / English / Japanese / Korean / German / French / Russian / Portuguese / Spanish / Italian
    ref_audio="my_voice.wav",     # path / URL / base64 / (np.ndarray, sr)
    ref_text="레퍼런스 wav의 정확한 transcript",
    x_vector_only_mode=False,     # True면 ref_text 불필요(품질↓)
    # 일반 generate kwargs도 전부 통과
    max_new_tokens=2048,
    temperature=0.9, top_p=1.0, top_k=50, repetition_penalty=1.05,
)
```

### 4.2 같은 보이스 여러 번 — 프롬프트 캐싱 (권장)
```python
# ref 처리는 한 번만
prompt = tts.create_voice_clone_prompt(
    ref_audio="my_voice.wav",
    ref_text="...",
    x_vector_only_mode=False,
)

# 이후 합성은 prompt만 재사용 → 빠름 + 일관됨
wavs, sr = tts.generate_voice_clone(
    text=["문장1", "문장2", "문장3"],
    language=["Korean", "Korean", "English"],
    voice_clone_prompt=prompt,
)
```

### 4.3 `ref_audio` 입력 형태 4가지
- 로컬 파일 경로 (`"./ref.wav"`)
- URL (`"https://.../ref.wav"`)
- base64 string
- `(numpy_array, sample_rate)` 튜플

### 4.4 `x_vector_only_mode`
- `False` (기본): ref_audio + ref_text 모두 사용 (ICL 모드, 품질↑)
- `True`: speaker x-vector만 추출 → ref_text 불필요. **품질은 조금 떨어짐**.

---

## 5. 학습(파인튜닝)이 필요한 경우 — 옵션

`finetuning/sft_12hz.py` — **단일 화자 SFT**.

언제 쓰나:
- zero-shot 클로닝 품질이 부족할 때 (특정 화자에 대해 더 정확한 timbre/prosody 필요)
- 동일 화자 발화 데이터가 충분할 때 (수십~수백 발화 + transcript)

워크플로 (참고만):
```
1) JSONL 작성 — {audio, text, ref_audio} 라인별 1개
2) python prepare_data.py    --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz ...
   → audio_codes 추출
3) python sft_12hz.py        --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base
                             --batch_size 32 --lr 2e-6 --num_epochs 10 ...
   → output/checkpoint-epoch-N
4) Qwen3TTSModel.from_pretrained("output/checkpoint-epoch-2")
   → generate_custom_voice(speaker="speaker_test", ...)
```

**우리는 일단 zero-shot 클로닝으로 시작 → 부족하면 파인튜닝 검토.** Colab T4에선 batch_size 32 / 10 epochs는 빡빡하므로 어차피 파인튜닝은 별도 환경 권장.

---

## 6. T4 Colab 환경 메모

- Qwen3-TTS-Base 1.7B bf16 ≈ ~3.4GB → **VRAM 여유 충분**.
- `attn_implementation="sdpa"` (flash-attn2 미지원).
- 의존성: `pip install -q -U qwen-tts` 한 줄로 끝 (transformers 등 자동 끌어옴).
- 출력 SR: 24kHz.

---

## 7. 만들 노트북 구상 — `Qwen3_VoiceClone_Colab_T4.ipynb`

| 셀 | 내용 |
|---|---|
| 1 | 헤더 (목적: 확보한 ref wav로 같은 보이스 계속 TTS) |
| 2 | `!nvidia-smi` |
| 3 | Drive 마운트 + `MyDrive/VoiceClone/refs/`, `MyDrive/VoiceClone/Qwen3/generated/` |
| 4 | `pip install -q -U qwen-tts gradio soundfile` |
| 5 | Base 모델 로드 (bf16 + sdpa, `lru_cache`) |
| 6 | `clone_voice(text, language, ref_path, ref_text)` 헬퍼 |
| 7 | `create_voice_clone_prompt`로 ref 캐싱 → batch 합성 데모 |
| 8 | 단일 합성 (퀵 테스트) |
| 9 | Gradio UI (ref wav 업로드/Drive 선택 + ref_text + 합성 텍스트) |
| 10 | 저장 wav 목록 |

### 결정해야 할 옵션 — `ref_text` 처리

| 안 | 설명 | 장단점 |
|---|---|---|
| A | **수동 입력** | 정확도 ↑, 매번 transcript 적어야 함 |
| B | **`x_vector_only_mode=True`** | transcript 불필요, **품질 살짝 ↓** |
| C | **Whisper 자동 전사 셀 추가** | 편의성 ↑, 노트북 무거워짐(+ Whisper 모델 로드) |

→ 사용자 결정 대기 중.

---

## 8. 참고 — 다른 두 모델은 언제 쓰나 (요약)

- **VoiceDesign** 모델: 처음 보이스를 *디자인*할 때만 (instruction → wav). 우리는 이미 wav 확보했으므로 이 노트북에서는 안 씀. → 별도 노트북 [`Qwen3_TTS_VoiceDesign_Colab_T4.ipynb`](../Qwen3_TTS_VoiceDesign_Colab_T4.ipynb) 참고.
- **CustomVoice** 모델: 9개 프리셋 보이스(한국어 *Sohee* 포함) 중 하나로 합성. instruction으로 감정/스타일만 제어. ref wav 필요 없음. → 우리 클로닝 시나리오와 무관.
