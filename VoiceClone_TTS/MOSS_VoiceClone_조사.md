# MOSS-TTS Voice Cloning — 사전 조사

작성일: 2026-05-10
대상 리포: `c:\workspace\voice\MOSS-TTS` ([OpenMOSS-Team/MOSS-TTS](https://github.com/OpenMOSS-Team/MOSS-TTS))
목적: 확보한 보이스 wav를 ref로 두고 같은 보이스로 계속 TTS 합성하는 클로닝 노트북 작성 전 조사.

---

## 1. 결론 (요약)

- **학습/파인튜닝 불필요**. Zero-shot 클로닝이 기본 기능 (ref wav 한 장만 있으면 됨).
- MOSS-TTS는 **5개 모델 패밀리** — 아키텍처 2종(Delay/Local/Realtime)에 외부 경량 모델 Nano 포함.
- `processor.build_user_message(text=..., reference=["wav"])` 한 줄로 클로닝 — **transcript 불필요**.
- 우리 케이스 = "확보한 wav로 같은 보이스 계속 합성" → **MOSS-TTS (Delay) 또는 MOSS-TTS-Realtime** 이 적합.

---

## 2. MOSS-TTS 패밀리 전체 구조

| 모델 | 아키텍처 | 파라미터 | 보이스 클론 | 파인튜닝 | 특징 |
|---|---|---|---|---|---|
| **MOSS-TTS** | MossTTSDelay | 8B | ✅ | ✅ | 기본 플래그십, 비스트리밍 |
| **MOSS-TTSD** | MossTTSDelay | 8B | ✅ | ✅ | Delay 아키텍처 변형 |
| **MOSS-VoiceGenerator** | MossTTSDelay | 8B | ✅ | ✅ | 다양한 보이스 디자인 특화 |
| **MOSS-SoundEffect** | MossTTSDelay | 8B | ✅ | ✅ | 효과음/배경음 생성 가능 |
| **MOSS-TTS-Local-Transformer** | MossTTSLocal | ? | ✅ | ✅ | Local attention, 빠른 추론 |
| **MOSS-TTS-Realtime** | MossTTSRealtime | 1.7B | ✅ | ✅ | 스트리밍, TTFB 180ms, 멀티턴 |
| **MOSS-TTS-Nano** | LLM (AutoReg) | ~100M | ✅ | ❓ | CPU 4코어 스트리밍, 별도 리포 |

### 파인튜닝 지원 확인 (README News)
- `2026.3.11`: MossTTSDelay 아키텍처 파인튜닝 튜토리얼 추가 (MOSS-TTS/MOSS-TTSD/MOSS-VoiceGenerator/MOSS-SoundEffect 포함)
- `2026.3.16`: MossTTSLocal 아키텍처 파인튜닝 튜토리얼 추가 (MOSS-TTS-Local-Transformer)
- `2026.3.26`: MOSS-TTS-Realtime 파인튜닝 튜토리얼 추가
- **MOSS-TTS-Nano**: 이 리포에 파인튜닝 스크립트 없음. 별도 리포 확인 필요.

### 파인튜닝 스크립트 위치
```
moss_tts_delay/finetuning/sft.py          ← Delay 아키텍처 전체
moss_tts_local/finetuning/sft.py          ← Local-Transformer
moss_tts_realtime/finetuning/sft.py       ← Realtime
```

---

## 3. 클로닝 API

### 3.1 기본 클로닝 (reference wav → 합성)
```python
from transformers import AutoProcessor, AutoModel

processor = AutoProcessor.from_pretrained(
    "OpenMOSS-Team/MOSS-TTS",
    trust_remote_code=True
)
model = AutoModel.from_pretrained(
    "OpenMOSS-Team/MOSS-TTS",
    trust_remote_code=True
).cuda()

# transcript 불필요 — reference 리스트에 wav 경로 전달
conv = [processor.build_user_message(
    text="합성할 문장",
    reference=["my_voice.wav"],   # 리스트 — 멀티 ref 지원
)]

inputs = processor(conv, return_tensors="pt").to("cuda")
output = model.generate(**inputs)
audio = processor.decode(output)
```

### 3.2 멀티 레퍼런스 (여러 wav로 화자 특성 강화)
```python
conv = [processor.build_user_message(
    text="합성할 문장",
    reference=["voice1.wav", "voice2.wav", "voice3.wav"],
)]
```

### 3.3 MOSS-TTS-Realtime (스트리밍)
```python
processor = AutoProcessor.from_pretrained(
    "OpenMOSS-Team/MOSS-TTS-Realtime",
    trust_remote_code=True
)
# 동일 API + 스트리밍 yield 지원
# 멀티턴 대화에서 화자 일관성 유지 내장
```

### 3.4 MOSS-TTS-Nano (CPU 경량)
- 별도 리포: [github.com/OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano)
- HuggingFace: `OpenMOSS-Team/MOSS-TTS-Nano`
- 동일 계열 클로닝 API 사용 추정 (확인 필요)
- 48kHz 스테레오 입출력

---

## 4. T4 Colab 환경 메모

| 모델 | VRAM (bf16) | T4 16GB 가능 여부 |
|---|---|---|
| MOSS-TTS 8B | ~16GB peak | ⚠️ 빡빡 (llama.cpp GGUF 백엔드로 8GB GPU도 가능) |
| MOSS-TTS-Realtime 1.7B | ~3.4GB | ✅ 여유 |
| MOSS-TTS-Nano ~100M | <1GB | ✅ CPU도 가능 |

- 8B bf16 = T4 16GB 한계 근처 → **`llama.cpp` GGUF 백엔드** 또는 **Realtime 1.7B** 권장
- Realtime 1.7B가 T4에서 가장 균형 잡힌 선택 (파인튜닝도 1.7B 베이스라 가벼움)

---

## 5. 다른 모델과 비교

| 항목 | Qwen3-TTS-Base | VoxCPM2 | MOSS-TTS-Realtime |
|---|---|---|---|
| ref transcript | 거의 필수 (또는 품질↓) | Controllable은 불필요 | **불필요** |
| 출력 SR | 24kHz | **48kHz** | 24kHz |
| 모델 크기 | 1.7B | 2B | 1.7B |
| T4 VRAM | ~3.4GB | ~8GB peak | ~3.4GB |
| 스트리밍 | ❌ | ❌ | **✅** (TTFB 180ms) |
| 파인튜닝 | SFT (별도 환경) | LoRA (5–10분 데이터) | SFT (별도 환경) |

---

## 6. 만들 노트북 구상 — `MOSS_VoiceClone_Colab_T4.ipynb`

| 셀 | 내용 |
|---|---|
| 1 | 헤더 (목적: ref wav 클로닝, Realtime vs 8B 선택 설명) |
| 2 | `!nvidia-smi` |
| 3 | Drive 마운트 + `MyDrive/VoiceClone/refs/`, `MyDrive/VoiceClone/MOSS/generated/` |
| 4 | `pip install -q transformers accelerate soundfile gradio` |
| 5 | 모델 선택 (Realtime 권장 / 8B + llama.cpp 옵션) |
| 6 | 모델 로드 (`trust_remote_code=True`, `lru_cache`) |
| 7 | `clone_voice(text, ref_paths)` 헬퍼 |
| 8 | 단일 합성 퀵 테스트 |
| 9 | Gradio UI: ref wav 업로드/Drive 선택 + 합성 텍스트 |
| 10 | 저장 wav 목록 |

### 헬퍼 로직
```python
def clone_voice(text, ref_paths):
    """ref_paths: 단일 str or 리스트"""
    if isinstance(ref_paths, str):
        ref_paths = [ref_paths]
    conv = [processor.build_user_message(text=text, reference=ref_paths)]
    inputs = processor(conv, return_tensors="pt").to("cuda")
    output = model.generate(**inputs)
    return processor.decode(output)
```

---

## 7. 결정 대기 사항

- **모델 선택**: Realtime 1.7B (간단, T4 여유) vs 8B (품질 최고, llama.cpp 필요)
- **Nano 포함 여부**: 별도 리포라 별도 노트북으로 분리할지
