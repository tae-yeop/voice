# Voice workspace

음성/TTS/VC 관련 실험 기록과 로컬 작업 공간입니다.

## Git 관리 원칙

- 이 저장소에는 직접 작성한 문서, 설정, 재현 스크립트만 커밋합니다.
- `repos/` 아래에 클론한 외부 오픈소스 저장소 원본은 커밋하지 않습니다.
- 모델 가중치, 체크포인트, 데이터셋, 음성/영상 산출물, `.env` 같은 비밀 값은 커밋하지 않습니다.

## 다른 컴퓨터에서 외부 오픈소스 저장소 다시 받기

루트 저장소를 클론한 뒤:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\clone-third-party.ps1
```

외부 저장소 목록은 `repos/third-party-repos.json`에서 관리합니다.
