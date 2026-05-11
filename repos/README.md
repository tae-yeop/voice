# Third-party open-source repositories

이 디렉터리에는 실험/참고용으로 클론한 외부 오픈소스 저장소가 들어갑니다.

원본 저장소 전체는 이 프로젝트 GitHub 저장소에 포함하지 않습니다. 대신
`third-party-repos.json`에 원격 URL, 브랜치, 현재 확인한 커밋을 기록하고,
다른 컴퓨터에서는 아래 스크립트로 다시 클론합니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\clone-third-party.ps1
```

## 현재 기록된 저장소

| Path | Remote | Branch | Pinned commit |
| --- | --- | --- | --- |
| `repos/fish-speech` | `https://github.com/fishaudio/fish-speech` | `main` | `3dd1f85` |
| `repos/MeanVC` | `https://github.com/ASLP-lab/MeanVC.git` | `main` | `b070245` |
| `repos/MOSS-TTS` | `https://github.com/OpenMOSS/MOSS-TTS.git` | `main` | `fd7dac7` |
| `repos/Qwen3-TTS` | `https://github.com/QwenLM/Qwen3-TTS` | `main` | `022e286` |
| `repos/VoxCPM` | `https://github.com/OpenBMB/VoxCPM.git` | `main` | `19b6bf7` |

## 갱신 규칙

1. 새 외부 저장소를 `repos/<name>`에 클론합니다.
2. `repos/third-party-repos.json`에 `name`, `path`, `url`, `branch`, `commit`을 추가합니다.
3. 외부 저장소의 소스 자체는 루트 Git에 커밋하지 않습니다.
4. 특정 버전 재현이 중요하면 `commit`을 최신 확인 커밋으로 갱신합니다.
