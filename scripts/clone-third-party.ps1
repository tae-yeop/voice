param(
    [string]$ManifestPath = "repos/third-party-repos.json",
    [switch]$SkipPinnedCheckout
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git 명령을 찾을 수 없습니다. Git을 설치한 뒤 다시 실행하세요."
}

$root = Split-Path -Parent $PSScriptRoot
$manifestFullPath = Join-Path $root $ManifestPath

if (-not (Test-Path -LiteralPath $manifestFullPath)) {
    throw "Manifest 파일을 찾을 수 없습니다: $manifestFullPath"
}

$repos = Get-Content -LiteralPath $manifestFullPath -Raw | ConvertFrom-Json

foreach ($repo in $repos) {
    $target = Join-Path $root $repo.path
    $gitDir = Join-Path $target ".git"

    Write-Host "==> $($repo.name)"

    if (Test-Path -LiteralPath $gitDir) {
        Write-Host "이미 존재합니다. 원격 정보를 갱신합니다: $($repo.path)"
        git -C $target fetch --all --tags --prune
    }
    else {
        $parent = Split-Path -Parent $target
        if (-not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Path $parent | Out-Null
        }

        git clone --branch $repo.branch $repo.url $target
    }

    if (-not $SkipPinnedCheckout -and $repo.commit) {
        git -C $target checkout $repo.commit
    }
}

Write-Host "완료: third-party repositories are ready."
