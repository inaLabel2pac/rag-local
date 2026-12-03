param([string]$Manifest = (Join-Path $PSScriptRoot 'models_manifest.json'))
$ErrorActionPreference = 'Stop'
python (Join-Path $PSScriptRoot 'check_offline.py') --root $PSScriptRoot --manifest $Manifest
if ($LASTEXITCODE -ne 0) { throw 'Проверка автономного пакета не пройдена' }
python -m pip install --no-index --disable-pip-version-check --find-links (Join-Path $PSScriptRoot 'wheelhouse') -r (Join-Path $PSScriptRoot 'requirements.lock')
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить пакеты из wheelhouse' }
Write-Host 'Python-пакеты установлены. Ollama/OCR и модели проверьте отдельно по OFFLINE_INSTALL.md.'
