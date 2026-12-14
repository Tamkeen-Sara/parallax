# Step 2: start the local reasoning model (port 8082) and vision model (port 8081) on the GPU and
# wait until both answer. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\workstation\2_models.ps1
# Stop them later with: docker compose -f docker-compose.models.gpu.yml down

$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "STOP: Docker not found. Install Docker Desktop (WSL 2 backend), or see the Ollama fallback in docs\WORKSTATION_SHIFT.md." -ForegroundColor Red; exit 1
}
docker compose -f docker-compose.models.gpu.yml up -d
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: docker compose failed." -ForegroundColor Red; exit 1 }

foreach ($s in @(@{n="reasoning (qwen3-4b)"; p=8082}, @{n="vision (qwen3-vl-2b)"; p=8081})) {
    Write-Host "Waiting for the $($s.n) server on port $($s.p) ..."
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-RestMethod "http://localhost:$($s.p)/v1/models" -TimeoutSec 5 | Out-Null; $ok = $true; break } catch { Start-Sleep 5 }
    }
    if ($ok) { Write-Host "  ready" -ForegroundColor Green }
    else { Write-Host "  not answering after 5 minutes; check: docker compose -f docker-compose.models.gpu.yml logs" -ForegroundColor Red; exit 1 }
}

Write-Host "`nOne test question to the reasoning model:"
$body = @{ model = "qwen3-4b"; messages = @(@{ role = "user"; content = "Reply with the single word ready." }); max_tokens = 20 } | ConvertTo-Json -Depth 4
(Invoke-RestMethod "http://localhost:8082/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
Write-Host "`nModels ready. Next: scripts\workstation\3_campus.ps1" -ForegroundColor Green
