# Loads .env into this process, then starts the inference service.
Set-Location $PSScriptRoot
foreach ($line in Get-Content .env) {
    if ($line -match '^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$') {
        Set-Item "env:$($Matches[1])" $Matches[2].Trim('"')
    }
}
if (-not (Test-Path $env:GOOGLE_APPLICATION_CREDENTIALS)) {
    Write-Error "Key file not found: $env:GOOGLE_APPLICATION_CREDENTIALS"; exit 1
}
python -m etanim_inference