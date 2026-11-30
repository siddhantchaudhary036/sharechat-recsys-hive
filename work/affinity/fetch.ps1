# Fetch affinity GPU outputs from chow volume ts-sharechat:/affinity/out to out/affinity/ (V2 + test preds + model + result).
#   powershell -File work/affinity/fetch.ps1 scaff_v2_s31 scaff_v2_s32
$env:MODAL_PROFILE = 'modal-acct-c'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
Set-Location (Join-Path $PSScriptRoot '..\..')
foreach ($t in $args) {
  foreach ($s in '_v2.npy', '_test.npy', '_model.json', '_result.json') {
    modal volume get ts-sharechat "/affinity/out/$t$s" "out/affinity/$t$s" --force 2>&1 | Select-Object -Last 1
  }
}
