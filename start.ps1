$ErrorActionPreference = 'Stop'
$taskPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$existingPython = Join-Path $PSScriptRoot '../../work/text-classifier-env/Scripts/python.exe'
if (Test-Path -LiteralPath $taskPython) {
    & $taskPython (Join-Path $PSScriptRoot 'app.py')
} elseif (Test-Path -LiteralPath $existingPython) {
    & $existingPython (Join-Path $PSScriptRoot 'app.py')
} else {
    & python (Join-Path $PSScriptRoot 'app.py')
}
