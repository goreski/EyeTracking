<#
Izdvajanje i provjera kvalitete jedne snimke, pa otvaranje preglednog lista uzoraka.

    .\scripts\obradi.ps1 S01
    .\scripts\obradi.ps1 S03 -Sesija 2
    .\scripts\obradi.ps1 -Sve            samo provjera svih snimki i ukupni brojevi

Izdvajanje traje 15-25 minuta i optereti procesor: ne pokreći ga dok netko snima.
#>
param(
    [Parameter(Position = 0)][ValidatePattern('^S\d{2}$')][string]$Sudionik,
    [string]$Sesija = '1',
    [switch]$Sve
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'

if ($Sve) {
    & $python (Join-Path $root 'src\data_collection\check_session.py') (Join-Path $root 'data\sessions\*\session_*')
    return
}
if (-not $Sudionik) { throw "Navedi sifru, npr. .\scripts\obradi.ps1 S01" }
$session = Join-Path $root "data\sessions\$Sudionik\session_$Sesija"
if (-not (Test-Path (Join-Path $session 'session.json'))) { throw "Nema snimke u $session." }

if (-not (Test-Path (Join-Path $session 'extracted\patches.csv'))) {
    & $python (Join-Path $root 'src\data_collection\extract_session.py') $session
    if ($LASTEXITCODE -ne 0) { throw "Izdvajanje nije uspjelo." }
}
& $python (Join-Path $root 'src\data_collection\check_session.py') $session
$sheet = Join-Path $session 'extracted\qc_contact_sheet.png'
if (Test-Path $sheet) { Start-Process $sheet }
