<#
Snimanje jednog sudionika s fiksnim postavkama protokola.

    .\scripts\snimi.ps1 S01                 sudionik bez naočala
    .\scripts\snimi.ps1 S02 -Naocale clear  sudionik vozi s dioptrijskim naočalama
    .\scripts\snimi.ps1 S00 -Proba          skraćena proba (~5 min), nije dio skupa podataka
    .\scripts\snimi.ps1 S03 -Sesija 2       ponovno snimanje nakon prekida

Šifra je uvijek S + dvije znamenke; ime sudionika nikada ne ide u naredbu ni u bilješke.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidatePattern('^S\d{2}$')][string]$Sudionik,
    [ValidateSet('none', 'clear')][string]$Naocale = 'none',
    [string]$Sesija = '1',
    [switch]$Proba,
    [string]$Svjetlo = 'NIR 860nm on, dnevno svjetlo',
    [string]$Postav = 'parkirani auto, Fakultet informatike, stup upravljaca, 70 cm',
    [string]$Biljeske = '',
    [switch]$Ispis  # samo ispiši naredbu, ne snimaj
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$cues = Join-Path $root 'data\cues_hr'
$session = Join-Path $root "data\sessions\$Sudionik\session_$Sesija"

if (-not (Test-Path (Join-Path $cues 'cues.json'))) { throw "Nema hrvatskih uputa u $cues. Pokreni src\data_collection\make_cues_hr.py." }
if ((Test-Path $session) -and (Get-ChildItem $session | Select-Object -First 1)) { throw "$session vec postoji. Za ponovno snimanje koristi -Sesija 2." }
$freeGb = [math]::Round((Get-PSDrive -Name (Split-Path -Qualifier $root).TrimEnd(':')).Free / 1GB)
if ($freeGb -lt 15) { throw "Na disku je slobodno samo $freeGb GB; snimka treba oko 10 GB." }
$envFile = Join-Path $root '.env'
if (-not (Test-Path $envFile) -or -not (Select-String -Path $envFile -Pattern '^USE_BASLER_CAMERA=(1|true)' -Quiet)) { throw ".env ne ukljucuje Basler kameru." }
if (Select-String -Path $envFile -Pattern '^BASLER_(EXPOSURE_US|GAIN)=auto' -Quiet) { throw "Ekspozicija ili pojacanje u .env su 'auto'; pokreni camera_setup.py." }

$arguments = @(
    (Join-Path $root 'src\data_collection\record_session.py'),
    '--subject', $Sudionik, '--session', $Sesija, '--consent-confirmed',
    '--cue-audio-dir', $cues, '--glasses', $Naocale,
    '--lighting', $Svjetlo, '--setup', $Postav
)
# PowerShell 5.1 drops empty arguments, which would leave --notes without a value
if ($Biljeske) { $arguments += @('--notes', $Biljeske) }
if ($Proba) { $arguments += '--quick' }

Write-Host "Sudionik $Sudionik, sesija $Sesija, naocale $Naocale$(if ($Proba) { ', PROBA' }); slobodno $freeGb GB"
if ($Ispis) { Write-Host "$python $($arguments -join ' ')"; return }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Snimanje nije uspjelo (izlazni kod $LASTEXITCODE)." }
Write-Host ""
Write-Host "Gotovo. Kad nitko ne snima, pokreni:  .\scripts\obradi.ps1 $Sudionik$(if ($Sesija -ne '1') { " -Sesija $Sesija" })"
