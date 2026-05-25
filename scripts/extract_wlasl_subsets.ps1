# Extract MediaPipe skeletons for WLASL 2000 / 1000 / 300 / 100 (nested subsets).
# Run from hspm_slr/:  .\scripts\extract_wlasl_subsets.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

$Py = "python"
$AnnDir = "..\Dataset\wlasl"
$Videos = "..\Dataset\wlasl\videos"
$SkelOut = "data\wlasl\skeletons"
$Classes = "..\Dataset\wlasl\wlasl_class_list.txt"

foreach ($n in @(2000, 1000, 300, 100)) {
    $csv = "..\Dataset\wlasl\wlasl${n}_all.csv"
    if (-not (Test-Path $csv)) {
        & $Py ..\prep_wlasl_csv.py --ann "$AnnDir\nslt_$n.json" --classes $Classes --split all --out $csv
    }
}

# Subsets are nested; 2000 covers all videos. Later passes only fill gaps.
foreach ($n in @(2000, 1000, 300, 100)) {
    $csv = "..\Dataset\wlasl\wlasl${n}_all.csv"
    Write-Host "=== WLASL$n : $csv -> $SkelOut ===" -ForegroundColor Cyan
    & $Py scripts/extract_skeletons.py `
        --csv $csv `
        --video-root $Videos `
        --out $SkelOut `
        --num-joints 143 `
        --num-frames 64 `
        --video-col video `
        --skip-existing
}

Write-Host "Done. Skeletons:" (Get-ChildItem $SkelOut -Filter *.npy).Count
