# Build paper/main.pdf: refresh the numbers from outputs/, then LaTeX + BibTeX.
#   powershell -ExecutionPolicy Bypass -File paper\build.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$tex = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
if (Test-Path $tex) { $env:PATH = "$tex;$env:PATH" }

& "$root\.venv\Scripts\python.exe" "$root\scripts\paper_numbers.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Push-Location $PSScriptRoot
try {
    # Copy every figure main.tex uses from outputs/ into paper/figures/ (keeps the folder Overleaf-ready)
    New-Item -ItemType Directory -Force figures | Out-Null
    $figs = Select-String -Path main.tex -Pattern '\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}' -AllMatches |
        ForEach-Object { $_.Matches } | ForEach-Object { $_.Groups[1].Value }
    foreach ($f in $figs) { Copy-Item "$root\outputs\$f" "figures\$f" -Force }

    # Zip of everything Overleaf needs: upload via New Project > Upload Project
    $zip = "$PSScriptRoot\overleaf.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Compress-Archive -Path main.tex, references.bib, numbers.tex, figures -DestinationPath $zip


    foreach ($step in "pdflatex", "bibtex", "pdflatex", "pdflatex") {
        if ($step -eq "bibtex") { bibtex main | Out-Null }
        else { pdflatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null }
        if ($LASTEXITCODE) { Write-Host "$step failed: see paper\main.log"; exit $LASTEXITCODE }
    }
    Write-Host "Built paper\main.pdf"
} finally { Pop-Location }
