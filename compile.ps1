# PowerShell script to compile the LaTeX presentation using xelatex
# Required for fontspec and system fonts (Segoe UI)

$FileName = "presentation"
$ErrorActionPreference = "Stop"

Write-Host "Starting compilation of $FileName.tex..." -ForegroundColor Cyan

try {
    # Typically 3 passes are needed for Beamer to resolve progress bars and navigation
    for ($i = 1; $i -le 3; $i++) {
        Write-Host "`n--- Pass $i of 3 ---" -ForegroundColor Yellow
        xelatex.exe -interaction=nonstopmode "$FileName.tex"
        
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Compilation failed on pass $i. Check $FileName.log for details." -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }

    Write-Host "`nCompilation successful! Created $FileName.pdf" -ForegroundColor Green
}
catch {
    Write-Host "`nAn error occurred: $_" -ForegroundColor Red
    exit 1
}
