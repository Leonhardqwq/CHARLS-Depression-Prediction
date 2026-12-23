[CmdletBinding()]
param(
    [switch]$Clean,
    [string]$FigDir
)

$ErrorActionPreference = "Stop"
$reportDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "."))
$repoDir = [System.IO.Path]::GetFullPath((Join-Path $reportDir ".."))
$buildDir = [System.IO.Path]::GetFullPath((Join-Path $reportDir ".build"))
$mainFile = Join-Path $reportDir "main.tex"
$pdfFile = Join-Path $reportDir "report.pdf"
$figPathFile = Join-Path $buildDir "figpath.tex"
$figureNames = @("roc.png", "pr.png", "cal_dca.png", "shap_bar.png")

function Assert-ChildPath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Parent
    )
    $separator = [string][System.IO.Path]::DirectorySeparatorChar
    $normalizedPath = [System.IO.Path]::GetFullPath($Path).TrimEnd($separator.ToCharArray())
    $normalizedParent = [System.IO.Path]::GetFullPath($Parent).TrimEnd($separator.ToCharArray())
    if (-not $normalizedPath.StartsWith($normalizedParent + $separator, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate outside the report directory: $normalizedPath"
    }
}

function Test-FigureSet {
    param([Parameter(Mandatory = $true)][string]$Directory)
    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
        return $false
    }
    foreach ($name in $figureNames) {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $name) -PathType Leaf)) {
            return $false
        }
    }
    return $true
}

function Resolve-FigureDirectory {
    param([Parameter(Mandatory = $true)][string]$InputPath)
    if ([System.IO.Path]::IsPathRooted($InputPath)) {
        return [System.IO.Path]::GetFullPath($InputPath)
    }
    $fromCurrent = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $InputPath))
    if (Test-Path -LiteralPath $fromCurrent -PathType Container) {
        return $fromCurrent
    }
    return [System.IO.Path]::GetFullPath((Join-Path $reportDir $InputPath))
}

function Convert-ToTexFigurePath {
    param([Parameter(Mandatory = $true)][string]$Directory)
    $full = [System.IO.Path]::GetFullPath($Directory).TrimEnd('\')
    $reportPrefix = $reportDir.TrimEnd('\') + '\'
    $repoPrefix = $repoDir.TrimEnd('\') + '\'
    if ($full.StartsWith($reportPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        $relative = $full.Substring($reportPrefix.Length)
        if ([string]::IsNullOrWhiteSpace($relative)) {
            return "."
        }
        return ($relative -replace '\\', '/')
    }
    if ($full.StartsWith($repoPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        $relative = $full.Substring($repoPrefix.Length) -replace '\\', '/'
        return "../$relative"
    }
    return ($full -replace '\\', '/')
}

if (-not (Test-Path -LiteralPath $mainFile -PathType Leaf)) {
    throw "Missing LaTeX source: $mainFile"
}

if ($Clean) {
    Assert-ChildPath -Path $buildDir -Parent $reportDir
    Assert-ChildPath -Path $pdfFile -Parent $reportDir
    if (Test-Path -LiteralPath $buildDir) {
        Remove-Item -LiteralPath $buildDir -Recurse -Force
    }
    if (Test-Path -LiteralPath $pdfFile) {
        Remove-Item -LiteralPath $pdfFile -Force
    }
    Write-Host "Cleaned report/.build/ and report/report.pdf."
    exit 0
}

New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
if (Test-Path -LiteralPath $figPathFile) {
    Remove-Item -LiteralPath $figPathFile -Force
}

$selectedFigureDirectory = $null
$selectedFigureSpec = $null
$explicitFigureDirectory = $PSBoundParameters.ContainsKey("FigDir") -and -not [string]::IsNullOrWhiteSpace($FigDir)

if ($explicitFigureDirectory) {
    $candidate = Resolve-FigureDirectory -InputPath $FigDir
    if (Test-FigureSet -Directory $candidate) {
        $selectedFigureDirectory = $candidate
        $selectedFigureSpec = Convert-ToTexFigurePath -Directory $candidate
    }
}
else {
    $localFigureDirectory = Join-Path $reportDir "fig"
    if (Test-FigureSet -Directory $localFigureDirectory) {
        $selectedFigureDirectory = [System.IO.Path]::GetFullPath($localFigureDirectory)
        $selectedFigureSpec = "fig"
    }
    else {
        $runsDir = Join-Path $repoDir "runs"
        $runCandidates = Get-ChildItem -LiteralPath $runsDir -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
        foreach ($run in $runCandidates) {
            $resultsFile = Join-Path $run.FullName "results.json"
            $candidateFigureDirectory = Join-Path $run.FullName "fig"
            if (-not (Test-Path -LiteralPath $resultsFile -PathType Leaf)) {
                continue
            }
            try {
                $results = Get-Content -LiteralPath $resultsFile -Raw | ConvertFrom-Json
                $finished = [string]$results.settings.finished
            }
            catch {
                continue
            }
            if ([string]::IsNullOrWhiteSpace($finished)) {
                continue
            }
            if (Test-FigureSet -Directory $candidateFigureDirectory) {
                $selectedFigureDirectory = [System.IO.Path]::GetFullPath($candidateFigureDirectory)
                $selectedFigureSpec = "../runs/$($run.Name)/fig"
                break
            }
        }
    }
}

if ($null -ne $selectedFigureSpec) {
    $figPathLine = "\renewcommand{\figdir}{$selectedFigureSpec}"
    Set-Content -LiteralPath $figPathFile -Value $figPathLine -Encoding utf8
    Write-Host "Using figure directory: $selectedFigureDirectory"
}
else {
    Write-Host "No complete figure set found. Using LaTeX fallback boxes."
}

Push-Location $reportDir
try {
    $xelatexArgs = @(
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        "-output-directory=$buildDir",
        $mainFile
    )

    & xelatex @xelatexArgs
    if ($LASTEXITCODE -ne 0) { throw "First XeLaTeX run failed with exit code $LASTEXITCODE." }

    & bibtex ".build/main"
    if ($LASTEXITCODE -ne 0) { throw "BibTeX run failed with exit code $LASTEXITCODE." }

    & xelatex @xelatexArgs
    if ($LASTEXITCODE -ne 0) { throw "Second XeLaTeX run failed with exit code $LASTEXITCODE." }

    & xelatex @xelatexArgs
    if ($LASTEXITCODE -ne 0) { throw "Third XeLaTeX run failed with exit code $LASTEXITCODE." }

    $builtPdf = Join-Path $buildDir "main.pdf"
    if (-not (Test-Path -LiteralPath $builtPdf -PathType Leaf)) {
        throw "XeLaTeX did not create the expected file: $builtPdf"
    }
    Copy-Item -LiteralPath $builtPdf -Destination $pdfFile -Force
    Write-Host "Created $pdfFile. Intermediate files remain in report/.build/."
}
finally {
    Pop-Location
}
