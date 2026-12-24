[CmdletBinding()]
param(
    [switch]$Clean,
    [string]$FigDir,
    [string]$MLFigDir,
    [string]$CausalFigDir
)

$ErrorActionPreference = "Stop"
$reportDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "."))
$repoDir = [System.IO.Path]::GetFullPath((Join-Path $reportDir ".."))
$buildDir = [System.IO.Path]::GetFullPath((Join-Path $reportDir ".build"))
$mainFile = Join-Path $reportDir "main.tex"
$pdfFile = Join-Path $reportDir "report.pdf"
$figPathFile = Join-Path $buildDir "figpath.tex"
# Never combine incomplete figure sets from different runs of one stage.
$mlFigures = @("roc.png", "shap_bar.png", "cal_dca.png")
$causalFigures = @("fig2_ate_estimators.png", "fig3_cate_policy.png")

function Assert-ChildPath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Parent
    )
    $separator = [string][System.IO.Path]::DirectorySeparatorChar
    $normalizedPath = [System.IO.Path]::GetFullPath($Path).TrimEnd($separator.ToCharArray())
    $normalizedParent = [System.IO.Path]::GetFullPath($Parent).TrimEnd($separator.ToCharArray())
    if (-not $normalizedPath.StartsWith($normalizedParent + $separator, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate outside ${Parent}: $normalizedPath"
    }
}

function Assert-LocalPath {
    param([string]$Path)
    Assert-ChildPath -Path $Path -Parent $repoDir
    for ($item = $Path; $item -and $item -ne $repoDir; $item = [IO.Path]::GetDirectoryName($item)) {
        if ((Test-Path -LiteralPath $item) -and ((Get-Item -LiteralPath $item -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Unexpected linked path: $item"
        }
    }
}

function Test-FigureSet {
    param([string]$Directory, [string[]]$Names)
    Assert-LocalPath $Directory
    foreach ($name in $Names) {
        $path = Join-Path $Directory $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
        Assert-LocalPath $path
        # Avoid reading a partially written PNG during automatic discovery.
        $stream = [IO.File]::OpenRead($path)
        try {
            if ($stream.Length -lt 45) { return $false }
            $buf = New-Object byte[] 8
            [void]$stream.Read($buf, 0, 8)
            if ([BitConverter]::ToString($buf) -ne "89-50-4E-47-0D-0A-1A-0A") { return $false }
            $stream.Position = $stream.Length - 8
            [void]$stream.Read($buf, 0, 8)
            if ([BitConverter]::ToString($buf) -ne "49-45-4E-44-AE-42-60-82") { return $false }
        }
        finally { $stream.Dispose() }
    }
    return $true
}

function Test-FinishedRun {
    param([string]$Path, [string]$Stage)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    Assert-LocalPath $Path
    try {
        $result = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($Stage -eq "ML") {
            return (-not [string]::IsNullOrWhiteSpace($result.settings.finished) -and
                    $result.flow.included -gt 0 -and $result.metrics.LR -and
                    $result.metrics.XGBoost -and $result.shap_top -and $result.dca)
        }
        return (-not [string]::IsNullOrWhiteSpace($result.audit.finished_utc) -and
                $result.flow.age45_final_rows -gt 0 -and $result.exposures.no_pain.policy -and
                $result.exposures.no_iadl.policy -and $result.target_trial_emulation)
    }
    catch { return $false }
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
    throw "Expected a figure directory inside the repository."
}

if (-not (Test-Path -LiteralPath $mainFile -PathType Leaf)) {
    throw "Missing LaTeX source: $mainFile"
}

foreach ($path in @($buildDir, $pdfFile, $figPathFile)) {
    Assert-ChildPath -Path $path -Parent $reportDir
    if ((Test-Path -LiteralPath $path) -and ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Unexpected link in report output: $path"
    }
}

if ($Clean) {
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

function Find-FigureDirectory {
    param([string]$Stage, [string[]]$Names, [string]$Override, [string]$Pattern, [string]$Json)
    if (-not [string]::IsNullOrWhiteSpace($Override)) {
        $candidate = Resolve-FigureDirectory $Override
        if (Test-FigureSet $candidate $Names) { return $candidate }
        return $null
    }
    $local = Join-Path $reportDir "fig"
    if (Test-FigureSet $local $Names) { return $local }

    $runs = Join-Path $repoDir "runs"
    if (-not (Test-Path -LiteralPath $runs -PathType Container)) { return $null }
    Assert-LocalPath $runs
    $folders = Get-ChildItem -LiteralPath $runs -Filter $Pattern -Directory | Sort-Object Name -Descending
    foreach ($run in $folders) {
        if ($run.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
        $candidate = Join-Path $run.FullName "fig"
        try {
            if ((Test-FigureSet $candidate $Names) -and (Test-FinishedRun (Join-Path $run.FullName $Json) $Stage)) {
                return $candidate
            }
        }
        catch { Write-Verbose "Skipping unavailable $Stage run $($run.Name)." }
    }
    return $null
}

function Get-FigureSpec {
    param([string]$Stage, [string]$Directory)
    if (-not $Directory) {
        Write-Host "$Stage figures unavailable. Using placeholder boxes."
        return ".build/no-$Stage-figures"
    }
    $relative = Convert-ToTexFigurePath $Directory
    if ($relative -match '[{}%#$^~&\r\n]') { throw "Unsupported TeX characters in figure directory." }
    Write-Host "Using $Stage figures: $relative"
    return $relative
}

# -FigDir keeps the original causal override and can also hold both sets.
# Use -MLFigDir and -CausalFigDir to pin the two stages independently.
if ($FigDir) {
    if (-not $CausalFigDir) { $CausalFigDir = $FigDir }
    if (-not $MLFigDir -and (Test-FigureSet (Resolve-FigureDirectory $FigDir) $mlFigures)) { $MLFigDir = $FigDir }
}
$ml = Find-FigureDirectory "ML" $mlFigures $MLFigDir "2026*" "results.json"
$causal = Find-FigureDirectory "causal" $causalFigures $CausalFigDir "causal_*" "causal_results.json"
$mlSpec = Get-FigureSpec "ML" $ml
$causalSpec = Get-FigureSpec "causal" $causal
@(
    "\renewcommand{\mlfigdir}{$mlSpec}"
    "\renewcommand{\causalfigdir}{$causalSpec}"
    # The Chinese typeset labels in main.tex depend on the exact order and
    # geometry of this aggregate chart. Leave any other run's own labels intact.
    if ($ml -and (Get-FileHash -LiteralPath (Join-Path $ml "shap_bar.png") -Algorithm SHA256).Hash -eq
        "AED4302BCADAE43232DE8CBBD46BCEEA2B40030894F12BD7C889B4533FC9D023") {
        "\def\localizedshap{}"
    }
) | Set-Content -LiteralPath $figPathFile -Encoding utf8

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
