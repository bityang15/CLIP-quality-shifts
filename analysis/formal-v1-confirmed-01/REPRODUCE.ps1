$ErrorActionPreference = 'Stop'
$repositoryPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$analysisPath = $PSScriptRoot
$analysisPython = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
Set-Location -LiteralPath $repositoryPath

# The isolated plotting dependencies are recorded in analysis_environment.json.
$env:PYTHONPATH = Join-Path $repositoryPath 'env\paper-libs'
$env:MPLCONFIGDIR = Join-Path $analysisPath 'tmp\mpl_cache'
& $analysisPython (Join-Path $analysisPath 'build_analysis.py')
if ($LASTEXITCODE -ne 0) { throw 'Numerical analysis failed' }

# Existing Clean assets can be reused. This only applies frozen image operations.
$env:PYTHONPATH = $repositoryPath
& (Join-Path $repositoryPath 'env\course-v1\Scripts\python.exe') (Join-Path $analysisPath 'prepare_examples.py')
if ($LASTEXITCODE -ne 0) { throw 'Formal image hash verification failed' }

$env:PYTHONPATH = Join-Path $repositoryPath 'env\paper-libs'
& $analysisPython (Join-Path $analysisPath 'render_figures.py')
if ($LASTEXITCODE -ne 0) { throw 'Figure rendering failed' }
& $analysisPython (Join-Path $analysisPath 'write_reports.py')
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
& $analysisPython (Join-Path $analysisPath 'validate_analysis.py')
if ($LASTEXITCODE -ne 0) { throw 'Analysis validation failed' }
