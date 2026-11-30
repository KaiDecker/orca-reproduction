param(
    [ValidateSet('formal', 'pilot', 'synthetic', 'additional', 'summary')]
    [string] $Mode = 'formal',
    [string[]] $Dataset = @('Blog', 'Fb1', 'Fb2')
)

$ErrorActionPreference = 'Stop'
$AuthorCommit = '596d98b2a6668467cba43181ef14be4e888e7b85'
$RunLock = $null
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Mode -in @('formal', 'pilot', 'additional')) {
        New-Item -ItemType Directory -Path 'work' -Force | Out-Null
        if ($Mode -eq 'formal' -and (Test-Path -LiteralPath 'work/formal.pid')) {
            $PreviousId = Get-Content -Raw -LiteralPath 'work/formal.pid'
            if ($PreviousId.Trim() -match '^\d+$' -and [int]$PreviousId -ne $PID) {
                $PreviousProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $([int]$PreviousId)"
                if ($PreviousProcess -and $PreviousProcess.CommandLine -like '*ORCA/run.ps1*') {
                    throw 'The local formal batch is active.'
                }
            }
        }
        $LockPath = Join-Path $PSScriptRoot "work/$Mode.lock"
        $RunLock = [IO.File]::Open($LockPath, 'OpenOrCreate', 'ReadWrite', 'None')
    }
    $Python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $Python)) {
        uv venv --python 3.11 .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the project Python environment.' }
    }
    if (-not (Test-Path -LiteralPath '.venv/orca-environment-ready')) {
        uv pip install --python $Python -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Could not install the pinned dependencies.' }
        uv pip install --python $Python --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
        if ($LASTEXITCODE -ne 0) { throw 'Could not install CPU PyTorch.' }
        & $Python -c 'import numpy, sklearn, scipy, pandas, torch, highspy, ortools'
        if ($LASTEXITCODE -ne 0) { throw 'A dependency could not be imported.' }
        New-Item -ItemType File -Path '.venv/orca-environment-ready' -Force | Out-Null
    }

    if ($Mode -eq 'summary') {
        & $Python scripts/summarize.py
        if ($LASTEXITCODE -ne 0) { throw 'Could not generate the summary.' }
        return
    }

    if (-not (Test-Path -LiteralPath 'work/author-orca/.git')) {
        New-Item -ItemType Directory -Path 'work' -Force | Out-Null
        git clone https://github.com/Minxing-Zheng/ORCA.git work/author-orca
        if ($LASTEXITCODE -ne 0) { throw 'Could not clone the ORCA source.' }
        git -C work/author-orca checkout --detach $AuthorCommit
        if ($LASTEXITCODE -ne 0) { throw 'Could not check out the pinned ORCA commit.' }
    }
    $Head = git -C work/author-orca rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $Head -ne $AuthorCommit) { throw 'The ORCA source uses a different commit.' }
    git -C work/author-orca diff --quiet HEAD --
    if ($LASTEXITCODE -ne 0) { throw 'The pinned ORCA source has local edits.' }
    New-Item -ItemType Directory -Path 'work/logs' -Force | Out-Null
    $Log = Join-Path 'work/logs' "$Mode-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff').log"
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    if ($Mode -eq 'additional') {
        $Sources = @(
            @{ Path = 'work/chr'; URL = 'https://github.com/msesia/chr.git'; Commit = '4f02607f2c7f35237b4e042132db9a6404294b04' },
            @{ Path = 'work/pcp'; URL = 'https://github.com/Zhendong-Wang/Probabilistic-Conformal-Prediction.git'; Commit = '54a31cbfe0c87182cbc4351f1d12a59a65452a40' },
            @{ Path = 'work/crd'; URL = 'https://github.com/nandantumu/conformal_region_designer.git'; Commit = '47ff4f5183b3a4299c8ee554feb03980c1461b36' }
        )
        foreach ($Source in $Sources) {
            if (-not (Test-Path -LiteralPath (Join-Path $Source.Path '.git'))) {
                git clone $Source.URL $Source.Path
                if ($LASTEXITCODE -ne 0) { throw "Could not clone $($Source.URL)." }
                git -C $Source.Path checkout --detach $Source.Commit
                if ($LASTEXITCODE -ne 0) { throw "Could not lock $($Source.Path)." }
            }
            $Revision = git -C $Source.Path rev-parse HEAD
            if ($LASTEXITCODE -ne 0 -or $Revision -ne $Source.Commit) { throw "Unexpected revision in $($Source.Path)." }
            git -C $Source.Path diff --quiet HEAD --
            if ($LASTEXITCODE -ne 0) { throw "Local edits in $($Source.Path)." }
        }
        & $Python -u scripts/additional_baselines.py --mode formal --method DistSplit CQR2 CHR CRD-residual --dataset @Dataset *> $Log
        $BaselineExit = $LASTEXITCODE
        & $Python scripts/summarize.py
        if ($LASTEXITCODE -ne 0) { throw "The summary failed. See $Log." }
        if ($BaselineExit -ne 0) { throw "One or more additional baseline runs failed. See $Log." }
    } elseif ($Mode -eq 'synthetic') {
        & $Python -u work/author-orca/scripts/run_pipeline.py --dataset s-shape --n 5000 --n-calib 2000 --n-exp 1 --solvers milp lp greedy --milp-time-limit 60 --out-dir results/synthetic *> $Log
        if ($LASTEXITCODE -ne 0) { throw "Synthetic validation failed. See $Log." }
    } else {
        & $Python -u scripts/reproduce.py --mode $Mode --dataset @Dataset --jobs 8 --solver-threads 4 --milp-limit 45 *> $Log
        $ExperimentExit = $LASTEXITCODE
        if ($Mode -eq 'formal') {
            & $Python scripts/summarize.py
            if ($LASTEXITCODE -ne 0) { throw "The summary failed. See $Log." }
            if ($ExperimentExit -eq 0 -and $Dataset.Count -eq 3) {
                & $Python scripts/verify_runs.py
                if ($LASTEXITCODE -ne 0) { throw "Independent validation failed. See $Log." }
                & $Python scripts/check_sensitivity.py
                if ($LASTEXITCODE -ne 0) { throw 'The sensitivity analysis failed.' }
                & $Python scripts/report_figures.py
                if ($LASTEXITCODE -ne 0) { throw 'The comparison figure failed.' }
            }
        }
        if ($ExperimentExit -ne 0) { throw "One or more runs failed. See $Log." }
    }
    Write-Output "Run log $Log"
} finally {
    if ($RunLock) { $RunLock.Dispose() }
    Pop-Location
}
