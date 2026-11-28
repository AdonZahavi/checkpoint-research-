$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$output = Join-Path $PSScriptRoot 'output'
New-Item -ItemType Directory -Force -Path $output | Out-Null
& (Join-Path $repo 'linear-regression-lab/run.ps1') -BuildOnly
# The anonymous Linux volume lives through all worker restarts and is removed on exit.
docker run --rm --network none --read-only --tmpfs /tmp:rw --mount type=volume,destination=/work --mount "type=bind,source=$repo,target=/repo,readonly" --mount "type=bind,source=$output,target=/out" -e TMPDIR=/work -e STEP=1 -e PYTHONPATH=/opt/pythia:/repo/model-lab:/repo/linear-regression-lab pythia-regression-lab:7105170-v2 python /repo/model-lab/bench.py
if ($LASTEXITCODE -ne 0) { throw 'The model benchmark failed.' }
