$ErrorActionPreference = 'Stop'
$lab = $PSScriptRoot
$revision = '7105170f6c35fb14ce2ec9806160c1ecb4b1c102'
$image = 'pythia-regression-lab:7105170'
$deps = Join-Path $lab '.deps'
$output = Join-Path $lab 'output'
New-Item -ItemType Directory -Force -Path $output | Out-Null

docker image inspect $image --format '{{.Id}}' 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    New-Item -ItemType Directory -Force -Path $deps | Out-Null
    $archive = Join-Path $deps 'pythia.zip'
    if (-not (Test-Path -LiteralPath $archive)) {
        Invoke-WebRequest "https://codeload.github.com/elazarg/pythia/zip/$revision" -OutFile $archive
    }
    $expectedHash = '88EBC175D6433147AA0F82DC9A330BE9CEAA7E4EA59F8907DC27E9C2CBE3A85E'
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $expectedHash) {
        throw 'Pythia archive digest differs from the tested download.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $deps "pythia-$revision"))) {
        Expand-Archive -LiteralPath $archive -DestinationPath $deps
    }
    docker build -t $image $lab
    if ($LASTEXITCODE -ne 0) { throw 'Experiment image build failed.' }
}
docker run --rm --network none --read-only --tmpfs /tmp:rw --mount "type=bind,source=$lab,target=/lab,readonly" --mount "type=bind,source=$output,target=/out" $image python /lab/verify.py
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed. See the worker output above.' }
Write-Output (Join-Path $output 'results.json')
