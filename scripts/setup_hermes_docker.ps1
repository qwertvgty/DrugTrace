param(
    [string]$Container = "hermes-agent",
    [string]$HermesHome = "/home/oa/.hermes"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$profiles = @(
    @{ Name = "drugtrace-planner"; Soul = Join-Path $repoRoot "hermes/planner/SOUL.md" },
    @{ Name = "drugtrace-reviewer"; Soul = Join-Path $repoRoot "hermes/reviewer/SOUL.md" }
)

foreach ($profile in $profiles) {
    & docker exec $Container hermes profile show $profile.Name *> $null
    if ($LASTEXITCODE -ne 0) {
        & docker exec $Container hermes profile create $profile.Name --clone-from default --no-alias
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create Hermes profile $($profile.Name)"
        }
    }

    $destination = "${Container}:${HermesHome}/profiles/$($profile.Name)/SOUL.md"
    & docker cp $profile.Soul $destination
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to copy SOUL.md for $($profile.Name)"
    }
}

& docker exec $Container hermes profile show drugtrace-planner
& docker exec $Container hermes profile show drugtrace-reviewer

