param(
    [string]$SkillsPath = "",
    [string]$OutputRoot = "",
    [int]$MaxSamples = 0,
    [int]$MaxIterations = 0,
    [int]$RequirementsPerSkill = 0,
    [int]$MaxLlmCalls = 0,
    [int]$TokenBudget = 0,
    [double]$HeldoutRatio = -1,
    [ValidateSet("auto", "heldout", "leave-one-out", "none")]
    [string]$ValidationStrategy = "auto",
    [double]$StopLossDelta = 0.01,
    [string]$EnvFile = ".env",
    [string]$RunName = "",
    [string]$FinalSkillOut = "data/output/final_skill/SKILL.md",
    [switch]$SkipApiPreflight,
    [int]$ProgressEvery = 1
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

if (Test-Path -LiteralPath $EnvFile) {
    Get-Content -Encoding UTF8 -LiteralPath $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) {
            return
        }
        $key, $value = $line.Split("=", 2)
        $key = $key.Trim()
        $value = $value.Trim().Trim('"').Trim("'")
        if ($key -and -not [Environment]::GetEnvironmentVariable($key, "Process")) {
            [Environment]::SetEnvironmentVariable($key, $value, "Process")
        }
    }
}

if ([string]::IsNullOrWhiteSpace($SkillsPath)) {
    $SkillsPath = if ($env:DISTILL_SKILLS_PATH) { $env:DISTILL_SKILLS_PATH } else { "data/input/skills" }
}
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = if ($env:DISTILL_OUTPUT_ROOT) { $env:DISTILL_OUTPUT_ROOT } else { "data/output" }
}
if ($MaxSamples -le 0) {
    $MaxSamples = if ($env:DISTILL_MAX_SAMPLES) { [int]$env:DISTILL_MAX_SAMPLES } else { 5 }
}
if ($MaxIterations -le 0) {
    $MaxIterations = if ($env:DISTILL_MAX_ITERATIONS) { [int]$env:DISTILL_MAX_ITERATIONS } else { 1 }
}
if ($RequirementsPerSkill -le 0) {
    $RequirementsPerSkill = if ($env:DISTILL_REQUIREMENTS_PER_SKILL) { [int]$env:DISTILL_REQUIREMENTS_PER_SKILL } else { 1 }
}
if ($MaxLlmCalls -le 0) {
    $MaxLlmCalls = if ($env:DISTILL_MAX_LLM_CALLS) { [int]$env:DISTILL_MAX_LLM_CALLS } else { 12 }
}
if ($TokenBudget -le 0) {
    $TokenBudget = if ($env:DISTILL_TOKEN_BUDGET) { [int]$env:DISTILL_TOKEN_BUDGET } else { 40000 }
}
if ($HeldoutRatio -lt 0) {
    $HeldoutRatio = 0.2
}
if ($env:DISTILL_VALIDATION_STRATEGY -and $ValidationStrategy -eq "auto") {
    $ValidationStrategy = $env:DISTILL_VALIDATION_STRATEGY
}

if (-not (Test-Path -LiteralPath $SkillsPath)) {
    throw "Skills path not found: $SkillsPath"
}

if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "Env file not found: $EnvFile"
}

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "llm-skill-distill-" + (Get-Date -Format "yyyyMMdd-HHmmss")
}

$OutputDir = Join-Path $OutputRoot $RunName
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

Write-Host "Starting one-round LLM skill distillation..."
Write-Host "SkillsPath: $SkillsPath"
Write-Host "OutputDir:  $OutputDir"
Write-Host "MaxSamples: $MaxSamples"
Write-Host "MaxLlmCalls: $MaxLlmCalls"
Write-Host "LLM retries: $($env:LLM_MAX_RETRIES)"

if (-not $SkipApiPreflight) {
    Write-Host "Running API preflight..."
    python -m deepagent_distill.preflight
    if ($LASTEXITCODE -ne 0) {
        throw "API preflight failed. The provider may be unavailable; retry later or use -SkipApiPreflight."
    }
}

python -m deepagent_distill train `
    --skills $SkillsPath `
    --out $OutputDir `
    --engine llm `
    --env-file $EnvFile `
    --max-samples $MaxSamples `
    --max-iterations $MaxIterations `
    --requirements-per-skill $RequirementsPerSkill `
    --max-llm-calls $MaxLlmCalls `
    --token-budget $TokenBudget `
    --heldout-ratio $HeldoutRatio `
    --validation-strategy $ValidationStrategy `
    --stop-loss-delta $StopLossDelta `
    --verbose `
    --progress-every $ProgressEvery

if ($LASTEXITCODE -ne 0) {
    throw "LLM training failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Training finished."
Write-Host "Meta skill:        $(Join-Path $OutputDir 'meta_skill.md')"
Write-Host "Generated skills: $(Join-Path $OutputDir 'generated_skills')"
Write-Host "Report:           $(Join-Path $OutputDir 'evaluation_report.json')"
Write-Host "Loss curve:       $(Join-Path $OutputDir 'loss_curve.md')"
Write-Host ""
Write-Host "Latest generated SKILL.md files:"
$latestSkills = Get-ChildItem -Path (Join-Path $OutputDir "generated_skills") -Filter "SKILL.md" -Recurse |
    Where-Object { $_.FullName -notmatch "\\round_\d+\\" } |
    Sort-Object FullName

$latestSkills | ForEach-Object { $_.FullName }

if ($FinalSkillOut) {
    $finalSkillParent = Split-Path -Parent $FinalSkillOut
    if ($finalSkillParent) {
        New-Item -ItemType Directory -Force -Path $finalSkillParent | Out-Null
    }

    if ($latestSkills.Count -gt 0) {
        Copy-Item -LiteralPath $latestSkills[0].FullName -Destination $FinalSkillOut -Force
        Write-Host ""
        Write-Host "Final generated skill copied to: $FinalSkillOut"
    } else {
        Copy-Item -LiteralPath (Join-Path $OutputDir "meta_skill.md") -Destination $FinalSkillOut -Force
        Write-Host ""
        Write-Host "No generated skill found; meta-skill copied to: $FinalSkillOut"
    }
}
