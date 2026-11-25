# Sync paper/ with the Overleaf project (git remote "overleaf", branch main).
#   powershell -ExecutionPolicy Bypass -File paper\sync_overleaf.ps1          # pull, then push
#   powershell -ExecutionPolicy Bypass -File paper\sync_overleaf.ps1 -PullOnly
#
# Pull: merges Overleaf edits into paper/ as a commit on the current branch.
# Push: sends paper/ commits to Overleaf. Only fast-forwards, never overwrites.
# Uncommitted changes in paper/ must be committed first.
param([switch]$PullOnly)
$ErrorActionPreference = "Continue"   # git writes progress to stderr; exit codes are checked instead
Set-Location (Split-Path $PSScriptRoot -Parent)

function Get-PaperSplit { (git subtree split --prefix paper 2>$null | Select-Object -Last 1).Trim() }

if (git status --porcelain -- paper) { Write-Host "paper/ has uncommitted changes: commit them first."; exit 1 }

git fetch -q overleaf
$remote = (git rev-parse overleaf/main).Trim()
$local = Get-PaperSplit

# Pull: Overleaf has commits this repo doesn't
git merge-base --is-ancestor $remote $local
if ($LASTEXITCODE) {
    $mainline = (git rev-parse HEAD).Trim()
    git merge -q --no-ff --no-commit -X subtree=paper $remote
    if ($LASTEXITCODE) { Write-Host "Merge conflict in paper/: resolve, then commit."; exit 1 }
    git commit -q -m "Pull paper edits from Overleaf" -m "git-subtree-dir: paper`ngit-subtree-mainline: $mainline`ngit-subtree-split: $remote"
    Write-Host "Pulled Overleaf edits:"; git diff --stat HEAD~1 HEAD -- paper
    $local = Get-PaperSplit
} else { Write-Host "Nothing new on Overleaf." }

if ($PullOnly) { exit 0 }

# Push: this repo has paper/ commits Overleaf doesn't
if ($local -eq $remote) { Write-Host "Overleaf is up to date."; exit 0 }
git push -q overleaf "${local}:refs/heads/main"
if ($LASTEXITCODE) { Write-Host "Push rejected: run the sync again to pull first."; exit 1 }
Write-Host "Pushed paper/ to Overleaf."
