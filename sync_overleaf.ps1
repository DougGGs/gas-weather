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

if (git status --porcelain -- paper) { Write-Host "paper/ has uncommitted changes: commit them first."; exit 1 }

git fetch -q overleaf
if ($LASTEXITCODE) { Write-Host "Could not reach Overleaf."; exit 1 }
$remote = (git rev-parse overleaf/main).Trim()
$remoteTree = (git rev-parse "overleaf/main^{tree}").Trim()

# Pull: Overleaf has commits this repo hasn't merged, with different contents
git merge-base --is-ancestor $remote HEAD
if ($LASTEXITCODE -and $remoteTree -ne (git rev-parse HEAD:paper).Trim()) {
    git merge -q --no-ff --no-commit -X subtree=paper $remote
    if ($LASTEXITCODE) { Write-Host "Merge conflict in paper/: resolve, then commit."; exit 1 }
    git commit -q -m "Pull paper edits from Overleaf"
    Write-Host "Pulled Overleaf edits:"; git diff --stat HEAD~1 HEAD -- paper
} else { Write-Host "Nothing new on Overleaf." }

if ($PullOnly) { exit 0 }

# Push: one commit holding paper/ as it is now, on top of Overleaf's latest commit.
# (Not `git subtree split`: it fails on this repo's history.)
$localTree = (git rev-parse HEAD:paper).Trim()
if ($localTree -eq $remoteTree) { Write-Host "Overleaf is up to date."; exit 0 }
$new = git commit-tree $localTree -p $remote -m "Sync paper from the main repo"
if ($LASTEXITCODE -or -not $new) { Write-Host "Could not build the commit to push."; exit 1 }
git push -q overleaf "${new}:refs/heads/main"
if ($LASTEXITCODE) { Write-Host "Push rejected: run the sync again to pull first."; exit 1 }
Write-Host "Pushed paper/ to Overleaf."
