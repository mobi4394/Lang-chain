# Real-time GitHub Auto-Sync Watcher for D:\Lang chain
param(
    [string]$RepoPath = "D:\Lang chain",
    [int]$DebounceSeconds = 8
)

# Ensure single instance using a named Mutex
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Local\LangChainGitHubAutoSync", [ref]$createdNew)
if (-not $createdNew) {
    exit 0
}

$logDir = Join-Path $env:LOCALAPPDATA "LangChainAutoSync"
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}
$logFile = Join-Path $logDir "auto-sync.log"

function Write-Log {
    param([string]$Message)
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$timestamp] $Message"
    Add-Content -Path $logFile -Value $line -ErrorAction SilentlyContinue
}

function Test-IgnoredPath {
    param([string]$FullPath)
    return ($FullPath -match '(\\|/)(\.git|venv|\.venv|huggingface_cache|__pycache__|node_modules)(\\|/|$)') -or
           ($FullPath -match '(\\|/)\.env(\.|$)')
}

function Invoke-GitSync {
    Set-Location -LiteralPath $RepoPath
    $status = git status --porcelain 2>&1
    if ([string]::IsNullOrWhiteSpace(($status -join "`n"))) {
        return
    }

    Write-Log "Changes detected. Staging and committing..."
    git add -A 2>&1 | Out-Null
    $commitMsg = "Auto-sync: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $commitOut = git commit -m $commitMsg 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Log "Commit skipped or failed: $($commitOut -join ' ')"
        return
    }

    $pushOut = git push origin main 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Log "Pushed to origin/main ($commitMsg)."
    } else {
        Write-Log "Initial push failed, attempting pull --rebase: $($pushOut -join ' ')"
        git pull --rebase origin main 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $retryPush = git push origin main 2>&1
            if ($LASTEXITCODE -eq 0) {
                Write-Log "Pushed after rebase ($commitMsg)."
            } else {
                Write-Log "Push failed after rebase: $($retryPush -join ' ')"
            }
        } else {
            git rebase --abort 2>&1 | Out-Null
            Write-Log "Rebase failed; aborted to avoid conflicts."
        }
    }
}

Write-Log "Starting auto-sync watcher on $RepoPath (debounce: ${DebounceSeconds}s)"

# Sync any pending changes that happened while watcher was offline
Invoke-GitSync

$watcher = New-Object System.IO.FileSystemWatcher
$watcher.Path = $RepoPath
$watcher.IncludeSubdirectories = $true
$watcher.NotifyFilter = [System.IO.NotifyFilters]::FileName -bor
                        [System.IO.NotifyFilters]::DirectoryName -bor
                        [System.IO.NotifyFilters]::LastWrite -bor
                        [System.IO.NotifyFilters]::Size
$watcher.EnableRaisingEvents = $true

$subs = @(
    Register-ObjectEvent -InputObject $watcher -EventName Created -SourceIdentifier "FSW_Created"
    Register-ObjectEvent -InputObject $watcher -EventName Changed -SourceIdentifier "FSW_Changed"
    Register-ObjectEvent -InputObject $watcher -EventName Deleted -SourceIdentifier "FSW_Deleted"
    Register-ObjectEvent -InputObject $watcher -EventName Renamed -SourceIdentifier "FSW_Renamed"
)

$pendingSync = $false
$lastChange = Get-Date

try {
    while ($true) {
        Start-Sleep -Seconds 2
        $events = Get-Event | Where-Object { $_.SourceIdentifier -like "FSW_*" }
        if ($events) {
            foreach ($ev in $events) {
                $fullPath = $ev.SourceEventArgs.FullPath
                if (-not (Test-IgnoredPath -FullPath $fullPath)) {
                    $pendingSync = $true
                    $lastChange = Get-Date
                }
                Remove-Event -EventIdentifier $ev.EventIdentifier -ErrorAction SilentlyContinue
            }
        }

        if ($pendingSync -and ((Get-Date) - $lastChange).TotalSeconds -ge $DebounceSeconds) {
            $pendingSync = $false
            Invoke-GitSync
        }
    }
}
finally {
    foreach ($sub in $subs) {
        Unregister-Event -SubscriptionId $sub.Id -ErrorAction SilentlyContinue
    }
    $watcher.Dispose()
    $mutex.ReleaseMutex()
    $mutex.Dispose()
    Write-Log "Watcher stopped."
}
