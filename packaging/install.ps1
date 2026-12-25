# raminfer installer for Windows 10/11 (64-bit). No administrator rights needed.
#
#   irm https://github.com/suyashkrishangarg/raminfer/releases/latest/download/install.ps1 | iex
#
# Options, when run as a file (install.ps1 -Dir D:\raminfer) or as
#   & ([scriptblock]::Create((irm <the address above>))) -Dir D:\raminfer
# Each one can also be set as an environment variable (in brackets) before the one-line command.
#   -Dir <folder>        where to install    [RAMINFER_DIR]     default: %LOCALAPPDATA%\Programs\raminfer
#   -ModelsDir <folder>  where models go     [RAMINFER_MODELS]  default: <Dir>\models
#   -Version <v1.2.3>    a specific release  [RAMINFER_VERSION] default: the latest
#   -Source <folder|url> take the files from here instead of GitHub (offline installs, tests)
#   -NoPath  -NoShortcut leave PATH / the Start menu alone
#   -Uninstall           remove the program; downloaded models are kept
param(
    [string]$Dir = $env:RAMINFER_DIR,
    [string]$ModelsDir = $env:RAMINFER_MODELS,
    [string]$Version = $env:RAMINFER_VERSION,
    [string]$Source,
    [switch]$NoPath,
    [switch]$NoShortcut,
    [switch]$Uninstall
)

function Install-Raminfer {
    param([string]$Dir, [string]$ModelsDir, [string]$Version, [string]$Source, [bool]$NoPath, [bool]$NoShortcut, [bool]$Uninstall)
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue' # the progress bar makes Windows PowerShell downloads many times slower
    $repo = 'https://github.com/suyashkrishangarg/raminfer/releases'
    $zipName = 'raminfer-windows-x64.zip'
    $programFiles = 'raminfer.exe', 'raminfer.exe.old', 'README-FIRST.txt', 'THIRD_PARTY_NOTICES.md', 'models-folder.txt'

    if (-not [Environment]::Is64BitOperatingSystem) { throw 'raminfer needs 64-bit Windows.' }
    if (-not $Dir) { $Dir = Join-Path $env:LOCALAPPDATA 'Programs\raminfer' }
    $Dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir).TrimEnd('\')
    $exe = Join-Path $Dir 'raminfer.exe'
    $shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'raminfer.lnk'

    # The user's PATH, edited in the registry so entries like %USERPROFILE%\bin stay as they were written.
    function Edit-UserPath([bool]$Add) {
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        try {
            $old = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
            $parts = @($old -split ';' | Where-Object { $_ })
            $has = @($parts | Where-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') -eq $Dir }).Count -gt 0
            if ($Add -eq $has) { return }
            if ($Add) { $parts += $Dir }
            else { $parts = @($parts | Where-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') -ne $Dir }) }
            $key.SetValue('Path', ($parts -join ';'), 'ExpandString')
        } finally { $key.Close() }
        # Setting (then removing) a variable this way tells running programs that the environment changed.
        [Environment]::SetEnvironmentVariable('RAMINFER_PATH_REFRESH', '1', 'User')
        [Environment]::SetEnvironmentVariable('RAMINFER_PATH_REFRESH', $null, 'User')
    }

    if ($Uninstall) {
        if (-not (Test-Path -LiteralPath $exe)) { throw "raminfer is not installed in $Dir" }
        foreach ($f in $programFiles) {
            $p = Join-Path $Dir $f
            if (Test-Path -LiteralPath $p) {
                try { Remove-Item -LiteralPath $p -Force }
                catch { throw "Cannot remove $p. Close raminfer and try again." }
            }
        }
        if (-not $NoPath) { Edit-UserPath $false }
        if (-not $NoShortcut -and (Test-Path -LiteralPath $shortcut)) {
            $target = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut).TargetPath
            if ($target -eq $exe) { Remove-Item -LiteralPath $shortcut -Force }
        }
        if (@(Get-ChildItem -LiteralPath $Dir -Force).Count -eq 0) { Remove-Item -LiteralPath $Dir -Force }
        else { Write-Host "Kept your models and saved files in $Dir (delete the folder to remove them too)." }
        Write-Host 'raminfer was removed.'
        return
    }

    if (-not $Source) {
        if ($Version) {
            if ($Version -notmatch '^v') { $Version = "v$Version" }
            $Source = "$repo/download/$Version"
        } else { $Source = "$repo/latest/download" }
    }
    $isUrl = $Source -match '^https?://'
    if ($isUrl) { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 }

    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    # Unpacked inside the target folder, so moving into place never crosses drives.
    $tmp = Join-Path $Dir ('.install-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "Getting raminfer from $Source ..."
        foreach ($f in 'SHA256SUMS', $zipName) {
            $out = Join-Path $tmp $f
            try {
                if ($isUrl) { Invoke-WebRequest -UseBasicParsing -Uri "$Source/$f" -OutFile $out }
                else { Copy-Item -LiteralPath (Join-Path $Source $f) -Destination $out }
            } catch { throw "Could not get $f from ${Source}: $($_.Exception.Message)" }
        }
        $want = $null
        foreach ($line in Get-Content -LiteralPath (Join-Path $tmp 'SHA256SUMS')) {
            if ($line -match '^([0-9a-fA-F]{64})\s+\*?(\S+)\s*$' -and $Matches[2] -eq $zipName) { $want = $Matches[1] }
        }
        if (-not $want) { throw "SHA256SUMS has no entry for $zipName. Nothing was installed." }
        $got = (Get-FileHash -LiteralPath (Join-Path $tmp $zipName) -Algorithm SHA256).Hash
        if ($got -ne $want) { throw "The download is damaged or was changed (SHA-256 is $got, expected $want). Nothing was installed." }

        Expand-Archive -LiteralPath (Join-Path $tmp $zipName) -DestinationPath (Join-Path $tmp 'x')
        $new = Join-Path $tmp 'x\raminfer'
        & (Join-Path $new 'raminfer.exe') help | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "The new raminfer.exe does not start on this computer (code $LASTEXITCODE). Nothing was changed." }

        # A program that is running can be renamed but not overwritten.
        $old = "$exe.old"
        if (Test-Path -LiteralPath $old) { try { Remove-Item -LiteralPath $old -Force } catch { throw 'raminfer is still running from an earlier update. Close it and try again.' } }
        if (Test-Path -LiteralPath $exe) { Move-Item -LiteralPath $exe -Destination $old }
        try { Move-Item -LiteralPath (Join-Path $new 'raminfer.exe') -Destination $exe }
        catch { if (Test-Path -LiteralPath $old) { Move-Item -LiteralPath $old -Destination $exe }; throw }
        foreach ($f in 'README-FIRST.txt', 'THIRD_PARTY_NOTICES.md') { Copy-Item -LiteralPath (Join-Path $new $f) -Destination $Dir -Force }
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue }
    } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }

    # raminfer reads this file: with it, models go to one fixed folder whatever folder a command is run in.
    $mark = Join-Path $Dir 'models-folder.txt'
    if ($ModelsDir) { $ModelsDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelsDir) }
    if ($ModelsDir -or -not (Test-Path -LiteralPath $mark)) {
        $m = if ($ModelsDir) { $ModelsDir } else { 'models' }
        [IO.File]::WriteAllText($mark, $m + "`r`n", (New-Object Text.UTF8Encoding $false))
    }

    if (-not $NoPath) {
        Edit-UserPath $true
        if (@($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -eq $Dir }).Count -eq 0) { $env:Path = "$env:Path;$Dir" }
    }
    if (-not $NoShortcut) {
        $s = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
        $s.TargetPath = $exe
        $s.WorkingDirectory = $Dir
        $s.Description = 'Chat with an AI that runs on this computer'
        $s.Save()
    }

    Write-Host ''
    Write-Host "raminfer is installed in $Dir"
    $cmd = if ($NoPath) { "& `"$exe`"" } else { 'raminfer' }
    Write-Host "  $cmd chat    chat here (offers to download a model the first time)"
    Write-Host "  $cmd web     chat in your browser"
    if (-not $NoShortcut) { Write-Host 'Or open "raminfer" from the Start menu.' }
}

Install-Raminfer -Dir $Dir -ModelsDir $ModelsDir -Version $Version -Source $Source -NoPath $NoPath.IsPresent `
    -NoShortcut $NoShortcut.IsPresent -Uninstall $Uninstall.IsPresent
