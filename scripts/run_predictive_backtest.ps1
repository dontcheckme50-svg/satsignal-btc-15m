# Run SATSIGNAL's read-only historical predictive backtest.
# This script never saves the database credential and never changes production data.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runner = Join-Path $root "scripts\run_predictive_backtest.py"

if (-not (Test-Path $runner)) {
    throw "Backtest runner not found: $runner"
}

$prompted = $false
$bstr = [IntPtr]::Zero
$secure = $null
$dbUrl = $env:DATABASE_URL

try {
    # If DATABASE_URL is not already set, check this project's local .env.
    if ([string]::IsNullOrWhiteSpace($dbUrl)) {
        $envFile = Join-Path $root ".env"
        if (Test-Path $envFile) {
            $line = Get-Content $envFile |
                Where-Object { $_ -match '^\s*DATABASE_URL\s*=' } |
                Select-Object -First 1
            if ($line) {
                $dbUrl = ($line -split '=', 2)[1].Trim()
                $dbUrl = $dbUrl.Trim('"').Trim("'")
            }
        }
    }

    # Ask only if neither the current session nor .env supplied the URL.
    if ([string]::IsNullOrWhiteSpace($dbUrl)) {
        Write-Host ""
        Write-Host "One-time database connection needed for the historical test." -ForegroundColor Yellow
        Write-Host "In Supabase, open Project Settings > Database > Connect." -ForegroundColor Yellow
        Write-Host "Copy the PostgreSQL Session or Transaction pooler URI." -ForegroundColor Yellow
        Write-Host "Paste it at the hidden prompt below. It will not be saved." -ForegroundColor Yellow
        $secure = Read-Host "Supabase PostgreSQL URI (hidden input)" -AsSecureString
        $prompted = $true
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        $dbUrl = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }

    if ([string]::IsNullOrWhiteSpace($dbUrl)) {
        throw "No DATABASE_URL was provided. The backtest did not start."
    }
    if (-not $dbUrl.StartsWith("postgresql://") -and -not $dbUrl.StartsWith("postgres://")) {
        throw "DATABASE_URL must be a PostgreSQL URI."
    }
    if ($dbUrl -notmatch 'sslmode=require') {
        throw "The database URI must include sslmode=require. Copy the Supabase pooler URI with TLS enabled."
    }

    $env:DATABASE_URL = $dbUrl
    $env:PYTHONPATH = $root

    Write-Host ""
    Write-Host "Starting READ-ONLY historical backtest..." -ForegroundColor Cyan
    Write-Host "The script does not write rows, alter schema, or deploy." -ForegroundColor Cyan

    Push-Location $root
    try {
        python $runner
        if ($LASTEXITCODE -ne 0) {
            throw "Backtest process failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    if ($prompted) {
        Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
    }
    if ($bstr -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
    if ($secure) {
        $secure.Dispose()
    }
    $dbUrl = $null
}
