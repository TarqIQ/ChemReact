# Download ORD dataset files from GitHub repository with parallel downloads
# PowerShell version for Windows

param(
    [int]$MaxParallel = 12,
    [string[]]$Folders = @()  # Empty by default, will be auto-discovered
)

# Configuration
$GITHUB_REPO = "open-reaction-database/ord-data"
$GITHUB_BRANCH = "main"
$DATA_PATH = "data"
$OUTPUT_DIR = "data\raw\ord"
$BASE_URL = "https://github.com/$GITHUB_REPO/tree/$GITHUB_BRANCH/$DATA_PATH"
$RAW_URL = "https://media.githubusercontent.com/media/$GITHUB_REPO/$GITHUB_BRANCH/$DATA_PATH"

# Create output directory
New-Item -ItemType Directory -Force -Path $OUTPUT_DIR | Out-Null

Write-Host "========================================================================"
Write-Host "ORD Dataset Downloader (Parallel - PowerShell)"
Write-Host "========================================================================"
Write-Host "Repository: $GITHUB_REPO"
Write-Host "Output directory: $OUTPUT_DIR"
Write-Host "Max parallel downloads: $MaxParallel"
Write-Host "========================================================================"
Write-Host ""

# Dynamically discover folders if not provided
if ($Folders.Count -eq 0) {
    Write-Host "Discovering available folders from GitHub..."
    $data_page_url = "https://github.com/$GITHUB_REPO/tree/$GITHUB_BRANCH/data"
    Write-Host "Fetching folder list from: $data_page_url"
    
    try {
        $html = (Invoke-WebRequest -Uri $data_page_url -UseBasicParsing).Content
        $folder_matches = [regex]::Matches($html, '"name":"([a-f0-9]{2})"')
        $Folders = $folder_matches | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
        
        if ($Folders.Count -gt 0) {
            Write-Host "Discovered $($Folders.Count) folders: $($Folders -join ', ')"
        }
        else {
            Write-Host "WARNING: Could not discover folders dynamically. Using default list."
            $Folders = @("00", "01", "02", "03", "04", "05", "06", "07", "08", "09")
        }
    }
    catch {
        Write-Host "WARNING: Error discovering folders: $_"
        Write-Host "Using default folder list."
        $Folders = @("00", "01", "02", "03", "04", "05", "06", "07", "08", "09")
    }
}

Write-Host "Folders to process: $($Folders -join ', ')"
Write-Host "========================================================================"
Write-Host ""

# Function to get filenames from a folder
function Get-FilenamesFromFolder {
    param([string]$Folder)
    
    $folder_url = "$BASE_URL/$Folder"
    Write-Host "Scanning folder: $Folder/"
    
    try {
        $html = (Invoke-WebRequest -Uri $folder_url -UseBasicParsing).Content
        $matches = [regex]::Matches($html, 'ord_dataset-[a-f0-9]{32}\.pb\.gz')
        $filenames = $matches | ForEach-Object { $_.Value } | Sort-Object -Unique
        return $filenames
    }
    catch {
        Write-Host "  Error scanning folder: $_"
        return @()
    }
}

# Function to download a single file
function Download-File {
    param(
        [string]$Folder,
        [string]$Filename
    )
    
    $output_path = Join-Path $OUTPUT_DIR $Filename
    $download_url = "$RAW_URL/$Folder/$Filename"
    
    # Skip if already exists and is larger than 1KB
    if (Test-Path $output_path) {
        $file_size = (Get-Item $output_path).Length
        if ($file_size -gt 1024) {
            Write-Host "  [SKIP] $Filename (already exists)"
            return @{ Success = $true; Skipped = $true }
        }
        else {
            Write-Host "  [RETRY] $Filename (previous download incomplete)"
            Remove-Item $output_path -Force
        }
    }
    
    Write-Host "  [DOWN] $Filename"
    
    try {
        # Use curl.exe for reliable downloads
        $result = & curl.exe -f -L -s -o $output_path $download_url 2>&1
        
        if ($LASTEXITCODE -eq 0 -and (Test-Path $output_path)) {
            $size_mb = [math]::Round((Get-Item $output_path).Length / 1MB, 2)
            Write-Host "  [OK]   $Filename ($size_mb MB)"
            return @{ Success = $true; Skipped = $false }
        }
        else {
            Write-Host "  [FAIL] $Filename"
            if (Test-Path $output_path) { Remove-Item $output_path -Force }
            return @{ Success = $false; Skipped = $false }
        }
    }
    catch {
        Write-Host "  [FAIL] $Filename - $_"
        if (Test-Path $output_path) { Remove-Item $output_path -Force }
        return @{ Success = $false; Skipped = $false }
    }
}

# Collect all files to download
$all_downloads = @()
foreach ($folder in $Folders) {
    Write-Host ""
    Write-Host "========================================================================"
    Write-Host "Processing folder: $folder/"
    Write-Host "========================================================================"
    
    $filenames = Get-FilenamesFromFolder -Folder $folder
    
    if ($filenames.Count -eq 0) {
        Write-Host "  No .pb.gz files found in folder $folder/"
        continue
    }
    
    Write-Host "  Found $($filenames.Count) files"
    
    foreach ($filename in $filenames) {
        $all_downloads += @{
            Folder = $folder
            Filename = $filename
        }
    }
}

# Download files in parallel
Write-Host ""
Write-Host "========================================================================"
Write-Host "Starting parallel downloads ($($all_downloads.Count) files)..."
Write-Host "========================================================================"
Write-Host ""

$results = $all_downloads | ForEach-Object -Parallel {
    $folder = $_.Folder
    $filename = $_.Filename
    
    # Re-import variables in parallel scope
    $OUTPUT_DIR = $using:OUTPUT_DIR
    $RAW_URL = $using:RAW_URL
    
    $output_path = Join-Path $OUTPUT_DIR $filename
    $download_url = "$RAW_URL/$folder/$filename"
    
    # Skip if already exists and is larger than 1KB
    if (Test-Path $output_path) {
        $file_size = (Get-Item $output_path).Length
        if ($file_size -gt 1024) {
            return @{ Success = $true; Skipped = $true; Filename = $filename }
        }
        else {
            Remove-Item $output_path -Force -ErrorAction SilentlyContinue
        }
    }
    
    try {
        # Use curl.exe for reliable downloads
        $null = & curl.exe -f -L -s -o $output_path $download_url 2>&1
        
        if ($LASTEXITCODE -eq 0 -and (Test-Path $output_path)) {
            return @{ Success = $true; Skipped = $false; Filename = $filename }
        }
        else {
            if (Test-Path $output_path) { Remove-Item $output_path -Force -ErrorAction SilentlyContinue }
            return @{ Success = $false; Skipped = $false; Filename = $filename }
        }
    }
    catch {
        if (Test-Path $output_path) { Remove-Item $output_path -Force -ErrorAction SilentlyContinue }
        return @{ Success = $false; Skipped = $false; Filename = $filename }
    }
} -ThrottleLimit $MaxParallel

# Count results
$total_downloaded = ($results | Where-Object { $_.Success -and -not $_.Skipped }).Count
$total_skipped = ($results | Where-Object { $_.Skipped }).Count
$total_failed = ($results | Where-Object { -not $_.Success }).Count

# Calculate total size
$total_size = "0 MB"
if (Test-Path $OUTPUT_DIR) {
    $size_bytes = (Get-ChildItem -Path $OUTPUT_DIR -Filter "*.pb.gz" -File | Measure-Object -Property Length -Sum).Sum
    if ($size_bytes) {
        $size_mb = [math]::Round($size_bytes / 1MB, 2)
        $total_size = "$size_mb MB"
    }
}

# Summary
Write-Host ""
Write-Host "========================================================================"
Write-Host "DOWNLOAD SUMMARY"
Write-Host "========================================================================"
Write-Host "  Files downloaded: $total_downloaded"
Write-Host "  Files skipped: $total_skipped"
Write-Host "  Files failed: $total_failed"
Write-Host "  Total size: $total_size"
Write-Host "  Location: $OUTPUT_DIR"
Write-Host "========================================================================"
Write-Host ""

if ($total_downloaded -eq 0 -and $total_skipped -eq 0) {
    Write-Host "WARNING: No files were downloaded!"
    Write-Host "Check your internet connection or GitHub repository access."
    exit 1
}
else {
    $total_files = $total_downloaded + $total_skipped
    Write-Host "SUCCESS: $total_files ORD dataset files ready!"
    Write-Host "Run 'python build_kg.py' to build the knowledge graph."
}
