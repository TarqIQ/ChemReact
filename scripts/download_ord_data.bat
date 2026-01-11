@echo off
REM Download ORD dataset files from GitHub repository (Windows batch version)
REM Requires: curl (built into Windows 10+), PowerShell

setlocal enabledelayedexpansion

REM Configuration
set GITHUB_REPO=open-reaction-database/ord-data
set GITHUB_BRANCH=main
set DATA_PATH=data
set OUTPUT_DIR=data\raw\ord
set BASE_URL=https://github.com/%GITHUB_REPO%/tree/%GITHUB_BRANCH%/%DATA_PATH%
REM Use media.githubusercontent.com for Git LFS files
set RAW_URL=https://media.githubusercontent.com/media/%GITHUB_REPO%/%GITHUB_BRANCH%/%DATA_PATH%

REM Create output directory
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

echo ========================================================================
echo ORD Dataset Downloader (Windows)
echo ========================================================================
echo Repository: %GITHUB_REPO%
echo Output directory: %OUTPUT_DIR%
echo ========================================================================
echo.
echo Discovering available folders from GitHub...

REM Dynamically discover folders from GitHub
set FOLDERS=
powershell -ExecutionPolicy Bypass -Command "$url='https://github.com/%GITHUB_REPO%/tree/%GITHUB_BRANCH%/data'; try { $html = (Invoke-WebRequest -Uri $url -UseBasicParsing).Content; $matches = [regex]::Matches($html, '\"name\":\"([a-f0-9]{2})\"'); $folders = $matches | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique; Write-Output ($folders -join ' ') } catch { Write-Output '00 01 02 03 04 05 06 07 08 09' }" > temp_folders.txt

set /p FOLDERS=<temp_folders.txt
del temp_folders.txt

if "%FOLDERS%"=="" (
    echo WARNING: Could not discover folders. Using default list.
    set FOLDERS=00 01 02 03 04 05 06 07 08 09
)

echo Folders to process: %FOLDERS%
echo ========================================================================
echo.

set /a total_downloaded=0
set /a total_failed=0

REM Process each folder
for %%F in (%FOLDERS%) do (
    echo.
    echo ========================================================================
    echo Processing folder: %%F/
    echo ========================================================================
    
    REM Get list of .pb.gz files from GitHub page
    echo Scanning folder for .pb.gz files...
    
    REM Use PowerShell to extract filenames from GitHub JSON
    powershell -ExecutionPolicy Bypass -Command "$url='%BASE_URL%/%%F'; $html = (Invoke-WebRequest -Uri $url -UseBasicParsing).Content; $html | Select-String -Pattern 'ord_dataset-[a-f0-9]{32}\.pb\.gz' -AllMatches | ForEach-Object { $_.Matches } | ForEach-Object { $_.Value } | Sort-Object -Unique | ForEach-Object { Write-Output $_ }" > temp_files_%%F.txt
    
    REM Count files found
    set /a file_count=0
    for /f %%L in (temp_files_%%F.txt) do set /a file_count+=1
    
    if !file_count! equ 0 (
        echo   No .pb.gz files found in folder %%F/
        del temp_files_%%F.txt
    ) else (
        echo   Found !file_count! files
        echo.
        
        REM Download each file
        for /f "delims=" %%N in (temp_files_%%F.txt) do (
            set filename=%%N
            set output_path=%OUTPUT_DIR%\!filename!
            set download_url=%RAW_URL%/%%F/!filename!
            set skip_download=0
            
            REM Skip if already exists and is larger than 1KB
            if exist "!output_path!" (
                for %%A in ("!output_path!") do set file_size=%%~zA
                if !file_size! GTR 1024 (
                    echo   [SKIP] !filename! ^(already exists^)
                    set skip_download=1
                ) else (
                    echo   [RETRY] !filename! ^(previous download incomplete^)
                    del "!output_path!"
                )
            )
            
            if !skip_download! equ 0 (
                echo   [DOWN] !filename!
                
                REM Download with curl.exe (not PowerShell alias)
                curl.exe -f -L -s -o "!output_path!" "!download_url!"
                
                if !errorlevel! equ 0 (
                    echo   [OK]   !filename!
                    set /a total_downloaded+=1
                ) else (
                    echo   [FAIL] !filename!
                    if exist "!output_path!" del "!output_path!"
                    set /a total_failed+=1
                )
            )
        )
        
        del temp_files_%%F.txt
    )
)

REM Summary
echo.
echo ========================================================================
echo DOWNLOAD SUMMARY
echo ========================================================================
echo   Files downloaded: %total_downloaded%
echo   Files failed: %total_failed%
echo   Location: %OUTPUT_DIR%
echo ========================================================================
echo.

if %total_downloaded% equ 0 (
    echo WARNING: No files were downloaded!
    echo Check your internet connection or GitHub repository access.
    exit /b 1
) else (
    echo SUCCESS: Downloaded %total_downloaded% ORD dataset files!
    echo Run 'python build_kg.py' to build the knowledge graph.
)

endlocal
