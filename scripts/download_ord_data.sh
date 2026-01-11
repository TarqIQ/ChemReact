#!/bin/bash
# Download ORD dataset files from GitHub repository with parallel downloads
# This script scrapes the GitHub web interface to find .pb.gz files and downloads them

# Configuration
GITHUB_REPO="open-reaction-database/ord-data"
GITHUB_BRANCH="main"
DATA_PATH="data"
OUTPUT_DIR="data/raw/ord"
BASE_URL="https://github.com/${GITHUB_REPO}/tree/${GITHUB_BRANCH}/${DATA_PATH}"
# Use media.githubusercontent.com for Git LFS files
RAW_URL="https://media.githubusercontent.com/media/${GITHUB_REPO}/${GITHUB_BRANCH}/${DATA_PATH}"

# Parallel download settings
MAX_PARALLEL=12  # Download 12 files simultaneously

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "========================================================================"
echo "ORD Dataset Downloader (Parallel)"
echo "========================================================================"
echo "Repository: ${GITHUB_REPO}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Max parallel downloads: ${MAX_PARALLEL}"
echo "========================================================================"
echo ""
echo "Discovering available folders from GitHub..."

# Dynamically discover folders from GitHub data directory
FOLDERS=()
data_page_url="https://github.com/${GITHUB_REPO}/tree/${GITHUB_BRANCH}/data"
echo "Fetching folder list from: ${data_page_url}"

folder_list=$(curl -s "${data_page_url}" | grep -oP '"name":"[a-f0-9]{2}"' | grep -oP '[a-f0-9]{2}' | sort -u)

if [ -z "${folder_list}" ]; then
    echo "WARNING: Could not discover folders dynamically. Using default list."
    FOLDERS=("00" "01" "02" "03" "04" "05" "06" "07" "08" "09")
else
    while IFS= read -r folder; do
        FOLDERS+=("${folder}")
    done <<< "${folder_list}"
    echo "Discovered ${#FOLDERS[@]} folders: ${FOLDERS[@]}"
fi

echo "Folders to process: ${FOLDERS[@]}"
echo "========================================================================"
echo ""

total_downloaded=0
total_failed=0
total_size=0

# Function to extract .pb.gz filenames from GitHub JSON
get_filenames_from_folder() {
    local folder=$1
    local folder_url="${BASE_URL}/${folder}"
    
    echo "Scanning folder: ${folder}/" >&2
    
    # Fetch the GitHub page which contains JSON data
    # Extract filenames from the embedded JSON in the HTML
    curl -s "${folder_url}" | \
        grep -oP 'ord_dataset-[a-f0-9]{32}\.pb\.gz' | \
        sort -u
}

# Function to download a single file
download_file() {
    local folder=$1
    local filename=$2
    local output_path="${OUTPUT_DIR}/${filename}"
    local download_url="${RAW_URL}/${folder}/${filename}"
    
    # Skip if already exists and is larger than 1KB (not an error page)
    if [ -f "${output_path}" ]; then
        local file_size=$(stat -f%z "${output_path}" 2>/dev/null || stat -c%s "${output_path}" 2>/dev/null || echo 0)
        if [ "${file_size}" -gt 1024 ]; then
            echo "  [SKIP] ${filename} (already exists)"
            return 0
        else
            echo "  [RETRY] ${filename} (previous download was incomplete)"
            rm -f "${output_path}"
        fi
    fi
    
    echo "  [DOWN] ${filename}"
    
    # Download with curl quietly
    # Use -L to follow redirects, -f to fail on HTTP errors, -s for silent
    if curl -f -L -s -o "${output_path}" "${download_url}"; then
        local file_size=$(du -h "${output_path}" 2>/dev/null | cut -f1)
        echo "  [OK]   ${filename} (${file_size})"
        return 0
    else
        echo "  [FAIL] ${filename}"
        rm -f "${output_path}"  # Clean up partial download
        return 1
    fi
}

# Export function for parallel execution
export -f download_file
export OUTPUT_DIR RAW_URL

# Main download loop
all_files=""
for folder in "${FOLDERS[@]}"; do
    echo ""
    echo "========================================================================"
    echo "Processing folder: ${folder}/"
    echo "========================================================================"
    
    # Get list of files in this folder
    filenames=$(get_filenames_from_folder "${folder}")
    
    if [ -z "${filenames}" ]; then
        echo "  No .pb.gz files found in folder ${folder}/"
        continue
    fi
    
    file_count=$(echo "${filenames}" | wc -l)
    echo "  Found ${file_count} files"
    
    # Add folder prefix to each filename
    while IFS= read -r filename; do
        all_files="${all_files}${folder}|${filename}"$'\n'
    done <<< "${filenames}"
done

# Download all files in parallel using GNU parallel or xargs
echo ""
echo "========================================================================"
echo "Starting parallel downloads..."
echo "========================================================================"
echo ""

if command -v parallel &> /dev/null; then
    # Use GNU parallel if available
    echo "${all_files}" | parallel -j ${MAX_PARALLEL} --colsep '|' download_file {1} {2}
elif command -v xargs &> /dev/null; then
    # Fallback to xargs (less features but more widely available)
    echo "${all_files}" | xargs -n 2 -P ${MAX_PARALLEL} -I {} bash -c 'IFS="|" read -ra PARTS <<< "{}"; download_file "${PARTS[0]}" "${PARTS[1]}"'
else
    # Serial fallback if no parallel tool available
    echo "WARNING: Neither 'parallel' nor 'xargs' found. Downloading serially..."
    while IFS='|' read -r folder filename; do
        [ -z "$folder" ] && continue
        download_file "$folder" "$filename"
    done <<< "${all_files}"
fi

# Count results
total_downloaded=$(find "${OUTPUT_DIR}" -name "*.pb.gz" -size +1k 2>/dev/null | wc -l)
total_failed=0  # TODO: track failures properly in parallel mode

# Calculate total size
if [ ${total_downloaded} -gt 0 ]; then
    total_size=$(du -sh "${OUTPUT_DIR}" 2>/dev/null | cut -f1)
fi

# Summary
echo ""
echo "========================================================================"
echo "DOWNLOAD SUMMARY"
echo "========================================================================"
echo "  Files downloaded: ${total_downloaded}"
echo "  Total size: ${total_size}"
echo "  Location: ${OUTPUT_DIR}"
echo "========================================================================"
echo ""

if [ ${total_downloaded} -eq 0 ]; then
    echo "WARNING: No files were downloaded!"
    echo "Check your internet connection or GitHub repository access."
    exit 1
else
    echo "SUCCESS: Downloaded ${total_downloaded} ORD dataset files!"
    echo "Run 'python build_kg.py' to build the knowledge graph."
fi
