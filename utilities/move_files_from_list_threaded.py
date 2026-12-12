import os
import csv
import shutil
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# calculate_background.py will output a list of missing files. 
# create a csv file with the original path and the destination path
# this script will copy the files from the original path to the destination path

# WORKS WITH df_sorted format from make_video.py FALL 2025 !!

# to use output from MODE 1 you move from /Volumes/LaCie/output_folder to /Volumes/LaCie/output_folder_tempname
# Set SEARCH_CSV_SUBFOLDERS to include CSVs in immediate subfolders.
# paths in that file are hardcoded to /Volumes/LaCie/output_folder/etc/etc.jpg

# if not USE_DF_SORTED then csv format should be <site_name_id>, <local_file_path> this is basic query:
'''
SELECT i.site_name_id, i.imagename
FROM Images i
JOIN ImagesKeywords ik on i.image_id = ik.image_id
JOIN SegmentOct20 s on i.image_id = s.image_id
WHERE ik.keyword_id = 4222


SELECT i.site_name_id, i.imagename
FROM Images i
JOIN SegmentHelper_T4_T11_T37_T40 s on i.image_id = s.image_id
WHERE NOT (EXISTS (SELECT 1 FROM SegmentHelper_T11_business h WHERE h.image_id = i.image_id))

'''

ROOT_GITHUB = os.path.join(Path.home(), "Documents/GitHub/takingstock/")
# caution: path[0] is reserved for script path (or '' in REPL)
sys.path.insert(1, ROOT_GITHUB)

# import file

from mp_db_io import DataIO

# Define the path to the CSV file
# csv_file = '/Users/michaelmandiberg/Documents/projects-active/facemap_production/test_orig/df_sorted_0_ct9422.csv'

VERBOSE = True
# set origin before constructing io

############################## CONFIG START #################################

#############################################################################
IS_SSD = True  # if True it will use the ORIGIN_SSD path, if False it will use the RAID path
USE_DF_SORTED = True  # if True it will use the df_sorted format from make_video.py, false expects output from SQL query above
#############################################################################

# 1. SOURCE OF TRUTH / which files to move
# this can to be the folder of df_sorted csv produced by MODE 0 if moving segment_images
# if moving output_folder 
# CSV_FOLDER = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/make_video_CSVs/SegmentHelper_Beauty/_BODY_fashion_T38headshot_oneshot" # for testing
CSV_FOLDER = "/Volumes/LaCie/output_folder/_BODY_Thoma_Nov28"
SEARCH_CSV_SUBFOLDERS = True  # also look one folder down, but no deeper

# 2. WHERE TO FIND THE FILES
if not IS_SSD: 
    ORIGIN_SSD = None # if not SSD, set it to None
else:
    # ORIGIN_SSD = "/Volumes/OWC5/segment_images_92_headphones"
    ORIGIN_SSD = "/Volumes/LaCie/output_folder"
    # ORIGIN_SSD = "/Volumes/RAID18/is_not_face18"
    # ORIGIN_SSD = "/Volumes/SSD4_Green/segment_images_detected_63_67"
io = DataIO(IS_SSD, VERBOSE, ORIGIN_SSD)

# 3. WHERE TO MOVE THE FILES
# DEST = os.path.join(io.ROOT_DBx, "NMLdeshard")
# DEST = "/Volumes/RAID18" 
DEST = "/Volumes/LaCie/output_folder_theoffice_final"  # for testing
# DEST = "output_folder_gym_nov7_2026"  # for testing
# DEST = "/Volumes/LaCie/segment_images"  # 250k for headphones
# DEST = "/Volumes/SSD4_Green/segment_images_67_phone_undetected"  # for testing

#############################################################################
MOVE_ORIGINAL_FILE = False # CAREFUL!!!!!!!!! IF TRUE, DELETES ORIGINAL FILES
#############################################################################

############################### CONFIG END ##################################



USE_RAW_PATHS = False # this skips the site_name_id and joins the ORIGIN to the filename in the CSV directly
if USE_RAW_PATHS: ORIGIN = "segment_images_COCO" # if USE_RAW_PATHS this needs to be path to segment_images/images_*
else: ORIGIN = None

USE_HASH_FOLDERS = True  # if True it will create hash folders in the destination folder
IS_TEST = False # this is old, does a shorter run or something. 
TESTING_PRINT_ONLY = False # if True doesn't move, just prints what it would do
OUTPUT_INTERVAL = 1000


if IS_TEST:
    # to run a smaller test, put a few files in the test folder
    DEST = DEST + "_test"
    CSV_FOLDER = CSV_FOLDER + "_test"
    print(f"Running in test mode. Using DEST: {DEST} and CSV_FOLDER: {CSV_FOLDER}")
START = 0
# START = 0  # for testing restart
# first csv file is restart at 2297000

# check for site folders
io.check_site_folders(DEST)

# make folders
if USE_DF_SORTED:
    print("Using df_sorted format")
    for path in io.folder_list[1:]:
        last_folder = os.path.basename(path)
        site_folder = os.path.join(DEST, last_folder)
        if last_folder == '':
            continue
        # else:
        #     print("site_folder", site_folder)
        #     print(f"Last folder: XX{last_folder}XX")

        if not os.path.exists(site_folder):
            os.makedirs(site_folder)
            print(f"Created folder: {site_folder}")
        io.make_hash_folders(site_folder)
else:
    io.make_hash_folders(DEST)

# if os.path.exists("/Volumes/RAID54/images_getty/5/54/975648904.jpg"):
#     print("file exists")
# quit()

moved_count = 0
exists_count = 0
failed_count = 0
i = 0
counter_lock = Lock()
MAX_WORKERS = io.NUMBER_OF_PROCESSES //2  # number of threads to use
MAX_IN_FLIGHT = MAX_WORKERS * 4  # throttle outstanding futures to cap memory

def move_file_pair(original_path, destination_path):
    # temp hack to check for existing files first (bc faster SSD read):
    if os.path.exists(destination_path):
        if VERBOSE:
            print(f" == File already exists, skipping: {destination_path}")
        return "exists"

    # Check if the file path exists
    if os.path.exists(original_path):
        try:
            if not os.path.exists(destination_path):
                destination_dir = os.path.dirname(destination_path)
                if destination_dir and not os.path.exists(destination_dir):
                    os.makedirs(destination_dir, exist_ok=True)
                if VERBOSE or TESTING_PRINT_ONLY:
                    print(f" ++ Copying file: {original_path} to {destination_path}")
                if not TESTING_PRINT_ONLY:
                    if MOVE_ORIGINAL_FILE:
                        # Move the file to the destination location
                        shutil.move(original_path, destination_path)
                    else:
                        # Copy the file to the destination location, but leave the original file in place
                        shutil.copy(original_path, destination_path)
            else:
                if VERBOSE or TESTING_PRINT_ONLY:
                    print(f"File already exists: {destination_path}")
                return "exists"
        except Exception as e:
            if VERBOSE or TESTING_PRINT_ONLY:
                print(f"An error occurred: {e}")
            return "error"
    else:
        if VERBOSE or TESTING_PRINT_ONLY:
            print(f" ><>< File does not exist: {original_path}")
        return "missing"

    return "moved"


def detect_csv_format(csv_path):
    """Auto-detect the CSV structure from its header columns."""
    filename = os.path.basename(csv_path).lower()
    if "cluster_files" in filename:
        return "cache_path"

    try:
        with open(csv_path, mode='r', newline='') as file:
            reader = csv.reader(file)
            try:
                header = next(reader)
            except StopIteration:
                return "unknown"
    except Exception:
        return "unknown"

    normalized = [str(col).strip().lower() for col in header]
    if 'path_to_cache_file' in normalized:
        return "cache_path"
    if 'site_name_id' in normalized and any(col in normalized for col in ['imagename', 'filepath', 'file_path', 'local_file_path']):
        return "legacy_site_path"
    if 'file_path' in normalized or 'path_to_file' in normalized or 'source_path' in normalized:
        return "direct_path"
    return "unknown"


def is_cluster_files_csv(csv_path):
    """Detect the newer cluster_files.csv export format."""
    return detect_csv_format(csv_path) == "cache_path"


def cluster_destination_path(cache_path):
    """Preserve the nested cache-file structure under DEST when a full cache path is provided."""
    path = Path(cache_path)
    parts = path.parts
    if 'output_folder' in parts:
        rel_parts = parts[parts.index('output_folder') + 1:]
    elif len(parts) > 1:
        rel_parts = parts[1:]
    else:
        rel_parts = (path.name,)
    return os.path.join(DEST, *rel_parts)


def worker_task(row_data):
    """Worker function for thread pool"""
    row, row_idx = row_data
    csv_format = detect_csv_format(CSV_FILE_PATH)

    if USE_RAW_PATHS:
        filename = row[1]
        original_path = os.path.join(ORIGIN, filename)
        destination_path = os.path.join(DEST, filename)
        return move_file_pair(original_path, destination_path)

    if VERBOSE:
        print(f"Processing row {row_idx}: {row}")

    if csv_format == "cache_path":
        if len(row) < 3:
            if VERBOSE:
                print(f"Skipping malformed cache-path row: {row}")
            return "error"
        original_path = str(row[2]).strip()
        if not original_path:
            return "error"
        destination_path = cluster_destination_path(original_path)
        return move_file_pair(original_path, destination_path)

    if csv_format == "direct_path":
        if len(row) < 2:
            if VERBOSE:
                print(f"Skipping malformed direct-path row: {row}")
            return "error"
        original_path = str(row[1]).strip()
        destination_path = os.path.join(DEST, os.path.basename(original_path))
        return move_file_pair(original_path, destination_path)

    # Legacy site/path format
    try:
        site_name_id = int(row[1]) if USE_DF_SORTED else int(row[0])
    except ValueError:
        if VERBOSE:
            print(f"Skipping invalid site_name_id line: {row[1] if USE_DF_SORTED else row[0]}")
        return "error"
    site_root = io.folder_list[site_name_id]
    last_folder = os.path.basename(site_root)
    filepath = row[3] if USE_DF_SORTED else row[1]
    original_path = os.path.join(site_root, filepath)
    if USE_HASH_FOLDERS:
        if IS_SSD:
            original_path = os.path.join(ORIGIN_SSD, last_folder, filepath)
            destination_path = os.path.join(DEST, last_folder, filepath)
        else:
            destination_path = os.path.join(DEST, last_folder, filepath)
    else:
        destination_path = os.path.join(DEST, os.path.basename(filepath))

    return move_file_pair(original_path, destination_path)


def move_files_from_csv(csv_file, start=0):
    global CSV_FILE_PATH
    CSV_FILE_PATH = csv_file
    global i, moved_count, exists_count, failed_count
    moved_count = 0
    exists_count = 0
    failed_count = 0
    interval_start_time = time.time()
    interval_moved = 0
    interval_exists = 0
    interval_failed = 0
    interval_processed = 0
    
    def handle_result(status):
        nonlocal interval_moved, interval_exists, interval_failed, interval_processed, interval_start_time
        global i, moved_count, exists_count, failed_count
        if status is None:
            return
        with counter_lock:
            if status == "moved":
                moved_count += 1
                interval_moved += 1
            elif status == "exists":
                exists_count += 1
                interval_exists += 1
            else:
                failed_count += 1
                interval_failed += 1

            i += 1
            interval_processed += 1

            if interval_processed >= OUTPUT_INTERVAL:
                interval_time = time.time() - interval_start_time
                per_file_sec = interval_time / max(1, interval_processed)
                projected_seconds = 100000 * per_file_sec
                proj_hours = int(projected_seconds // 3600)
                proj_minutes = int((projected_seconds % 3600) // 60)
                print(
                    f"Interval ({interval_processed} files): moved {interval_moved}, existed {interval_exists}, failed {interval_failed}; "
                    f"time {interval_time:.1f}s; projected 100000 files: {proj_hours}h {proj_minutes}m"
                )
                current_total = moved_count + exists_count + failed_count
                current_thousands = current_total // 1000
                if current_thousands % 100 == 0:
                    print(f"\n  {current_thousands*1000} done\n")
                interval_start_time = time.time()
                interval_moved = interval_exists = interval_failed = 0
                interval_processed = 0

    submitted = 0
    futures = []
    with open(csv_file, mode='r', newline='') as file:
        # print total number of lines in the csv file without consuming it
        total_lines = sum(1 for _ in file)
        file.seek(0)  # Reset file pointer to the beginning
        print(f"Total lines in CSV file: {total_lines}")
        detected_format = detect_csv_format(csv_file)
        if detected_format == "cache_path":
            print("Detected cache-path CSV format: preserving the full source tree under DEST.")
        elif detected_format == "legacy_site_path":
            print("Detected legacy site/path CSV format.")
        elif detected_format == "direct_path":
            print("Detected direct-path CSV format.")
        else:
            print("Detected unknown CSV format; using generic legacy fallback.")
        reader = csv.reader(file)
        next(reader)  # Skip the header row
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for idx, row in enumerate(reader):
                if idx < start:
                    continue
                futures.append(executor.submit(worker_task, (row, idx)))
                submitted += 1

                if len(futures) >= MAX_IN_FLIGHT:
                    for future in as_completed(futures):
                        handle_result(future.result())
                    futures.clear()

            # drain any remaining futures
            for future in as_completed(futures):
                handle_result(future.result())

    print(f"Processed {submitted} files with up to {MAX_WORKERS} threads (max in-flight {MAX_IN_FLIGHT}).")

def discover_csv_files(folder, search_subfolders):
    skip_files = {
        "meta.csv", "metas.csv", "installation.csv",
        "leg_pose_separability_log.csv", "full_body_used_image_ids.csv",
    }

    def eligible(path):
        return path.is_file() and path.suffix.lower() == ".csv" and path.name.lower() not in skip_files

    entries = sorted(Path(folder).iterdir())
    csv_files = [path for path in entries if eligible(path)]
    if search_subfolders:
        for entry in entries:
            if entry.is_dir():
                csv_files.extend(path for path in sorted(entry.iterdir()) if eligible(path))
    return csv_files


def main():
    global i
    csv_file_list = discover_csv_files(CSV_FOLDER, SEARCH_CSV_SUBFOLDERS)
    if VERBOSE: 
        print(f"Found {len(csv_file_list)} CSV files in {CSV_FOLDER}")
        print(f"this is the list {[str(path) for path in csv_file_list]}")
    for csv_file_path in csv_file_list:
        print(f"Processing CSV file: {csv_file_path}")
        print(f"moving to {DEST}")
        if IS_SSD:
            print(f"  from SSD path: {ORIGIN_SSD}")
        i = 0
        print("Starting to move files from CSV... starting at ", START)
        move_files_from_csv(csv_file_path, start=START)
        print(f"Total files processed: {i}")
        print(f"  Moved: {moved_count}, existed: {exists_count}, failed: {failed_count}")
        print("Finished moving files.")

if __name__ == '__main__':
    main()