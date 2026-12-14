import math
import cv2
import os
import random
import json
import tempfile
import numpy as np
import pandas as pd

# mine
from mp_db_io import DataIO
import re
from pymediainfo import MediaInfo



# conda activate minimal_ds -- requires mps_torch310 or minimal_ds but not base. minimal_ds for video

# I/O utils
io = DataIO()
db = io.db

MODES = ["merge_images_paris_photo", "merge_images_body_autocrop", "make_video", "make_video_smooth_osc", "make_video_smooth_linear"]
MODE_CHOICE = 1
CURRENT_MODE = MODES[MODE_CHOICE]

DEBUG = False
SHOW_BLEND_POSITION = False # this draws image i count on the frame

# Provide the path to the folder containing the images
ROOT_FOLDER_PATH = '/Volumes/LaCie/'
# ROOT_FOLDER_PATH = '/Volumes/OWC4'
# ROOT_FOLDER_PATH = '/Users/michaelmandiberg/Documents/projects-active/facemap_production/'
# if IS_CLUSTER this should be the folder holding all the cluster folders
# if not, this should be the individual folder holding the images
# will not accept clusterNone -- change to cluster00
# FOLDER_NAME = "/Volumes/LaCie/output_folder/_ARMS_Thoma_1x1_hz"
FOLDER_NAME = "/Volumes/LaCie/output_folder/_ARMS_fashion_T38headshot_oneshot/"

# FOLDER_NAME = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/_TheOffice_BaselInstall_archival/"
if io.IS_TENCH:
    ROOT_FOLDER_PATH = '/Users/tenchc/Documents/GitHub/taking_stock_production/segment_images'
    FOLDER_NAME = "installation_images"

# iterate through folders? 
IS_CLUSTER = True
PARALLEL_MERGE_WORKERS = 10  # set > 1 to parallelize per-subfolder work with multiprocessing.Pool
STILL_MERGE_MAX_IMAGES = 64
# Stills retain the legacy pairwise behavior: unpaired images are dropped at each
# round, so only the largest power-of-two prefix contributes to the final image.
# Intermediates are uncompressed; allow space for up to six full-size images per worker.
STILL_MERGE_TEMP_DIR = None  # None uses the system temporary directory

# if None, won't crop. else if int, will crop output to that count
CROP_AFTER_COUNT = None

# minimum-image cutoff. Set to None or 0 to disable entirely.
# This applies to the actual mp4 build, not the GIF preview export path.
# Video-only, unless you turn on USE_THRESHOLD_FOR_IMAGES
CUTOFF_THRESHOLD = 0
USE_THRESHOLD_FOR_IMAGES = True


# if you borked the installation file, turn this on to JUST rebuilt it
DO_INSTALLATION_ONLY = False

LOOPING = False # defaults
REPEAT = 1 # will repeat the entire sequence this many times, for looping videos
EXPORT_GIF = False # if true, it will save still jpg and animated gif for each subfolder
STRICT_UNIQUE_IMAGE_PLACEMENT = False
BLEND_END_TO_FIRST = True
OFFSET_ON_BUILD = True
START_FRAME_OFFSET = 0
pending_offset_frames = []

# these have separate overrides for "osc" mode below
MERGE_PERIOD = 1  # repeats each merge-size level during ramp up/down
FULL_MERGE_PERIOD = 0  # explicit hold-at-peak frames per cycle
FULL_MERGE_PERIOD_GIF = None  # None -> reuse FULL_MERGE_PERIOD for GIF cycle length
AUTO_DISTRIBUTE_CYCLE_PERIOD = False  # optionally spread images into near-even full cycles
SINGLETON_MODE = "blended_singleton"  # blended_singleton preserves the current soft singleton behavior
# Preserve full frame budget by default: do not drop boundary singletons.
SKIP_BOUNDARY_SINGLETONS = False
# Keep strict-unique exports at target duration by avoiding extra seam coda frames.
STRICT_UNIQUE_SEAM_EXTRA_FRAMES = False
# Target number of visible singleton frames at cycle transitions in strict mode.
# Keeping this at 1 preserves a clean transition without changing frame count.
TRANSITION_SINGLETON_TARGET = 1

# GIF export tuning (size/quality/speed tradeoffs).
GIF_EXPORT_MAX_DIM = 512  # max of width/height, preserving aspect ratio
GIF_FRAME_DELAY_SECONDS = None  # set explicit per-frame delay in seconds, e.g. 0.024
GIF_FRAME_DELAY_MULTIPLIER = 3.0  # used when GIF_FRAME_DELAY_SECONDS is None
GIF_QUANTIZE_COLORS = 160  # 2-256, smaller means smaller file and less color detail
GIF_DITHER = True
GIF_OPTIMIZE = True
GIF_LOOP_COUNT = 0  # 0 means infinite loop
GIF_CREATION_COUNT = 3 # number of times to create the GIF, to get a better result. Save all three
GIF_DO_OSC = False # if True, will do an oscillating merge from START_MERGE up to MERGE_COUNT and back down to START_MERGE
GIF_USE_SMOOTH_MERGE_COUNT = False # if True, creates tweens between keyframes
if GIF_USE_SMOOTH_MERGE_COUNT:
    GIF_FRAME_DELAY_MULTIPLIER = 1.0  # use the same frame delay as the smooth merge count

# control if it limits work to just preview image creation. Only one of these can be true. skip video takes precedence
GIF_SO_SKIP_VIDEO = False # if True, will skip the video merge and just do the GIF merge
GIF_SO_STOP_VIDEO_AFTER_JPG = False # if True, will stop the video merge after the first JPG is written

singleton_skip_counts = {
    "leading_non_first": 0,
    "terminal_non_final": 0,
    "terminal_final": 0,
}
EXPORT_FIRST_CYCLE_STILL_ENABLED = False
EXPORT_STILL_COUNT = 0
EXPORT_FIRST_CYCLE_STILL_PATH = None
last_image_written = None
first_image_written = None
run_counter = 0
LOOP_SEAM_BLEND_STEPS = 4

MERGE_COUNT = START_MERGE = PERIOD = FRAMERATE = ALREADY_CROPPED = None
IS_VIDEO = IS_VIDEO_MERGE = SMOOTH_MERGE = OSCILATING_MERGE = False
if "merge_images" in CURRENT_MODE:
# are we making videos or making merged stills?
    IS_VIDEO = False

    # handle the autocropped bodies
    if "autocrop" in CURRENT_MODE:
        ALREADY_CROPPED = True # images are already cropped to ratio for each subfolder, and need to be scaled
    else:
        ALREADY_CROPPED = False # images are not cropped to ratio, need to be cropped and scaled

elif "make_video" in CURRENT_MODE:
    IS_VIDEO = True

    # control default merging behavior
    FRAMERATE = 12
    PERIOD = 30 # how many images in each merge cycle
    MERGE_COUNT = 12 # largest number of merged images, overriden below
    START_MERGE = 1 # number of images merged into the first image. Can be 1 (no merges) or >1 (two or more images merged)

    if "smooth" in CURRENT_MODE:
        # all smooth video shared settings go here
        SMOOTH_MERGE = True # if true, will do a smooth merge from MERGE_COUNT down to START_MERGE
        IS_VIDEO_MERGE = True
        FRAMERATE = 30

    if "linear" in CURRENT_MODE:
        SMOOTH_MERGE_COUNT = 2 # how many transition tween frames betwen each keyframe
        MERGE_COUNT = 8 # how many additional images are sent in to the merge funciton (1 + MERGE_COUNT is total)
    elif "osc" in CURRENT_MODE:
        OSCILATING_MERGE = True # if true, will do an oscillating merge from START_MERGE up to MERGE_COUNT and back down to START_MERGE 
        LOOPING = True
        # Enforce no cycle overlap and no source-image duplication for this mode.
        STRICT_UNIQUE_IMAGE_PLACEMENT = True
        # distinct_singleton is fully reaches singleton
        # blended_singleton is a softer version never fully reaches singleton
        SINGLETON_MODE = "distinct_singleton"
        PERIOD = 30 # how many images in each merge cycle
        MERGE_COUNT = 8 # largest number of merged images 
        START_MERGE = 1 # number of images merged into the first image. Can be 1 (no merges) or >1 (two or more images merged)
        MERGE_PERIOD = 1 
        FULL_MERGE_PERIOD_GIF = 6  # None -> reuse FULL_MERGE_PERIOD for GIF cycle length
        MERGE_COUNT_GIF = 6
        if REPEAT > 1: 
            # if more than 100 frames (e.g. 60s video) make longer loop cycles that progress through images
            # longer ramp up/down, produce min period of 42
            # MERGE_PERIOD = 2  # set to 2 to double ramp duration
            FULL_MERGE_PERIOD = 19  # set >0 to hold at MERGE_COUNT for N frames
        else: 
            # shorter ramp up/down, produce period of 30, which will round up to 33 or 34, to loop 3x per 100
            FULL_MERGE_PERIOD = 14
        AUTO_DISTRIBUTE_CYCLE_PERIOD = True # this controls whether the period is calculated from total count
        SMOOTH_MERGE_COUNT = 2 # how many transition tween frames betwen each keyframe. 2 is standard (3 frames per image/10 img per second). I slowed it down with 3 (4 frames per image)

# import moviepy only if making videos
if IS_VIDEO:
    # need conda activate minimal_ds
    from moviepy import *
    from moviepy import VideoFileClip, AudioFileClip

SAVE_METAS_AUDIO = False
SAVE_INSTALLATION_METAS = True
BUILD_WITH_AUDIO = False
ALL_ONE_VIDEO = False
USE_CURRENT_DIMS = True # don't do any scaling
LOWEST_DIMS = True # make this False if assembling big images eg full body # False if doing Paris Photo faces
FULLBODY = True # this is for full body images, will change GIGA_DIMS to FULLBODY_DIMS
SORT_ORDER = "Chronological"
DO_RATIOS = False
GIGA_DIMS = [20688,20648]
FULLBODY_DIMS = [32000,32000]
TEST_DIMS = [4000,4000] 
REG_DIMS = [3448,3448]
VID_DIMS_TEST = [2160,2160] # this is the target dimension for BSC videos. it is also the key to the ratio dict if USE_CANONICAL_RATIOS is True
# VID_DIMS_TEST = [1785,1785]
# VID_DIMS_TEST = [1000, 1000] # this is the target dimension for BSC videos. it is also the key to the ratio dict if USE_CANONICAL_RATIOS is True
SKIP_PREFIX = "_x"
FORCE_LS = True

############################
USE_CANONICAL_RATIOS = True
# override, as LOWEST_DIMS must be true to USE_CANONICAL_RATIOS
if USE_CANONICAL_RATIOS: LOWEST_DIMS = True 

# to do scale aware video selection, you need to
# 1. in merge, USE_CANONICAL_RATIOS must be true
# 2. must run merge x number of times, for each size you want to have videos at
# 3. all output files should be registered in the same installation.csv and have the size in the filename
# that is all you need to do in takingstock
# 
# in taking-stock-install you need to set scale select to true
 
############################

ADD_TO_EXISTING_INSTALLATION_CSV = True  # if True, append new rows to existing installation.csv instead of overwriting

LIMIT_DICT = {
    720: [1280, 720],
    1000: [3840, 1000],
    1080: [1920, 1080],
    1785: [3840, 1785],
    2160: [3840, 2160]
}

SCALE_IMGS = False # default
if USE_CURRENT_DIMS: 
	GIGA_DIMS = None
elif LOWEST_DIMS: 
    if "smooth" in CURRENT_MODE:
        GIGA_DIMS = VID_DIMS_TEST
    else:
        GIGA_DIMS = REG_DIMS
    SCALE_IMGS = True
elif FULLBODY:
    GIGA_DIMS = FULLBODY_DIMS
    SCALE_IMGS = False
elif ALREADY_CROPPED:
    SCALE_IMGS = True
VERBOSE = True
None_counter = 0
# Provide the path to the folder containing the images
# if IS_CLUSTER this should be the folder holding all the cluster folders
# if not, this should be the individual folder holding the images
# will not accept clusterNone -- change to cluster00
FOLDER_PATH = os.path.join(ROOT_FOLDER_PATH,FOLDER_NAME)
# FOLDER_PATH = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/keyword_body3D_tests/body3D_512" # temp override for testing
# FOLDER_PATH = os.path.join(io.ROOT_PROD,"render_folder")
DIRS = ["1x1", "4x3", "16x10"]
OUTPUT = os.path.join(io.ROOTSSD, "audioproduction")
# Extract the topic number from the folder name
match = re.search(r'topic(\d+)', FOLDER_NAME)
if match:
    TOPIC = int(match.group(1))
    print("TOPIC", TOPIC)
else:
    TOPIC = None
    print("TOPIC", TOPIC)
CSV_FILE = f"metas_{TOPIC}.csv"
OBJECT_SIGNATURE_EXPORT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "utilities",
    "data",
    "ObjectSignatures_ImagesObjectSignatures_202609091654.csv",
)

# print out current settings:
print(f"SCALE_IMGS {SCALE_IMGS}, USE_CANONICAL_RATIOS {USE_CANONICAL_RATIOS}, GIGA_DIMS {GIGA_DIMS}, FULLBODY {FULLBODY}, ALREADY_CROPPED {ALREADY_CROPPED}, USE_CURRENT_DIMS {USE_CURRENT_DIMS}, LOWEST_DIMS {LOWEST_DIMS}")

def smooth_merge_transition(image1, image2, blend_steps):
    transition_images = []
    total_alphas = np.linspace(0, 1, (blend_steps + 2))  # including the start and end images
    # exclude the start one, as that is not needed
    useful_alphas = total_alphas[1:]
    for alpha in useful_alphas:
        # print(f"alpha: {alpha:.2f}")
        blended = cv2.addWeighted(image1, 1 - alpha, image2, alpha, 0)
        blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
        transition_images.append(blended_uint8)
    return transition_images


def build_loop_seam_transition(last_frame, first_frame, blend_steps=LOOP_SEAM_BLEND_STEPS):
    """Return in-between seam frames from last rendered frame to first rendered frame.

    Excludes both endpoints to avoid duplicating existing boundary frames.
    """
    if last_frame is None or first_frame is None:
        return []

    last_u8 = np.clip(last_frame, 0, 255).astype(np.uint8)
    first_u8 = np.clip(first_frame, 0, 255).astype(np.uint8)

    if last_u8.shape != first_u8.shape:
        first_u8 = cv2.resize(first_u8, (last_u8.shape[1], last_u8.shape[0]), interpolation=cv2.INTER_AREA)

    if blend_steps is None or int(blend_steps) <= 0:
        return []

    total = int(blend_steps)
    # Keep only interior alphas so we do not duplicate the already-written endpoints.
    alphas = np.linspace(0.0, 1.0, total + 2)[1:-1]
    seam_frames = []
    for alpha in alphas:
        blended = cv2.addWeighted(last_u8, 1.0 - alpha, first_u8, alpha, 0.0)
        seam_frames.append(np.clip(blended, 0, 255).astype(np.uint8))
    return seam_frames

def merge_images_numpy(image_list, make_first_image=False):
    global last_image_written
    """
    Merge multiple cv2 images with equal weighting using pure NumPy operations.
    
    Args:
        image_list: List of cv2 images (already loaded with cv2.imread)
    
    Returns:
        Merged image as a cv2/numpy array
    """
    # print("merge_images_numpy merging", len(image_list), "images with numpy")
    if not image_list:
        print("No images to merge")
        return None
    elif len(image_list) == 1 and last_image_written is None:
        print("only one image, returning it directly AS LIST, shape is", image_list[0].shape)
        if make_first_image:
            last_image_written = image_list[0].astype(np.float32)
            return last_image_written
        return [image_list[0]]
    # print("image_list[0].shape", image_list[0].shape)
    if len(image_list[0].shape) == 2:
        print("removed item 0 from the list - i think for non-images?")
        image_list.pop(0)
    # Get dimensions of the first image
    h, w = image_list[0].shape[:2]
    
    # Ensure all images are the same size and format
    processed_images = []
    images_to_return = []
    # print(f"last_image_written before processing: {last_image_written.shape if last_image_written is not None else 'None'}")
    for img in image_list:
        # Handle grayscale images
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # Resize if needed
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        processed_images.append(img.astype(np.float32))
    
    # old route, two images to one:
    # Stack all images along a new axis
    stacked = np.stack(processed_images, axis=0)
    
    # Take the mean along the stacking axis
    merged_img = np.mean(stacked, axis=0)
        
    # Convert back to uint8
    merged_img = np.clip(merged_img, 0, 255).astype(np.uint8)
    merged_img_float = merged_img.astype(np.float32)

    if make_first_image == True: 
        print("make_first_image is True, returning merged_img_float as first image, shape", merged_img_float.shape)
        last_image_written = merged_img_float
        return last_image_written
    
    this_last_image_written = last_image_written.astype(np.float32) if last_image_written is not None else None

    # print("this_last_image_written shape", this_last_image_written.shape if this_last_image_written is not None else 'None')
    # print("merged_img_float shape", merged_img_float.shape)
    if SMOOTH_MERGE:
        images_to_return = smooth_merge_transition(this_last_image_written, merged_img_float, SMOOTH_MERGE_COUNT)
    else:
        merged_img_uint8 = np.clip(merged_img, 0, 255).astype(np.uint8)
        images_to_return.append(merged_img_uint8)
    return images_to_return

def get_median_image_dimensions(all_img_path_list, subfolder_path=None):
    # all_img_path_list is a list of paths to images
    # use pymediainfo to get median dimensions withouth opening all the files
    # just check the metadata
    heights = []
    widths = []
    counter = 0
    for image_path in all_img_path_list:
        # print("checking image for dimensions", image_path)
        if subfolder_path and not os.path.isabs(image_path):
            image_path = os.path.join(subfolder_path, image_path)
        metadata = MediaInfo.parse(image_path)
        if metadata is None or metadata.tracks is None: continue
        for track in metadata.tracks:   
            if track.track_type == 'Image':
                # if VERBOSE: print("track.height, track.width", track.height, track.width)
                if track.height is not None and track.width is not None:
                    heights.append(track.height)
                    widths.append(track.width)
        counter += 1
        if counter > 20: break
    if len(heights) == 0 or len(widths) == 0:
        print("no heights or widths found, need to skip this one")
        return None
    median_height = np.median(heights)
    median_width = np.median(widths)
    return int(median_height), int(median_width)

def crop_scale_giga(img1, DIMS=GIGA_DIMS):
    if GIGA_DIMS is None:
        print("GIGA_DIMS is None, returning original image")
        return img1
    elif SCALE_IMGS:
        # this is potentially messy, because it was originally designed to crop images when there were small size differences
        # but now I'm using it to resize gigas during test runs. 
        # Resize the image to GIGA_DIMS
        if abs(img1.shape[0] - img1.shape[1]) > img1.shape[0] // 10:
            aspect_ratio = img1.shape[1] / img1.shape[0]
            if VERBOSE: print("aspect_ratio", aspect_ratio)
            if abs((16/9) - aspect_ratio) < 0.1:
                if VERBOSE: print("scaling to HORIZ 16x9")
                # make the long side 16 units
                if DIMS[0] == 1080:
                    resize_width = 1920
                    resize_height = DIMS[0]
                else: print("DIMS not changed for 16x9")
            elif abs((9/16) - aspect_ratio) < 0.1:
                if VERBOSE: print("scaling to VERT 9x16")
                if DIMS[1] == 1080:
                    resize_height = 1920
                    resize_width = DIMS[1]
                else: print("DIMS not changed for 9x16")

                # DIMS = [DIMS[1]*9//16, DIMS[1]]
                print(f"DIMS set to resize_height: {resize_height}, resize_width: {resize_width}")
                # DIMS = [DIMS[1]*9//16, DIMS[1]]
            # if the image is not square, establish a DIMS ratio based on the larger dimension
            elif img1.shape[0] > img1.shape[1]:
                ratio = DIMS[0] / img1.shape[0]
                resize_width = int(img1.shape[1] * ratio)
                resize_height = DIMS[0]
            else:
                ratio = DIMS[1] / img1.shape[1]
                resize_height = int(img1.shape[0] * ratio)
                resize_width = DIMS[1]
        elif abs(img1.shape[0] - img1.shape[1]) < img1.shape[0] // 10:
            # catch the square ones for video merge
            if DIMS == [1080, 1080]:
                if VERBOSE: print("scaling to 1920,1920")
                resize_width = 1920
                resize_height = 1920
        else:
            resize_width = DIMS[1]
            resize_height = DIMS[0]
        if VERBOSE: print("resizing image to", resize_width, resize_height)
        img1 = cv2.resize(img1, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
        if VERBOSE: print("img1.shape after resize", img1.shape)
    else:
        if VERBOSE: print("cropping image to", DIMS)
        # height, width = img1.shape[:3]
        if img1.shape[0] > DIMS[0] or img1.shape[1] > DIMS[1]:
            height, width, _ = img1.shape
            start_row = (height - DIMS[0]) // 2
            start_col = (width - DIMS[1]) // 2
            print("start_row", start_row, "start_col", start_col)
            img1 = img1[start_row:start_row + DIMS[0], start_col:start_col + DIMS[1]]
    return img1

def crop_scale_canonical(img1, ratios_table=None, limit=None):
    """This function is used to crop and scale images to a canonical ratio, it is enabled by setting USE_CANONICAL_RATIOS to True in the top of merge_expanded_images.py file.
    It uses a table of ratios and limits to determine the appropriate ratio and limit to use.
    The ratio table is stored on the shared DataIO instance as io.RATIOS_DICT.
    The limit is the maximum width and height of the image.
    The ratio is the aspect ratio of the image.
    The function returns the cropped and scaled image.
    """
    img_height, img_width = img1.shape[:2]
    print(f"crop_scale_canonical: img shape {img1.shape}, VID_DIMS_TEST[0]={VID_DIMS_TEST[0]}")

    if ratios_table is None and VID_DIMS_TEST[0] is not None:
        this_dim = VID_DIMS_TEST[0]
        try: 
            ratio_list = io.RATIOS_DICT[this_dim]
            limit = LIMIT_DICT[this_dim]
            # ratios_table = eval("RATIOS_"+this_dim)
            # limit = eval("LIMIT_"+this_dim)
            print(f"crop_scale_canonical: VID_DIMS_TEST[0]={this_dim}, selected ratio_list {ratio_list}, limit", limit)
        except: 
            print(f"ERROR crop_scale_canonical: VID_DIMS_TEST[0]={VID_DIMS_TEST[0]} must be 1080 or 2160 to select a ratios table — exiting")
            import sys; sys.exit(1)
    else:
        print("crop_scale_canonical: using provided ratios_table, limit", limit)

    print(f"crop_scale_canonical: this_dim={this_dim}, {len(ratio_list)} canonical ratios available")

    aspect_ratio = img_width / img_height
    print(f"crop_scale_canonical: image aspect_ratio (w/h) = {aspect_ratio:.4f}")

    closest_ratio_key = None
    closest_dims = None
    min_diff = float('inf')
    for ratio_dict in ratio_list:
        for ratio_key, dims in ratio_dict.items():
            diff = abs(ratio_key - aspect_ratio)
            print(f"  checking canonical ratio {ratio_key} -> dims {dims}, diff={diff:.4f}")
            if diff < min_diff:
                min_diff = diff
                closest_ratio_key = ratio_key
                closest_dims = dims

    print(f"crop_scale_canonical: closest canonical ratio={closest_ratio_key}, target dims (w,h)={closest_dims}, diff={min_diff:.4f}")

    target_w, target_h = closest_dims

    # Many mp4 pipelines/codecs require even frame dimensions.
    # Round down to the nearest even size to avoid silent writer failures.
    if target_w % 2 != 0:
        print(f"crop_scale_canonical: target width {target_w} is odd, decrementing to {target_w - 1}")
        target_w -= 1
    if target_h % 2 != 0:
        print(f"crop_scale_canonical: target height {target_h} is odd, decrementing to {target_h - 1}")
        target_h -= 1
    if target_w > limit[0] or target_h > limit[1]:
        print(f"WARNING crop_scale_canonical: target dims [{target_w},{target_h}] exceed limit {limit} — clamping")
        target_w = min(target_w, limit[0])
        target_h = min(target_h, limit[1])
        print(f"crop_scale_canonical: clamped target dims to [{target_w},{target_h}]")
    else:
        print(f"crop_scale_canonical: target dims [{target_w},{target_h}] within limit {limit} — ok")

    scale_w = target_w / img_width
    scale_h = target_h / img_height
    scale = max(scale_w, scale_h)
    # Use ceil and floor guards so resized dims are never smaller than target dims.
    scaled_w = max(target_w, int(math.ceil(img_width * scale)))
    scaled_h = max(target_h, int(math.ceil(img_height * scale)))
    print(f"crop_scale_canonical: scale_w={scale_w:.4f}, scale_h={scale_h:.4f}, using scale={scale:.4f}")
    print(f"crop_scale_canonical: resizing to ({scaled_w}, {scaled_h}) before crop")

    img1 = cv2.resize(img1, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    print(f"crop_scale_canonical: img shape after resize {img1.shape}")

    start_row = max(0, (scaled_h - target_h) // 2)
    start_col = max(0, (scaled_w - target_w) // 2)
    print(f"crop_scale_canonical: center-crop start_row={start_row}, start_col={start_col}")
    end_row = min(start_row + target_h, scaled_h)
    end_col = min(start_col + target_w, scaled_w)
    img1 = img1[start_row:end_row, start_col:end_col]
    if img1.shape[0] != target_h or img1.shape[1] != target_w:
        # Final safety net against any boundary/rounding edge case.
        print(
            "crop_scale_canonical: safety resize to target dims",
            f"from {img1.shape[:2]} to ({target_h}, {target_w})",
        )
        img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_AREA)
    print(f"crop_scale_canonical: img shape after center-crop {img1.shape}")

    return img1

def iterate_image_list(FOLDER_PATH,image_files, successes, output_dims=None, reuse_first=False):

    def handle_giga_dims(img1, output_dims=None):
        # Always resize img1 to GIGA_DIMS
        if output_dims is not None:
            print("resizing to output_dims", output_dims)
            output_height, output_width = output_dims
            # need to flip these for cv2
            if img1.shape[:2] != (output_height, output_width):
                img1 = cv2.resize(img1, (output_width, output_height), interpolation=cv2.INTER_AREA)
            print("img1.shape after resize to output_dims", img1.shape)
        elif img1.shape[0] > TEST_DIMS[0] or img1.shape[1] > TEST_DIMS[1]:
            # if VERBOSE: print("image shape >", img1.shape, image_files[i])
            img1 = crop_scale_giga(img1)
        elif img1.shape[0] == REG_DIMS[0] and img1.shape[1] == REG_DIMS[1]:
            # not change needed
            pass
        elif img1.shape[0] > REG_DIMS[0] or img1.shape[1] > REG_DIMS[1]:
            if VERBOSE: print(f"image shape {img1.shape} > {REG_DIMS}, {image_files[i]}")
            img1 = crop_scale_giga(img1, REG_DIMS)
        return img1

    def handle_canonical_dims(img1, output_dims=None):
        """This function is used to crop and scale images to a canonical ratio, it is enabled by setting USE_CANONICAL_RATIOS to True in the top of merge_expanded_images.py file."""
        print(f"handle_canonical_dims: img shape {img1.shape}, output_dims={output_dims}")
        if output_dims is not None:
            print("handle_canonical_dims: output_dims provided, resizing directly to", output_dims)
            output_height, output_width = output_dims
            # need to flip these for cv2
            if img1.shape[:2] != (output_height, output_width):
                img1 = cv2.resize(img1, (output_width, output_height), interpolation=cv2.INTER_AREA)
            print("handle_canonical_dims: img shape after resize to output_dims", img1.shape)
        else:
            print("handle_canonical_dims: no output_dims, delegating to crop_scale_canonical")
            img1 = crop_scale_canonical(img1)
            print("handle_canonical_dims: img shape after crop_scale_canonical", img1.shape)
        return img1

    def load_image(img_file_or_path):
        if type(img_file_or_path) is np.ndarray:
            img1 = img_file_or_path
        else:
            print("loading", img_file_or_path)
            img1 = cv2.imread(os.path.join(FOLDER_PATH, img_file_or_path))
        return img1
    
    # Initialize the merged pairs list with the images in pairs
    merged_pairs = []
    if type(image_files[0]) is np.ndarray:
        loaded = True
    else:
        loaded = False
    print(f"[iterate_image_list] loaded {loaded} and USE_CANONICAL_RATIOS {USE_CANONICAL_RATIOS} ")
    # Iterate through the image files and merge them in pairs
    for i in range(0, len(image_files), 2):
        img1 = load_image(image_files[i])
        if USE_CANONICAL_RATIOS:
            img1 = handle_canonical_dims(img1, output_dims)
        else:
            img1 = handle_giga_dims(img1, output_dims)
        print("starting round", i, "img1.shape", img1.shape)
        # Check if there is a second image available
        if i + 1 < len(image_files):
            img2 = load_image(image_files[i+1])
            if USE_CANONICAL_RATIOS:
                img2 = handle_canonical_dims(img2, output_dims)
            else:
                img2 = handle_giga_dims(img2, output_dims)

            if len(img1.shape) == 2:  # img1 is grayscale
                img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
            if len(img2.shape) == 2:  # img2 is grayscale
                img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
            print(i, img1.shape, img2.shape)

            # Merge the pair of images 50/50
            if reuse_first and img1.flags.c_contiguous and img1.flags.writeable:
                blend = cv2.addWeighted(img1, 0.5, img2, 0.5, 0.0, dst=img1)
            else:
                blend = cv2.addWeighted(img1, 0.5, img2, 0.5, 0.0)
            merged_pairs.append(blend)
            successes += 1
        else:
            if IS_VIDEO and IS_VIDEO_MERGE:
                merged_pairs.append(img1)
                successes += 1
            else:
                print("skipping image key number", str(i))
            # Only one image left, add it to the merged pairs list directly
            # merged_pairs.append(img1)
    print("len(merged_pairs) after iterate_image_list", len(merged_pairs))
    # quit()
    return merged_pairs, successes

def merge_still_streaming(image_paths, folder_path, output_dims=None):
    """Reproduce the pairwise still merge while keeping intermediate images on disk."""
    pending = {}
    successes = 0
    readable_count = 0
    reference_shape = None

    with tempfile.TemporaryDirectory(prefix="takingstock-merge-", dir=STILL_MERGE_TEMP_DIR) as temp_dir:
        print(f"Still merge temporary files: {temp_dir}")
        for image_path in image_paths[:STILL_MERGE_MAX_IMAGES]:
            path = os.path.join(folder_path, image_path)
            image = safe_imread(path)
            if image is None:
                print(f"Skipping unreadable image: {path}")
                continue
            readable_count += 1
            if reference_shape is None:
                reference_shape = image.shape
            elif image.shape != reference_shape:
                image = cv2.resize(image, (reference_shape[1], reference_shape[0]), interpolation=cv2.INTER_AREA)

            level = 0
            while level in pending:
                previous_path = pending.pop(level)
                previous = np.load(previous_path, allow_pickle=False)
                os.remove(previous_path)
                merged, successes = iterate_image_list(
                    folder_path, [previous, image], successes, output_dims, reuse_first=True
                )
                image = merged[0]
                del previous, merged
                level += 1
            temp_path = os.path.join(temp_dir, f"level-{level}.npy")
            np.save(temp_path, image, allow_pickle=False)
            del image
            pending[level] = temp_path

        if readable_count < 2:
            print("Fewer than two readable images; no still merge was produced")
            return None, 0, readable_count
        if CUTOFF_THRESHOLD not in (None, 0, False) and readable_count < int(CUTOFF_THRESHOLD) and USE_THRESHOLD_FOR_IMAGES:
            print(f"still cutoff threshold enabled: {readable_count} readable images < {CUTOFF_THRESHOLD}; skipping this folder")
            return None, 0, readable_count

        # The old rounds discard an unpaired image at every level. The highest
        # completed level is therefore the same power-of-two prefix.
        final_path = pending[max(pending)]
        return np.load(final_path, allow_pickle=False), successes, readable_count

def merge_images(images_to_build, FOLDER_PATH, output_dims=None):
    global None_counter
    print("merging images, this many images_to_build", len(images_to_build))
    if len(images_to_build) % 2 != 0:
        print("odd number of images, skipping last image")
    cluster_no = handpose_no = background_hsv_no = object_hsv_no = topic_no = None
    successes = 0
    if len(images_to_build) > 1:
        # this is legacy stuff to get the cluster number and handpose number from the folder name
        image_folder = FOLDER_PATH.split("/")[-1]
        if "cluster" in image_folder:
            filters = image_folder.split("_")
            print(f"filters: {filters}")
            for f in filters:
                if f.startswith("cluster"):
                    try:
                        cluster_no = int(f.replace("cluster",""))
                    except:
                        try:
                            cluster_no = int(f.replace("clustercc",""))
                        except:
                            print("could not parse cluster number from", f)
                            cluster_no = None_counter
                            None_counter += 1
                if f.startswith("p"):
                    try:
                        handpose_no = f.replace("p","", 1)
                    except:
                        print("could not parse handpose number from", f)
                        handpose_no = None
                if f.startswith("om"):
                        try:
                            object_hsv_no = f.replace("om","", 1)
                        except:
                            print("could not parse object hsv number from", f)
                            object_hsv_no = None
                elif f.startswith("h"):
                        try:
                            background_hsv_no = f.replace("h","", 1)
                        except:
                            print("could not parse hue number from", f)
                            background_hsv_no = None
                if f.startswith("t"):
                    try:
                        topic_no = f.replace("t","", 1)
                    except:
                        print("could not parse topic number from", f)
                        topic_no = None
            print(
                "FOUND cluster_no", cluster_no,
                "handpose_no", handpose_no,
                "background_hsv_no", background_hsv_no,
                "object_hsv_no", object_hsv_no,
                "topic_no", topic_no,
            )
                
        if len(images_to_build) > STILL_MERGE_MAX_IMAGES:
            print(f"Limiting still merge to the first {STILL_MERGE_MAX_IMAGES} images")
        final_merged, successes, readable_count = merge_still_streaming(images_to_build, FOLDER_PATH, output_dims)
        print(f"Processed {readable_count} readable images in {successes} pairwise merges")
        return final_merged, successes, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no
    else:
        return None, 0, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no

def save_merge(merged_image, count, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no, FOLDER_PATH):
    if cluster_no is not None:
        savename_parts = ["merged", f"cluster{cluster_no}"]
        if handpose_no is not None:
            savename_parts.append(f"p{handpose_no}")
        if topic_no is not None:
            savename_parts.append(f"t{topic_no}")
        if background_hsv_no is not None:
            savename_parts.append(f"h{background_hsv_no}")
        if object_hsv_no is not None:
            savename_parts.append(f"om{object_hsv_no}")
        if REPEAT > 1:
            savename_parts.append(f"x{REPEAT}")
        savename_parts.append(str(count * 2))
        savename = "_".join(savename_parts) + '.jpg'
    else:
        savename = 'merged_image'+str(count)+'.jpg'
    output_path = os.path.join(FOLDER_PATH, savename)
    if not cv2.imwrite(output_path, merged_image):
        raise OSError(f"Could not save merged image: {output_path}")

    print('Merged image/video saved successfully here', output_path)


def get_img_list_subfolders(subfolders):
    all_img_path_list = []
    for subfolder_path in subfolders:
        print("subfolder_path", subfolder_path)
        img_path_list = get_cluster_input_paths(subfolder_path, FORCE_LS)
        all_img_path_list += img_path_list
    # print(all_img_path_list)
    return all_img_path_list


def get_cluster_input_paths(subfolder_path, force_ls=False):
    cluster_files_path = os.path.join(subfolder_path, "cluster_files.csv")
    if os.path.exists(cluster_files_path):
        try:
            cluster_files_df = pd.read_csv(cluster_files_path)
            required_cols = {"image_number", "image_id", "path_to_cache_file"}
            if not required_cols.issubset(set(cluster_files_df.columns)):
                print(
                    f"cluster_files.csv missing required columns in {cluster_files_path}, "
                    "falling back to jpg listing"
                )
            else:
                cluster_files_df = cluster_files_df.copy()
                cluster_files_df["image_number"] = pd.to_numeric(
                    cluster_files_df["image_number"], errors="coerce"
                )
                cluster_files_df = cluster_files_df.sort_values(
                    by="image_number", kind="stable"
                )
                candidate_paths = [
                    str(path).strip()
                    for path in cluster_files_df["path_to_cache_file"].tolist()
                    if isinstance(path, str) and str(path).strip()
                ]

                path_list = []
                for cache_path in candidate_paths:
                    if os.path.exists(cache_path):
                        path_list.append(cache_path)
                    else:
                        print(f"warning: missing cache file listed in cluster_files.csv, skipping: {cache_path}")

                if path_list:
                    path_list = path_list[:CROP_AFTER_COUNT] if CROP_AFTER_COUNT else path_list
                    print(f"using cluster_files.csv in {subfolder_path}: {len(path_list)} paths")
                    print("first few paths:", path_list[:5])
                    return path_list
        except Exception as e:
            print(f"failed to read cluster_files.csv at {cluster_files_path}: {e}")

    print(f"no valid cluster_files.csv found in {subfolder_path}, falling back to jpg listing")
    img_list = io.get_img_list(subfolder_path, force_ls, sort=True, walk=False)
    img_list = [img for img in img_list if isinstance(img, str) and img.endswith(".jpg")]
    img_list.sort()
    if CROP_AFTER_COUNT is not None:
        img_list = img_list[:CROP_AFTER_COUNT]

    return [os.path.join(subfolder_path, img) for img in img_list]

def get_path(subfolder_path, img_array):
    if subfolder_path:
        cluster_no = subfolder_path.split("/")[-1]
        if os.path.isabs(img_array[0]):
            image_path = img_array[0]
        else:
            image_path = os.path.join(subfolder_path, img_array[0])
    else:
        cluster_no = img_array[0].replace(FOLDER_PATH,"").split("/")[0]
        image_path = img_array[0]
    return cluster_no, image_path

def crop_images(img_array, subfolder_path=None):
    cluster_no, image_path = get_path(subfolder_path, img_array)
    img = cv2.imread(image_path)
    height, width, _ = img.shape
    cropfset = 70
    if height >= width:
        crop_dict = {
            "1x1": [0,width, cropfset,width+cropfset],
            "4x3": [0,width, int(cropfset/2),int(width*4/3+cropfset/2)],
            "4x2": [0,width, 0,height],
            "16x10": [0,int(height*10/16) , 0,height]
        }
    elif width > height:
        # this offset isn't configured right but without hsomething the code doesn't work 
        crop_dict = {
            "1x1": [0, height, cropfset, height + cropfset],
            "4x3": [0, height, int(cropfset / 2), int(height * 4 / 3 + cropfset / 2)],
            "4x2": [0, height, 0, width],
            "16x10": [0, int(width * 10 / 16), 0, width]
        }
    # elif height == width:
    #     crop_dict = []


    for dir in DIRS:
        if subfolder_path:
            dir_path = os.path.join(subfolder_path, dir)
        else:
            dir_path = os.path.join(FOLDER_PATH, dir)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        for filename in img_array:
            if subfolder_path:
                image_path = os.path.join(subfolder_path, filename)
            else:
                image_path = filename
            print(image_path)
            img = cv2.imread(image_path)
            # check if img is not None
            if img is not None:
                crop_img = img[crop_dict[dir][2]:crop_dict[dir][3], crop_dict[dir][0]:crop_dict[dir][1]]
                # crop_img = img[0:crop_dict[dir][1], 0:crop_dict[dir][0]]
                cv2.imwrite(os.path.join(dir_path, filename), crop_img)
            else:
                print("no image found at", image_path)
        write_video(io.get_img_list(dir_path), dir_path)

def shift_video_frames(video_path):
    # I want to start the video at the MERGE_COUNT frame, so that it starts with the fully merged image
    # and add the removed frames to the end of the video
    print("reordering video frames to start at MERGE_COUNT frame")
    # get dimensions of video
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    cap.release()
    temp_video_path = video_path.replace(".mp4", "_temp.mp4")
    temp_video_writer = cv2.VideoWriter(temp_video_path, fourcc, FRAMERATE, (width, height))
    
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    # Write frames starting from MERGE_COUNT to end
    for i in range(MERGE_COUNT - 1, len(frames)):
        temp_video_writer.write(frames[i])
    # Then write frames from start to MERGE_COUNT - 1
    for i in range(0, MERGE_COUNT - 1):
        temp_video_writer.write(frames[i])
    
    temp_video_writer.release()
    
    # Replace original video with reordered video
    os.remove(video_path)
    os.rename(temp_video_path, video_path)
    print("reordered video saved")     

def save_images_to_video(images_to_return, video_writer, debug_meta=None):
    global last_image_written
    global first_image_written
    global run_counter
    global pending_offset_frames
    global EXPORT_FIRST_CYCLE_STILL_ENABLED
    global EXPORT_STILL_COUNT
    global EXPORT_FIRST_CYCLE_STILL_PATH
    # print("save_images_to_video called with", len(images_to_return) if images_to_return is not None else 0, "images")
    if images_to_return is not None: 
        if isinstance(images_to_return, np.ndarray):
            image_batch = [images_to_return]
        else:
            image_batch = list(images_to_return)

        for batch_index, img in enumerate(image_batch):
            run_counter += 1
            if first_image_written is None:
                first_image_written = img.copy()
            if SHOW_BLEND_POSITION and debug_meta is not None:
                img = overlay_position_label(img, debug_meta.get("position_label"), x=30, y=30)
            if DEBUG and debug_meta is not None:
                debug_lines = [
                    f"frame={run_counter} batch={batch_index + 1}/{len(image_batch)}",
                    f"phase={debug_meta.get('phase', 'unknown')} step={debug_meta.get('step_i', '?')}/{debug_meta.get('schedule_len', '?')} size={debug_meta.get('size', '?')}",
                    f"idx={debug_meta.get('start_idx', '?')}:{debug_meta.get('end_idx', '?')} current_pos={debug_meta.get('current_pos', '?')}",
                    f"period={debug_meta.get('period', '?')} this_period={debug_meta.get('this_period', '?')} merge_count={debug_meta.get('merge_count', '?')}",
                    f"merge_period={debug_meta.get('merge_period', '?')} full_merge_period={debug_meta.get('full_merge_period', '?')}",
                    f"singleton_mode={debug_meta.get('singleton_mode', '?')} strict_unique={debug_meta.get('strict_unique', '?')} auto_distribute={debug_meta.get('auto_distribute', '?')}",
                ]
                if debug_meta.get("skipped"):
                    debug_lines.append(f"skipped={debug_meta['skipped']}")
                img = overlay_debug_lines(img, debug_lines)
            this_cycle = run_counter // debug_meta.get('schedule_len', 0) if debug_meta else 0
            print(f"considering whether to save still jpg for run_counter {run_counter}, EXPORT_STILL_COUNT={EXPORT_STILL_COUNT}, batch_index={batch_index}, len(image_batch)={len(image_batch)}, debug_meta={debug_meta}")
            # Export one still frame when first cycle first reaches MERGE_COUNT.
            if (
                EXPORT_FIRST_CYCLE_STILL_ENABLED
                and (not this_cycle > GIF_CREATION_COUNT)
                and EXPORT_FIRST_CYCLE_STILL_PATH
                and debug_meta is not None
                and int(debug_meta.get("current_pos", -1)) == 0
                and int(debug_meta.get("size", -1)) == int(MERGE_COUNT)
                and batch_index == (len(image_batch) - 1)
            ):
                still_frame = img
                if still_frame.dtype != np.uint8:
                    still_frame = np.clip(still_frame, 0, 255).astype(np.uint8)
                if len(still_frame.shape) == 2:
                    still_frame = cv2.cvtColor(still_frame, cv2.COLOR_GRAY2BGR)
                this_still_path = EXPORT_FIRST_CYCLE_STILL_PATH.replace(".jpg", f"_v{this_cycle}.jpg")
                saved = cv2.imwrite(this_still_path, still_frame)
                print(
                    "first-cycle still export",
                    f"saved={saved}",
                    f"path={EXPORT_FIRST_CYCLE_STILL_PATH}",
                    f"frame={run_counter}",
                    f"size={debug_meta.get('size')}",
                    f"current_pos={debug_meta.get('current_pos')}",
                )
                if GIF_SO_STOP_VIDEO_AFTER_JPG:
                    print("GIF_SO_SKIP_VIDEO is True, and jpg just written, so bailing out")
                    return
                
                EXPORT_STILL_COUNT += 1 if bool(saved) else 0

            # save this image for testing
            # cv2.imwrite(os.path.join(FOLDER_PATH, f"test_{run_counter}.png"), img)
            # print(f"save_images_to_video test_{run_counter}.png", img.shape)
            # print(img.shape, img.dtype, img.flags['C_CONTIGUOUS'])
            # print("video_writer.isOpened:", video_writer.isOpened())
            if OFFSET_ON_BUILD and len(pending_offset_frames) < START_FRAME_OFFSET:
                # Hold first N frames so playback starts at offset, then append held frames at end.
                pending_offset_frames.append(img.copy())
            else:
                video_writer.write(img)
        last_image_written = image_batch[-1]

def process_images(images_to_build, video_writer, total_images, current_pos=0, merge_count=MERGE_COUNT):
    global last_image_written

    last_ten_images = images_to_build[-10:]
    first_ten_images = images_to_build[:10]

    padded_images_to_build = last_ten_images + images_to_build + first_ten_images

    # no periods for this one. Just merge merge_count images at a time, sliding through the array
    for i in range(current_pos, total_images + merge_count + 1):

        make_first_image = True
        start_idx = i
        end_idx = i + merge_count
        if last_image_written is None:
            print(" ~~~~ making first last_image_written for i", i, "start_idx", start_idx, "end_idx", end_idx)
            last_image_written = merge_images_numpy(padded_images_to_build[start_idx:end_idx], make_first_image=make_first_image)
        print("type images_to_return, last_image_written", type(last_image_written))
        # Load and merge images from current_pos to current_pos + MERGE_COUNT
        images_to_return = merge_images_numpy(padded_images_to_build[start_idx:end_idx])
        print(f"have images for i {i}, start_idx {start_idx}, end_idx {end_idx}, len images_to_build {len(images_to_build)}")
        if i <= merge_count: continue
        if i + merge_count*2 >= len(padded_images_to_build): continue
        save_images_to_video(images_to_return, video_writer)
        # Print the current number of frames written so far
        # print(f"{video_writer.get(cv2.CAP_PROP_POS_FRAMES)} frames written so far")
        print(f"saved merged img current_pos+i", start_idx, "len images_to_build", len(images_to_build), merge_count)


def get_osc_target_cycle_steps(merge_count=MERGE_COUNT, start_merge=START_MERGE):
    """
    Return desired oscillation cycle length from explicit ramp/hold controls.
    The math is: calculate ramp up, hold, and ramp down
    ramp up/down is (number of layers merged (merge_count) - start_merge + 1) all * 2, to stretch it out
    so with merge_count=8, you get 16 up, 10 hold, and 16 down, for total of 42 frames
    """
    local_start_merge = max(1, int(start_merge))
    local_merge_count = max(local_start_merge, int(merge_count))
    levels = (local_merge_count - local_start_merge) + 1
    ramp_steps = levels * max(1, int(MERGE_PERIOD))
    hold_frames = max(0, int(FULL_MERGE_PERIOD))
    print(f"get_osc_target_cycle_steps: merge_count={merge_count}, start_merge={start_merge}, levels={levels}, ramp_steps={ramp_steps}, hold_frames={hold_frames}")
    print(f" will return rampe_steps * 2 + hold_frames = {(ramp_steps * 2) + hold_frames}")
    return (ramp_steps * 2) + hold_frames


def build_osc_size_sequence(start_merge, peak_size, merge_period, full_merge_period=0):
    """Build a discrete oscillation sequence with repeated merge-size steps.

    MERGE_PERIOD controls how many image positions each merge size occupies.
    """
    local_start_merge = max(1, int(start_merge))
    local_peak_size = max(local_start_merge, int(peak_size))
    local_merge_period = max(1, int(merge_period))
    local_full_merge_period = max(0, int(full_merge_period))

    up_sizes = []
    for size in range(local_start_merge, local_peak_size + 1):
        up_sizes.extend([size] * local_merge_period)

    hold_sizes = [local_peak_size] * local_full_merge_period

    down_sizes = []
    for size in range(local_peak_size, local_start_merge - 1, -1):
        down_sizes.extend([size] * local_merge_period)

    return up_sizes + hold_sizes + down_sizes


def fit_osc_size_sequence(size_sequence, cycle_steps):
    """Fit oscillation sizes to cycle_steps while preserving start/end shape.

    This keeps singleton endpoints stable when AUTO_DISTRIBUTE_CYCLE_PERIOD changes
    cycle length, avoiding abrupt peak->singleton resets across cycles.
    """
    if cycle_steps <= 0:
        return []
    if not size_sequence:
        return []
    if len(size_sequence) == cycle_steps:
        return [int(v) for v in size_sequence]

    sample_idx = np.linspace(0, len(size_sequence) - 1, num=cycle_steps, endpoint=True)
    sample_idx = np.rint(sample_idx).astype(int)
    sample_idx = np.clip(sample_idx, 0, len(size_sequence) - 1)
    return [int(size_sequence[i]) for i in sample_idx]


def build_osc_schedule(current_pos, this_period, total_images, merge_count, start_merge=START_MERGE):
    """Build a symmetric oscillating schedule of window sizes and index spans.

    Returns a list of dicts with keys: step, size, start_idx, end_idx.
    end_idx is exclusive to support Python slicing.
    """
    print(f"build_osc_schedule: current_pos={current_pos}, this_period={this_period}, total_images={total_images}, merge_count={merge_count}, start_merge={start_merge}")
    if this_period <= 0:
        return []

    local_start_merge = max(1, int(start_merge))
    local_merge_count = max(local_start_merge, int(merge_count))

    max_available = total_images - current_pos
    if max_available < local_start_merge:
        return []

    if STRICT_UNIQUE_IMAGE_PLACEMENT:
        cycle_steps = min(max_available, max(1, int(this_period)))
    else:
        cycle_steps = min(max_available, max(1, int(this_period) - 1))

    peak_size = min(local_merge_count, max_available)

    # Strict-unique mode uses a deterministic 3-phase schedule:
    # 1) ramp up from singleton to peak,
    # 2) hold at peak while start/end indices are spread across the period,
    # 3) ramp down toward the next cycle boundary (next singleton anchor).
    if STRICT_UNIQUE_IMAGE_PLACEMENT and cycle_steps > 0:
        merge_period = max(1, int(MERGE_PERIOD))

        up_sizes = []
        for size in range(local_start_merge, peak_size + 1):
            up_sizes.extend([size] * merge_period)

        # Descend to start_merge + 1 so the singleton belongs to the next cycle.
        down_sizes = []
        if peak_size > local_start_merge:
            for size in range(peak_size, local_start_merge, -1):
                down_sizes.extend([size] * merge_period)

        base_steps = len(up_sizes) + len(down_sizes)
        hold_steps = cycle_steps - base_steps

        if hold_steps < 0:
            # If the requested cycle is too short, time-compress the legacy schedule.
            # This preserves bounded behavior for short trailing cycles.
            size_sequence = build_osc_size_sequence(
                start_merge=local_start_merge,
                peak_size=peak_size,
                merge_period=merge_period,
                full_merge_period=FULL_MERGE_PERIOD,
            )
            size_sequence = fit_osc_size_sequence(size_sequence, cycle_steps)
            schedule = []
            for step, size in enumerate(size_sequence[:cycle_steps]):
                end_idx = current_pos + step + 1
                if end_idx > total_images:
                    break
                start_idx = max(current_pos, end_idx - int(size))
                if start_idx >= end_idx:
                    continue
                schedule.append(
                    {
                        "step": step,
                        "size": int(size),
                        "start_idx": int(start_idx),
                        "end_idx": int(end_idx),
                    }
                )
            print(f"build_osc_schedule: built schedule with {len(schedule)} steps, cycle_steps={cycle_steps}, size_sequence={size_sequence[:cycle_steps]}")
            return schedule

        hold_sizes = [peak_size] * hold_steps
        size_sequence = up_sizes + hold_sizes + down_sizes

        def _spread_ints(start_value, end_value, count):
            if count <= 0:
                return []
            if count == 1:
                return [int(end_value)]
            span = end_value - start_value
            if span <= 0:
                return [int(start_value)] * count
            return [
                int(start_value + (i * span) // (count - 1))
                for i in range(count)
            ]

        schedule = []
        cycle_anchor = current_pos + cycle_steps
        up_len = len(up_sizes)
        hold_len = len(hold_sizes)

        # Build ramp-up windows with local adjacency.
        for step in range(up_len):
            size = int(size_sequence[step])
            end_idx = current_pos + step + 1
            if end_idx > total_images:
                break
            start_idx = max(current_pos, end_idx - size)
            if start_idx >= end_idx:
                continue
            schedule.append(
                {
                    "step": step,
                    "size": size,
                    "start_idx": int(start_idx),
                    "end_idx": int(end_idx),
                }
            )

        # Spread peak windows across the cycle so they can "cover distance"
        # and arrive at the descent handoff point near (period - merge_count).
        hold_start_step = len(schedule)
        if hold_len > 0:
            hold_first_end = current_pos + up_len + 1
            # Let the hold phase reach cycle_anchor so the last hold window
            # lands one step further before descending.
            hold_last_end = max(hold_first_end, cycle_anchor)
            hold_end_indices = _spread_ints(hold_first_end, hold_last_end, hold_len)
            for i, end_idx in enumerate(hold_end_indices):
                step = hold_start_step + i
                size = peak_size
                end_idx = min(end_idx, total_images)
                start_idx = max(current_pos, end_idx - size)
                if start_idx >= end_idx:
                    continue
                schedule.append(
                    {
                        "step": step,
                        "size": int(size),
                        "start_idx": int(start_idx),
                        "end_idx": int(end_idx),
                    }
                )

        # Keep descending windows anchored to the next cycle boundary.
        down_start_step = len(schedule)
        for i, size in enumerate(down_sizes):
            step = down_start_step + i
            # Use one-step lookahead (exclusive) so tail windows can include
            # the next-cycle singleton image. On final cycle this can overflow
            # by exactly 1 and is resolved via wrap-aware slicing.
            end_idx = cycle_anchor + 1
            start_idx = max(current_pos, end_idx - int(size))
            if start_idx >= end_idx:
                continue
            schedule.append(
                {
                    "step": step,
                    "size": int(size),
                    "start_idx": int(start_idx),
                    "end_idx": int(end_idx),
                }
            )
    else:
        size_sequence = build_osc_size_sequence(
            start_merge=local_start_merge,
            peak_size=peak_size,
            merge_period=MERGE_PERIOD,
            full_merge_period=FULL_MERGE_PERIOD,
        )

        if AUTO_DISTRIBUTE_CYCLE_PERIOD:
            size_sequence = fit_osc_size_sequence(size_sequence, cycle_steps)
        else:
            if cycle_steps > len(size_sequence):
                cycle_steps = len(size_sequence)
            elif cycle_steps < len(size_sequence):
                size_sequence = size_sequence[:cycle_steps]

        schedule = []
        for step, size in enumerate(size_sequence[:cycle_steps]):
            end_idx = current_pos + step + 1

            if end_idx > total_images:
                break

            start_idx = end_idx - size
            if start_idx < current_pos:
                start_idx = current_pos

            if start_idx >= end_idx:
                continue

            schedule.append(
                {
                    "step": step,
                    "size": int(size),
                    "start_idx": int(start_idx),
                    "end_idx": int(end_idx),
                }
            )
    print(f"build_osc_schedule: built schedule with {len(schedule)} steps, cycle_steps={cycle_steps}, size_sequence={size_sequence[:cycle_steps]}")
    return schedule


def merge_images_keyframe_numpy(image_list):
    """Merge a window into a single keyframe without smooth tween expansion."""
    if not image_list:
        return None

    first = image_list[0]
    if len(first.shape) == 2:
        first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    h, w = first.shape[:2]

    processed_images = []
    for img in image_list:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        processed_images.append(img.astype(np.float32))

    merged_img = np.mean(np.stack(processed_images, axis=0), axis=0)
    return np.clip(merged_img, 0, 255).astype(np.uint8)


def build_first_cycle_loop_keyframes(images_to_build, cycle_period, merge_count, include_tweens=False):
    """Build one repeatable GIF cycle using oscillating or fixed-window schedule."""
    local_period = int(max(1, cycle_period))
    if len(images_to_build) < local_period:
        print(
            "first-cycle gif: not enough preprocessed images for requested period",
            f"need={local_period}",
            f"have={len(images_to_build)}",
        )
        return []

    # Slice first-cycle source images only.
    cycle_images = list(images_to_build[:local_period])
    total_images = len(cycle_images)
    if total_images <= 0:
        return []

    if GIF_DO_OSC:
        schedule = build_osc_schedule(
            current_pos=0,
            this_period=local_period,
            total_images=total_images,
            merge_count=merge_count,
            start_merge=START_MERGE,
        )
    else:
        local_merge_count = max(1, int(merge_count))
        schedule = []
        for step in range(local_period):
            schedule.append(
                {
                    "step": step,
                    "size": local_merge_count,
                    "start_idx": int(step),
                    # Exclusive bound; overflow is resolved by wrap-aware slicing below.
                    "end_idx": int(step + local_merge_count),
                }
            )

    if not schedule:
        print("first-cycle gif: empty schedule")
        return []

    # Keep strict-unique singleton normalization consistent with process_images_osc.
    if GIF_DO_OSC and STRICT_UNIQUE_IMAGE_PLACEMENT and schedule:
        target_singletons = max(0, int(TRANSITION_SINGLETON_TARGET))

        def _promote_singleton_step(step):
            if step["size"] != 1:
                return
            promoted_size = min(2, step["end_idx"])
            if promoted_size > 1:
                step["size"] = promoted_size
                step["start_idx"] = max(0, step["end_idx"] - promoted_size)
                return
            if step["end_idx"] < total_images:
                step["size"] = 2
                step["start_idx"] = step["end_idx"] - 1
                step["end_idx"] = step["end_idx"] + 1

        singleton_idxs = [i for i, step in enumerate(schedule) if step["size"] == 1]
        keep_idx_set = set(singleton_idxs[: min(target_singletons, len(singleton_idxs))])
        for idx in singleton_idxs:
            if idx not in keep_idx_set:
                _promote_singleton_step(schedule[idx])

    def _slice_with_cycle_handoff(start_exclusive_idx, end_exclusive_idx):
        if end_exclusive_idx <= total_images:
            return cycle_images[start_exclusive_idx:end_exclusive_idx]
        base = cycle_images[start_exclusive_idx:total_images]
        overflow = end_exclusive_idx - total_images
        if overflow > 0:
            base = list(base) + list(cycle_images[:overflow])
        return base

    keyframes_bgr = []
    prev_keyframe = None
    for step in schedule:
        start_idx = step["start_idx"]
        end_idx = step["end_idx"]
        if end_idx - start_idx <= 0:
            continue
        window_images = _slice_with_cycle_handoff(start_idx, end_idx)
        merged_frame = merge_images_keyframe_numpy(window_images)
        if merged_frame is not None:
            if include_tweens and prev_keyframe is not None:
                keyframes_bgr.extend(
                    smooth_merge_transition(prev_keyframe, merged_frame, SMOOTH_MERGE_COUNT)
                )
            else:
                keyframes_bgr.append(merged_frame)
            prev_keyframe = merged_frame

    print(
        "first-cycle gif keyframes",
        f"count={len(keyframes_bgr)}",
        f"target_period={local_period}",
    )
    return keyframes_bgr


def resize_gif_frames_max_dim(frames_bgr, max_dim):
    """Resize frames so max(width, height) <= max_dim while preserving aspect ratio."""
    if not frames_bgr:
        return []
    if max_dim is None:
        return frames_bgr
    local_max_dim = int(max_dim)
    if local_max_dim <= 0:
        return frames_bgr

    resized = []
    for frame in frames_bgr:
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= local_max_dim:
            resized.append(frame)
            continue

        scale = float(local_max_dim) / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized.append(cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA))
    return resized


def save_first_cycle_loop_gif(images_to_build, gif_path, merge_count, source_start_idx=0):
    """Save one seamless looping GIF cycle next to the MP4 output."""
    if GIF_DO_OSC:
        
        gif_merge_count = MERGE_COUNT if MERGE_COUNT_GIF is None else MERGE_COUNT_GIF
        gif_hold_period = FULL_MERGE_PERIOD if FULL_MERGE_PERIOD_GIF is None else FULL_MERGE_PERIOD_GIF
        gif_period = int(max(1, (int(gif_merge_count) * 2) + int(gif_hold_period)))
    else:
        gif_hold_period = 0
        gif_period = int(max(1, int(merge_count) * 2))

    local_source_start = max(0, int(source_start_idx))
    local_source_end = local_source_start + gif_period
    if local_source_end > len(images_to_build):
        print(
            "first-cycle gif: not enough source images for requested window",
            f"start={local_source_start}",
            f"end={local_source_end}",
            f"have={len(images_to_build)}",
        )
        return False

    source_images = list(images_to_build[local_source_start:local_source_end])

    keyframes_bgr = build_first_cycle_loop_keyframes(
        source_images,
        gif_period,
        merge_count,
        include_tweens=bool(GIF_USE_SMOOTH_MERGE_COUNT),
    )
    if not keyframes_bgr:
        print("first-cycle gif: no keyframes generated, skipping export")
        return False

    keyframes_bgr = resize_gif_frames_max_dim(keyframes_bgr, GIF_EXPORT_MAX_DIM)

    base_delay_s = 1.0 / max(1, int(FRAMERATE or 30))
    if GIF_FRAME_DELAY_SECONDS is not None:
        frame_delay_s = max(0.001, float(GIF_FRAME_DELAY_SECONDS))
    else:
        frame_delay_s = max(0.001, base_delay_s * float(GIF_FRAME_DELAY_MULTIPLIER))
    duration_ms = max(1, int(round(frame_delay_s * 1000.0)))

    keyframes_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in keyframes_bgr]

    try:
        from PIL import Image

        pil_frames = [Image.fromarray(frame) for frame in keyframes_rgb]

        palette_colors = int(max(2, min(256, int(GIF_QUANTIZE_COLORS))))
        dither_mode = Image.Dither.FLOYDSTEINBERG if GIF_DITHER else Image.Dither.NONE

        # Build a shared palette from the first frame for consistency and smaller files.
        first_q = pil_frames[0].convert("RGB").quantize(
            colors=palette_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=dither_mode,
        )
        quantized_frames = [first_q]
        for frame in pil_frames[1:]:
            quantized_frames.append(
                frame.convert("RGB").quantize(
                    palette=first_q,
                    dither=dither_mode,
                )
            )

        quantized_frames[0].save(
            gif_path,
            save_all=True,
            append_images=quantized_frames[1:],
            duration=duration_ms,
            loop=int(GIF_LOOP_COUNT),
            optimize=bool(GIF_OPTIMIZE),
            disposal=2,
        )
    except Exception as exc:
        # Fallback path if PIL is unavailable.
        try:
            import imageio.v2 as imageio
            imageio.mimsave(gif_path, keyframes_rgb, duration=frame_delay_s, loop=int(GIF_LOOP_COUNT))
        except Exception as exc2:
            print(f"first-cycle gif: export failed (PIL and imageio): {exc} | {exc2}")
            return False

    print(
        "first-cycle gif export",
        f"path={gif_path}",
        f"source_start={local_source_start}",
        f"frames={len(keyframes_bgr)}",
        f"period={gif_period}",
        f"hold_period={gif_hold_period}",
        f"gif_do_osc={GIF_DO_OSC}",
        f"include_tweens={GIF_USE_SMOOTH_MERGE_COUNT}",
        f"smooth_merge_count={SMOOTH_MERGE_COUNT if GIF_USE_SMOOTH_MERGE_COUNT else 0}",
        f"max_dim={GIF_EXPORT_MAX_DIM}",
        f"delay_s={frame_delay_s:.6f}",
        f"delay_ms={duration_ms}",
        f"colors={GIF_QUANTIZE_COLORS}",
        f"dither={GIF_DITHER}",
        f"optimize={GIF_OPTIMIZE}",
    )
    return True


def save_first_cycle_loop_gif_variants(images_to_build, gif_path, merge_count, creation_count=1):
    """Save one or more GIF variants from consecutive source windows.

    Variant naming:
    - first: base gif_path unchanged
    - second+: append _vN before extension
    """
    local_creation_count = max(1, int(creation_count or 1))
    root, ext = os.path.splitext(gif_path)

    if GIF_DO_OSC:
        gif_hold_period = FULL_MERGE_PERIOD if FULL_MERGE_PERIOD_GIF is None else FULL_MERGE_PERIOD_GIF
        gif_period = int(max(1, (int(merge_count) * 2) + int(gif_hold_period)))
    else:
        gif_period = int(max(1, int(merge_count) * 2))

    saved_paths = []
    for variant_idx in range(local_creation_count):
        source_start_idx = variant_idx * gif_period
        if variant_idx == 0:
            variant_path = gif_path
        else:
            variant_path = f"{root}_v{variant_idx + 1}{ext}"

        saved = save_first_cycle_loop_gif(
            images_to_build=images_to_build,
            gif_path=variant_path,
            merge_count=merge_count,
            source_start_idx=source_start_idx,
        )
        if not saved:
            print(
                "first-cycle gif variants: stopping early",
                f"requested={local_creation_count}",
                f"saved={len(saved_paths)}",
                f"failed_variant={variant_idx + 1}",
            )
            break
        saved_paths.append(variant_path)

    print(
        "first-cycle gif variants summary",
        f"requested={local_creation_count}",
        f"saved={len(saved_paths)}",
        f"period={gif_period}",
    )
    return saved_paths


def debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason=None):
    if not DEBUG:
        return

    schedule_len = len(schedule)
    first_non_singleton = next((i for i, s in enumerate(schedule) if s["size"] > 1), schedule_len)
    last_non_singleton = -1
    for i in range(schedule_len - 1, -1, -1):
        if schedule[i]["size"] > 1:
            last_non_singleton = i
            break

    size = step["size"]
    if step_i < first_non_singleton:
        phase = "merging_up"
    elif step_i > last_non_singleton:
        phase = "merging_down"
    elif size == max(s["size"] for s in schedule):
        phase = "holding"
    else:
        phase = "transition"

    global_frame = current_pos + step_i
    print(
        "[OSC DEBUG]",
        f"global_frame={global_frame}",
        f"cycle_step={step_i}/{schedule_len - 1 if schedule_len else 0}",
        f"phase={phase}",
        f"size={size}",
        f"start_idx={step['start_idx']}",
        f"end_idx={step['end_idx'] - 1}",
        f"period={period}",
        f"this_period={this_period}",
        f"target_merge_count={merge_count}",
        f"merge_period={MERGE_PERIOD}",
        f"full_merge_period={FULL_MERGE_PERIOD}",
        f"singleton_mode={SINGLETON_MODE}",
        f"strict_unique={STRICT_UNIQUE_IMAGE_PLACEMENT}",
        f"auto_distribute={AUTO_DISTRIBUTE_CYCLE_PERIOD}",
        f"is_final_cycle={is_final_cycle}",
        f"last_cycle={last_cycle}",
        f"skipped={skipped_reason if skipped_reason else 'no'}",
    )


def overlay_debug_lines(frame, debug_lines):
    """Draw a compact debug panel onto a frame."""
    if not DEBUG or not debug_lines:
        return frame

    if frame.dtype != np.uint8:
        display_frame = np.clip(frame, 0, 255).astype(np.uint8)
    else:
        display_frame = frame.copy()

    if len(display_frame.shape) == 2:
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)

    height, width = display_frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = (0.42 if max(width, height) > 1000 else 0.36) * 4.0
    thickness = 2
    line_height = max(20, int(18 * (font_scale / 0.42)))
    padding = 16
    box_width = min(width - 2 * padding, int(width * 0.92))
    box_height = min(height - 2 * padding, padding + line_height * len(debug_lines) + 16)

    overlay = display_frame.copy()
    cv2.rectangle(overlay, (padding, padding), (padding + box_width, padding + box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.60, display_frame, 0.40, 0, display_frame)

    y = padding + line_height
    for line in debug_lines:
        cv2.putText(
            display_frame,
            line,
            (padding + 10, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        y += line_height

    return display_frame


def overlay_position_label(frame, label_text, x=30, y=30):
    """Draw large black blend-position text in the upper-left corner."""
    if not label_text:
        return frame

    if frame.dtype != np.uint8:
        display_frame = np.clip(frame, 0, 255).astype(np.uint8)
    else:
        display_frame = frame.copy()

    if len(display_frame.shape) == 2:
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.8
    thickness = 5
    baseline_y = y + int(42 * font_scale)

    cv2.putText(
        display_frame,
        label_text,
        (x, baseline_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )
    return display_frame

def process_images_osc(images_to_build, video_writer, total_images, period, current_pos=0, merge_count=MERGE_COUNT, is_final_cycle=False):
    global last_image_written
    global singleton_skip_counts
    print(f"process_images_osc called with total_images {total_images}, images_to_build {len(images_to_build)}, period {period}, current_pos {current_pos}, merge_count {merge_count}")

    if total_images - current_pos < period:
        this_period = total_images - current_pos
        last_cycle = True
        print(f"adjusting this_period to {this_period} because {total_images} - {current_pos} < {period}")
    else:
        this_period = period
        last_cycle = False

    schedule = build_osc_schedule(
        current_pos=current_pos,
        this_period=this_period,
        total_images=total_images,
        merge_count=merge_count,
        start_merge=START_MERGE,
    )
    if not schedule:
        print("empty oscillating schedule, skipping cycle")
        return

    # Prime smooth state so the first emitted singleton also returns a full smooth batch.
    # Without this, the first step can return a single frame when last_image_written is None.
    # if SMOOTH_MERGE and last_image_written is None:
    #     for step in schedule:
    #         if step["end_idx"] - step["start_idx"] > 0:
    #             _ = merge_images_numpy(
    #                 images_to_build[step["start_idx"]:step["end_idx"]],
    #                 make_first_image=True,
    #             )
    #             break

    schedule_sizes = [step["size"] for step in schedule]
    print(
        "osc schedule summary:",
        f"steps={len(schedule)}",
        f"min_size={min(schedule_sizes)}",
        f"max_size={max(schedule_sizes)}",
        f"first_sizes={schedule_sizes[:8]}",
        f"last_sizes={schedule_sizes[-8:]}",
    )

    # Detect full leading/trailing singleton runs, not just one endpoint frame.
    first_non_singleton = next((i for i, s in enumerate(schedule) if s["size"] > 1), len(schedule))
    last_non_singleton = -1
    for i in range(len(schedule) - 1, -1, -1):
        if schedule[i]["size"] > 1:
            last_non_singleton = i
            break

    if STRICT_UNIQUE_IMAGE_PLACEMENT and schedule:
        target_singletons = max(0, int(TRANSITION_SINGLETON_TARGET))

        def _promote_singleton_step(step):
            if step["size"] != 1:
                return
            promoted_size = min(2, step["end_idx"] - current_pos)
            if promoted_size > 1:
                step["size"] = promoted_size
                new_start = step["end_idx"] - promoted_size
                step["start_idx"] = max(current_pos, new_start)
                return

            # At the cycle start, backward promotion can be impossible (end_idx-current_pos == 1).
            # In that case, expand forward by one frame when available so we still get a 2-image blend.
            if step["end_idx"] < total_images:
                step["size"] = 2
                step["start_idx"] = step["end_idx"] - 1
                step["end_idx"] = step["end_idx"] + 1

        # Non-final cycles keep the leading singleton so the next cycle can begin cleanly.
        # The final cycle keeps the trailing singleton and we later replace that frame
        # with the very first frame, which closes the loop without adding duration.
        singleton_idxs = [i for i, step in enumerate(schedule) if step["size"] == 1]
        keep_count = min(target_singletons, len(singleton_idxs))
        if is_final_cycle:
            keep_idx_set = set(singleton_idxs[-keep_count:])
        else:
            keep_idx_set = set(singleton_idxs[:keep_count])
        for idx in singleton_idxs:
            if idx not in keep_idx_set:
                _promote_singleton_step(schedule[idx])

        # Recompute singleton boundaries after normalization for phase/debug labels.
        first_non_singleton = next((i for i, s in enumerate(schedule) if s["size"] > 1), len(schedule))
        last_non_singleton = -1
        for i in range(len(schedule) - 1, -1, -1):
            if schedule[i]["size"] > 1:
                last_non_singleton = i
                break

    for step_i, step in enumerate(schedule):
        start_idx = step["start_idx"]
        end_idx = step["end_idx"]
        if end_idx - start_idx <= 0:
            continue

        def _slice_with_cycle_handoff(start_exclusive_idx, end_exclusive_idx):
            """Return a window using exclusive bounds with +1 overflow wrap support."""
            if end_exclusive_idx <= total_images:
                return images_to_build[start_exclusive_idx:end_exclusive_idx]

            base = images_to_build[start_exclusive_idx:total_images]
            overflow = end_exclusive_idx - total_images
            if overflow > 0:
                base = list(base) + list(images_to_build[:overflow])
            return base

        visible_indices = list(range(start_idx, end_idx))
        if SHOW_BLEND_POSITION:
            print(
                "[BLEND POSITION]",
                f"current_pos={current_pos}",
                f"cycle_step={step_i}",
                f"image_array_indices={visible_indices}",
            )

        is_leading_boundary_singleton = step["size"] == 1 and step_i < first_non_singleton
        is_trailing_boundary_singleton = step["size"] == 1 and step_i > last_non_singleton

        if SKIP_BOUNDARY_SINGLETONS and STRICT_UNIQUE_IMAGE_PLACEMENT and BLEND_END_TO_FIRST:
            if SINGLETON_MODE == "blended_singleton":
                # Preserve the current soft singleton behavior by dropping boundary singleton frames.
                if current_pos > 0 and is_leading_boundary_singleton:
                    singleton_skip_counts["leading_non_first"] += 1
                    print("skipping leading singleton on non-first cycle")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="leading_boundary_singleton")
                    continue
                if (not is_final_cycle) and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_non_final"] += 1
                    print("skipping terminal singleton on non-final cycle")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="terminal_boundary_singleton")
                    continue

                # Avoid a visible hard hold on the last source image before seam blending.
                if is_final_cycle and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_final"] += 1
                    print("skipping terminal singleton on final cycle to improve end seam")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="final_boundary_singleton")
                    continue
            elif SINGLETON_MODE == "distinct_singleton":
                # Distinct singleton mode still suppresses boundary runs to avoid abrupt multi-frame holds.
                if current_pos > 0 and is_leading_boundary_singleton:
                    singleton_skip_counts["leading_non_first"] += 1
                    print("skipping leading singleton run on non-first cycle (distinct mode)")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="leading_boundary_singleton")
                    continue
                if (not is_final_cycle) and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_non_final"] += 1
                    print("skipping trailing singleton run on non-final cycle (distinct mode)")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="terminal_boundary_singleton")
                    continue
                if is_final_cycle and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_final"] += 1
                    print("skipping trailing singleton on final cycle to improve end seam (distinct mode)")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="final_boundary_singleton")
                    continue
            else:
                print(f"unknown SINGLETON_MODE={SINGLETON_MODE!r}, defaulting to blended_singleton behavior")
                if current_pos > 0 and is_leading_boundary_singleton:
                    singleton_skip_counts["leading_non_first"] += 1
                    print("skipping leading singleton on non-first cycle")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="leading_boundary_singleton")
                    continue
                if (not is_final_cycle) and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_non_final"] += 1
                    print("skipping terminal singleton on non-final cycle")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="terminal_boundary_singleton")
                    continue
                if is_final_cycle and is_trailing_boundary_singleton:
                    singleton_skip_counts["terminal_final"] += 1
                    print("skipping terminal singleton on final cycle to improve end seam")
                    debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle, skipped_reason="final_boundary_singleton")
                    continue

        window_images = _slice_with_cycle_handoff(start_idx, end_idx)
        images_to_return = merge_images_numpy(window_images)
        # if is_final_cycle and step["size"] == 1 and first_image_written is not None and step_i == max(keep_idx_set) if 'keep_idx_set' in locals() and keep_idx_set else False:
        #     images_to_return = first_image_written.copy()
        debug_osc_step(step_i, step, schedule, current_pos, period, this_period, total_images, merge_count, is_final_cycle, last_cycle)
        phase = "merging_up" if step_i < first_non_singleton else ("merging_down" if step_i > last_non_singleton else ("holding" if step["size"] == max(schedule_sizes) else "transition"))
        debug_meta = {
            "phase": phase,
            "step_i": step_i,
            "schedule_len": len(schedule),
            "size": step["size"],
            "start_idx": start_idx,
            "end_idx": end_idx,
            "position_label": f"idx {start_idx}:{end_idx - 1}",
            "current_pos": current_pos,
            "period": period,
            "this_period": this_period,
            "merge_count": merge_count,
            "merge_period": MERGE_PERIOD,
            "full_merge_period": FULL_MERGE_PERIOD,
            "singleton_mode": SINGLETON_MODE,
            "strict_unique": STRICT_UNIQUE_IMAGE_PLACEMENT,
            "auto_distribute": AUTO_DISTRIBUTE_CYCLE_PERIOD,
            "skipped": None,
        }
        print(
            "osc step",
            step["step"],
            "size",
            step["size"],
            "start_idx",
            start_idx,
            "end_idx",
            end_idx - 1,
            "last_cycle",
            last_cycle,
        )
        save_images_to_video(images_to_return, video_writer, debug_meta=debug_meta)    

def calculate_period(images_to_build):
    image_count = len(images_to_build) # subtract one for the duplicate first image at the end
    if image_count <= 0:
        return 0

    if SMOOTH_MERGE and OSCILATING_MERGE:
        target_period = get_osc_target_cycle_steps(MERGE_COUNT, START_MERGE)
    else:
        target_period = PERIOD

    if target_period <= 0:
        print("target_period <= 0, falling back to image_count", image_count)
        return image_count

    if not (SMOOTH_MERGE and OSCILATING_MERGE):
        return min(image_count, target_period)

    if not AUTO_DISTRIBUTE_CYCLE_PERIOD:
        return min(image_count, target_period)

    # Optional mode: split into near-even cycles, but keep each cycle >= target_period.
    cycle_count = max(1, int(round(image_count / target_period)))
    while cycle_count > 1 and (image_count / cycle_count) < target_period:
        cycle_count -= 1

    calculated_period = int(math.floor(image_count / cycle_count))
    min_required = target_period
    if calculated_period < min_required:
        calculated_period = min_required

    leftover = image_count - (cycle_count * calculated_period)
    print(
        "period allocation:",
        "image_count", image_count,
        "target_period", target_period,
        "full_cycles", cycle_count,
        "calculated_period", calculated_period,
        "leftover_after_even_split", leftover,
    )
    return calculated_period


def build_cycle_lengths(image_count, target_period):
    """Split image_count into near-even cycle lengths.

    Example: 100 with target around 30 -> [33, 33, 34].
    """
    if image_count <= 0:
        return []

    if target_period is None or target_period <= 0:
        return [image_count]

    cycle_count = max(1, int(round(image_count / target_period)))
    base = image_count // cycle_count
    remainder = image_count % cycle_count

    lengths = [base] * cycle_count
    # Put remainder at the end so 100 -> 33,33,34 (not 34,33,33).
    for i in range(remainder):
        lengths[-(i + 1)] += 1

    return lengths

def _video_cluster_token(cluster_no):
    return re.sub(r"_\d+\.\d+$", "", str(cluster_no).replace("clustercc", "c"))


def write_video(img_array, subfolder_path=None):
    global last_image_written
    global first_image_written
    global run_counter
    global OFFSET_ON_BUILD
    global START_FRAME_OFFSET
    global pending_offset_frames
    global singleton_skip_counts
    global EXPORT_FIRST_CYCLE_STILL_ENABLED
    global EXPORT_STILL_COUNT
    global EXPORT_FIRST_CYCLE_STILL_PATH
    export_first_cycle_gif_path = None
    last_image_written = None
    first_image_written = None
    run_counter = 0
    OFFSET_ON_BUILD = False
    START_FRAME_OFFSET = 0
    pending_offset_frames = []
    singleton_skip_counts = {
        "leading_non_first": 0,
        "terminal_non_final": 0,
        "terminal_final": 0,
    }
    EXPORT_FIRST_CYCLE_STILL_ENABLED = False
    EXPORT_STILL_COUNT = 0
    EXPORT_FIRST_CYCLE_STILL_PATH = None
    img_array = [img for img in img_array if img.endswith(".jpg")]
    if CROP_AFTER_COUNT is not None and len(img_array) > CROP_AFTER_COUNT:
        img_array = img_array[:CROP_AFTER_COUNT]
    print("len img_array before cropping", len(img_array))
    if len(img_array) == 0:
        print("no jpg images found, skipping this folder")
        return
    elif CUTOFF_THRESHOLD not in (None, 0, False) and len(img_array) < int(CUTOFF_THRESHOLD):
        print(f"video cutoff threshold enabled: len(img_array)={len(img_array)} < CUTOFF_THRESHOLD={CUTOFF_THRESHOLD}; skipping this folder")
        return
    elif SMOOTH_MERGE and OSCILATING_MERGE and len(img_array) < max(2, START_MERGE + 1):
        print(f"not enough images for smooth oscillating mode (need at least {max(2, START_MERGE + 1)}), skipping this folder")
        return
    elif len(img_array) < PERIOD/2:
        print(f"not enough images to fill half a period ({PERIOD/2}), skipping this folder")
        return
    # if IS_VIDEO_MERGE:
    #     # this had a "and not STRICT_UNIQUE_IMAGE_PLACEMENT" condition but I think it needs to be removed July 1 2026
    #     img_array.append(img_array[0]) # add the first image to the end to make a loop
    images_to_build = load_images(img_array, subfolder_path)
    # print("img_array", img_array)
    print("len images_to_build", len(images_to_build))
    if LOOPING:
        period = calculate_period(images_to_build)
    else:
        period = PERIOD
    print("using period of", period)

    if LOWEST_DIMS:
        # run crop/scale on all images to ensure they are the same dimensions
        for i in range(len(images_to_build)):
            if USE_CANONICAL_RATIOS:
                images_to_build[i] = crop_scale_canonical(images_to_build[i])
            else:
                images_to_build[i] = crop_scale_giga(images_to_build[i])

    # Get the dimensions of the first image in the array
    cluster_no, image_path = get_path(subfolder_path, img_array)
    # img = cv2.imread(image_path)
    height, width, _ = images_to_build[0].shape

    # Defensive normalization: enforce even frame size for mp4 encoders.
    # If an odd size slipped through, trim one pixel and keep the image content centered.
    if width % 2 != 0:
        width -= 1
    if height % 2 != 0:
        height -= 1
    if width <= 0 or height <= 0:
        raise ValueError(
            f"invalid output dimensions after preprocessing: width={width}, height={height}, first_shape={images_to_build[0].shape}"
        )
    if images_to_build[0].shape[1] != width or images_to_build[0].shape[0] != height:
        print(f"write_video: enforcing even output dims -> ({width}, {height})")
        for i in range(len(images_to_build)):
            img = images_to_build[i]
            if img.shape[1] != width or img.shape[0] != height:
                images_to_build[i] = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    if IS_VIDEO_MERGE: merge_info = f"_p{period}_st{START_MERGE}_ct{MERGE_COUNT}_fr{len(images_to_build)}"
    else: merge_info = ""
    scale_info = f"_scale_{VID_DIMS_TEST[0]}" if USE_CANONICAL_RATIOS else ""
    cluster_info = os.path.basename(os.path.normpath(FOLDER_NAME)).removeprefix("_")
    cluster_no = _video_cluster_token(cluster_no)
    print(f"cluster_info: {cluster_no}")
    video_path = os.path.join(FOLDER_PATH, cluster_info+"_"+cluster_no+merge_info+scale_info+".mp4")
    print("video_path", video_path)

    if GIF_SO_SKIP_VIDEO:
        if not EXPORT_GIF:
            print("GIF_SO_SKIP_VIDEO is True but EXPORT_GIF is False; skipping all exports for this folder")
            return None

        export_first_cycle_gif_path = os.path.splitext(video_path)[0] + "_preview.gif"
        print("GIF_SO_SKIP_VIDEO enabled: skipping mp4 writer and exporting GIF only")
        gif_paths = save_first_cycle_loop_gif_variants(
            images_to_build=images_to_build,
            gif_path=export_first_cycle_gif_path,
            merge_count=MERGE_COUNT,
            creation_count=GIF_CREATION_COUNT,
        )
        if not gif_paths:
            print("GIF_SO_SKIP_VIDEO: gif export failed")
            return None
        print("GIF variants saved:", gif_paths)
        return gif_paths[0]

    if EXPORT_GIF and LOOPING and IS_VIDEO_MERGE and SMOOTH_MERGE and OSCILATING_MERGE:
        EXPORT_FIRST_CYCLE_STILL_ENABLED = True
        EXPORT_STILL_COUNT = 0
        EXPORT_FIRST_CYCLE_STILL_PATH = os.path.splitext(video_path)[0] + "_preview.jpg"
        export_first_cycle_gif_path = os.path.splitext(video_path)[0] + "_preview.gif"
        print("first-cycle still export armed", EXPORT_FIRST_CYCLE_STILL_PATH)
        print("first-cycle gif export armed", export_first_cycle_gif_path)

    video_writer = cv2.VideoWriter(video_path, fourcc, FRAMERATE, (width, height))
    if not video_writer.isOpened():
        raise RuntimeError(
            f"failed to open VideoWriter for path={video_path}, codec=mp4v, fps={FRAMERATE}, dims=({width},{height})"
        )


    if IS_VIDEO_MERGE:
        # Validate and adjust parameters for edge cases
        total_images = len(img_array)
        current_pos = 0

        if LOOPING:
            offset_center = max(0, int(MERGE_COUNT))
            offset_min = max(0, offset_center - 2)
            offset_max = max(offset_min, offset_center + 2)
            START_FRAME_OFFSET = random.randint(offset_min, offset_max)
            OFFSET_ON_BUILD = START_FRAME_OFFSET > 0
            print(
                "on-build start offset enabled:",
                f"start_offset={START_FRAME_OFFSET}",
                f"range=[{offset_min},{offset_max}]",
            )

        if SMOOTH_MERGE and OSCILATING_MERGE:
            merge_count = MERGE_COUNT
            # this code was replaced by build_cycle_lengths() I believe
            # target_cycle_steps = get_osc_target_cycle_steps(merge_count, START_MERGE)
            # if period < target_cycle_steps:
            #     print(
            #         "warning: period shorter than target oscillation cycle; schedule will be time-compressed",
            #         f"period={period}",
            #         f"target_cycle_steps={target_cycle_steps}",
            #     )
            # print(
            #     "osc controls:",
            #     f"MERGE_PERIOD={MERGE_PERIOD}",
            #     f"FULL_MERGE_PERIOD={FULL_MERGE_PERIOD}",
            #     f"target_cycle_steps={target_cycle_steps}",
            #     f"auto_distribute={AUTO_DISTRIBUTE_CYCLE_PERIOD}",
            #     f"cycle_seconds={period / FRAMERATE:.3f}",
            # )
                
            # if STRICT_UNIQUE_IMAGE_PLACEMENT:
            #     cycle_advance = max(1, int(period))
            #     cycle_overlap_step = max(1, cycle_advance - 1)
            # else:
            #     cycle_advance = max(1, merge_count - START_MERGE)

            # Process only if there are enough images to build at least one peak merge.
            if total_images >= max(merge_count, START_MERGE):
                # Use only real source images for cycle accounting (exclude appended duplicate tail).
                image_count = max(0, total_images)

                if AUTO_DISTRIBUTE_CYCLE_PERIOD:
                    cycle_lengths = build_cycle_lengths(image_count, period)
                else:
                    fixed = max(1, int(period))
                    cycle_lengths = []
                    remaining_steps = image_count
                    while remaining_steps > 0:
                        step_len = min(fixed, remaining_steps)
                        cycle_lengths.append(step_len)
                        remaining_steps -= step_len

                print("cycle_lengths", cycle_lengths, "sum", sum(cycle_lengths), "image_count", image_count)

                current_pos = 0
                for idx, cycle_len in enumerate(cycle_lengths):
                    if cycle_len <= 0:
                        continue
                    is_final_cycle = idx == len(cycle_lengths) - 1
                    process_images_osc(
                        images_to_build,
                        video_writer,
                        image_count,
                        cycle_len,
                        current_pos,
                        merge_count,
                        is_final_cycle=is_final_cycle,
                    )
                    current_pos += cycle_len
                    print("current_pos", current_pos)

                # No tail pass needed; cycles explicitly partition image_count.
                remaining = image_count - current_pos
                print("remaining after explicit cycle plan", remaining)
                if "smooth_osc" in CURRENT_MODE:
                    if remaining > START_MERGE:
                        print("remaining", remaining)
                        tail_merge_count = min(merge_count, remaining)
                        process_images_osc(images_to_build, video_writer, image_count, remaining, current_pos, tail_merge_count)

                    if BLEND_END_TO_FIRST:
                        # Coda: bridge last rendered frame back toward first rendered frame.
                        # Excludes endpoints, so this adds only in-between blend frames.
                        if STRICT_UNIQUE_IMAGE_PLACEMENT:
                            # Preserve a minimal closing bridge so the final frame blends
                            # toward the first image of the loop. This restores the missing
                            # MERGE_PERIOD seam stages (e.g. 2 when MERGE_PERIOD=2).
                            seam_blend_steps = max(1, int(MERGE_PERIOD))
                            if STRICT_UNIQUE_SEAM_EXTRA_FRAMES:
                                seam_blend_steps = max(seam_blend_steps, int(LOOP_SEAM_BLEND_STEPS))
                            print(
                                "strict unique seam blend",
                                f"steps={seam_blend_steps}",
                                f"extra_frames={STRICT_UNIQUE_SEAM_EXTRA_FRAMES}",
                            )
                        else:
                            print("non-strict seam blend, adding seam blend")
                            seam_blend_steps = LOOP_SEAM_BLEND_STEPS
                        print("last_image_written", type(last_image_written), last_image_written.shape if last_image_written is not None else None)
                        seam_frames = build_loop_seam_transition(
                            last_image_written,
                            first_image_written,
                            blend_steps=seam_blend_steps,
                        )
                        print(
                            "creating seam bridge between rendered last and first frames:",
                            f"seam_count={len(seam_frames)}",
                        )
                        if seam_frames:
                            save_images_to_video(seam_frames, video_writer)
                        

                else:
                    print("handling remaining images the old way")
                    if remaining > 0:
                        for i in range(START_MERGE, min(merge_count + 1, remaining + 1)):
                            merged_img = merge_images_numpy(images_to_build[current_pos:current_pos + i])
                            if merged_img is not None: video_writer.write(merged_img)
                        
                        if remaining > merge_count:
                            for i in range(1, remaining - merge_count + 1):
                                merged_img = merge_images_numpy(images_to_build[current_pos + i:current_pos + i + merge_count])
                                if merged_img is not None: video_writer.write(merged_img)
                            
                            for i in range(merge_count - 1, START_MERGE - 1, -1):
                                end_idx = total_images
                                start_idx = end_idx - i
                                if start_idx < end_idx:
                                    merged_img = merge_images_numpy(images_to_build[start_idx:end_idx])
                                    if merged_img is not None: video_writer.write(merged_img)
        else:
            process_images(images_to_build, video_writer, total_images, current_pos)

    else:
        # Original behavior - write each frame directly
        for img in images_to_build:
            video_writer.write(img)


    # Release the video writer and close the video file
    if OFFSET_ON_BUILD and pending_offset_frames:
        print(f"appending deferred offset frames at end: {len(pending_offset_frames)}")
        for frame in pending_offset_frames:
            video_writer.write(frame)

    singleton_skip_total = (
        singleton_skip_counts["leading_non_first"]
        + singleton_skip_counts["terminal_non_final"]
        + singleton_skip_counts["terminal_final"]
    )
    print(
        "singleton_skip_counts",
        f"leading_non_first={singleton_skip_counts['leading_non_first']}",
        f"terminal_non_final={singleton_skip_counts['terminal_non_final']}",
        f"terminal_final={singleton_skip_counts['terminal_final']}",
        f"total={singleton_skip_total}",
    )
    if FRAMERATE:
        estimated_duration = run_counter / FRAMERATE
        print(
            "[video accounting]",
            f"frames_written={run_counter}",
            f"offset_buffered={len(pending_offset_frames)}",
            f"singleton_skipped={singleton_skip_total}",
            f"estimated_duration_s={estimated_duration:.3f}",
        )
    else:
        print(
            "[video accounting]",
            f"frames_written={run_counter}",
            f"offset_buffered={len(pending_offset_frames)}",
            f"singleton_skipped={singleton_skip_total}",
            "estimated_duration_s=None",
        )

    video_writer.release()

    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"video file was not created by writer: {video_path}"
        )
    print("outfile size", os.path.getsize(video_path))

    print(f"Video saved at: {video_path}")

    if export_first_cycle_gif_path:
        save_first_cycle_loop_gif_variants(
            images_to_build=images_to_build,
            gif_path=export_first_cycle_gif_path,
            merge_count=MERGE_COUNT,
            creation_count=GIF_CREATION_COUNT,
        )




    if LOOPING and not STRICT_UNIQUE_IMAGE_PLACEMENT and not OFFSET_ON_BUILD:
        shift_video_frames(video_path)

    # Add audio to the video if needed
    if BUILD_WITH_AUDIO:
        audio_file = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/audioproduction/multitrack_mixdown_offset_32.71.wav"
        print("Adding audio to video...")
        print("video_path", video_path)
        print("audio_file", audio_file)
        
        # Load video and audio using moviepy
        video_clip = VideoFileClip(video_path)
        audio_clip = AudioFileClip(audio_file)
        
        # Set the audio clip to both channels (stereo)
        final_clip = video_clip.set_audio(audio_clip)
        
        # Save the final video with audio
        final_video_path = video_path.replace(".mp4", "_with_audio.mp4")
        final_clip.write_videofile(final_video_path, codec="libx264", audio_codec="aac")
        
        print(f"Video with audio saved at: {final_video_path}")
        return final_video_path
    
    return video_path


def safe_imread(image_path):
    """Read an image, falling back to imdecode for edge-case paths/codecs."""
    img = cv2.imread(image_path)
    if img is not None:
        return img
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
    except OSError as exc:
        print(f"Could not read image {image_path}: {exc}")
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_images(image_list, subfolder_path=None):
    """
    Load and merge a list of images using cv2.addWeighted
    
    Args:
        image_list: List of image paths to merge
        subfolder_path: Optional subfolder path containing the images
    
    Returns:
        Merged image
    """
    if len(image_list) == 0:
        raise ValueError("Empty image list provided")

    def construct_image_path(subfolder_path, image_list, index):
        # Load the image at the specified index
        candidate_path = image_list[index]
        if isinstance(candidate_path, str) and os.path.isabs(candidate_path):
            image_path = candidate_path
        elif subfolder_path:
            image_path = os.path.join(subfolder_path, candidate_path)
        else:
            image_path = candidate_path
        return image_path

    # Find first readable image to initialize result.
    result = None
    start_index = 0
    for idx in range(len(image_list)):
        candidate_path = construct_image_path(subfolder_path, image_list, idx)
        candidate = safe_imread(candidate_path)
        if candidate is not None:
            result = candidate
            start_index = idx
            break
        print(f"Skipping unreadable image at init: {candidate_path}")

    if result is None:
        raise ValueError("No readable images found in image_list")

    # If only one image, return it
    if len(image_list) == 1:
        return [result]
    
    # Merge multiple images with equal weighting
    weight_per_image = 1.0 / len(image_list)
    
    # Start with the first image at full weight
    result = result.copy()
    
    images_to_build = [result]
    # Gradually blend in the other images
    for i in range(start_index + 1, len(image_list)):

        image_path = construct_image_path(subfolder_path, image_list, i)        
        img = safe_imread(image_path)
        if img is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        # Handle grayscale images
        if len(result.shape) == 2:  # result is grayscale
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        if len(img.shape) == 2:  # img is grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Ensure dimensions match
        if img.shape != result.shape:
            img = cv2.resize(img, (result.shape[1], result.shape[0]), interpolation=cv2.INTER_AREA)
        
        if i % 10 == 0:
            print("i", i, "image_path", image_path)
        # # Calculate weights to maintain proper blending
        # alpha = (len(image_list) - i) / len(image_list)
        # beta = 1.0 / (len(image_list) - i)
        
        # alpha = 1.0 / (i + 1)
        # beta = 1.0 - alpha

        # # Blend current result with new image
        # result = cv2.addWeighted(result, alpha, img, beta, 0.0)

        images_to_build.append(img)

    
    return images_to_build

def save_concatenated_metas(subfolders, output_path, csv_file):
    cat_metas = pd.DataFrame(columns=["image_id", "description", "topic_fit"])
    print(cat_metas)
    for subfolder_path in subfolders:
        metas_path = os.path.join(subfolder_path, "metas.csv")
        if os.path.exists(metas_path):
            # Load the metas into a DataFrame
            metas_df = pd.read_csv(metas_path)
            # Assign columns=["image_id", "description", "topic_fit"] to metas_df
            metas_df.columns = ["image_id", "description", "topic_fit"]

            print(len(metas_df))
            # Append metas_df to cat_metas
            cat_metas = pd.concat([cat_metas, metas_df], ignore_index=True)
    # Save cat_metas to CSV
    output_csv_path = os.path.join(output_path, csv_file)
    print("Output path for CSV:", output_csv_path)
    cat_metas.to_csv(output_csv_path, index=False)


def save_installation_metas(subfolders, output_path, csv_file):
    print(f"\n[save_installation_metas] output_path={output_path}, csv_file={csv_file}")
    print(f"[save_installation_metas] {len(subfolders)} subfolders to check")

    def _normalize_installation_df(raw_df, metas_path):
        required_cols = ["cluster_no", "hsv_no", "pose_no"]
        if all(col in raw_df.columns for col in required_cols):
            return raw_df[required_cols].copy()
        if len(raw_df.columns) >= 3:
            print(
                f"  [subfolder] non-standard installation.csv columns in {metas_path}; "
                "using first three columns as cluster_no/hsv_no/pose_no"
            )
            normalized_df = raw_df.iloc[:, :3].copy()
            normalized_df.columns = required_cols
            return normalized_df
        print(
            f"  [subfolder] invalid installation.csv shape in {metas_path}; "
            f"expected >=3 columns, got {len(raw_df.columns)}"
        )
        return None

    # def _normalize_cluster_token(value):
    #     if value is None or pd.isna(value):
    #         return None
    #     if isinstance(value, str):
    #         token = value.strip()
    #         if not token or token.lower() in ("none", "nan"):
    #             return None
    #         value = token
    #     try:
    #         return int(float(value))
    #     except (TypeError, ValueError):
    #         return None

    # def _load_object_signature_registry():
    #     slot_cols = ["LH", "RH", "TF", "LE", "RE", "MO", "SH", "WA", "FT"]
    #     if not os.path.exists(OBJECT_SIGNATURE_EXPORT_PATH):
    #         print(
    #             f"[save_installation_metas] object signature export missing: {OBJECT_SIGNATURE_EXPORT_PATH}"
    #         )
    #         return {}

    #     try:
    #         signature_df = pd.read_csv(OBJECT_SIGNATURE_EXPORT_PATH)
    #     except Exception as exc:
    #         print(f"[save_installation_metas] failed to load object signature export: {exc}")
    #         return {}

    #     missing_cols = [col for col in ["cluster_id", *slot_cols] if col not in signature_df.columns]
    #     if missing_cols:
    #         print(
    #             f"[save_installation_metas] object signature export missing columns: {missing_cols}"
    #         )
    #         return {}

    #     registry = {}
    #     for _, row in signature_df.iterrows():
    #         cluster_id = _normalize_cluster_token(row.get("cluster_id"))
    #         if cluster_id is None:
    #             continue
    #         object_ids = []
    #         for col in slot_cols:
    #             obj_id = _normalize_cluster_token(row.get(col))
    #             if obj_id is not None and obj_id != 0:
    #                 object_ids.append(obj_id)
    #         registry[cluster_id] = json.dumps(sorted(set(object_ids)))

    #     print(
    #         f"[save_installation_metas] loaded object signature registry: {len(registry)} rows"
    #     )
    #     return registry

    # Check each cluster subfolder for its own installation.csv
    any_missing = False
    installation_metas = pd.DataFrame(columns=["cluster_no", "hsv_no", "pose_no"])
    for subfolder_path in subfolders:
        metas_path = os.path.join(subfolder_path, "installation.csv")
        subfolder_basename = os.path.basename(os.path.normpath(subfolder_path))
        if os.path.exists(metas_path):
            installation_metas_raw_df = pd.read_csv(metas_path)
            print(f"  [subfolder] {subfolder_path}")
            print(f"    raw columns: {list(installation_metas_raw_df.columns)}")
            print(f"    shape: {installation_metas_raw_df.shape}")
            print(f"    head:\n{installation_metas_raw_df.head()}")
            installation_metas_df = _normalize_installation_df(installation_metas_raw_df, metas_path)
            if installation_metas_df is None:
                any_missing = True
                continue
            # stamp each row with its unique subfolder so video_dims can key by it later
            installation_metas_df["_subfolder_basename"] = subfolder_basename
            installation_metas = pd.concat([installation_metas, installation_metas_df], ignore_index=True)
        else:
            print(f"  [subfolder] installation.csv MISSING in: {subfolder_path}")
            any_missing = True

    print(f"\n[save_installation_metas] combined installation_metas shape: {installation_metas.shape}")
    print(installation_metas.head())
    # if the df is empty, print a big error warning, and return
    if installation_metas.empty:
        print(f"[save_installation_metas]  ❌ ❌  ERROR: no valid installation.csv files found in any subfolder")
        return

    output_filename = "missing_installation.csv" if any_missing else csv_file
    print(f"[save_installation_metas] any_missing={any_missing} → output file: {output_filename}")

    # Build a lookup: subfolder_basename -> LIST of (width, height, file_name, duration)
    # Using a list allows one subfolder to produce multiple rows — one per scale variant
    # (e.g. _scale_1080, _scale_1712, _scale_2160) when multiple runs have been done.
    video_dims = {}
    mp4_files = [f for f in os.listdir(output_path) if f.endswith(".mp4")]
    cluster_info = os.path.basename(os.path.normpath(FOLDER_NAME)).removeprefix("_")
    print(f"\n[save_installation_metas] mp4 files found in output_path: {mp4_files}")
    for subfolder_path in subfolders:
        subfolder_basename = os.path.basename(os.path.normpath(subfolder_path))
        video_prefix = f"{cluster_info}_{_video_cluster_token(subfolder_basename)}"
        all_matched = [
            f
            for f in mp4_files
            if (stem := os.path.splitext(f)[0]) == video_prefix or stem.startswith(f"{video_prefix}_")
        ]
        print(
            f"  subfolder_basename={subfolder_basename!r}, video_prefix={video_prefix!r} "
            f"→ matched mp4s={all_matched!r}"
        )
        entries = []
        for matched in all_matched:
            cap = cv2.VideoCapture(os.path.join(output_path, matched))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = round(frame_count / fps, 3) if fps > 0 else None
            cap.release()
            print(f"    {matched}: w={w}, h={h}, fps={fps}, frame_count={frame_count}, duration={duration}")
            entries.append((w, h, matched, duration))
        if entries:
            video_dims[subfolder_basename] = entries

    print(f"\n[save_installation_metas] video_dims keys: {list(video_dims.keys())}")
    print(f"[save_installation_metas] _subfolder_basename values in df: {installation_metas['_subfolder_basename'].tolist()}")

    # Drop rows for subfolders that produced no video (skipped due to too few/no images)
    before_count = len(installation_metas)
    installation_metas = installation_metas[
        installation_metas["_subfolder_basename"].apply(lambda x: str(x) in video_dims)
    ].reset_index(drop=True)
    dropped = before_count - len(installation_metas)
    if dropped:
        print(f"[save_installation_metas] dropped {dropped} row(s) with no matching video")
    if installation_metas.empty:
        print(
            "[save_installation_metas] no metadata rows have matching videos; "
            "leaving the existing installation CSV unchanged"
        )
        return

    object_signature_registry = io.load_object_signature_registry(OBJECT_SIGNATURE_EXPORT_PATH)

    # Expand each row into N rows — one per matched mp4 (scale variant)
    expanded_rows = []
    for _, row in installation_metas.iterrows():
        key = str(row["_subfolder_basename"])
        for w, h, file_name, duration in video_dims[key]:
            new_row = row.copy()
            new_row["width"] = w
            new_row["height"] = h
            new_row["ratio"] = round(w / h, 3) if h != 0 else None
            new_row["file_name"] = file_name
            new_row["duration"] = duration
            expanded_rows.append(new_row)
    installation_metas = pd.DataFrame(expanded_rows).reset_index(drop=True)

    # drop the internal tracking column before saving
    installation_metas = installation_metas.drop(columns=["_subfolder_basename"])
    installation_metas["object"] = installation_metas["pose_no"].apply(
        lambda x: object_signature_registry.get(io.normalize_cluster_token(x), "[]")
    )

    print(f"\n[save_installation_metas] final DataFrame:\n{installation_metas}")
    output_csv_path = os.path.join(output_path, output_filename)
    print(f"[save_installation_metas] saving to: {output_csv_path}")
    if ADD_TO_EXISTING_INSTALLATION_CSV and os.path.exists(output_csv_path):
        existing_df = pd.read_csv(output_csv_path)
        new_rows = installation_metas[~installation_metas["file_name"].isin(existing_df["file_name"])]
        skipped = len(installation_metas) - len(new_rows)
        print(f"[save_installation_metas] append mode: {len(new_rows)} new row(s), {skipped} duplicate(s) skipped")
        combined = pd.concat([existing_df, new_rows], ignore_index=True)
        combined.to_csv(output_csv_path, index=False)
    else:
        installation_metas.to_csv(output_csv_path, index=False)


##### GOING TO GET OBJECTS FROM CLUSTER MEDIANS, TBD NOT WORKING YET

# ---------------------------------------------------------------------------
# Per-subfolder pool workers — module-level so they can be pickled.
# ---------------------------------------------------------------------------

def _video_worker(subfolder_path: str) -> dict:
    """Pool worker: build one video from one subfolder."""
    try:
        all_img_path_list = get_cluster_input_paths(subfolder_path, FORCE_LS)
        if REPEAT > 1:
            all_img_path_list = all_img_path_list * REPEAT
        write_video(all_img_path_list, subfolder_path)
        return {"subfolder": subfolder_path, "success": True, "error": None}
    except Exception as exc:
        print(f"[MERGE WORKER] error in {subfolder_path}: {exc}")
        return {"subfolder": subfolder_path, "success": False, "error": str(exc)}


def _still_merge_worker(subfolder_path: str) -> dict:
    """Pool worker: merge images into a single still from one subfolder."""
    try:
        all_img_path_list = get_cluster_input_paths(subfolder_path, FORCE_LS)
        if len(all_img_path_list) > STILL_MERGE_MAX_IMAGES:
            print(f"Limiting still merge to the first {STILL_MERGE_MAX_IMAGES} images")
            all_img_path_list = all_img_path_list[:STILL_MERGE_MAX_IMAGES]
        output_dims = get_median_image_dimensions(all_img_path_list, subfolder_path)
        if output_dims is None:
            print(f"no output_dims found, skipping {subfolder_path}")
            return {"subfolder": subfolder_path, "success": False, "error": "no output_dims"}
        merged_image, count, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no = merge_images(
            all_img_path_list, subfolder_path, output_dims
        )
        if count == 0:
            print(f"no images in {subfolder_path}")
            return {"subfolder": subfolder_path, "success": False, "error": "count == 0"}
        save_merge(merged_image, count, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no, FOLDER_PATH)
        return {"subfolder": subfolder_path, "success": True, "error": None}
    except Exception as exc:
        print(f"[MERGE WORKER] error in {subfolder_path}: {exc}")
        return {"subfolder": subfolder_path, "success": False, "error": str(exc)}


def _run_pool(worker_fn, subfolders):
    """Dispatch worker_fn over subfolders via Pool.imap_unordered or serial fallback."""
    if PARALLEL_MERGE_WORKERS > 1:
        import multiprocessing as _mp
        print(f"[MERGE] parallel dispatch: {len(subfolders)} subfolders across {PARALLEL_MERGE_WORKERS} workers")
        with _mp.Pool(processes=PARALLEL_MERGE_WORKERS) as pool:
            for result in pool.imap_unordered(worker_fn, subfolders):
                if not result.get("success"):
                    print(f"[MERGE WORKER] failed: {result.get('subfolder')} — {result.get('error')}")
    else:
        for subfolder_path in subfolders:
            result = worker_fn(subfolder_path)
            if not result.get("success"):
                print(f"[MERGE] failed: {result.get('subfolder')} — {result.get('error')}")


def main():
    print("starting merge_expanded_images.py, looking in FOLDER_PATH:", FOLDER_PATH)
    if IS_CLUSTER is True:
        subfolders = io.get_folders(FOLDER_PATH, SORT_ORDER)
        # skip any folder with SKIP_PREFIX in it
        subfolders = [subfolder for subfolder in subfolders if not os.path.basename(subfolder.rstrip('/')).startswith(SKIP_PREFIX)]
        print("subfolders", subfolders)
        if DO_INSTALLATION_ONLY:
            print("doing installation only")
            # need it to recreate the installations.csv file
            # contains: cluster_no,hsv_no,pose_no,width,height,ratio,file_name,duration,object
            save_installation_metas(subfolders, FOLDER_PATH, "installation.csv")
        elif IS_VIDEO is True and ALL_ONE_VIDEO is True:
            print("making regular combined video")
            all_img_path_list = get_img_list_subfolders(subfolders)
            write_video(all_img_path_list)
            if SAVE_METAS_AUDIO is True:
                print("saving metas")
                save_concatenated_metas(subfolders, OUTPUT, CSV_FILE)
            if SAVE_INSTALLATION_METAS is True:
                print("saving installation metas")
                save_installation_metas(subfolders, FOLDER_PATH, "installation.csv")
            # # const_videowriter(subfolder_path)
            # for subfolder_path in subfolders:
            #     write_video(subfolder_path)
        elif IS_VIDEO is True and ALL_ONE_VIDEO is False:
            _run_pool(_video_worker, subfolders)
            if SAVE_INSTALLATION_METAS is True:
                print("saving installation metas")
                save_installation_metas(subfolders, FOLDER_PATH, "installation.csv")

        elif SAVE_METAS_AUDIO is True:
            save_concatenated_metas(subfolders, OUTPUT, CSV_FILE)
        else:
            # for merging images into stills
            _run_pool(_still_merge_worker, subfolders)
    else:
        print("going to get folder ls", FOLDER_PATH)
        all_img_path_list = io.get_img_list(FOLDER_PATH)
        if IS_VIDEO is True:
            if DO_RATIOS: crop_images(all_img_path_list, FOLDER_PATH)
            write_video(all_img_path_list, FOLDER_PATH)
        else:
            print("going to merge images to make still")
            merged_image, count, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no = merge_images(all_img_path_list, FOLDER_PATH)
            if merged_image is None:
                print("No still merge was produced")
                return
            save_merge(merged_image, count, cluster_no, handpose_no, background_hsv_no, object_hsv_no, topic_no, FOLDER_PATH)





if __name__ == '__main__':
    main()





