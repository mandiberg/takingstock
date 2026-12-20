import math
from random import random
import cv2
import pandas as pd
import os
import shutil
import glob
import time
import sys
import threading
import re
import resource
import subprocess
import pickle
import base64
import json
import ast
import traceback
import statistics
import ast
import numpy as np
from operator import add
from pick import pick

from mediapipe.framework.formats import landmark_pb2
from sqlalchemy import create_engine, text,select, MetaData, Table, Column, Numeric, Integer, VARCHAR, update, Float
from sqlalchemy.pool import NullPool
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
# my ORM
from my_declarative_base import Base, Encodings, ImagesTopics, SegmentTable,ImagesBackground, Hands, Column, Integer, String, Date, Boolean, DECIMAL, BLOB, ForeignKey, JSON, Images, Detections
import pymongo 

#mine
from mp_sort_pose import SortPose, TSPSorterTwoPhase
from mp_db_io import DataIO
from constants_make_video import *
from tools_clustering import ToolsClustering

# Initialize sorter
sorter = TSPSorterTwoPhase(
    skip_frac=0.25,     # Skip 25% of points
    verbose=True,
    iterations=2        # 2-3 iterations recommended
)

title = 'Please choose your operation: '
options = ['sequence and save CSV', 'assemble images from CSV']
if '--0' in sys.argv:
    option, MODE = options[0], 0
elif '--1' in sys.argv:
    option, MODE = options[1], 1
else:
    option, MODE = pick(options, title)

_ck_idx = sys.argv.index('--crop-key') if '--crop-key' in sys.argv else -1
FILTER_1x1_CROP_KEY = sys.argv[_ck_idx + 1] if _ck_idx >= 0 else None

# keep this live, even if not SSD
# SegmentTable_name = 'SegmentOct20'
# SegmentHelper_name = None
SegmentTable_name = 'SegmentBig_isface'
# SegmentTable_name = 'SegmentBig_isnotface'
# SegmentHelper_name = 'SegmentHelper_T25_fashion'
# SegmentHelper_name = 'SegmentHelper_T22_finger'
# SegmentHelper_name = 'SegmentHelper_T35_skin'
# SegmentHelper_name = 'SegmentHelper_T38_headshot'
# SegmentHelper_name = 'SegmentHelper_T47_shirt'
# SegmentHelper_name = 'SegmentHelper_T9_makeup'
# SegmentHelper_name = "SegmentHelper_T20_medicine"

# SegmentHelper_name = "SegmentHelper_T3_player"
# SegmentHelper_name = "SegmentHelper_T0_sport"
# SegmentHelper_name = "SegmentHelper_T15_muscle"
SegmentHelper_name = "SegmentHelper_T45_nature"

# SegmentHelper_name = 'SegmentHelper_Beauty'
# SegmentHelper_name = 'SegmentHelper_TheStore'
# SegmentHelper_name = 'SegmentHelper_TheGym'
# SegmentHelper_name = 'None' # set below for heft keywords
# SegmentHelper_name = None
# this is MM specific
# for when I'm using files on my SSD vs RAID
IS_SSD = False
SSD_PATH = "/Volumes/Lacie/segment_images" # this controls where the source files are located, not cache files
# SSD_PATH = "/Volumes/LaCie/segment_images_thegym"

# override for cache writes only. this controls where the cached files are written. if not None will override io.ROOT below
CACHE_ROOT_OVERRIDE = "/Volumes/Lacie/output_folder/"  # e.g. None or "/Volumes/LaCie/output_folder" <- have been using output_folder

ONLY_SAVE_CACHE = True # only save CSVs to cluster folder, not images which are saved in cache folders -- for speed
# DO_ENRICH_IMAGE_METAS = False ## defaults to true. comment out for installation production runs. uncomment for speed
USE_PAINTED = True # this may be rewritten below, but putting a default value here. 
MAKE_CACHE_MODE = False # only make cache folders, skips dedupe and is_face testing
MODE1_ENABLE_DB_DEDUPE = True # False skips dedupe during crunch time drafts  
SKIP_PAIRCHECK = True # True for draft mode, False does paircheck, and caches them << I don't understand, but if USE_PAINTED = True, it fails pair_check unless this is True
START_CLUSTER = 0
PARALLEL_WORKERS = 10  # set > 1 to parallelize per-CSV work in MODE 0 and MODE 1
VERBOSE = True

start = time.time()

#IS_MOVE is in move_toSSD_files.py

# I/O utils
io = DataIO(IS_SSD, VERBOSE=VERBOSE, SSD_PATH=SSD_PATH)
db = io.db

# OWC4 SNAFU WORKAROUND

if not (io.IS_TENCH or io.IS_MICHELLE) and IS_SSD:
    ### THIS IS WHERE IT WILL SAVE OUTPUT_FOLDER FILES ###
    io.ROOT_PROD=  "/Volumes/LaCie" ## only on Mac
    # io.ROOT_PROD=  "/Users/michaelmandiberg/Documents/projects-active/facemap_production" ## MBP
    print("Setting io.ROOT to ROOTSSD:", io.ROOTSSD)
    io.ROOT = os.path.join(io.ROOT_PROD, "output_folder")

if CACHE_ROOT_OVERRIDE is not None:
    print("Overriding io.ROOT with CACHE_ROOT_OVERRIDE:", CACHE_ROOT_OVERRIDE)
    # io.ROOT = os.path.join("/Volumes/LaCie/segment_images_thegym", "output_folder")
    io.ROOT = CACHE_ROOT_OVERRIDE

print("io.ROOTSSD:", io.ROOTSSD)
print("io.ROOT:", io.ROOT)

CSV_FOLDER = os.path.join(io.ROOTSSD, "make_video_CSVs") # default, overridden below for heft keywords

# CSV_FOLDER = os.path.join("/Users/michaelmandiberg/Documents/projects-active/facemap_production/body3D_segmentbig_useall256_CSVs_test")
# CSV_FOLDER = os.path.join("/Volumes/SSD4_Green/arms3D_placard_Dec12_undetected")

# TENCH UNCOMMENT FOR YOUR COMP:
# CSV_FOLDER = os.path.join(io.ROOT_DBx, "body3D_segmentbig_useall256_CSVs_test")

# CSV_FOLDER = "/Users/michael.mandiberg/Documents/projects-active/facemap_production/make_video_CSVs/obj_bbox_fusion128_test220K"
CSV_MAIN_FOLDER = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/make_video_CSVs/"
# CSV_MAIN_FOLDER = "/Volumes/LaCie"
CSV_RUN_FOLDER = "SegmentHelper_TheGym/_BODY_T15_dec18/"
### >>> go check FULL_BODY_SWITCH, 1x1, /data manifest,  multiplier, FUSION_PAIR_DICT_DETECTIONS //  this is the folder that will be made inside CSV_MAIN_FOLDER, and is also the name of the SegmentHelper that will be used for the SQL query. It is also added to the manifest file for reference.
# if full body, INCLUDE_LEG_POSE_FEATURES is overriden below and turned off
FULL_BODY_CSV_RUN_FOLDER = "SegmentHelper_TheGym/_BODY_T15_dec18" # canonical full_body goes here, so I don't reuse for ARMS (for 1x1 set to None)
CSV_FOLDER = os.path.join(CSV_MAIN_FOLDER, CSV_RUN_FOLDER)
FULL_BODY_CSV_FOLDER = os.path.join(CSV_MAIN_FOLDER, FULL_BODY_CSV_RUN_FOLDER)
MAX_ROWS_PER_OUTPUT_CSV = 400 # for default policy this defines how the large clusters are split (using standard cl.knn clustering)
DEFAULT_LARGE_CLUSTER_SPLIT_CONSTANT = 0 # this gets subtracted from the result of dividing count by MAX_ROWS to determin knn clusters
ENABLE_MODE0_TIMING = True
ENABLE_MODE1_TIMING = True
MODE0_WRITE_TYPED_INTERMEDIATE = True
MODE0_WRITE_CSV_FALLBACK = True

# MODE0 adaptive stop: compare each run against its own early-sequence median.
MODE0_RELATIVE_DISTANCE_CUTOFF_ENABLED = True
MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS = 3
MODE0_RELATIVE_DISTANCE_RATIO = 2.3 # threshold for stopping early if there more than MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS greater than this cluster specific standardized deviation
MODE0_RELATIVE_DISTANCE_BASELINE_FRACTION = 0.25 # this is the pct of the data that forms the baseline for the median distance calculation. 0.25 means the first 25% of the sequence is used to calculate the median distance, which is then multiplied by MODE0_RELATIVE_DISTANCE_RATIO to determine the cutoff for early stopping.
MODE0_RELATIVE_DISTANCE_MIN_FRACTION = 0.70 # doesn't consider anything before this point as a potential cut off
MODE1_USE_TYPED_INTERMEDIATE = True
MODE1_TYPED_STRICT = False
MODE_TYPED_SCHEMA_VERSION = "typed_intermediate_v1"
def resolve_arms_object_fusion_folder(
    root_data_path,
    arms_cluster_dim,
    expected_mode=None,
    expected_cluster_type="ArmsPoses3D_ObjectFusion",
):
    pattern = os.path.join(
        root_data_path,
        f"heft_{matrix_family}_{arms_cluster_dim}_ObjectFusion_*",
        "fusion_manifest.json",
    )
    manifest_paths = glob.glob(pattern)
    if not manifest_paths:
        raise FileNotFoundError(
            f"No fusion manifest found matching {pattern}. Run query_all_fusion_clusters.py first."
        )

    def folder_key(manifest_path):
        folder_name = os.path.basename(os.path.dirname(manifest_path))
        try:
            return int(folder_name.rsplit("_", 1)[-1])
        except (TypeError, ValueError):
            return -1

    matching_manifests = []
    for manifest_path in manifest_paths:
        print(f"opening {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)

        if expected_mode is not None and manifest.get("mode") != expected_mode:
            continue
        if expected_cluster_type is not None and manifest.get("cluster_type") != expected_cluster_type:
            continue
        matching_manifests.append((manifest_path, manifest))

    if not matching_manifests:
        raise FileNotFoundError(
            "No fusion manifest matched the requested metadata: "
            f"mode={expected_mode}, cluster_type={expected_cluster_type}."
        )

    if len(matching_manifests) > 1:
        folder_names = [os.path.basename(os.path.dirname(path)) for path, _ in matching_manifests]
        raise RuntimeError(
            "Multiple fusion manifests match the requested metadata. "
            f"Set a more specific selector or remove stale exports: {folder_names}"
        )

    manifest_path, _manifest = matching_manifests[0]
    folder_name = os.path.basename(os.path.dirname(manifest_path))
    object_cluster_dim = folder_key(manifest_path)
    print(
        f"Resolved Arms/Object fusion folder from manifest: {folder_name} "
        f"(OBJECT_CLUSTER_DIM={object_cluster_dim})"
    )
    return folder_name, object_cluster_dim



HSV_SOURCE_MODE = "background"
SKIP_OBJECT_NONE_CLUSTERS = [] # set to 1 if you want to skip Nones
DO_OBJECT_COLLAPSE = False #TEMP TK       # compute and apply per-topic object signature collapse mapping
OBJECT_COLLAPSE_MIN = 1000       # minimum topic-count for a signature bin to be retained
MULTIPOLICY = False

# CONTROL LEG STUFF FOR ARMS CLUSTERS
INCLUDE_LEG_POSE_FEATURES = True  # join LocationHandsFeet for leg-shape cluster separability testing
                                    # turns off if full body is true
LEG_POSE_FLOOR_PCT = 5.0             # minimum visible-leg percentage required before split test
LEG_POSE_MIN_BUCKET_SIZE = 20        # minimum rows required on each side of the candidate valley
LEG_POSE_MIN_GAP_RATIO = 0.35        # valley-to-peak ratio for a real split; not a literal empty-gap width
LEG_POSE_PRESENCE_MIN_PCT = 2.0     # first-stage legless vs leg-visible split needs each side >= this % of the cluster
LEG_POSE_PRESENCE_MIN_COUNT = 40    # first-stage legless vs leg-visible split min count for each side to split
LEG_POSE_ASYMMETRY_THRESHOLD = 0.15  # leg_asymmetry threshold for single- vs both-leg extended
print("THISISTHENEWTHING")
# overriding DB for testing
# io.db["name"] = "stock"
# io.db["name"] = "ministock"

MODES = {0:'paris_photo_torso_images_topics', 1:'paris_photo_torso_videos_topics', 
         2:'3D_bodies_topics', 3:'3D_full_bodies_topics', 4:'3D_arms', 5:'3D_arms_meta',
         6:'heft_torso_keywords'}
MODE_CHOICE = 6
CURRENT_MODE = MODES[MODE_CHOICE]

LIMIT = 1000000 # this is the limit for the SQL query, needs to be above 150
MODE1_MAX_ROWS_PER_CLUSTER = 45 # if None, no cap; otherwise process at most this many rows per cluster (sends all rows into calc multiplier)
MODE1_MIN_CLUSTER_ROWS = 50 # skip any cluster if there are less than this number of rows
CROP_MULTIPLIER = 5
CANONICAL_MULT_1x1_GRID_MODE = None #"1x1_vertical"  # when not None, every image uses CANONICAL_MULT_FALLBACKS[this value] as its multiplier; None disables
CANONICAL_MULT_FALLBACKS = {
    "1x1_horizontal": resolve_multiplier("9x16_regular_miami"),
    # "1x1_square":     resolve_multiplier("sq_medium"), #destructing this
    # "1x1_vertical":   resolve_multiplier("16x9_portrait_torso"), # use this for arms
    "1x1_vertical":   resolve_multiplier("16x9_fullbody"), # use this for full_body
}
canonical_1x1_fallback_pairs = set()  # populated by _mode1_set_multiplier; written to CSV at end of run
GRID_MODE_DIMS = {
    # w x h dimensions
    "1x1_horizontal": (3840, 2160),
    "1x1_square":     (2160, 2160),
    "1x1_vertical":   (2160, 3840),
}
canonical_1x1_export_dims = GRID_MODE_DIMS[CANONICAL_MULT_1x1_GRID_MODE] if CANONICAL_MULT_1x1_GRID_MODE else None

image_edge_multiplier = None
# image_edge_multiplier = [1.3,2,2.9,2] # [top, right, bottom, left] setting a default. not sure if this will mess up places it looks for None
MULTIPLIER_PADDING = 1.25 # this is how much extra padding every BODY_3D Lms + OBJECT BBOXs multiplier gets - if FULL_BODY is 2x'd below
# percentile is what point you take the upper/lower bounds of the dimensions for multiplier
# lower means more padding. BTW 5 was leaving too many anomalies in there. 
PERCENTILE = 30

N_TOPICS = 64 # changing this to 14 triggers the affect topic fusion, 100 is keywords. 64 is default
if "paris" in CURRENT_MODE:
    IS_HAND_POSE_FUSION = True # do we use fusion clusters
    GENERATE_FUSION_PAIRS = False # if true it will query based on MIN_VIDEO_FUSION_COUNT and create pairs
                                    # if false, it will grab the list of pair lists below
    USE_FUSION_PAIR_DICT = True
    FUSION_PAIR_DICT_NAME = "FUSION_PAIR_DICT_TOPICS_64"
    N_HSV = 23 # don't do HSV clusters
    DO_HSV_KNN = True
    # this control whether sorting by topics
    # IS_TOPICS = True # if using Clusters only, must set this to False
    if CURRENT_MODE == 'paris_photo_torso_images_topics':
        # controls which type of sorting/column sorted on
        CLUSTER_TYPE = SORT_TYPE = "planar_hands"
        image_edge_multiplier = [1.3,2,2.9,2] # portrait crop for paris photo images < Aug 30

    elif CURRENT_MODE == 'paris_photo_torso_videos_topics':
        CLUSTER_TYPE = SORT_TYPE = "128d"
        #TEMP TESTING
        # CLUSTER_TYPE = SORT_TYPE = "obj_bbox"
        MIN_VIDEO_FUSION_COUNT = 300

        JUMP_SHOT = True # jump to random file if can't find a run (I don't think this applies to planar?)

        # initializing default square crop
        # if this is defined, then it will not call calc_dynamic_multiplier_from_min_max_body_landmarks
        image_edge_multiplier = [1.3,1.85,2.4,1.85] # tighter square crop for paris photo videos < Oct 29 FINAL VERSION NOV 2024 DO NOT CHANGE

        USE_PAINTED = False
        INPAINT= True
        INPAINT_COLOR = None # "white" or "black" or None (none means generative inpainting with size limits)

        # when doing IS_HAND_POSE_FUSION code currently only supports one topic at a time
        IS_ONE_TOPIC = True
        TOPIC_NO = [63] # if doing an affect topic fusion, this is the wrapper topic
elif "3D" in CURRENT_MODE:
    AUTO_EDGE_CROP = True
    CHOP_FIRST = True
    ONE_SHOT = True # take all files, based off the very first sort order.
    USE_ALL = True # this is for outputting all images from a oneshot, forces ONE_SHOT, skips face comparison
    SegmentTable_name = 'SegmentBig_isface'
    INPAINT_COLOR = "white" # "white" or "black" or None (none means generative inpainting with size limits)

    # FOCUS_CLUSTER_HACK_LIST = [24,42,71,93,167,204,294,301,358,398,443,526,532,590,623,658,708,729] #768
    # FOCUS_CLUSTER_HACK_LIST = [239, 299, 443]
    if "bod" in CURRENT_MODE:
        CLUSTER_TYPE = SORT_TYPE = "body3D"
        if "full" in CURRENT_MODE:
            FULL_BODY = False # this requires is_feet, defaults to false
        EXPAND = True # expand with white for prints, as opposed to inpaint and crop. (not video, which is controlled by INPAINT_COLOR) 
    elif CURRENT_MODE == '3D_arms':
        # META = True
        CLUSTER_TYPE = SORT_TYPE = "ArmsPoses3D"
        # CLUSTER_TYPE = SORT_TYPE = "body3D"
        # FULL_BODY = False # defaults to false
        # either AUTO_EDGE_CROP or image_edge_multiplier must be set. Not both
        # AUTO_EDGE_CROP = True # this triggers the dynamic cropping based on min_max_body_landmarks_for_crop
        if AUTO_EDGE_CROP:
            EXPAND = True
        else:
            image_edge_multiplier = [1.3,2,2.9,2] # portrait crop for paris photo images < Aug 30

    ONLY_ONE = False # only one cluster, or False for video fusion, this_cluster = [CLUSTER_NO, HAND_POSE_NO]
    USE_POSE_CROP_DICT = False
    # GENERATE_FUSION_PAIRS = True # if true it will query based on MIN_VIDEO_FUSION_COUNT and create pairs
    USE_FUSION_PAIR_DICT = True
    FUSION_PAIR_DICT_NAME = "FUSION_PAIR_DICT_TOPICS_64"

    # this is an attempt to activate the FOCUS_CLUSTER_HACK_LIST via FOCUS_CLUSTER_DICT
    # it may conflict with the USE_POSE_CROP_DICT/USE_FUSION_PAIR_DICT above, or the IS_CLUSTER below, dunno
    TOPIC_NO = [0]
    IS_ONE_TOPIC = True

    # # only for print production, for file sorting
    # ONLY_SAVE_CACHE = False # if False in MODE=1 it will save images to each folder

    IS_CLUSTER = True
    # this is for IS_ONE_CLUSTER to only run on a specific CLUSTER_NO
    IS_ONE_CLUSTER = False # make IS_CLUSTER == False
    CLUSTER_NO = 242 # sort on this one as HAND_POSITION for IS_HAND_POSE_FUSION
                    # if not IS_HAND_POSE_FUSION, then this is selecting HandsGestures
                    # I think this is pose number from BodyPoses3D if CLUSTER_TYPE = SORT_TYPE == "body3D"
    START_CLUSTER = 0
    SUBSELECT_ON_CLASS_ID = 0 # set to 0 to disable. Number will filter class_id

###########################################################
################## HEFT KEYWORD SETTINGS ##################
###########################################################




elif CURRENT_MODE == 'heft_torso_keywords':

    '''
    SORT_TYPE options: "planar_hands", "128d", "obj_bbox", "object_fusion"
    object_fusion is only for ArmsPoses3D_ObjectFusion cluster type. It combines:
        pitch, yaw, roll, and bbox for all 9 object positions.
    '''

    # main switches
    INSTALLATION_VIDEO = True # if false, it will do the animation TSP sort
    HAND_POSE_GESTURE_FUSION = False # this triggers cluster on hand pose/gesture, and sort on object fusion features. Used for phone/money facing forward
    DO_SMALL_CLUSTER_FUSION_BUCKET = False # if MULTIPOLICY is True, this controls whether clusters below the CLUSTER_MIN_HSV_OBJ threshold get put into a small cluster fusion bucket, or just skipped for fusion entirely. If False, they get skipped for fusion and go to the end of the sort. If True, they get put into a small cluster fusion bucket that gets sorted after the main fusion buckets, but before the non-fusion clusters.
    ONLY_USE_GOOD_IMAGES = False # only use images where Exclude.is_good = True. These are images that have been through manual sorting, but the cluster is huuuge.
    HSV_SOURCE_MODE = "background" # "background" or "object" or "both"
    FULL_BODY = True # FULL_BODY_SWITCH
    if FULL_BODY: 
        matrix_family = "BodyPoses3D" 
        MULTIPLIER_PADDING = MULTIPLIER_PADDING+.5 # if body, add to the padding
        INCLUDE_LEG_POSE_FEATURES = False # override for body to turn this off
    else: 
        matrix_family = "ArmsPoses3D"

    # turning off face pair testing, as it was misbehaving
    TRUST_FACE_PAIR_CACHE = False # if True it will accept what is in the DB. it was acting funny, so turning off
    SKIP_FACE_PAIR_TESTING = True  # set True to skip face pair testing entirely (use with caution, may lead to poor sorting results)

    FUSION_PAIR_DICT_NAME = "FUSION_PAIR_DICT_DETECTIONS_THEGYM"

    # # cludgy hack to get dynamic cropping for testing mar 2026    
    AUTO_EDGE_CROP = True
    if AUTO_EDGE_CROP:
        EXPAND = True
        # FULL_BODY = True # haxxor TK

    # set to 0 to disable obj helper segment query stuff. this is also for object_fusion
    class_id = 0  # TEST: match exported ArmsPoses3D_67.csv
    # SORT_TYPE = "obj_bbox"
    # SORT_TYPE = "object_fusion"

    # current arms sort
    # CLUSTER_TYPE = "ArmsPoses3D"
    # SORT_TYPE = "planar_hands"
    # USE_HSV = True

    # current obj sort
    CLUSTER_TYPE = f"{matrix_family}_ObjectFusion"  # TEST: new Arms/ObjectFusion mode
    SORT_TYPE = "object_fusion" # for ArmsPoses3D_ObjectFusion keep SORT_TYPE as object_fusion
    SORT_TYPE_NONEOBJECT = "object_fusion" # sort used when pose_no is in OBJECT_NONE_CLUSTERS
    USE_HSV = False
    # Use a single-topic filter for the active topic run; bump TOPIC_NO to [45] for a different topic.
    IS_ONE_TOPIC = True
    TOPIC_NO = [0]
    # MULTIPOLICY = False # MULTIPOLICY conflicts with GENERATE_FUSION_PAIRS 

    if HAND_POSE_GESTURE_FUSION:
        # SELECT ON HAND LOCATION + OBJECT SIGNATURE
        # will cycle through the entire FUSION_PAIR_DICT and all the signature keys
        CLUSTER_TYPE = "planar_hands_ObjectFusion"
        OBJECT_SIG = 258 # this is not connected to anything
        # image_edge_multiplier = [1.3,1.85,2.4,1.85] # tighter square crop for paris photo videos < Oct 29 FINAL VERSION NOV 2024 DO NOT CHANGE
        image_edge_multiplier = [1.6,2.35,2.9,2.35] #18 using as default for money/phones for testing
        USE_PAINTED = False
        INPAINT= True
        INPAINT_COLOR = "white" # "white" or "black" or None (none means generative inpainting with size limits)
        # when doing IS_HAND_POSE_FUSION code currently only supports one topic at a time
        IS_ONE_TOPIC = True
        TOPIC_NO = [63] # I'm not sure this matters

        # to make HSV sort work with hand pose gesture, you need 
        # USE_HSV = True
        # and to have class_id = 0
        # that will force it to look for pose/gesture pairs in this MANUALLY created matrix:
        # /utilities/data/heft_clusters_ArmsPoses3D_768/ArmsPoses3D_all.csv
        # this matrix is a WILD guess, picking the biggest pairs across each signature. it will likely produce some noise
        class_id = 0 # I'm not sure that this has any role other than to trigger the HSV matrix
        MULTIPOLICY = True # hopefully will split on HSV


    # CLUSTER_TYPE = "object_fusion"
    # CLUSTER_TYPE = "ArmsPoses3D" # this triggers meta body poses 3D
    # CLUSTER_TYPE = "object_fusion"
    cl = ToolsClustering(SORT_TYPE, VERBOSE=VERBOSE)


    class_token = ID_SEGMENT_DICT.get(class_id, None)
    ssd = ID_SSD_DICT.get(class_id, None)
    if class_id in ID_FOLDER_DICT: folder_token = ID_FOLDER_DICT[class_id]
    else: folder_token = class_token 

    # SegmentTable_name = 'SegmentOct20'
    SegmentTable_name = 'SegmentBig_isface'
    if class_token and "fusion" not in (CLUSTER_TYPE+SORT_TYPE).lower():
        OBJ_DONT_SUBSELECT = False # False means SQL select for OBJ. Set to True by default
        SegmentHelper_name = f'SegmentHelperObject_{class_token}' # TK revisit this for prodution run
        SegmentFolder = f"/Volumes/{ssd}/segment_images_{folder_token}"
        if MODE == 0:
            CSV_FOLDER = os.path.join(CSV_FOLDER, f"{class_token}_{class_id}")
    else:
        # doesn't use class_token helper/select
        SegmentHelper_name = SegmentHelper_name # TK revisit this for prodution run
        SegmentFolder = None
    if io.IS_TENCH or io.IS_MICHELLE:
        SegmentFolder = io.ROOT
        CSV_FOLDER = "/Users/tenchc/Documents/GitHub/taking_stock_production/body3D_segmentbig_useall256_CSVs_test"
        print(f'CSV FOLDER IS {CSV_FOLDER}')
        print("IO ROOT", io.ROOT)
        print("SEGMENT FOLDER", SegmentFolder)
    # META = True
    USE_HEAD_POSE = True
    IS_HAND_POSE_FUSION = True # do we use fusion clusters
    CHOP_FIRST = True # does a first pass chop before whatever sort happens - this is default now

    OBJECT_NONE_CLUSTERS = [1] # if MULTIPOLICY these get HSV BG, else these don't run in fusion. 
    # to turn off all object nones use SKIP_OBJECT_NONE_CLUSTERS 
    # MULTIPOLICY = True # controls whether it does multi-bucket fusion policy based on cluster size for HSV, clusters, and metabodyposes3D
    MULTIPOLICY = True # controls whether it does multi-bucket fusion policy based on cluster size for HSV, clusters, and metabodyposes3D

    CLUSTER_MIN_HSV_FACEANGLE = CLUSTER_MIN_HSV_BG = 1000
    CLUSTER_MIN_HSV_OBJ = 1000 # 1000 triggers hsv for hand-gestures. generally, set this low when you are trying to force obj HSV om clusters
    OBJ_CLUSTER_COLUMN_MIN_FOR_FUSION_SORT = 1000 # for DO_SMALL_CLUSTER_FUSION_BUCKET
    FORCE_TOPIC_FIT_SCORE = True # adds topic score to csvs at the very end of linear sort

    if INSTALLATION_VIDEO:
        ONE_SHOT = True # take all files, based off the very first sort order. (turn on for testing/speed)
        TSP_SORT = False
        CHOP_ITTER_TSP_SORT = False
        KNN_LARGE_CLUSTERS = True
        if "ObjectFusion" in CLUSTER_TYPE:
            print(f"in first condition for INSTALLATION_VIDEO: {CLUSTER_TYPE}")
            # For production, GENERATE_FUSION_PAIRS = False
            # for determining the set of pair, set to True
            GENERATE_FUSION_PAIRS = True 

            # use this to turn on multiplier CSV creation/augmentation
            FORCE_CANONICAL_MULT_CREATION = True # GENERATE_FUSION_PAIRS = False disables canonical creation. this turns it back on. 
            RECALCULATE_CANONICALS = False # When this is True, and FORCE_CANONICAL_MULT_CREATION is true it ignores existing canonicals and recalcs and overwrites them
            USE_BIIIIIG_FULL_BODY_MULTIPLIER = False # this is an override to force consistent very large expansions for making prints. it conflicts with FORCE_CANONICAL_MULT_CREATION
            # BIIIIIG_FULL_BODY_MULTIPLIER = [8, 11, 14, 11] # for mural prints
            BIIIIIG_FULL_BODY_MULTIPLIER = [4, 6, 12, 6] # for life-sized prints

            # # temp hack for T45 Nature
            # USE_POSE_CROP_DICT = True # override canonical multipliers for production
            # DO_ENRICH_IMAGE_METAS = False # don't bother getting topics/detections because it isn't used.
            # ONLY_SAVE_CACHE = False # if False in MODE=1 it will save images to each folder

            # OBJECT_NONE_CLUSTERS = [] # sneaky HACK to force non multi to run P1
            # MULTIPOLICY = False # MULTIPOLICY conflicts with GENERATE_FUSION_PAIRS 
            # META = True
            # ONE_SHOT = True # use this to override during testing
        else:
            print(f"in second condition for INSTALLATION_VIDEO: {CLUSTER_TYPE}")

            # either you use a FUSION_PAIR_DICT or GENERATE_FUSION_PAIRS. 
            GENERATE_FUSION_PAIRS = False # if true it will query based on MIN_VIDEO_FUSION_COUNT and create pairs
                                            # if false, it will grab the list of pair lists below from CONSTANTS
            AUTO_EDGE_CROP = False # override for production, will call in POSE_CROP_DICT
            USE_POSE_CROP_DICT = True # override canonical multipliers for production
            # turning all three off to do old style non-tsp itter-sort    
            TSP_SORT = False
            CHOP_ITTER_TSP_SORT = False
            ONE_SHOT = False # take all files, based off the very first sort order.

    else:
        # this is for short animation production, set crop sizes 1:1 or 9:16/16:9
        GENERATE_FUSION_PAIRS = False # if true it will query based on MIN_VIDEO_FUSION_COUNT and create pairs
        MULTIPOLICY = True # MULTIPOLICY conflicts with GENERATE_FUSION_PAIRS 
        AUTO_EDGE_CROP = False # override for production, will call in POSE_CROP_DICT
        USE_POSE_CROP_DICT = True # override canonical multipliers for production
        EXPAND = False # if USE_POSE_CROP_DICT, then no expansion
        # turning all three off to do old style non-tsp itter-sort    
        TSP_SORT = False
        CHOP_ITTER_TSP_SORT = False
        ONE_SHOT = False # take all files, based off the very first sort order.
        ONLY_SAVE_CACHE = False # if False in MODE=1 it will save images to each folder
        DO_ENRICH_IMAGE_METAS = False # don't bother getting topics/detections because it isn't used.

    if DO_SMALL_CLUSTER_FUSION_BUCKET:
        # set above, going to override fusion pairs, MULTIPOLICY and set keep clusters
        GENERATE_FUSION_PAIRS = False # 
        MULTIPOLICY = True # 
        OBJ_CLUSTER_COLUMN_MIN_FOR_FUSION_SORT = 13000 # override defaults to grab as much as we can
        # after you do a bulk run of all suitable clusters, put the ones you want in this list, and it will only run those. 
        # but once you have them finalized, move them to the constants file
        OBJECT_KEEP_CLUSTERS = [21, 2883, 2996, 3096, 3131, 3150, 321, 3234, 3252, 3276, 3408, 3546, 3634, 3682]
        OBJECT_KEEP_CLUSTERS = [2230]
        # use an empty list for the first run, to test everything
        # OBJECT_KEEP_CLUSTERS = []
    if GENERATE_FUSION_PAIRS:
        # this is an override for development purposes. will only make CSVs from these clusters:
        # OBJECT_KEEP_CLUSTERS = [25,2341,1685,734,727,2263,586,28,733,258,960,84,2230,728,783,964,1660,2630,3052,3269]
        if bool(OBJECT_KEEP_CLUSTERS):
            # how to skip objects (columns!)
            SKIP_OBJECT_NONE_CLUSTERS = [i for i in range(4000) if i not in OBJECT_KEEP_CLUSTERS] # skip these and go to 18
    else:
        USE_FUSION_PAIR_DICT = True # if True, it will use the FUSION_PAIR_DICT_NAME above
    if USE_HSV == True:
        N_HSV = 23 # 0-22 metaclusters of 96 HSV clusters
    else:
        N_HSV = 0 # don't do HSV clusters

    PURGING_DUPES = False # skips build/save, just compares dupes

    ###### IMPORTANT ######
    # this is the switch that controls the CSV output count
    # this is a target goal/cutoff. set to 1M or something to get everythin. 
    # FORCE_TARGET_COUNT = 90 # default for GIF version
    # FORCE_TARGET_COUNT = 200 # this controls TSP sort target output count. The dynamic IQR head angle filter uses this to scale the amount of filtering.
    FORCE_TARGET_COUNT = None # turn off limits on CSV output count!
    ###### IMPORTANT ######

    TSP_NOLIMITS = False # if True, it will not apply the FORCE_TARGET_COUNT cutoff to the TSP sort, which means it will sort on all files. If False, it will apply the cutoff, which means it will only sort on the top FORCE_TARGET_COUNT files. This is for testing whether the TSP sort is working on all files or just the top ones.
    # if TESTING: IS_HAND_POSE_FUSION = GENERATE_FUSION_PAIRS = False

    # get cutoff for this class_id from constants dict
    cutoff = ID_CUTOFF_DICT.get(class_id, None)

    if not USE_HSV:
        if cutoff is not None:
            # this is for testing all cluster-poses for a class_id
            MIN_VIDEO_FUSION_COUNT = cutoff # this is the cut off for the CSV fusion pairs
            MIN_CYCLE_COUNT = max(int(cutoff/2), FORCE_TARGET_COUNT) # this is the cut off for the SQL query results
        else:
            # # TEMP HACK for stills, to force small clusters to run
            # # for fusion clusters that don't run on class_id, just take the MAX_ROWS_PER_OUTPUT_CSV
            # MIN_VIDEO_FUSION_COUNT = 10 # this is the cut off for the CSV fusion pairs
            # MIN_CYCLE_COUNT = 10 # at least 100 in the cluster 

            # for fusion clusters that don't run on class_id, just take the MAX_ROWS_PER_OUTPUT_CSV
            MIN_VIDEO_FUSION_COUNT = 100 # this is the cut off for the CSV fusion pairs
            MIN_CYCLE_COUNT = 64 # at least 100 in the cluster 
    elif PURGING_DUPES:
        MIN_VIDEO_FUSION_COUNT = 100
        MIN_CYCLE_COUNT = 200
        USE_HEAD_POSE = False
        ONE_SHOT = True
        TSP_SORT = CHOP_ITTER_TSP_SORT = False
    else:
        # smaller numbers when using HSV clusters
        MIN_VIDEO_FUSION_COUNT = 200 # this is the cut off for the CSV fusion pairs
        if not INSTALLATION_VIDEO: MIN_CYCLE_COUNT = 80 # creating a low cutoff when doing the targetting looping videos (when fully excluded, this count can be quite low and still viable)
        elif TSP_SORT: MIN_CYCLE_COUNT = FORCE_TARGET_COUNT
        else: MIN_CYCLE_COUNT = 150 # this is the cut off for the SQL query results
    print(f"MIN_VIDEO_FUSION_COUNT {MIN_VIDEO_FUSION_COUNT}, MIN_CYCLE_COUNT {MIN_CYCLE_COUNT}, FORCE_TARGET_COUNT {FORCE_TARGET_COUNT}")


    # HAAAAAAACK
    # SegmentHelper_name = 'SegmentHelperObject_67_phone'
    # SegmentHelper_name = "SegmentHelperObject_82_money"
    # SegmentFolder = "/Volumes/SSD4_Green/segment_images_detected_63_67"
    # SegmentFolder = "/Volumes/LaCie/segment_images_82_money_cards"
    # SegmentFolder = "/Volumes/LaCie/segment_images_96_bitcoin"
    # MIN_CYCLE_COUNT = 200
    # USE_HSV = True

    # HAAAAACK
    # MIN_CYCLE_COUNT = 60
    # this control whether sorting by topics
    # IS_TOPICS = True # if using Clusters only, must set this to False
    # JUMP_SHOT = True # jump to random file if can't find a run (I don't think this applies to planar?)
    USE_ALL = True # do this for HEFT bc it turns off face xyz and mouthgap filters && if SORT_TYPE == "planar_hands" forces ONE_SHOT

    USE_PAINTED = True
    INPAINT= True
    INPAINT_COLOR = "white" # "white" or "black" or None (none means generative inpainting with size limits)

    # when doing IS_HAND_POSE_FUSION code currently only supports one topic at a time
    IS_ONE_TOPIC = True
    N_TOPICS = 100 # turns topic into keyword

    # XYZ_FILTER_OCT2025_HEFT_KEYWORDS = " AND s.face_x > -33 AND s.face_x < -27 AND s.face_y > -2 AND s.face_y < 2 AND s.face_z > -2 AND s.face_z < 2"
    # XYZ_FILTER_OCT2025_HEFT_KEYWORDS = " AND s.face_x IS NOT NULL "
    # this gets added in the sql select function, based on whether cluster in in the XYZ_FILTER_LIST_10DEGREES list
    # XYZ_FILTER_10DEGREES = " AND s.face_x > -45 AND s.face_x < -5 AND s.face_y > -15 AND s.face_y < 15 AND s.face_z > -15 AND s.face_z < 15"
    XYZ_FILTER_10DEGREES = " "
    
    # generate the CSV files with /query_all_fusion_clusters.py

    if "usion" in CLUSTER_TYPE:
        TOPIC_NO = [class_id]
    else:
        TOPIC_NO = [class_id] if class_token else [0] # if doing an affect topic fusion, this is the wrapper topic, OR keyword. add .01, .1 etc for sub selects from KEYWORD_DICT
    OBJ_KEYWORD_CUTOFF = 160 # if below this number it is treated as an object_id and not a keyword with AND/NOT
    
    # this needs to be integrated into the search for each cluster, but doing here for the moment when doing single topic/cluster testing
    # this is CLUSTER_TYPE
    KEYWORD_OBJECT = KEYWORD_ORIENTATION = None
    KEYWORD_EXCLUDE = False
    cluster_map_key = CLUSTER_MAP.get(CLUSTER_TYPE, (None, None))[0]
    OBJ_ORIENTATION_VALS = OBJ_ORIENTATION_DICT.get(TOPIC_NO[0],None)
    if OBJ_ORIENTATION_VALS is not None:
        CLUSTER_ORIENTATION_VALS = OBJ_ORIENTATION_VALS.get(FOCUS_CLUSTER_DICT[cluster_map_key].get(math.floor(TOPIC_NO[0]), None)[0]) 
        if CLUSTER_ORIENTATION_VALS is not None:
            KEYWORD_OBJECT, KEYWORD_ORIENTATION = CLUSTER_ORIENTATION_VALS
        

    ARMS_CLUSTER_DIM = 768
    OBJECT_CLUSTER_DIM = None

    if CLUSTER_TYPE == "object_fusion":
        folder = "objectfusion_object_hsv"
    elif CLUSTER_TYPE in ["ArmsPoses3D_ObjectFusion", "BodyPoses3D_ObjectFusion"]:
        folder, OBJECT_CLUSTER_DIM = resolve_arms_object_fusion_folder(
            os.path.join(os.getcwd(), "utilities", "data"),
            ARMS_CLUSTER_DIM,
            expected_mode="ObjectSignatures",
            expected_cluster_type=CLUSTER_TYPE,
        )
    elif META: folder = "heft_keyword_fusion_clusters_hsv_meta"
    else: folder = f"heft_clusters_{matrix_family}_768/"

    FUSION_FOLDER = os.path.join("utilities/data/", folder)
    # CSV_FOLDER = os.path.join("/Users/michaelmandiberg/Documents/projects-active/facemap_production/heft_keyword_fusion_clusters/", folder)

    # initializing default square crop
    # if this is defined, then it will not call min_max_body_landmarks_for_crop
    # image_edge_multiplier = [1.3,1.85,2.4,1.85] # tighter square crop for paris photo videos < Oct 29 FINAL VERSION NOV 2024 DO NOT CHANGE
    # image_edge_multiplier = [1.3,2,2.9,2] # portrait crop for paris photo images < Aug 30
    # image_edge_multiplier = [1.5,2,4.5,2]

else:
    print("unknown mode, exiting")
    pass
    # SORT_TYPE ="planar"
    # SORT_TYPE = "planar_body"
    # SORT_TYPE = "fingertips_positions"
    USE_AFFECT_GROUPS = False

# set POSE_CROP_DICT
if USE_POSE_CROP_DICT: # I'm not sure if it needs this conditional
    if FULL_BODY:
        POSE_CROP_DICT = ALL_POSE_CROP_DICTS.get("FULL_BODY")
    else:
        POSE_CROP_DICT = ALL_POSE_CROP_DICTS.get("ARMS_3D")


print(f"doing {CURRENT_MODE}: CLUSTER_TYPE {CLUSTER_TYPE}, SORT_TYPE {SORT_TYPE}, IS_HAND_POSE_FUSION {IS_HAND_POSE_FUSION}, GENERATE_FUSION_PAIRS {GENERATE_FUSION_PAIRS}, MIN_VIDEO_FUSION_COUNT {MIN_VIDEO_FUSION_COUNT}, IS_TOPICS {IS_TOPICS}, IS_ONE_TOPIC {IS_ONE_TOPIC}, TOPIC_NO {TOPIC_NO}, USE_AFFECT_GROUPS {USE_AFFECT_GROUPS}, CHOP_FIRST {CHOP_FIRST}, ONE_SHOT {ONE_SHOT}, TSP_SORT {TSP_SORT}, CHOP_ITTER_TSP_SORT {CHOP_ITTER_TSP_SORT},  USE_FUSION_PAIR_DICT {USE_FUSION_PAIR_DICT}, FUSION_PAIR_DICT_NAME {FUSION_PAIR_DICT_NAME}, USE_HSV {USE_HSV}, N_HSV {N_HSV}, USE_HEAD_POSE {USE_HEAD_POSE}, FULL_BODY {FULL_BODY}, EXPAND {EXPAND}, INPAINT_COLOR {INPAINT_COLOR}, AUTO_EDGE_CROP {AUTO_EDGE_CROP}, image_edge_multiplier {image_edge_multiplier}, USE_POSE_CROP_DICT {USE_POSE_CROP_DICT}, len POSE_CROP_DICT {len(POSE_CROP_DICT) if POSE_CROP_DICT else None}")

if USE_AFFECT_GROUPS:
    # groupings of affect topics
    NEG_TOPICS = [0,1,3,5,8,9,13]
    POS_TOPICS = [4,6,7,10,11,12]
    NEUTRAL_TOPICS = [16]
    AFFECT_GROUPS_LISTS = [NEG_TOPICS, POS_TOPICS, NEUTRAL_TOPICS]

IS_SEGONLY= True # This is for when you only have the segment table. RW SQL query



VISIBLE_HAND_LEFT = False
VISIBLE_HAND_RIGHT = False
USE_NOSEBRIDGE = True 

# this is for selecting, set dynamically based on CLUSTER_TYPE set above
if CLUSTER_TYPE == "object_fusion":
    CLUSTER1 = "ObjectFusion"
    CLUSTER2 = None

elif IS_HAND_POSE_FUSION:
    CLUSTER1, CLUSTER2 = CLUSTER_MAP.get(CLUSTER_TYPE, (None, None))

else:
    if CLUSTER_TYPE == "ArmsPoses3D":
        if META:
            # if fusion, select on ArmsPoses3D and gesture, sort on hands positions
            # SORT_TYPE = "planar_hands"
            CLUSTER1 = "MetaBodyPoses3D"
        else:
            CLUSTER1 = "ArmsPoses3D"
    else:
        # choose the cluster type manually here
        # CLUSTER1 = "BodyPoses" # usually this one
        CLUSTER1 = "BodyPoses3D" # 
        # CLUSTER1 = "HandsPositions" # 2d hands
        # CLUSTER1 = "HandsGestures"
        # CLUSTER1 = "Clusters" # manual override for 128d
    CLUSTER2 = None
print(f"CLUSTER_TYPE {CLUSTER_TYPE}, CLUSTER1 {CLUSTER1}, CLUSTER2 {CLUSTER2}")
DROP_LOW_VIS = False

# body3D/ArmsPoses3D only: BodyPoses3D cluster_ids whose sort vector gets hand position + hand gesture (world) landmarks.
# All other clusters get zeros in those slots, so vector length is the same for every cluster.
# Set to [] to disable and leave the body vector untouched.

if FULL_BODY:
    # ADD_ARM_POSITION_AND_GESTURE = None
    # ADD_ARM_POSITION_AND_GESTURE = [[718,1], [70, 1], [708, 15], [678, 15],]
    ADD_ARM_POSITION_AND_GESTURE = [25, 40, 48, 68, 70, 71, 79, 87, 93, 109, 111, 112, 122, 133, 156, 158, 177, 184, 220, 256, 266, 287, 294, 299, 301, 308, 317, 361, 386, 398, 408, 431, 438, 442, 460, 462, 466, 495, 502, 508, 530, 533, 537, 549, 551, 552, 557, 559, 580, 581, 584, 585, 601, 620, 623, 628, 642, 645, 646, 654, 655, 658, 660, 663, 678, 685, 708, 717, 718, 731, 734, 737, 741, 742, 754]
else:
    # arms
    ADD_ARM_POSITION_AND_GESTURE = [7, 35, 42, 47, 50, 65, 69, 83, 100, 105, 121, 129, 133, 136, 140, 164, 167, 173, 174, 221, 227, 232, 263, 272, 285, 290, 298, 299, 303, 307, 319, 330, 335, 336, 384, 390, 402, 416, 423, 436, 468, 490, 498, 510, 523, 537, 542, 566, 573, 581, 592, 593, 660, 678, 720, 749, 752, 764, 84,]

# True drops images with no hand landmarks (both hands empty) from arm clusters; False keeps them zero-filled
DROP_IMAGES_WITHOUT_HANDS = True

# Total influence of each feature group in the arm-cluster KMeans partition.
# Each group is standardized, then scaled by weight/sqrt(n_dims) so group size doesn't skew the balance.
PARTITION_GROUP_WEIGHTS = {"head_pose": 1.0, "hand_presence": 1.0, "hand_position": 1.0, "hand_depth": 1.5, "hand_gesture": 2.5}

# cut the kids
NO_KIDS = True
ONLY_KIDS = False

# in/out paint constants
INPAINT_MAX_SHOULDERS = {"top":.4,"right":.15,"bottom":.2,"left":.15}
# if INPAINT_COLOR: INPAINT_MAX_SHOULDERS = INPAINT_MAX = {"top":3.4,"right":3.4,"bottom":3.075,"left":3.4}
if INPAINT_COLOR: INPAINT_MAX_SHOULDERS = INPAINT_MAX = {"top":10,"right":10,"bottom":10,"left":10}
else: INPAINT_MAX = {"top":.4,"right":.4,"bottom":.075,"left":.4}
OUTPAINT_MAX = {"top":.7,"right":.7,"bottom":.2,"left":.7}
BLUR_THRESH_MAX={"top":50,"right":100,"bottom":10,"left":100}
BLUR_THRESH_MIN={"top":0,"right":20,"bottom":10,"left":20}
BLUR_RADIUS = 1  ##computationally more expensive
BLUR_RADIUS = io.oddify(BLUR_RADIUS)
MASK_OFFSET = [50,50,50,50]
if OUTPAINT: from outpainting_modular import outpaint, image_resize

# Manual control over HSV. Only affects initial segment filtering. Currently turned off. 
HSV_CONTROL = False # defining so it doesn't break below, if commented out
# This tells it to pull luminosity. Comment out if not using
if HSV_CONTROL: HSV_BOUNDS = {"LUM_MIN": 0, "LUM_MAX": 40, "SAT_MIN": 0, "SAT_MAX": 1000, "HUE_MIN": 0, "HUE_MAX": 360}
else: HSV_BOUNDS = {"LUM_MIN": 0, "LUM_MAX": 100, "SAT_MIN": 0, "SAT_MAX": 1000, "HUE_MIN": 0, "HUE_MAX": 360}
HSV_BOUNDS["d128_WEIGHT"] = 1
HSV_BOUNDS["HSV_WEIGHT"] = 1
HSV_BOUNDS["LUM_WEIGHT"] = 1
# converts everything to a 0-1 scale
HSV_NORMS = {"LUM": .01, "SAT": 1,  "HUE": 0.002777777778, "VAL": 1}


# process stuff
CALIBRATING = False
SAVE_IMG_PROCESS = False
# this controls whether it is using the linear or angle process
IS_ANGLE_SORT = False


# gets focus cluster list from the FOCUS_CLUSTER_DICT via CLUSTER1 and TOPIC_NO (which is a list of one keyword)
# skip for CURRENT_MODE == 'heft_torso_keywords'
if TOPIC_NO is not None and IS_ONE_TOPIC and (IS_HAND_POSE_FUSION or USE_FUSION_PAIR_DICT) and not PURGING_DUPES and CURRENT_MODE != 'heft_torso_keywords':
    print("setting FOCUS_CLUSTER_HACK_LIST for TOPIC_NO", TOPIC_NO, "with CLUSTER1", CLUSTER1)
    # FOCUS_CLUSTER_HACK_LIST = FOCUS_CLUSTER_DICT.get(CLUSTER1, {}).get(int(math.floor(TOPIC_NO[0])), None)
    FOCUS_CLUSTER_HACK_DICT = FOCUS_CLUSTER_DICT.get(CLUSTER1, {})
    if FOCUS_CLUSTER_HACK_DICT is not None:
        FOCUS_CLUSTER_HACK_LIST = FOCUS_CLUSTER_HACK_DICT.get(int(math.floor(TOPIC_NO[0])), None)
    
    # development override
    if bool(TEMP_FOCUS_CLUSTER_HACK_LIST):
        print("WARNING: FOCUS_CLUSTER_HACK_DICT is None, using TEMP_FOCUS_CLUSTER_HACK_LIST")
        FOCUS_CLUSTER_HACK_LIST = TEMP_FOCUS_CLUSTER_HACK_LIST


DRAW_TEST_LMS = False # this is for testing the landmarks

#TK not sure, but leaving as is
if SORT_TYPE == "planar_hands" and USE_ALL: ONE_SHOT = True

NORMED_BODY_LMS = True

MOUTH_GAP = 0
# if planar_body set OBJ_CLS_ID for each object type
# 67 is phone, 63 is laptop, 26: 'handbag', 27: 'tie', 32: 'sports ball'
if "key" in CURRENT_MODE: 
    # try the old way
    OBJ_CLS_ID = OBJ_DICT.get(math.floor(TOPIC_NO[0]), 0)
    if OBJ_CLS_ID == 0 and str(TOPIC_NO[0]) in SegmentHelper_name:
        # assign directly from name
        OBJ_CLS_ID = math.floor(TOPIC_NO[0])
    elif OBJ_CLS_ID <= OBJ_KEYWORD_CUTOFF:
        print(f"ADVISORY: OBJ_CLS_ID {OBJ_CLS_ID} for TOPIC_NO {TOPIC_NO[0]} is below OBJ_KEYWORD_CUTOFF {OBJ_KEYWORD_CUTOFF}, assigning from TOPIC_NO")
        OBJ_CLS_ID = math.floor(TOPIC_NO[0])
else: OBJ_CLS_ID = 0

DO_OBJ_SORT = True
PHONE_BBOX_LIMITS = [0] # this is an attempt to control the BBOX placement. I don't think it is going to work, but with non-zero it will make a bigger selection. Fix this hack TK. 
if "obj_bbox" in [SORT_TYPE, CLUSTER_TYPE] and OBJ_CLS_ID == 0 and "fusion" not in (SORT_TYPE+CLUSTER_TYPE).lower():
    print(f"WARNING: OBJ_CLS_ID is 0 for obj_bbox SORT_TYPE/CLUSTER_TYPE {SORT_TYPE}/{CLUSTER_TYPE}, quitting")
    sys.exit()

if USE_FUSION_PAIR_DICT:
    #set the actual dict from the name
    FUSION_PAIR_DICT = ALL_FUSION_PAIRS_DICTS[FUSION_PAIR_DICT_NAME]

if not GENERATE_FUSION_PAIRS:
    FUSION_PAIRS = FUSION_PAIRS_LEGACY_LIST
    print("FUSION_PAIRS", FUSION_PAIRS)
METAS_FILE = "metas.csv"
INSTALLATION_METAS_FILE = "installation.csv"
NUMBER_OF_PROCESSES = io.NUMBER_OF_PROCESSES

# if IS_SSD:
#     io.ROOT = io.ROOT_PROD 
# else:
#     io.ROOT = io.ROOT36

########################## BEGIN SQL CONSTRUCTION ##############################

# Object signature collapse mapping globals — populated inside main() per topic run.
# selectSQL reads these directly as module-level globals.
_collapse_discarded_set = set()          # pose_no values to skip entirely
_collapse_sources_map = {}               # source_cluster_id → target_cluster_id
_collapse_targets_to_sources = {}        # target_cluster_id → [source_cluster_ids]

if IS_SEGONLY is not True:
    print("production run. IS_SSD is", IS_SSD)

    # # # # # # # # # # # #
    # # for production  # #
    # # # # # # # # # # # #

    # SAVE_SEGMENT controls whether the result will be saved to the db as a new table
    SAVE_SEGMENT = False
    SELECT = "DISTINCT(i.image_id), i.site_name_id, i.contentUrl, i.imagename, i.description e.face_x, e.face_y, e.face_z, e.mouth_gap, e.face_landmarks, e.bbox, e.face_encodings68, i.site_image_id"

    # don't need keywords if SegmentTable
    # this is for MM segment table
    # FROM =f"Images i LEFT JOIN Encodings e ON i.image_id = e.image_id INNER JOIN {SegmentTable_name} seg ON i.site_image_id = seg.site_image_id"
    # WHERE = "e.is_face IS TRUE AND e.face_encodings IS NOT NULL AND e.bbox IS NOT NULL AND i.site_name_id = 8 AND i.age_id NOT IN (1,2,3,4)"

    # this is for gettytest3 table
    FROM ="Images i JOIN ImagesKeywords ik ON i.image_id = ik.image_id JOIN Keywords k on ik.keyword_id = k.keyword_id LEFT JOIN Encodings e ON i.image_id = e.image_id JOIN ImagesClusters ic ON i.image_id = ic.image_id"
    WHERE = "e.is_face IS TRUE AND e.bbox IS NOT NULL AND i.site_name_id = 1 AND k.keyword_text LIKE 'smil%'"
    LIMIT = LIMIT

##################MICHAEL#####################
elif IS_SEGONLY and io.platform == "darwin":

    SAVE_SEGMENT = False
    # no JOIN just Segment table

    FROM =f"{SegmentTable_name} s "
    dupe_table_pre  = "s"
    if "SegmentBig_" in SegmentTable_name:
         # handles segmentbig which doesn't have is_dupe_of?
        FROM += f" JOIN Encodings e ON s.image_id = e.image_id "
        dupe_table_pre = "e"

    SELECT = f"DISTINCT(s.image_id), s.site_name_id, s.contentUrl, s.imagename, s.description, s.face_x, s.face_y, s.face_z, s.mouth_gap, s.bbox, s.site_image_id, {dupe_table_pre}.pitch, {dupe_table_pre}.yaw, {dupe_table_pre}.roll"

    WHERE = f" {dupe_table_pre}.is_dupe_of IS NULL "
    # this is the standard segment topics/clusters query for June 2024
    if SegmentHelper_name is None:
        pass
    # if SegmentHelper_name == "SegmentHelper_sept2025_heft_keywords" and MODE == 5:
    #     # hacky thing to narrow the XYZ face space for heft keywords
    #     WHERE += XYZ_FILTER_OCT2025_HEFT_KEYWORDS
    elif PHONE_BBOX_LIMITS:
        pass
        # WHERE += " AND s.face_x > -50 "
    else:
        WHERE += " AND s.face_x > -33 AND s.face_x < -27 AND s.face_y > -2 AND s.face_y < 2 AND s.face_z > -2 AND s.face_z < 2"
        # OVERRIDE FOR TESTING
        # WHERE += " AND s.face_x > -27 AND s.face_x < 0 AND s.face_y > -5 AND s.face_y < 5 AND s.face_z > -5 AND s.face_z < 5"
    # HIGHER
    # WHERE = "s.site_name_id != 1 AND face_encodings68 IS NOT NULL AND face_x > -27 AND face_x < -23 AND face_y > -2 AND face_y < 2 AND face_z > -2 AND face_z < 2"

    if MOUTH_GAP: WHERE += f" AND mouth_gap > {MOUTH_GAP} "
    # WHERE += " AND s.age_id NOT IN (1,2,3,4) "
    # WHERE += " AND s.age_id > 4 "

    ## To add keywords to search
    # FROM += " JOIN ImagesKeywords ik ON s.image_id = ik.image_id JOIN Keywords k ON ik.keyword_id = k.keyword_id "
    # WHERE += " AND k.keyword_text LIKE 'shout%' "

    def add_topic_select():
        global FROM, WHERE, SELECT, WrapperTopicTable
        if N_TOPICS == 14: 
            ImagesTopics = "ImagesTopics_affect"
            WrapperTopicTable = "ImagesTopics" # use this to narrow down an interative search through the affect topic(s)
            topic_keyword_id = "topic_id"
        elif N_TOPICS == 64: 
            ImagesTopics = "ImagesTopics"
            WrapperTopicTable = None
            topic_keyword_id = "topic_id"
        elif N_TOPICS == 100:
            ImagesTopics = "ImagesKeywords"
            WrapperTopicTable = None
            topic_keyword_id = "keyword_id"
        FROM += f" JOIN {ImagesTopics} it ON s.image_id = it.image_id "
        if not N_TOPICS == 100:
            WHERE += " AND it.topic_score > .1"
            SELECT += ", it.topic_score" # add description here, after resegmenting

    if IS_HAND_POSE_FUSION:
        # handle META situation, where ArmsPoses3D needs to look for meta clusters
        if CLUSTER_TYPE in ["ArmsPoses3D", "ArmsPoses3D_ObjectFusion"] and META:
            # this is for META 
            cluster_table = f"ImagesBodyPoses3D"
            # ihp as ClustersMetaBodyPoses3D - selecting the meta clusters id below
            # join Segment to ImagesBodyPoses3D
            # join ImagesBodyPoses3D to ClustersMetaBodyPoses3D

            # FROM += f" JOIN ClustersMetaBodyPoses3D ihp ON s.image_id = ihp.image_id "    
            FROM += f" JOIN ImagesBodyPoses3D ihp ON s.image_id = ihp.image_id "
            FROM += f" JOIN ClustersMetaBodyPoses3D cmp ON ihp.cluster_id = cmp.cluster_id "
        else: 
            print("[setting junction] IS_HAND_POSE_FUSION normal")
            cluster_table = f"Images{CLUSTER1}"
            FROM += f" JOIN {cluster_table} ihp ON s.image_id = ihp.image_id "
        SELECT += ", ihp.cluster_dist "
        if CLUSTER2: FROM += f" JOIN Images{CLUSTER2} ih ON s.image_id = ih.image_id "
        # WHERE += " AND ihp.cluster_dist < 2.5" # isn't really working how I want it
        if IS_HAND_POSE_FUSION: add_topic_select()
    elif IS_ONE_CLUSTER and IS_ONE_TOPIC:
        print("[setting junction] if IS_ONE_CLUSTER and IS_ONE_TOPIC")
        FROM += f" JOIN Images{CLUSTER1} ic ON s.image_id = ic.image_id "
        add_topic_select()
        print(f"SELECTING ONE CLUSTER {CLUSTER_NO} AND ONE TOPIC {TOPIC_NO}. This is my WHERE: {WHERE}")
    else:
        # when doing 3D bodies
        if META:
            print("[setting junction] META")
            FROM += f" JOIN ImagesBodyPoses3D ihp ON s.image_id = ihp.image_id "
            FROM += f" JOIN ClustersMetaBodyPoses3D cmp ON ihp.cluster_id = cmp.cluster_id "
        elif IS_CLUSTER or IS_ONE_CLUSTER:
            print("[setting junction] if IS_CLUSTER or IS_ONE_CLUSTER")
            FROM += f" JOIN Images{CLUSTER1} ic ON s.image_id = ic.image_id "
        if IS_TOPICS or IS_ONE_TOPIC:
            add_topic_select()
            # TEMP OVERRIDE FOR FINGER POINT TESTING
        # if TOPIC_NO == [22]:
        #     CLUSTER1 = "Clusters"
        #     FROM += f" JOIN Images{CLUSTER1} ic ON s.image_id = ic.image_id "
        #     WHERE += " AND ic.cluster_id = 126"

    if SegmentHelper_name is not None:
        FROM += f" JOIN {SegmentHelper_name} sh ON s.image_id = sh.image_id "

    if VISIBLE_HAND_LEFT or VISIBLE_HAND_RIGHT:
        if SegmentTable_name == "SegmentBig_isface":
            # handles segmentbig which doesn't have is_dupe_of?
            this_seg = "e"
        else:
            this_seg = "s"
        if VISIBLE_HAND_LEFT and VISIBLE_HAND_RIGHT:
            WHERE += f" AND {this_seg}.is_bodyhand_left = 1 AND {this_seg}.is_bodyhand_right = 1 "
        elif VISIBLE_HAND_LEFT: 
            WHERE += f" AND {this_seg}.is_bodyhand_left = 1 AND {this_seg}.is_bodyhand_right = 0 "  
        elif VISIBLE_HAND_RIGHT: 
            WHERE += f" AND {this_seg}.is_bodyhand_right = 1 AND {this_seg}.is_bodyhand_left = 0 "
    if FULL_BODY:
        if "Encodings" not in FROM: FROM += f" JOIN Encodings e ON s.image_id = e.image_id "
        WHERE += " AND e.is_feet = 1 "
    if NO_KIDS:
        WHERE += " AND s.age_id NOT IN (1,2,3) "
    if ONLY_KIDS:
        WHERE += " AND s.age_id IN (1,2,3) "
    if HSV_BOUNDS:
        FROM += " JOIN ImagesBackground ibg ON s.image_id = ibg.image_id "
        # WHERE += " AND ibg.lum > .3"
        SELECT += ", ibg.lum, ibg.lum_bb, ibg.hue, ibg.hue_bb, ibg.sat, ibg.sat_bb, ibg.val, ibg.val_bb, ibg.lum_torso, ibg.lum_torso_bb " # add description here, after resegmenting
    if INCLUDE_LEG_POSE_FEATURES:
        # LEFT JOIN: not every image has a LocationHandsFeet row yet, and it must not filter the segment
        FROM += " LEFT JOIN LocationHandsFeet lhf ON s.image_id = lhf.image_id "
        SELECT += ", lhf.mid_hip_x, lhf.knee_left_x, lhf.knee_right_x, lhf.foot_left_x, lhf.foot_right_x, lhf.ankle_rel_y_left, lhf.ankle_rel_y_right, lhf.leg_extension_max, lhf.leg_extension_min, lhf.leg_asymmetry, lhf.visible_leg_count, lhf.foot_left_vis, lhf.foot_right_vis "
    ###
    if SUBSELECT_ON_CLASS_ID > 0:
        # HACKY TK FIX THIS LATER
        print(f"subselecting on class id {SUBSELECT_ON_CLASS_ID}")
        FROM += " JOIN Detections dsub ON s.image_id = dsub.image_id "
        WHERE += f" AND dsub.class_id = {SUBSELECT_ON_CLASS_ID} "
    if (OBJ_CLS_ID > 0 and not OBJ_DONT_SUBSELECT):
        # old way
        # FROM += " JOIN PhoneBbox pb ON s.image_id = pb.image_id "
        # # SELECT += ", pb.bbox_67, pb.conf_67, pb.bbox_63, pb.conf_63, pb.bbox_26, pb.conf_26, pb.bbox_27, pb.conf_27, pb.bbox_32, pb.conf_32 "
        # SELECT += ", pb.bbox_"+str(OBJ_CLS_ID)+"_norm, pb.conf_"+str(OBJ_CLS_ID)
        # WHERE += " AND pb.bbox_"+str(OBJ_CLS_ID)+"_norm IS NOT NULL "

        # new way with object keywords
        FROM += " JOIN Detections d ON s.image_id = d.image_id "
        SELECT += ", d.bbox_norm, d.obj_no, d.orientation, d.meta_cluster_id "
        WHERE += f" AND d.class_id = {OBJ_CLS_ID} "
        # for some reason I have to set OBJ_CLS_ID to 0 if I'm doing planar_body
        # but I want to store the value in OBJ_SUBSELECT to use in SQL
        #TK not sure if SORT or SELECT but I think it is moot bc planar_body is kind of deprecated
        if SORT_TYPE == "planar_body" and not DO_OBJ_SORT: OBJ_CLS_ID = 0
    if KEYWORD_OBJECT is not None:
        # this is for filtering by object keyword
        print(f"filtering by keyword object {KEYWORD_OBJECT} and orientation {KEYWORD_ORIENTATION}")
        # math floor to get rid of the decimal that is used to access dict values
        FROM += f" LEFT JOIN Images{int(math.floor(TOPIC_NO[0]))} ik_obj ON s.image_id = ik_obj.image_id "
        if KEYWORD_OBJECT == 999:
            # this is for testing, to return only unsorted images
            WHERE += f" AND ik_obj.object_id IS NULL "
        else:
            WHERE += f" AND ik_obj.object_id = {KEYWORD_OBJECT} "
            if KEYWORD_ORIENTATION is not None:
                WHERE += f" AND ik_obj.orientation = {KEYWORD_ORIENTATION} "
    if SORT_TYPE == "planar_body":
        # sort because selecting data to sort on, not for clustering
        WHERE += " AND s.mongo_body_landmarks = 1  " 
    LIMIT = LIMIT

############SATYAM##################
elif IS_SEGONLY and io.platform == "win32":

    SAVE_SEGMENT = False
    # no JOIN just Segment table
    SELECT = "DISTINCT(s.image_id), s.site_name_id, s.contentUrl, s.imagename, s.description, s.face_x, s.face_y, s.face_z, s.mouth_gap, s.bbox, s.site_image_id"
    # SELECT = "DISTINCT(s.image_id), s.site_name_id, s.contentUrl, s.imagename,s.face_x, s.face_y, s.face_z, s.mouth_gap, s.face_landmarks, s.bbox, s.face_encodings68, s.site_image_id, s.body_landmarks"

    FROM =f"{SegmentTable_name} s "

    # this is the standard segment topics/clusters query for April 2024
    # WHERE = " face_encodings68 IS NOT NULL AND face_x > -33 AND face_x < -27 AND face_y > -2 AND face_y < 2 AND face_z > -2 AND face_z < 2"
    WHERE = "  s.face_x > -33 AND s.face_x < -27 AND s.face_y > -2 AND s.face_y < 2 AND s.face_z > -2 AND s.face_z < 2"
    # HIGHER
    # WHERE = "s.site_name_id != 1 AND face_encodings68 IS NOT NULL AND face_x > -27 AND face_x < -23 AND face_y > -2 AND face_y < 2 AND face_z > -2 AND face_z < 2"

    # WHERE += " AND mouth_gap > 15 "
    # WHERE += " AND s.age_id NOT IN (1,2,3,4) "
    # WHERE += " AND s.age_id > 4 "

    ## To add keywords to search
    # FROM += " JOIN ImagesKeywords ik ON s.image_id = ik.image_id JOIN Keywords k ON ik.keyword_id = k.keyword_id "
    # WHERE += " AND k.keyword_text LIKE 'shout%' "

    if IS_CLUSTER or IS_ONE_CLUSTER:
        FROM += f" JOIN Images{CLUSTER1} ic ON s.image_id = ic.image_id "
    if IS_TOPICS or IS_ONE_TOPIC:
        FROM += " JOIN ImagesTopics it ON s.image_id = it.image_id "
        WHERE += " AND it.topic_score > .3"
        SELECT += ", it.topic_score" # add description here, after resegmenting
    # if NO_KIDS:
    #     WHERE += " AND s.age_id NOT IN (1,2,3) "
    if HSV_BOUNDS:
        FROM += " JOIN ImagesBackground ibg ON s.image_id = ibg.image_id "
        # WHERE += " AND ibg.lum > .3"
        WHERE +=" AND ibg.selfie_bbox IS NOT NULL "
        SELECT += ", ibg.lum, ibg.lum_bb, ibg.hue, ibg.hue_bb, ibg.sat, ibg.sat_bb, ibg.val, ibg.val_bb, ibg.lum_torso, ibg.lum_torso_bb, ibg.selfie_bbox " # add description here, after resegmenting
    if OBJ_CLS_ID:
        FROM += " JOIN PhoneBbox pb ON s.image_id = pb.image_id "
        SELECT += ", pb.bbox_67_norm, pb.conf_67, pb.bbox_63_norm, pb.conf_63, pb.bbox_26_norm, pb.conf_26, pb.bbox_27_norm, pb.conf_27, pb.bbox_32_norm, pb.conf_32 "
    if SORT_TYPE == "planar_body":
        # sort because selecting data to sort on, not for clustering
        WHERE += " AND s.mongo_body_landmarks = 1 "
    # # join to keywords
    # FROM += " JOIN ImagesKeywords ik ON s.image_id = ik.image_id JOIN Keywords k ON ik.keyword_id = k.keyword_id "
    # WHERE += " AND k.keyword_text LIKE 'surpris%' "

    # WHERE = "s.site_name_id != 1"
    LIMIT = LIMIT

    # TEMP TK TESTING
    # WHERE += " AND s.site_name_id = 8"

########################## END SQL CONSTRUCTION ##############################


if USE_ALL:
    # if USE_ALL is True, set "use_all": True
    motion["use_all"] = True
else:
    # this sets the range of face xyz narrower
    motion["forward_wider"] = True



# face_height_output is how large each face will be. default is 750
face_height_output = 1000

# face_height_output = 250

# define crop ratios, in relationship to nose
# units are ratio of faceheight
# top, right, bottom, left
# image_edge_multiplier = [1,1,1,1]
    # image_edge_multiplier = [1.4,2.6,1.9,2.6] # wider for hands (2023 finger point)
# image_edge_multiplier = [1.4,3.5,5.6,3.5] # yoga square crop for April 2025 videos < 
# sort.max_image_edge_multiplier is the maximum of the elements

UPSCALE_MODEL_PATH=os.path.join(os.getcwd(), "models", "FSRCNN_x4.pb")
# construct my own objects
cfg = {
    'motion': motion,
    'face_height_output': face_height_output,
    'image_edge_multiplier': image_edge_multiplier,
    'EXPAND': EXPAND,
    'ONE_SHOT': ONE_SHOT,
    'JUMP_SHOT': JUMP_SHOT,
    'HSV_CONTROL': HSV_BOUNDS,
    'VERBOSE': VERBOSE,
    'INPAINT': INPAINT,
    'SORT_TYPE': SORT_TYPE,
    'OBJ_CLS_ID': OBJ_CLS_ID,
    'UPSCALE_MODEL_PATH': UPSCALE_MODEL_PATH,
    'TSP_SORT': TSP_SORT,
    'USE_HEAD_POSE': USE_HEAD_POSE,
    'DO_HSV_KNN': DO_HSV_KNN,
    'FORCE_TARGET_COUNT': FORCE_TARGET_COUNT,
}
sort = SortPose(config=cfg)
sort.trust_face_pair_cache = TRUST_FACE_PAIR_CACHE
sort.skip_face_pair_testing = SKIP_FACE_PAIR_TESTING
sort.FULL_BODY_DEDUPE = FULL_BODY # dedupe uses resize-tolerant signals instead of selfie SSIM
if USE_BIIIIIG_FULL_BODY_MULTIPLIER: 
    print("MAKING PRINTS: USE_BIIIIIG_FULL_BODY_MULTIPLIER is True, setting image_edge_multiplier to [8, 11, 14, 11]")
    sort.image_edge_multiplier = BIIIIIG_FULL_BODY_MULTIPLIER  # HACK to reset the mult because CLUSTER_TYPE is not available to sortpose
if canonical_1x1_export_dims is not None:
    sort.canonical_1x1_export_dims = canonical_1x1_export_dims
# Keep EXPAND background fill consistent with INPAINT_COLOR.
if INPAINT_COLOR == "black":
    sort.BGCOLOR = [0, 0, 0]
elif INPAINT_COLOR == "white":
    sort.BGCOLOR = [255, 255, 255]

# # TEMP TK TESTING
# sort.MIND = .5
# sort.MAXD = .8
sort.MIND = sort.MIND*2
sort.MAXD = sort.MAXD*30
sort.ARM_HAND_BLOCKS = bool(ADD_ARM_POSITION_AND_GESTURE)

if USE_NOSEBRIDGE: sort.ORIGIN = 6

# CLUSTER1 is passed to sort. THIS SEEMS REDUNDANT!!!
# sort.set_subset_landmarks(CLUSTER1)

start_img_name = "median"
start_site_image_id = None



d = None
CURRENT_HSV_CYCLE_META = None

CACHE_WORKER_STATE = threading.local()
MODE0_TIMING_CALLBACK = None
MODE1_ASSEMBLY_TIMING_CALLBACK = None


def record_mode0_timing(stage, elapsed):
    if MODE0_TIMING_CALLBACK is not None:
        MODE0_TIMING_CALLBACK(stage, elapsed)


def record_mode1_assembly_timing(stage, elapsed):
    if MODE1_ASSEMBLY_TIMING_CALLBACK is not None:
        MODE1_ASSEMBLY_TIMING_CALLBACK(stage, elapsed)


def get_cache_worker_upscale_model():
    model = getattr(CACHE_WORKER_STATE, "upscale_model", None)
    if model is None:
        CACHE_WORKER_STATE.upscale_model = sort.set_upscale_model(UPSCALE_MODEL_PATH)
        model = CACHE_WORKER_STATE.upscale_model
    return model


# override io.db for testing mode
# db['name'] = "123test"

######################################################################################
######################################################################################
######################## CODE CHANGED FOR IS TENCH####################################
######################################################################################
######################################################################################

if not (io.IS_TENCH or io.IS_MICHELLE):
    if db['unix_socket']:
        # for MM's MAMP config
        engine = create_engine("mysql+pymysql://{user}:{pw}@/{db}?unix_socket={socket}".format(
            user=db['user'], pw=db['pass'], db=db['name'], socket=db['unix_socket']
        ), poolclass=NullPool)
    else:
        engine = create_engine("mysql+pymysql://{user}:{pw}@{host}/{db}"
                                    .format(host=db['host'], db=db['name'], user=db['user'], pw=db['pass']), poolclass=NullPool)
    # metadata = MetaData(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    Base = declarative_base()

    if (
        SORT_TYPE == "object_fusion"
        or "fusion" in SORT_TYPE
        or (CLUSTER_TYPE == "ArmsPoses3D_ObjectFusion" and SORT_TYPE == "obj_bbox")
    ):
        # Pass session to ToolsClustering instance for database access
        cl.session = session

    sort.set_face_pair_cache_engine(engine)

    mongo_client = pymongo.MongoClient(io.dbmongo['host'])
    mongo_db = mongo_client[io.dbmongo['name']]
    io.mongo_db = mongo_db


    # handle the table objects based on CLUSTER1
    if META:table_cluster_type = "BodyPoses3D"
    else:table_cluster_type = CLUSTER1
    ClustersTable_name = table_cluster_type
    ImagesClustersTable_name = "Images"+table_cluster_type
    MetaClustersTable_name = "Meta"+table_cluster_type
    ClustersMetaClustersTable_name = "Clusters"+MetaClustersTable_name

    print("ClustersTable_name: ",ClustersTable_name, " ImagesClustersTable_name: ",ImagesClustersTable_name, " MetaClustersTable_name: ",MetaClustersTable_name, " ClustersMetaClustersTable_name: ",ClustersMetaClustersTable_name)

    class Clusters(Base):
        # this doubles as MetaClusters
        __tablename__ = ClustersTable_name

        cluster_id = Column(Integer, primary_key=True, autoincrement=True)
        cluster_median = Column(BLOB)

    class ImagesClusters(Base):
        __tablename__ = ImagesClustersTable_name

        image_id = Column(Integer, ForeignKey(Images.image_id, ondelete="CASCADE"), primary_key=True)
        cluster_id = Column(Integer, ForeignKey(f'{ClustersTable_name}.cluster_id', ondelete="CASCADE"))
        cluster_dist = Column(Float)

    class MetaClusters(Base):
        __tablename__ = MetaClustersTable_name

        cluster_id = Column(Integer, primary_key=True, autoincrement=True)
        cluster_median = Column(BLOB)

    class ClustersMetaClusters(Base):
        __tablename__ = ClustersMetaClustersTable_name
        # cluster_id is pkey, and meta_cluster_id will appear multiple times for multiple clusters
        cluster_id = Column(Integer, ForeignKey(f'{ClustersTable_name}.cluster_id', ondelete="CASCADE"), primary_key=True)
        meta_cluster_id = Column(Integer, ForeignKey(f'{MetaClustersTable_name}.cluster_id', ondelete="CASCADE"))
        cluster_dist = Column(Float)


    # # handle the table objects based on CLUSTER1
    # if CLUSTER1 == "ArmsPoses3D": 
    #     ClustersTable_name = "MetaBodyPoses3D" # need to handle Meta cases, this is clumsy
    #     JunctionTable_name = "Clusters"
    # else:
    #     ClustersTable_name = CLUSTER1
    #     JunctionTable_name = "Images"
    # ImagesClustersTable_name = JunctionTable_name+ClustersTable_name
    # print("ClustersTable_name", ClustersTable_name, ImagesClustersTable_name)


    # class Clusters(Base):
    #     __tablename__ = ClustersTable_name

    #     cluster_id = Column(Integer, primary_key=True, autoincrement=True)
    #     cluster_median = Column(BLOB)

    # class ImagesClusters(Base):
    #     __tablename__ = ImagesClustersTable_name

    #     image_id = Column(Integer, ForeignKey(Images.image_id, ondelete="CASCADE"), primary_key=True)
    #     cluster_id = Column(Integer, ForeignKey(f'{ClustersTable_name}.cluster_id', ondelete="CASCADE"))

    class IsNotDupeOf(Base):
        __tablename__ = 'IsNotDupeOf'
        image_id_i = Column(Integer, ForeignKey('Images.image_id'), primary_key=True)
        image_id_j = Column(Integer, ForeignKey('Encodings.encoding_id'), primary_key=True)
        manual_check = Column(Boolean, default=False)

    class Exclude(Base):
        __tablename__ = 'Exclude'
        seg_image_id = Column(Integer, primary_key=True, autoincrement=True)
        image_id = Column(Integer, ForeignKey('Images.image_id'))
        c_id = Column(Integer)
        p_id = Column(Integer)
        looping_only = Column(Boolean)
        is_good = Column(Boolean)

    # not currently in use
    if IS_HAND_POSE_FUSION and CLUSTER2:
        ClustersTable_name_2 = CLUSTER2
        ImagesClustersTable_name_2 = "Images"+CLUSTER2

        class Clusters_2(Base):
            __tablename__ = ClustersTable_name_2

            cluster_id = Column(Integer, primary_key=True, autoincrement=True)
            cluster_median = Column(BLOB)

        class ImagesClusters_2(Base):
            __tablename__ = ImagesClustersTable_name_2

            image_id = Column(Integer, ForeignKey(Images.image_id, ondelete="CASCADE"), primary_key=True)
            cluster_id = Column(Integer, ForeignKey(f'{ClustersTable_name_2}.cluster_id', ondelete="CASCADE"))

    def prep_cluster_medians():
        # store the results in a dictionary where the key is the cluster_id
        if results:
            cluster_medians = {}
            for i, row in enumerate(results, start=1):
                cluster_median = pickle.loads(row.cluster_median)
                cluster_medians[i] = cluster_median
                # print("cluster_medians", i, cluster_median)
                N_CLUSTERS = i # will be the last cluster_id which is count of clusters

    # TK IS_HAND_POSE_FUSION ??
    if IS_CLUSTER or IS_ONE_CLUSTER or IS_HAND_POSE_FUSION:
        # select cluster_median from Clusters
        results = session.execute(select(Clusters.cluster_id, Clusters.cluster_median)).fetchall()
        cluster_medians, N_CLUSTERS = sort.prep_cluster_medians(results)
        sort.cluster_medians = cluster_medians
        # if any of the cluster_medians are empty, then we need to resegment
        # print("cluster results", len(results))
        # print("cluster_medians", len(cluster_medians))
        if cluster_medians is None:
        # if not any(cluster_medians):
            print("cluster results are empty", cluster_medians)
    if IS_HANDS or IS_ONE_HAND:
        results = session.execute(select(Hands.cluster_id, Hands.cluster_median)).fetchall()
        hands_medians, N_HANDS = sort.prep_cluster_medians(results)
        sort.hands_medians = hands_medians
        print("hands results len", len(results))

        # # store the results in a dictionary where the key is the cluster_id
        # if results:
        #     cluster_medians = {}
        #     for i, row in enumerate(results, start=1):
        #         cluster_median = pickle.loads(row.cluster_median)
        #         cluster_medians[i] = cluster_median
        #         # print("cluster_medians", i, cluster_median)
        #         N_CLUSTERS = i # will be the last cluster_id which is count of clusters
        #     sort.set_cluster_medians(cluster_medians)




    # mongo_collection = mongo_db[io.dbmongo['collection']]


    # construct mediapipe objects
    # mp_drawing = mp.solutions.drawing_utils

    # mp_face_detection = mp.solutions.face_detection
    # face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.7)

    # mp_face_mesh = mp.solutions.face_mesh
    # face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,min_detection_confidence=0.5)



    ###################
    # SQL  FUNCTIONS  #
    ###################

    def selectSQL(
        cluster_no=None,
        topic_no=None,
        hsv_cluster=None,
        hsv_source="background",
        use_hsv_override=None,
        allow_object_none=False,
        use_meta_cluster=False,
        meta_cluster_id=None,
    ):
        global SELECT, FROM, WHERE, LIMIT, WrapperTopicTable
        local_select = SELECT
        local_from = FROM
        local_where = WHERE
        from_affect = where_affect = from_hsv = where_hsv = xyz_where = " "
        cluster_dict_AND = cluster_dict_NOT = None
        effective_use_hsv = USE_HSV if use_hsv_override is None else bool(use_hsv_override)

        # start of code that handles excluded images by fusion cluster
        def normalize_exclude_token(value):
            if value is None:
                return None
            if isinstance(value, str):
                token = value.strip()
                if not token or token.lower() in ("none", "nan"):
                    return None
                if token[0] in ("c", "p") and len(token) > 1:
                    token = token[1:]
                value = token
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return None

        def resolve_base_image_id_column(from_sql):
            if " s " in from_sql or " s\n" in from_sql or " s\t" in from_sql:
                return "s.image_id"
            return "i.image_id"

        def build_exclude_where_sql(dedupe_cluster_id, dedupe_pose_id):
            if dedupe_cluster_id is None or dedupe_pose_id is None:
                return ""
            pair_clause = f"(ex.c_id = {dedupe_cluster_id} AND ex.p_id = {dedupe_pose_id})"
            return build_exclude_where_sql_from_pair_clause(pair_clause)

        def build_exclude_where_sql_from_pair_clause(pair_clause):
            if not pair_clause:
                return ""
            if INSTALLATION_VIDEO:
                return f"({pair_clause} AND (ex.looping_only IS NULL OR ex.looping_only != 1))"
            return pair_clause
        # end of code that handles excluded images by fusion cluster

        def is_query_list_string(topic_no, inclusion=True):
            if inclusion:
                list_comparison = "IN"
                int_comparison = "="
            else:
                list_comparison = "NOT IN"
                int_comparison = "!="

            if isinstance(topic_no, list):
                # Convert the list into a comma-separated string
                topic_ids = ', '.join(map(str, topic_no))
                query_string = f" {list_comparison} ({topic_ids})"
            else:
                query_string = f" {int_comparison} {str(topic_no)}"
            return query_string

        def access_keyword_dict(cluster_topic_no):
            if isinstance(cluster_topic_no, str):
                cluster_topic_no = float(cluster_topic_no)
            # check if the topic_no has related keywords in the KEYWORD_DICT
            if cluster_topic_no < OBJ_KEYWORD_CUTOFF:
                # if below cutoff, just return the int value and no AND/NOT
                cluster_topic_no = int(math.floor(cluster_topic_no))
                return [cluster_topic_no], None, None
            print(f" KEYWORD_DICT", KEYWORD_DICT.keys())
            print(f"accessing keyword dict for topic_no {cluster_topic_no}: {KEYWORD_DICT[cluster_topic_no]} from KEYWORD_DICT", KEYWORD_DICT.keys())
        
            cluster_dict_OR = cluster_dict_AND = cluster_dict_NOT = None
            # cluster_topic_OR = cluster_dict_AND = cluster_dict_NOT = this_cluster_topic_no = None
            cluster_dict_values = KEYWORD_DICT.get(cluster_topic_no, None)
            cluster_topic_no = int(math.floor(float(cluster_topic_no)))
            if cluster_dict_values is not None:
                cluster_topic_OR = cluster_dict_values.get("OR", None)
                cluster_dict_AND = cluster_dict_values.get("AND", None)
                cluster_dict_NOT = cluster_dict_values.get("NOT", None)
                # merge the OR values and the cluster_topic_no
                if cluster_topic_OR is not None:
                    if cluster_topic_no not in cluster_topic_OR:
                        cluster_topic_OR.append(cluster_topic_no)
                    this_cluster_topic_no = cluster_topic_OR
                if cluster_dict_AND is not None:
                    print(f"cluster_dict_AND for topic {cluster_topic_no} is {cluster_dict_AND}")
                # AND and NOT will be handled below
            print(f"accessed keyword dict for topic_no {cluster_topic_no}: OR {cluster_topic_OR}, AND {cluster_dict_AND}, NOT {cluster_dict_NOT}")
            return this_cluster_topic_no, cluster_dict_AND, cluster_dict_NOT

        def cluster_topic_select(cluster_topic_table, cluster_topic_no):
            # convert topic_no to a query string
            IN_or_equal_query_string = is_query_list_string(cluster_topic_no)
            cluster = f"AND {cluster_topic_table} {IN_or_equal_query_string} "
            return cluster
            # if isinstance(cluster_topic_no, list):
            #     # Convert the list into a comma-separated string
            #     cluster_topic_ids = ', '.join(map(str, cluster_topic_no))
            #     # Use the IN operator to check if topic_id is in the list of values
            #     return f"AND {cluster_topic_table} IN ({cluster_topic_ids}) "
            # else:
            #     # If topic_no is not a list, simply check for equality
            #     return f"AND {cluster_topic_table} = {str(cluster_topic_no)} "            

        def handle_hsv_cluster_lists(cluster_topic_no, hsv_cluster):
            if isinstance(hsv_cluster, list) and hsv_cluster[0] == cluster_topic_no:
                # cluster_topic_no is a list that contains [metacluster, hsv]
                # remove the hsv from the list for passing into select_map_images
                hsv_cluster = hsv_cluster[1]
            return hsv_cluster

        def resolve_object_hsv_class_scope(topic_value):
            if OBJ_CLS_ID and OBJ_CLS_ID > 0:
                return OBJ_CLS_ID
            if N_TOPICS != 100:
                return None
            if isinstance(topic_value, list) and topic_value:
                candidate = topic_value[0]
            else:
                candidate = topic_value
            if isinstance(candidate, str):
                try:
                    candidate = float(candidate)
                except ValueError:
                    return None
            if isinstance(candidate, float):
                candidate = int(math.floor(candidate))
            if isinstance(candidate, int) and candidate > 0 and candidate < OBJ_KEYWORD_CUTOFF:
                return candidate
            return None

        def ensure_detection_fields_selected():
            nonlocal local_select
            detection_fields = ", d.bbox_norm, d.obj_no, d.orientation, d.meta_cluster_id "
            if detection_fields.strip() not in local_select:
                local_select += detection_fields

        def normalize_edgecase_ids(values):
            if values is None:
                return []
            normalized = []
            for value in values:
                normalized_value = normalize_exclude_token(value)
                if normalized_value is not None:
                    normalized.append(normalized_value)
            return sorted(set(normalized))

        def resolve_fusion_edgecase_expansions(requested_cluster_no, requested_topic_no):
            expanded_topic_no = requested_topic_no
            expanded_gesture_ids = None

            if not (USE_FUSION_EDGECASE_RULES and HAND_POSE_GESTURE_FUSION and N_TOPICS == 100):
                return expanded_topic_no, expanded_gesture_ids
            if not isinstance(requested_cluster_no, list) or len(requested_cluster_no) < 2:
                return expanded_topic_no, expanded_gesture_ids

            requested_hands_position_id = normalize_exclude_token(requested_cluster_no[0])
            requested_hands_gesture_id = normalize_exclude_token(requested_cluster_no[1])
            requested_object_signature_id = normalize_exclude_token(requested_topic_no)
            if (
                requested_hands_position_id is None
                or requested_hands_gesture_id is None
                or requested_object_signature_id is None
            ):
                return expanded_topic_no, expanded_gesture_ids

            merged_gesture_ids = [requested_hands_gesture_id]
            merged_object_signature_ids = [requested_object_signature_id]

            for rule in FUSION_EDGECASE_RULES:
                match = rule.get("match", {})
                match_hands_position_ids = normalize_edgecase_ids(match.get("hands_position_ids"))
                match_hands_gesture_ids = normalize_edgecase_ids(match.get("hands_gesture_ids"))
                match_object_signature_ids = normalize_edgecase_ids(match.get("object_signature_ids"))

                if match_hands_position_ids and requested_hands_position_id not in match_hands_position_ids:
                    continue
                if match_hands_gesture_ids and requested_hands_gesture_id not in match_hands_gesture_ids:
                    continue
                if match_object_signature_ids and requested_object_signature_id not in match_object_signature_ids:
                    continue

                expand = rule.get("expand", {})
                merged_gesture_ids += normalize_edgecase_ids(expand.get("hands_gesture_ids"))
                merged_object_signature_ids += normalize_edgecase_ids(expand.get("object_signature_ids"))

            merged_gesture_ids = sorted(set(merged_gesture_ids))
            merged_object_signature_ids = sorted(set(merged_object_signature_ids))
            if len(merged_gesture_ids) > 1:
                expanded_gesture_ids = merged_gesture_ids
            if len(merged_object_signature_ids) > 1:
                expanded_topic_no = merged_object_signature_ids
            return expanded_topic_no, expanded_gesture_ids

        cluster = " " #declare as empty string
        print(
            f"[selectSQL] cluster_no {cluster_no} and topic_no {topic_no} and "
            f"hsv_cluster {hsv_cluster} hsv_source {hsv_source}"
        )
        # handle the case where hsv_cluster is passed in as part of a list with cluster_no
        if hsv_cluster and isinstance(hsv_cluster, list) and len(hsv_cluster) == 2:
            hsv_cluster = handle_hsv_cluster_lists(cluster_no, hsv_cluster)
            print(f"after handling hsv, cluster_no {cluster_no} and hsv_cluster {hsv_cluster}")

        dedupe_cluster_id = dedupe_pose_id = None
        if isinstance(cluster_no, list):
            if len(cluster_no) >= 1:
                dedupe_cluster_id = normalize_exclude_token(cluster_no[0])
            if len(cluster_no) >= 2:
                dedupe_pose_id = normalize_exclude_token(cluster_no[1])

        topic_no_for_sql, expanded_gesture_ids = resolve_fusion_edgecase_expansions(cluster_no, topic_no)
        if expanded_gesture_ids is not None:
            print(
                "[selectSQL edgecase] expanded HandsGestures cluster filter "
                f"from {cluster_no[1]} to {expanded_gesture_ids}"
            )
        if isinstance(topic_no_for_sql, list):
            print(
                "[selectSQL edgecase] expanded ObjectSignatures filter "
                f"from {topic_no} to {topic_no_for_sql}"
            )

        print(f"checking SegmentHelper_name {SegmentHelper_name} for heft keywords and MODES {MODES[MODE_CHOICE]}")
        if SegmentHelper_name == "SegmentHelper_sept2025_heft_keywords" and "heft" in MODES[MODE_CHOICE]:
            print("checking heft keyword filter for cluster_no:", cluster_no)
            # hacky thing to narrow the XYZ face space for heft keywords
            if cluster_no in XYZ_FILTER_LIST_10DEGREES: 
                print("applying 10 degrees filter for heft keywords")
                xyz_where += XYZ_FILTER_10DEGREES
                print(f"updated WHERE clause for heft keywords: {xyz_where}")

        if IS_HAND_POSE_FUSION:
            if use_meta_cluster:
                cluster_target_col = "cmp.meta_cluster_id"
            elif META:
                cluster_target_col = "cmp.meta_cluster_id"
            else:
                cluster_target_col = "ihp.cluster_id"
            if isinstance(cluster_no, list):
                print("cluster_no is a list", cluster_no)
                # set target column based on CLUSTER_TYPE, ArmsPoses3D means we have a meta_cluster_id

                # we have two values, C1 and C2. C1 should be IHP, C2 should be IH
                if use_meta_cluster:
                    if meta_cluster_id is None:
                        print(f"meta fallback requested but no meta_cluster_id for pair {cluster_no}; skipping")
                        return []
                    meta_join = " JOIN ClustersMetaBodyPoses3D cmp ON ihp.cluster_id = cmp.cluster_id "
                    if meta_join not in (local_from + from_affect + from_hsv):
                        local_from += meta_join
                    cluster += f" AND {cluster_target_col} = {int(meta_cluster_id)} "
                else:
                    cluster += f" AND {cluster_target_col} = {str(cluster_no[0])} "
                if cluster_no[1] is not None:
                    try:
                        requested_ih_cluster_id = int(float(cluster_no[1]))
                    except (TypeError, ValueError):
                        print(f"invalid ih.cluster_id in pair {cluster_no}; skipping")
                        return []

                    if requested_ih_cluster_id in OBJECT_NONE_CLUSTERS and not allow_object_none:
                        print(
                            f"skipping pair because ih.cluster_id {requested_ih_cluster_id} is in OBJECT_NONE_CLUSTERS"
                        )
                        return []

                    if expanded_gesture_ids is not None:
                        cluster += f" AND ih.cluster_id IN ({', '.join(str(i) for i in expanded_gesture_ids)}) "
                    else:
                        ih_cluster_sql_id = requested_ih_cluster_id
                        _extra_sources = _collapse_targets_to_sources.get(ih_cluster_sql_id, [])
                        if DO_OBJECT_COLLAPSE and _extra_sources:
                            _all_ids = [ih_cluster_sql_id] + _extra_sources
                            cluster += f" AND ih.cluster_id IN ({', '.join(str(i) for i in _all_ids)}) "
                        else:
                            cluster += f" AND ih.cluster_id = {str(ih_cluster_sql_id)} "
            else:
                print("cluster_no is a single value", cluster_no)
                # set target column based on CLUSTER_TYPE, ArmsPoses3D means we have a meta_cluster_id
                cluster += f" AND {cluster_target_col} = {str(cluster_no)} "  
            if KEYWORD_EXCLUDE:
                print("adding KEYWORD_EXCLUDE to selectSQL")
                if KEYWORD_OBJECT is None and "ik_obj" not in local_from:
                    # do the join if not being done elsewhere
                    local_from += f" LEFT JOIN Images{topic_no} ik_obj ON s.image_id = ik_obj.image_id "
                cluster += f" AND (ik_obj.exclude_cluster IS NULL OR ik_obj.exclude_cluster != {cluster_no}) "         
        # elif cluster_no is not None or topic_no is not None:
        elif IS_CLUSTER or IS_ONE_CLUSTER:
            print("setting cluster_no in selectSQL via IS_CLUSTER or IS_ONE_CLUSTER:", cluster_no)
            if META: cluster_column = "cmp.meta_cluster_id"
            else: cluster_column = "ic.cluster_id"
            cluster += cluster_topic_select(cluster_column, cluster_no)
        if IS_TOPICS or IS_ONE_TOPIC:
            print("current SQL statement before topic handling: ", local_select, local_from, local_where)
            this_alias = "it"
            if IS_TOPICS and IS_ONE_TOPIC and USE_AFFECT_GROUPS and WrapperTopicTable is not None:

                # topic fusion, so join to a second topics table
                from_affect = f" JOIN {WrapperTopicTable} iwt ON s.image_id = iwt.image_id "
                where_affect = f" AND iwt.topic_id = {TOPIC_NO[0]} AND iwt.topic_score > .3"
            # cluster +=f"AND it.topic_id = {str(topic_no)} "
            if N_TOPICS == 100:
                if HAND_POSE_GESTURE_FUSION:
                    print("handling topic_no with potential keyword logic for object cluster type")
                    local_from += f" JOIN ImagesObjectSignatures ios ON s.image_id = ios.image_id "
                    signature_filter_sql = is_query_list_string(topic_no_for_sql)
                    local_where += f" AND ios.cluster_id {signature_filter_sql} "
                    print(f"after joining to ImagesObjectSignatures for topic_no {topic_no_for_sql}, local_from is {local_from} and local_where is {local_where}")
                else: 
                    # check if the topic_no has related keywords in the KEYWORD_DICT
                    # if it doesn't, it just returns the same topic_no
                    topic_no, cluster_dict_AND, cluster_dict_NOT = access_keyword_dict(topic_no)
                    print(f"after accessing keyword dict, topic_no is {topic_no}")
                    if topic_no[0] >= OBJ_KEYWORD_CUTOFF: this_id = "keyword_id"
                    else: 
                        this_id = "class_id"
                        this_alias = "d" # for Detections table
            else: 
                this_id = "topic_id"

            # convert topic_no to a query string
            IN_or_equal_topic_ids_string = is_query_list_string(topic_no)
            if not OBJ_DONT_SUBSELECT: cluster += f"AND {this_alias}.{this_id} {IN_or_equal_topic_ids_string} "

        if effective_use_hsv and (bool(hsv_cluster) or hsv_cluster == 0):
            print("hsv_cluster is not empty:", hsv_cluster)
            IN_or_equal_hsv_string = is_query_list_string(hsv_cluster)
            if hsv_source == "object":
                if " JOIN Detections d ON s.image_id = d.image_id " not in (local_from + from_affect + from_hsv):
                    # add detection join only when object-HSV logic requires detection fields
                    from_hsv += " JOIN Detections d ON s.image_id = d.image_id "
                ensure_detection_fields_selected()
                object_hsv_class_scope = resolve_object_hsv_class_scope(topic_no)
                where_hsv = f" AND d.meta_cluster_id {IN_or_equal_hsv_string} "
                if object_hsv_class_scope is not None and f"d.class_id = {object_hsv_class_scope}" not in (local_where + cluster + where_hsv):
                    where_hsv += f" AND d.class_id = {object_hsv_class_scope} "
            else:
                from_hsv = " JOIN ImagesHSV ihsv ON s.image_id = ihsv.image_id JOIN ClustersMetaHSV cmhsv ON ihsv.cluster_id = cmhsv.cluster_id "
                where_hsv = f" AND cmhsv.meta_cluster_id {IN_or_equal_hsv_string} "
                # set cluster_no here, as it doesn't catch any of the other condtionals. (admittedly messy)
                if META: local_where += f" AND cmp.meta_cluster_id = {str(cluster_no)} "
        print(f"after HSV from/where: where_hsv {where_hsv} from_hsv {from_hsv} local_where: {local_where}")
        if bool(cluster_dict_AND):
            print(f"cluster_dict_AND for topic in SQL is {cluster_dict_AND}")
            extra_boolean_keyword_string = is_query_list_string(cluster_dict_AND)
            join_and = " JOIN ImagesKeywords and_ik ON and_ik.image_id = s.image_id "
            if join_and not in local_from:
                local_from += join_and
            cluster +=  f" AND and_ik.{this_id} {extra_boolean_keyword_string} "
        if bool(cluster_dict_NOT):
            extra_boolean_keyword_string = is_query_list_string(cluster_dict_NOT, inclusion=False)
            cluster +=  f" AND it.{this_id} {extra_boolean_keyword_string} "

        # treat -1 cluster_id as special case meaning "no cluster filter" so not null
        cluster = cluster.replace(".cluster_id = -1", ".cluster_id IS NOT NULL")

        if MODE == 0:
            # Prefer SQL column-based pair matching for fusion queries so Exclude
            # filtering remains correct even if cluster tokens are formatted unexpectedly.
            from_sql = local_from + from_affect + from_hsv
            if IS_HAND_POSE_FUSION and " ihp." in from_sql and " ih." in from_sql:
                if ONLY_USE_GOOD_IMAGES:
                    image_id_column = resolve_base_image_id_column(from_sql)
                    local_where += (
                        f" AND EXISTS ("
                        f"SELECT 1 FROM Exclude ex "
                        f"WHERE ex.image_id = {image_id_column} "
                        # f"AND ex.image_id IS NOT NULL "
                        f"AND ex.is_good = 1 "
                        f")"
                    )
                    print(
                        "[MODE0 EXCLUDE -- ONLY_USE_GOOD_IMAGES] only taking known good images "
                        f"though it doesn't call cluster, it is ={dedupe_cluster_id} pose={dedupe_pose_id} "
                        f"installation_video={INSTALLATION_VIDEO}"
                    )
                    exclude_where_sql = False # skip the conflicting exclude statement below
                elif DO_SMALL_CLUSTER_FUSION_BUCKET:
                    # handle the fact that they are written to exclude as -1 for ihp armspose3D 
                    exclude_where_sql = build_exclude_where_sql_from_pair_clause(
                        "(ex.c_id = -1 AND ex.p_id = ih.cluster_id)"
                    )
                else:                
                    exclude_where_sql = build_exclude_where_sql_from_pair_clause(
                        "(ex.c_id = ihp.cluster_id AND ex.p_id = ih.cluster_id)"
                    )
                exclude_source = "sql_pair_columns"
            else:
                exclude_where_sql = build_exclude_where_sql(dedupe_cluster_id, dedupe_pose_id)
                exclude_source = "parsed_tokens"
            if exclude_where_sql:
                image_id_column = resolve_base_image_id_column(from_sql)
                local_where += (
                    f" AND NOT EXISTS ("
                    f"SELECT 1 FROM Exclude ex "
                    f"WHERE ex.image_id = {image_id_column} "
                    f"AND (ex.image_id IS NOT NULL AND ex.is_good = 0) "
                    f"AND {exclude_where_sql}"
                    f")"
                )
                print(
                    "[MODE0 EXCLUDE] Applied Exclude backstop in SELECT "
                    f"cluster={dedupe_cluster_id} pose={dedupe_pose_id} "
                    f"installation_video={INSTALLATION_VIDEO} source={exclude_source}"
                )
        print(f"cluster SELECT is {cluster}")

        selectsql = f"SELECT {local_select} FROM {local_from + from_affect + from_hsv} WHERE {local_where + where_affect + where_hsv + xyz_where} {cluster} LIMIT {str(LIMIT)};"
        print("actual SELECT is: ",selectsql)
        result = engine.connect().execute(text(selectsql))
        resultsjson = ([dict(row) for row in result.mappings()])
        return(resultsjson)


    def select_cluster_median(cluster_no):
        cluster_selectsql = f"SELECT c.cluster_median FROM Clusters c WHERE cluster_id={cluster_no};"
        result = engine.connect().execute(text(cluster_selectsql))
        resultsjson = ([dict(row) for row in result.mappings()])
        cluster_median = (resultsjson[0]['cluster_median'])
        return(cluster_median)




    def save_segment_DB(df_segment):
        #save the df to a table
        # Assuming you have your DataFrame named 'df' containing the query results
        for _, row in df_segment.iterrows():
            instance = SegmentTable(
                image_id=row['image_id'],
                site_name_id=row['site_name_id'],
                contentUrl=row['contentUrl'],
                imagename=row['imagename'],
                face_x=row['face_x'],
                face_y=row['face_y'],
                face_z=row['face_z'],
                mouth_gap=row['mouth_gap'],
                face_landmarks=pickle.dumps(row['face_landmarks'], protocol=3),
                bbox=row['bbox'],
                face_encodings=pickle.dumps(row['face_encodings'], protocol=3),
                site_image_id=row['site_image_id']
            )
            session.add(instance)
        session.commit()

######################################################################################
######################################################################################
######################## END CODE CHANGED FOR IS TENCH################################
######################################################################################
######################################################################################

###################
# SORT FUNCTIONS  #
###################


# need to pass through start_img_enc rather than start_img_name
# for linear it is in the df_enc, but for itter, the start_img_name is in prev df_enc
# takes a dataframe of images and encodings and returns a df sorted by distance

def expand_vector_column(df, vector_col="face_encodings68", prefix="enc", expected_len=None):
    """Expand one vector-like DataFrame column into numeric feature columns."""
    if vector_col not in df.columns:
        raise KeyError(f"Vector column '{vector_col}' not found. Available columns: {list(df.columns)}")

    def parse_vector(value):
        if isinstance(value, str):
            parsed = ast.literal_eval(value)
        else:
            parsed = value

        if isinstance(parsed, np.ndarray):
            parsed = parsed.tolist()

        if isinstance(parsed, (list, tuple)):
            return list(parsed)

        raise ValueError(f"Unsupported vector value type for '{vector_col}': {type(value)}")

    parsed_vectors = df[vector_col].apply(parse_vector)

    lengths = parsed_vectors.apply(len)
    unique_lengths = sorted(lengths.unique().tolist())
    if expected_len is not None and any(length != int(expected_len) for length in unique_lengths):
        raise ValueError(
            f"Column '{vector_col}' has vector lengths {unique_lengths}, expected only {expected_len}."
        )
    if len(unique_lengths) != 1:
        raise ValueError(
            f"Column '{vector_col}' has inconsistent vector lengths: {unique_lengths}."
        )

    vector_len = unique_lengths[0]
    vector_df = pd.DataFrame(
        parsed_vectors.tolist(),
        columns=[f"{prefix}_{i}" for i in range(vector_len)],
        index=df.index,
    )
    vector_df = vector_df.apply(pd.to_numeric, errors="coerce")
    if vector_df.isnull().any().any():
        nan_rows = int(vector_df.isnull().any(axis=1).sum())
        raise ValueError(
            f"Column '{vector_col}' produced non-numeric values after parsing; rows with NaNs: {nan_rows}."
        )
    return vector_df

def apply_mode0_relative_distance_cutoff(
    df_sorted,
    df_enc,
    output_cols,
    initial_candidate_count,
):
    """Trim a MODE0 sequence once distance remains above its run-relative baseline."""
    if not MODE0_RELATIVE_DISTANCE_CUTOFF_ENABLED or df_sorted.empty:
        return df_sorted, False, None
    if output_cols is None or output_cols not in df_sorted.columns:
        return df_sorted, False, None

    total_count = int(initial_candidate_count)
    if total_count < 10:
        return df_sorted, False, None

    baseline_count = max(
        10,
        min(100, int(math.ceil(total_count * MODE0_RELATIVE_DISTANCE_BASELINE_FRACTION))),
    )
    if len(df_sorted.index) < baseline_count + MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS:
        return df_sorted, False, None

    distances = pd.to_numeric(df_sorted[output_cols], errors="coerce")
    baseline = distances.iloc[:baseline_count].dropna()
    if len(baseline.index) < max(5, baseline_count // 2):
        return df_sorted, False, None

    baseline_median = float(baseline.median())
    if not math.isfinite(baseline_median) or baseline_median <= 0:
        return df_sorted, False, None

    search_start = max(
        baseline_count,
        int(math.ceil(total_count * MODE0_RELATIVE_DISTANCE_MIN_FRACTION)),
    )
    cutoff_index = None
    for start in range(search_start, len(df_sorted.index) - MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS + 1):
        sustained = distances.iloc[start:start + MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS]
        if sustained.notna().all() and bool((sustained / baseline_median >= MODE0_RELATIVE_DISTANCE_RATIO).all()):
            cutoff_index = start
            break

    if cutoff_index is None:
        return df_sorted, False, baseline_median

    print(
        "[MODE0 RELATIVE CUTOFF] "
        f"trimmed at row {cutoff_index}/{total_count}; "
        f"baseline_median={baseline_median:.4f}; "
        f"ratio={MODE0_RELATIVE_DISTANCE_RATIO:.2f}; "
        f"sustained_rows={MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS}"
    )
    return df_sorted.iloc[:cutoff_index].reset_index(drop=True), True, baseline_median


def get_closest_knn_or_break(df_enc, df_sorted, initial_candidate_count):
    # send in both dfs, and return same dfs with 1+ rows sorted
    print(" -- BEFORE sort_by_face_dist_NN _ for loop df_enc is", df_enc)
    print(" BEFORE, df cols are", df_enc.columns.tolist())
    is_break = False
    termination_reason = None
    df_enc, df_sorted, output_cols = sort.get_closest_df_NN(df_enc, df_sorted)

    print(" -- AFTER sort_by_face_dist_NN _ for loop df_enc is", len(df_enc))
    print(" -- AFTER sort_by_face_dist_NN _ for loop df_sorted is", len(df_sorted))
    print(" AFTER, df_enc cols are", df_enc.columns.tolist())
    print(" AFTER, df_sorted cols are", df_sorted.columns.tolist())

    # Relative cutoff is intentionally not evaluated during iterative sorting.
    # It is applied once the complete sequence has been produced so threshold
    # analysis cannot interact with the active KNN candidate set.

    # # test to see if body_landmarks for row with image_id = 5251199 still is the same as test_lms
    # retest_row = df_enc.loc[df_enc['image_id'] == 10498233]
    # print("body_landmarks for retest_row")
    # retest_lms = retest_row['body_landmarks']
    # print(retest_lms)
    # calculate any different between test_lms to retest_lms


    # Break out of the loop if greater than MAXDIST
    if ONE_SHOT:
        df_sorted = pd.concat([df_sorted, df_enc])
        # only return the first x rows
        df_sorted = df_sorted.head(sort.CUTOFF)
        print("one shot, breaking out", df_sorted)
        is_break = True
        termination_reason = "one_shot_cutoff"
    # commenting out SHOT_CLOCK for now, Sept 28
    # elif dist > sort.MAXD and sort.SHOT_CLOCK != 0:
    elif df_enc.empty:
        is_break = True
        termination_reason = (
            "completed"
            if len(df_sorted.index) >= initial_candidate_count
            else "candidates_exhausted_before_completion"
        )
    else:
        print("df_sorted.iloc[-1], " , df_sorted.iloc[-1])
        dist = df_sorted.iloc[-1][output_cols]
        print("sort_by_face_dist_NN _ for loop dist is", dist)
        if dist > sort.MAXD or df_enc.empty:
            print("should breakout, dist is", dist)
            is_break = True
            termination_reason = "absolute_max_distance"
    return df_enc, df_sorted, is_break, output_cols, termination_reason


def sort_by_face_dist_NN(df_enc):
    sort_stage_start = time.perf_counter()
    initial_candidate_count = int(len(df_enc.index))
    
    # start here
    # create emtpy df_sorted with the same columns as df_enc

    # # debugging -- will save full df_enc to csv
    # df_enc_outpath = os.path.join(sort.counter_dict["outfolder"],"df_enc.csv")
    # # write the dataframe df_enc to csv at df_enc_outpath
    # df_enc.to_csv(df_enc_outpath, index=False)

    if CHOP_ITTER_TSP_SORT:
        sort.CUTOFF = min(FORCE_TARGET_COUNT * FORCE_CUTOFF_MULTIPLIER, len(df_enc.index))
        itters = min(math.floor(FORCE_TARGET_COUNT * FORCE_TARGET_MULTIPLIER), len(df_enc.index))
    else:
        print(f"sort_by_face_dist_NN len(df_enc.index) is {len(df_enc.index)}")
        if FORCE_TARGET_COUNT is not None and FORCE_TARGET_COUNT > 0 and FORCE_TARGET_COUNT < len(df_enc.index): itters = math.floor(FORCE_TARGET_COUNT * FORCE_TARGET_MULTIPLIER)
        elif sort.CUTOFF < len(df_enc.index): itters = sort.CUTOFF
        else: itters = len(df_enc.index)
        print("sort_by_face_dist_NN itters is", itters, "sort.CUTOFF is", sort.CUTOFF)

    if CHOP_FIRST or CHOP_ITTER_TSP_SORT:
        sort.ONE_SHOT = True # force it to chop
        chop_start = time.perf_counter()
        df_enc = sort_and_chop(df_enc, initial_candidate_count)
        record_mode0_timing("chop_first", time.perf_counter() - chop_start)
    
    if CHOP_ITTER_TSP_SORT or not TSP_SORT:
        sort.ONE_SHOT = False # force it to do full itters
        print("CHOP_ITTER_TSP_SORT is true or not TSP_SORT, so doing itter_sort")
        itter_start = time.perf_counter()
        df_enc = itter_sort(df_enc, itters, initial_candidate_count)
        record_mode0_timing("itter_sort", time.perf_counter() - itter_start)
    
    if CHOP_ITTER_TSP_SORT or TSP_SORT:
        print("CHOP_ITTER_TSP_SORT is true or TSP_SORT, so doing TSP_sort")
        tsp_start = time.perf_counter()
        df_enc = tsp_sort(df_enc)
        record_mode0_timing("tsp_sort", time.perf_counter() - tsp_start)


    # use the colum site_name_id to asign the value of io.folder_list[site_name_id] to the folder column
    df_enc['folder'] = df_enc['site_name_id'].apply(lambda x: io.folder_list[x])
    
    print("df_enc", df_enc)

    # # debugging -- will save full df_enc to csv
    # df_enc_outpath = os.path.join(sort.counter_dict["outfolder"],"df_enc.csv")
    # df_enc.to_csv(df_enc_outpath, index=False)

    # # make a list of df_enc dist
    # dist_list = df_enc['dist'].tolist()
    # print("dist_list", dist_list)
    
    # print all columns in df_enc
    print("df_enc.columns", df_enc.columns)
    record_mode0_timing("sort_by_face_dist_NN", time.perf_counter() - sort_stage_start)
    
    ## Set a start_img_name for next round --> for clusters
    try:
        #last_file = imagename from last row in df_enc
        last_file = df_enc.iloc[-1]['imagename']
        print("last_file ",last_file)
    except:
        # not sure what is going on here, but this_start is undefined
        last_file = this_start
        print("last_file is this_start",last_file)
    sort.counter_dict["start_img_name"] = last_file
    termination_reason = df_enc.attrs.get("mode0_termination_reason", "completed")
    df_enc, relative_cutoff_reached, baseline_median = apply_mode0_relative_distance_cutoff(
        df_enc,
        pd.DataFrame(),
        "dist" if "dist" in df_enc.columns else None,
        initial_candidate_count,
    )
    if relative_cutoff_reached:
        termination_reason = "relative_distance_cutoff"
    retained_fraction = len(df_enc.index) / initial_candidate_count if initial_candidate_count else 0.0
    df_enc.attrs["mode0_initial_candidate_count"] = initial_candidate_count
    df_enc.attrs["mode0_retained_count"] = int(len(df_enc.index))
    df_enc.attrs["mode0_retained_fraction"] = retained_fraction
    df_enc.attrs["mode0_termination_reason"] = termination_reason
    print(
        "[MODE0 SEQUENCE RESULT] "
        f"reason={termination_reason}; initial={initial_candidate_count}; "
        f"retained={len(df_enc.index)}; retained_fraction={retained_fraction:.1%}; "
        f"baseline_median={baseline_median}"
    )

    return df_enc

def itter_sort(df_enc, itters, initial_candidate_count):
    df_sorted = pd.DataFrame(columns = df_enc.columns)
    output_cols = None
    termination_reason = "iteration_cap"
    for i in range(itters):
        print("sort_by_face_dist_NN _ for loop itters i is", i)
                ## Find closest
        try:
            df_enc, df_sorted, is_break, output_cols, stop_reason = get_closest_knn_or_break(
                df_enc,
                df_sorted,
                initial_candidate_count,
            )
            if stop_reason:
                termination_reason = stop_reason
            if len(df_sorted) >= itters:
                is_break = True
                termination_reason = "iteration_cap"
            print(f"break for itters {i} is {is_break} because len(df_sorted) is {len(df_sorted)} and itters is {itters}")
            if is_break: break
        except Exception as e:
            print("exception on going to get closest")
            print(str(e))
            traceback.print_exc()
            termination_reason = "sort_exception"
            # rename the distance column to dist -- there is no dist for TSP
    # Drop any pre-existing 'dist' column so that the rename below never creates duplicates.
    # This can happen when df_enc was produced by a prior sort pass (e.g. one_shot_sort_dataframe
    # on an oversized partition subset), which already carries a 'dist' column.
    if 'dist' in df_sorted.columns and output_cols and output_cols != 'dist':
        df_sorted = df_sorted.drop(columns=['dist'])
    if output_cols:
        df_sorted.rename(columns={output_cols: 'dist'}, inplace=True)
    df_sorted.attrs["mode0_termination_reason"] = termination_reason
    return df_sorted

def sort_and_chop(df_enc, initial_candidate_count):
    sort_and_chop_cutoff = sort.CUTOFF
    df_sorted = pd.DataFrame(columns = df_enc.columns)
    # print(f"CHOP_FIRST is true with sort.counter_dict['start_img_name'], {sort.counter_dict['start_img_name']}")
    if sort.counter_dict["start_img_name"] is None:
        sort.counter_dict["start_img_name"] = start_img_name
    print(f"CHOP_FIRST is true at {sort_and_chop_cutoff} to yield {sort.CUTOFF} - sort.counter_dict['start_img_name'], {sort.counter_dict['start_img_name']}")

    df_enc, df_sorted, is_break, output_cols, stop_reason = get_closest_knn_or_break(
        df_enc,
        df_sorted,
        initial_candidate_count,
    )
    df_sorted = df_sorted.head(sort_and_chop_cutoff)
    df_sorted.attrs["mode0_termination_reason"] = stop_reason or "one_shot_cutoff"
    print("AFTER CHOP_FIRST df_enc is", len(df_enc))
    print("AFTER CHOP_FIRST df_sorted is", len(df_sorted))
    return df_sorted


def tsp_sort(df_enc):
    # Build TSP input from the active sort vector so TSP and KNN use the same feature family.
    sort_column, _ = sort.get_sort_column_mapping(sort.SORT_TYPE, CLUSTER1)
    print(f"[TSP DEBUG] SORT_TYPE={sort.SORT_TYPE} resolved sort_column={sort_column}")
    if sort_column not in df_enc.columns:
        raise KeyError(
            f"TSP input column '{sort_column}' not found for SORT_TYPE={sort.SORT_TYPE}. "
            f"Available columns: {list(df_enc.columns)}"
        )

    try:
        vector_lengths = df_enc[sort_column].apply(lambda x: len(x) if hasattr(x, "__len__") else -1)
        unique_lengths = sorted(vector_lengths.unique().tolist())
        print(
            f"[TSP DEBUG] input rows={len(df_enc)} column={sort_column} "
            f"unique_vector_lengths={unique_lengths[:10]}"
        )
    except Exception as debug_exc:
        print(f"[TSP DEBUG] unable to summarize vector lengths for {sort_column}: {debug_exc}")

    df_clean = expand_vector_column(df_enc, vector_col=sort_column, prefix="tsp")
    print(f"[TSP DEBUG] expanded matrix shape={df_clean.shape}")
    df_clean = sort.apply_sort_feature_weights_df(df_clean, sort_type=sort.SORT_TYPE)
    print(f"[TSP DEBUG] weighted matrix shape={df_clean.shape}")
    df_clean['original_index'] = df_clean.index  # or however they map
    START_IDX = END_IDX = None
    if TSP_NOLIMITS: force_count = None
    else: force_count = FORCE_TARGET_COUNT
    sorter.set_TSP_sort(df_clean, START_IDX, END_IDX, force_count)
    df_sorted_clean = sorter.do_TSP_SORT(df_clean)

    # Then map back 
    df_sorted = df_enc.iloc[df_sorted_clean['original_index']].reset_index(drop=True)
    return df_sorted

def _coerce_landmark_xyz(landmark):
    if landmark is None:
        return None
    if isinstance(landmark, dict):
        x = landmark.get('x')
        y = landmark.get('y')
        z = landmark.get('z', 0.0)
        if x is not None and y is not None:
            return [float(x), float(y), float(z)]
        return None
    if hasattr(landmark, 'x') and hasattr(landmark, 'y'):
        z = getattr(landmark, 'z', 0.0)
        return [float(landmark.x), float(landmark.y), float(z)]
    if isinstance(landmark, (list, tuple, np.ndarray)):
        if len(landmark) >= 3:
            return [float(landmark[0]), float(landmark[1]), float(landmark[2])]
    return None


def _normalize_world_landmarks(world_landmarks):
    if world_landmarks is None:
        return []
    if isinstance(world_landmarks, (list, tuple, np.ndarray)) and len(world_landmarks) > 0:
        if isinstance(world_landmarks[0], (list, tuple, np.ndarray)) and len(world_landmarks[0]) >= 3:
            pts = [_coerce_landmark_xyz(lm) for lm in world_landmarks]
            pts = [pt for pt in pts if pt is not None]
            return pts
        if hasattr(world_landmarks[0], 'x') and hasattr(world_landmarks[0], 'y'):
            pts = [_coerce_landmark_xyz(lm) for lm in world_landmarks]
            pts = [pt for pt in pts if pt is not None]
            return pts
        if len(world_landmarks) >= 21 and all(isinstance(v, (int, float, np.floating)) for v in world_landmarks[:21]):
            normal = []
            for i in range(0, min(len(world_landmarks), 63), 3):
                if i + 2 < len(world_landmarks):
                    normal.append([float(world_landmarks[i]), float(world_landmarks[i + 1]), float(world_landmarks[i + 2])])
            return normal
    return []


def _compact_gesture_block_for_hand(world_landmarks):
    pts = _normalize_world_landmarks(world_landmarks)
    if len(pts) < 21:
        return [0.0] * 15

    wrist = pts[0]
    palm_center = [
        (pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 4.0,
        (pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 4.0,
        (pts[5][2] + pts[9][2] + pts[13][2] + pts[17][2]) / 4.0,
    ]
    thumb_tip = pts[4]
    index_tip = pts[8]
    middle_tip = pts[12]

    feature_vectors = [
        [palm_center[i] - wrist[i] for i in range(3)],
        [palm_center[i] - thumb_tip[i] for i in range(3)],
        [palm_center[i] - index_tip[i] for i in range(3)],
        [palm_center[i] - middle_tip[i] for i in range(3)],
        [wrist[i] - palm_center[i] for i in range(3)],
    ]
    flat = [coord for vec in feature_vectors for coord in vec]
    if not any(abs(v) > 1e-9 for v in flat):
        return [0.0] * 15
    return flat


def _compact_gesture_array_from_world_landmarks(left_world_landmarks, right_world_landmarks):
    left_block = _compact_gesture_block_for_hand(left_world_landmarks)
    right_block = _compact_gesture_block_for_hand(right_world_landmarks)
    compact = left_block + right_block
    if len(compact) < sort.ARM_HAND_BLOCK_DIMS:
        compact.extend([0.0] * (sort.ARM_HAND_BLOCK_DIMS - len(compact)))
    return compact[:sort.ARM_HAND_BLOCK_DIMS]


def build_basic_partition_features(df_segment):
    """Numeric, standardized features for the default (non-arm) partition.

    pointer knuckles are [x, y, z] lists, which kmeans_cluster silently drops as non-numeric,
    so expand them to x/y columns (off-screen default [0, 8] when missing).
    """
    from sklearn.preprocessing import StandardScaler

    def knuckle_xy(value):
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            return [float(value[0]), float(value[1])]
        return [0.0, 8.0]

    head = df_segment[["pitch", "yaw", "roll", "is_feet"]].astype(float).to_numpy()
    pos = np.array([
        knuckle_xy(l) + knuckle_xy(r)
        for l, r in zip(df_segment["left_pointer_knuckle_norm"], df_segment["right_pointer_knuckle_norm"])
    ])
    arr = np.nan_to_num(np.hstack([head, pos]))
    columns = ["pitch", "yaw", "roll", "is_feet", "left_knuckle_x", "left_knuckle_y", "right_knuckle_x", "right_knuckle_y"]
    return pd.DataFrame(StandardScaler().fit_transform(arr), columns=columns, index=df_segment.index)


def build_arm_partition_features(df_segment):
    """Numeric, standardized, group-weighted feature frame for partitioning ADD_ARM_POSITION_AND_GESTURE clusters.

    head_pose: pitch, yaw, roll, is_feet
    hand_presence: whether the hand detector found the left / right hand
    hand_position: left/right pointer knuckle x,y (standardized only over rows where that hand exists)
    hand_depth: how far each wrist is in front of its shoulder (body world landmarks), so an extended arm
        separates from a hand held at the face
    hand_gesture: compact world-landmark vectors per hand (palm->wrist, palm->thumb/index/middle tips)
    """
    from sklearn.preprocessing import StandardScaler

    def knuckle_xy(value):
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            return [float(value[0]), float(value[1])]
        return [0.0, 8.0]  # same off-screen default as prep_knuckle_landmarks

    def gesture_vec(value):
        # compact layout is 15 dims per hand; the 5th vector (wrist - palm) just negates the 1st, so drop it
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 30:
            return [float(v) for v in list(value[0:12]) + list(value[15:27])]
        return [0.0] * 24

    head = df_segment[["pitch", "yaw", "roll", "is_feet"]].astype(float).to_numpy()
    pos = np.array([
        knuckle_xy(l) + knuckle_xy(r)
        for l, r in zip(df_segment["left_pointer_knuckle_norm"], df_segment["right_pointer_knuckle_norm"])
    ])
    ges = np.array([gesture_vec(v) for v in df_segment["hand_gesture_array"]])

    # a hand counts as present only if the hand detector produced a gesture block for it.
    # (knuckle xy and depth come from body landmarks, which the pose model emits even with no visible hand)
    left_present = np.abs(ges[:, :12]).sum(axis=1) > 0
    right_present = np.abs(ges[:, 12:]).sum(axis=1) > 0

    def arm_depth(body_array, wrist_idx, shoulder_idx):
        # body_landmarks_array is flat [x, y, z, visibility] * 33 from the 3D world landmarks (hip-centered, z smaller = closer to camera)
        try:
            # visibility is not gated: a detected hand already confirms the wrist, and the pose z is still emitted
            return float(body_array[shoulder_idx * 4 + 2] - body_array[wrist_idx * 4 + 2]), True
        except (TypeError, IndexError):
            return 0.0, False

    depth_l = [arm_depth(b, 15, 11) for b in df_segment["body_landmarks_array"]]
    depth_r = [arm_depth(b, 16, 12) for b in df_segment["body_landmarks_array"]]
    depth = np.array([[l[0], r[0]] for l, r in zip(depth_l, depth_r)])
    left_depth_ok = left_present & np.array([l[1] for l in depth_l])
    right_depth_ok = right_present & np.array([r[1] for r in depth_r])

    def masked_standardize(arr, mask):
        # standardize using only rows where the hand exists; absent rows get 0 (the neutral mean) so they
        # neither skew the mean/std of real hands nor pull KMeans toward a fake position
        arr = np.nan_to_num(np.asarray(arr, dtype=float))
        out = np.zeros_like(arr)
        if mask.sum() > 1:
            mu = arr[mask].mean(axis=0)
            sd = arr[mask].std(axis=0)
            sd[sd < 1e-9] = 1.0
            out[mask] = (arr[mask] - mu) / sd
        return out

    presence = np.column_stack([left_present, right_present]).astype(float)
    groups = [
        ("head_pose", StandardScaler().fit_transform(np.nan_to_num(head.astype(float)))),
        ("hand_presence", StandardScaler().fit_transform(presence)),
        ("hand_position", np.hstack([masked_standardize(pos[:, 0:2], left_present), masked_standardize(pos[:, 2:4], right_present)])),
        ("hand_depth", np.hstack([masked_standardize(depth[:, 0:1], left_depth_ok), masked_standardize(depth[:, 1:2], right_depth_ok)])),
        ("hand_gesture", np.hstack([masked_standardize(ges[:, :12], left_present), masked_standardize(ges[:, 12:], right_present)])),
    ]

    columns, blocks = [], []
    print(f"[partition] arm feature diagnostics for {len(df_segment)} rows: hands present L {int(left_present.sum())} R {int(right_present.sum())} "
          f"both {int((left_present & right_present).sum())} neither {int((~left_present & ~right_present).sum())}; "
          f"depth valid L {int(left_depth_ok.sum())} R {int(right_depth_ok.sum())}, raw depth min {depth.min():.3f} max {depth.max():.3f}")
    for name, scaled in groups:
        scaled = scaled * (PARTITION_GROUP_WEIGHTS[name] / np.sqrt(scaled.shape[1]))
        print(f"[partition]   {name}: variance share {float((scaled ** 2).sum(axis=1).mean()):.3f}")
        blocks.append(scaled)
        columns += [f"{name}_{i}" for i in range(scaled.shape[1])]
    return pd.DataFrame(np.hstack(blocks), columns=columns, index=df_segment.index)


def add_arm_hand_blocks(df_segment, add_arms, sort_type=None, is_multislot_obj_bbox_mode=False):
    """
    Append hand position (norm) and hand gesture (world) blocks (126 each) to the vector the KNN
    actually sorts on, so every vector ends with [..., hand_position(126), hand_gesture(126)].
    Non-arm clusters get zeros in both blocks, so vector length is the same for every cluster.
    - fusion sorts: appended to obj_bbox_fusion_list (and obj_bbox_list for multislot obj_bbox).
      That list is rebuilt on every prep_encodings_NN call, so no idempotency handling is needed.
    - body3D/ArmsPoses3D: appended to body_landmarks_array, rebuilt from body_landmarks_array_base.
    """
    sort_type = sort_type or sort.SORT_TYPE
    print(f"[arm hands] add_arm_hand_blocks: {len(df_segment)} rows, add_arms={add_arms}, sort_type={sort_type}")
    n = sort.ARM_HAND_BLOCK_DIMS
    zeros = [0.0] * n
    is_fusion = ("fusion" in sort_type) or is_multislot_obj_bbox_mode
    if is_fusion:
        target_cols = ["obj_bbox_fusion_list"]
        if is_multislot_obj_bbox_mode: target_cols.append("obj_bbox_list")
        base_series = df_segment["obj_bbox_fusion_list"]
    else:
        target_cols = ["body_landmarks_array"]
        if "body_landmarks_array_base" not in df_segment.columns:
            df_segment["body_landmarks_array_base"] = df_segment["body_landmarks_array"]
        base_series = df_segment["body_landmarks_array_base"]

    def as_block(value):
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) == n:
            return [float(x) for x in value]
        return zeros

    def zero_series():
        return pd.Series([zeros] * len(df_segment), index=df_segment.index)

    if add_arms:
        pos = df_segment["hand_landmarks"].apply(as_block) if "hand_landmarks" in df_segment.columns else zero_series()
        ges = df_segment["hand_gesture_array"].apply(as_block) if "hand_gesture_array" in df_segment.columns else zero_series()
        no_hands = pos.apply(lambda v: not any(v)) & ges.apply(lambda v: not any(v))
        print(f"[arm hands] cluster in ADD_ARM_POSITION_AND_GESTURE: {len(df_segment)} rows, {int(no_hands.sum())} without any hand lms ({100*no_hands.mean():.1f}%)")
        if DROP_IMAGES_WITHOUT_HANDS and no_hands.any():
            keep = ~no_hands
            df_segment, pos, ges, base_series = df_segment[keep].copy(), pos[keep], ges[keep], base_series[keep]
            print(f"[arm hands] DROP_IMAGES_WITHOUT_HANDS: dropped {int(no_hands.sum())}, {len(df_segment)} rows left")
    else:
        pos, ges = zero_series(), zero_series()

    if df_segment.empty:
        return df_segment

    combined = [list(b) + p + g for b, p, g in zip(base_series, pos, ges)]
    for col in target_cols:
        df_segment[col] = combined

    # report value ranges going into the KNN, before and after weighting
    mat = np.asarray(combined, dtype=float)
    weighted = sort.apply_sort_feature_weights_array(mat, sort_type=sort_type)
    print(f"[arm hands] vector len {mat.shape[1]} in {target_cols}, weights applied={not np.array_equal(mat, weighted)}, "
          f"weights={ {k: sort.SORT_VECTOR_WEIGHTS[k] for k in ('hand_position', 'hand_gesture')} }, sort_type={sort_type}, ARM_HAND_BLOCKS={sort.ARM_HAND_BLOCKS}")
    split = {"core": slice(0, mat.shape[1] - 2 * n), "hand_position": slice(mat.shape[1] - 2 * n, mat.shape[1] - n), "hand_gesture": slice(mat.shape[1] - n, mat.shape[1])}
    for name, sl in split.items():
        block, wblock = mat[:, sl], weighted[:, sl]
        rows = np.any(block != 0, axis=1)
        if not rows.any():
            print(f"[arm hands] {name}: all zeros")
            continue
        nz, wnz = block[rows], wblock[rows]
        print(f"[arm hands] {name}: nonzero rows {len(nz)}/{len(block)} | raw min {nz.min():.4f} max {nz.max():.4f} mean {nz.mean():.4f} std {nz.std():.4f} mean|x| {np.abs(nz).mean():.4f} | weighted min {wnz.min():.4f} max {wnz.max():.4f} std {wnz.std():.4f} mean|x| {np.abs(wnz).mean():.4f}")
    return df_segment

def prep_encodings_NN(df_segment, effective_sort_type=None):
    _sort_type = effective_sort_type if effective_sort_type is not None else SORT_TYPE
    def create_hsv_list(row):
        if row['hue_bb'] >= 0:
            # print("create_hsv_list bb", [row['hue_bb'], row['sat_bb'], row['lum_bb']])
            return [row['hue_bb']*HSV_NORMS["HUE"], row['sat_bb']*HSV_NORMS["SAT"], row['val_bb']*HSV_NORMS["VAL"]]
        else:
            return [row['hue']*HSV_NORMS["HUE"], row['sat']*HSV_NORMS["SAT"], row['val']*HSV_NORMS["VAL"]]    
    def create_lum_list(row):
        lum_value = row['lum']
        # Idempotent path: when prep_encodings_NN runs twice, lum may already be [lum, lum_torso].
        if isinstance(lum_value, (list, tuple, np.ndarray)) and len(lum_value) > 0:
            try:
                base_lum = float(lum_value[0])
            except (TypeError, ValueError):
                base_lum = 0.0
        else:
            try:
                base_lum = float(lum_value)
            except (TypeError, ValueError):
                base_lum = 0.0

        try:
            torso_lum = float(row['lum_torso'])
        except (TypeError, ValueError):
            torso_lum = base_lum

        try:
            torso_bb_lum = float(row['lum_torso_bb'])
        except (TypeError, ValueError):
            torso_bb_lum = -1.0

        if row['lum_torso_bb'] >= 0 and row['lum_torso_bb'] != 1:
            # print("create_hsv_list bb", [row['hue_bb'], row['sat_bb'], row['lum_bb']])
            return [base_lum*HSV_NORMS["LUM"], torso_bb_lum*HSV_NORMS["LUM"]]
        else:
            return [base_lum*HSV_NORMS["LUM"], torso_lum*HSV_NORMS["LUM"]]   

    is_multislot_obj_bbox_mode = (CLUSTER_TYPE == "ArmsPoses3D_ObjectFusion" and _sort_type == "obj_bbox")

    print("prep_encodings_NN df_segment columns", df_segment.columns)
    sort_column, source_col = sort.get_sort_column_mapping(_sort_type, CLUSTER1)
    print(f"degugging df_segment prep encodings for {source_col}:", df_segment.columns)      
    # drop rows where body_landmarks_normalized is None
    # TK this needs to be adapted to handle left vs right hand. 
    # subset needs to be both of them, if both are na
    if not sort_column == "hand_landmarks" and not _sort_type == "object_fusion" and not is_multislot_obj_bbox_mode:
        # hand_landmarks are all giving 0's if null, so no NA
        # skip for object_fusion, as 0's are valid values
        print("df_segment source_col", df_segment[source_col].to_string())
        df_segment = df_segment.dropna(subset=[source_col])
        print("df_segment length", len(df_segment.index))
    
        # print rows where body_landmarks_normalized is None
        null_encodings = df_segment[df_segment[source_col].isnull()]
        if not null_encodings.empty:
            print("Rows with invalid body_landmarks_normalized data:")
            print(null_encodings)
    if source_col is not None and source_col in df_segment.columns:
        print(df_segment.size)
        print(df_segment[source_col])
    elif source_col is not None:
        print(f"prep_encodings_NN advisory: source_col {source_col} not present in df_segment; continuing")


    # create a column for the hsv values using df_segment.apply(lambda row: create_hsv_list(row), axis=1)
    df_segment['hsv'] = df_segment.apply(lambda row: create_hsv_list(row), axis=1)
    df_segment['lum'] = df_segment.apply(lambda row: create_lum_list(row), axis=1)
    # load the OBJ_CLS_ID bbox as list into obj_bbox_list
    # df_segment['obj_bbox_list'] = df_segment.apply(lambda row: json_to_list(row), axis=1)

    # prep the face pitch, yaw, roll into a list for fusion
    if "pitch" in df_segment.columns and "yaw" in df_segment.columns and "roll" in df_segment.columns:
        df_segment['pitch_yaw_roll_list'] = df_segment.apply(lambda row: [row['pitch'], row['yaw'], row['roll']], axis=1)

    if _sort_type == "object_fusion" or "fusion" in _sort_type or is_multislot_obj_bbox_mode:
        # Process detections and classify their relationship to hands/face
        print("Processing detections for object_fusion...")
        df_segment = cl.process_detections_for_df(df_segment)
        
        # Construct obj_bbox_fusion_list using class method
        df_segment['obj_bbox_fusion_list'] = df_segment.apply(cl.construct_fusion_list, axis=1)
        projection_indices = cl.build_signature_projection_indices(sort.counter_dict.get("pose_no"))
        if projection_indices is not None:
            df_segment['obj_bbox_fusion_list'] = df_segment['obj_bbox_fusion_list'].apply(
                lambda value: cl.project_vector_by_indices(value, projection_indices)
            )
        if is_multislot_obj_bbox_mode:
            # Route obj_bbox distance math through a fixed-length, slot-aware vector.
            df_segment['obj_bbox_list'] = df_segment['obj_bbox_fusion_list']
        if VERBOSE:
            print("df_segment obj_bbox_fusion_list sample:")
            print(df_segment[['image_id', 'obj_bbox_fusion_list']].head())
            print(f"Fusion list length: {len(df_segment['obj_bbox_fusion_list'].iloc[0])}")
    elif OBJ_CLS_ID > 0: 
        obj_bbox_col = "bbox_norm"
        print(f" prepping {obj_bbox_col} for {CLUSTER1}")
        # move all rows with null obj_bbox_col values to a new df_nulls, and drop them from df_segment
        df_nulls = df_segment[df_segment[obj_bbox_col].isnull()]
        print("df_nulls length", len(df_nulls.index))
        df_segment = df_segment.dropna(subset=[obj_bbox_col])

        df_segment['obj_bbox_list'] = df_segment[obj_bbox_col].apply(sort.json_to_list)
        null_bboxes = df_segment[df_segment['obj_bbox_list'].isnull()]
        if not null_bboxes.empty:
            print("Rows with invalid bbox data:")
            print(null_bboxes)
        # make a obj_bbox_fusion_list column that combines bbox_norm, meta_cluster_id, 'pitch', 'yaw', 'roll'
        # start by creating a pitch_yaw_roll_list column
        df_segment['obj_bbox_fusion_list'] = df_segment.apply(lambda row: row['obj_bbox_list'] + [row['meta_cluster_id']] + row['pitch_yaw_roll_list'], axis=1)
        print("df_segment obj_bbox_fusion_list", df_segment['obj_bbox_fusion_list'].head())

    print("df_segment length", len(df_segment.index))

    # convert body_landmarks_normalized to a list (only for SUBSET_LANDMARKS)
    # if sort_column == "hand_landmarks_array":
    #     print(f"prepping {sort_column} for {CLUSTER1}")
    #     print(df_segment[source_col].head())
    #     print(df_segment[source_col][0])
    #     print(len(df_segment[source_col][0]))
    #     # df_segment[sort_column] = df_segment["left_hand_landmarks_norm"].apply(lambda x: sort.prep_enc(x, structure="list3")) + df_segment["right_hand_landmarks_norm"].apply(lambda x: sort.prep_enc(x, structure="list")) # swittching to 3d
    #     df_segment[sort_column] = df_segment[source_col].apply(lambda x: sort.prep_enc(x, structure="list3"))
    #     print(sort_column, df_segment[sort_column].head())

    if sort_column == "body_landmarks_array":
        print(f"prepping {sort_column} for {CLUSTER1}")
        print(df_segment['body_landmarks_normalized'].head())
        df_segment[sort_column] = df_segment["body_landmarks_normalized"].apply(lambda x: sort.prep_enc(x, structure="list")) # swittching to 3d
        print(sort_column, df_segment[sort_column].head())
            # if USE_HEAD_POSE:
            #     df_segment = df_segment.apply(sort.weight_face_pose, axis=1)            
            #     head_columns = ['face_x', 'face_y', 'face_z', 'mouth_gap']

            #     # Add the face_x, face_y, face_z, and mouth_gap to the body_landmarks_array
            #     df_segment["body_landmarks_array"] = df_segment.apply(
            #         lambda row: row["body_landmarks_array"] + [row[col] for col in head_columns] if isinstance(row["body_landmarks_array"], list) else row["body_landmarks_array"],
            #         axis=1
            #     )            
            #     # print("body_landmarks_array after adding head pose", df_segment["body_landmarks_array"])
        
    if sort.ARM_HAND_BLOCKS:
        _is_fusion_vec = ("fusion" in _sort_type) or is_multislot_obj_bbox_mode
        if _is_fusion_vec and "obj_bbox_fusion_list" in df_segment.columns:
            df_segment = add_arm_hand_blocks(df_segment, sort.counter_dict.get("add_arms", False), sort_type=_sort_type, is_multislot_obj_bbox_mode=is_multislot_obj_bbox_mode)
        elif _sort_type in ("body3D", "ArmsPoses3D") and "body_landmarks_array" in df_segment.columns:
            df_segment = add_arm_hand_blocks(df_segment, sort.counter_dict.get("add_arms", False), sort_type=_sort_type)

    if USE_HEAD_POSE:
        pass

    if sort_column == "body_landmarks_array" and DROP_LOW_VIS:

        # if planar_body drop rows where self.BODY_LMS are low visibility
        df_segment['hand_visible'] = df_segment.apply(lambda row: any(sort.test_landmarks_vis(row)), axis=1)

        # delete rows where hand_visible is false
        df_segment = df_segment[df_segment['hand_visible'] == True].reset_index(drop=True)
        # df_segment = df_segment[df_segment['hand_visible'] == True]
        print("df_segment length visible hands", len(df_segment.index))

    return df_segment

def generate_cropped_image(img, context):
    """Generate a crop and return a structured status without sequence validation."""
    if not context or not context.get("is_valid"):
        return None, "failed"

    face_landmarks = context.get("face_landmarks")
    bbox = context.get("bbox")
    geometry = context.get("geometry")
    use_pure_geometry = context.get("use_pure_geometry", False)
    upscale_model = context.get("upscale_model")
    if face_landmarks is None or bbox is None:
        return None, "failed"

    if use_pure_geometry and geometry and geometry.get("is_valid"):
        if sort.EXPAND:
            cropped_image, resize = sort.expand_image_from_geometry(
                geometry,
                upscale_model=upscale_model,
            )
            if cropped_image is None:
                return None, "failed"
            if FULL_BODY or AUTO_EDGE_CROP:
                print(f'[generate_cropped_image] use_pure_geometry: running AUTO_EDGE_CROP because FULL_BODY {FULL_BODY} or AUTO_EDGE_CROP {AUTO_EDGE_CROP} is True')
                cropped_image = sort.auto_edge_crop_from_geometry(
                    bbox,
                    cropped_image,
                    resize,
                    geometry.get("face_height"),
                )
            else:
                cropped_image = sort.crop_whitespace(cropped_image)
            if cropped_image is None:
                return None, "failed"
            return cropped_image, "ok"

        crop_data = context.get("crop_data") or sort.compute_scalable_crop_data(geometry)
        cropped_image, is_inpaint = sort.crop_image_from_geometry(
            geometry,
            crop_data=crop_data,
            upscale_model=upscale_model,
        )
        if cropped_image is None and is_inpaint:
            return None, "needs_inpaint"
        if cropped_image is None:
            return None, "failed"
        return cropped_image, "ok"

    if sort.EXPAND:
        cropped_image, resize = sort.expand_image(img, face_landmarks, bbox)
        if cropped_image is None:
            return None, "failed"
        if FULL_BODY or AUTO_EDGE_CROP:
            print(f'[generate_cropped_image] if sort.EXPAND: running AUTO_EDGE_CROP because FULL_BODY {FULL_BODY} or AUTO_EDGE_CROP {AUTO_EDGE_CROP} is True')
            cropped_image = sort.auto_edge_crop(bbox, cropped_image, resize)
        else:
            # crop the expanded image back down based on incremental dimensions
            cropped_image = sort.crop_whitespace(cropped_image)
        if cropped_image is None:
            return None, "failed"
        return cropped_image, "ok"

    cropped_image, is_inpaint = sort.crop_image(img, face_landmarks, bbox)
    if cropped_image is None and is_inpaint:
        return None, "needs_inpaint"
    if cropped_image is None:
        return None, "failed"
    if is_inpaint:
        return None, "needs_inpaint"
    return cropped_image, "ok"

def const_imgfilename_NN(UID, df, imgfileprefix, counter_state=None):
    # print("filename", filename)
    # UID = filename.split('-id')[-1].split("/")[-1].replace(".jpg","")
    # print("UID ",UID)
    counter_state = counter_state if counter_state is not None else sort.counter_dict
    counter_str = str(counter_state["counter"]).zfill(len(str(df.size)))  # Add leading zeros to the counter
    imgfilename = imgfileprefix+"_"+str(counter_str)+"_"+str(UID)+".jpg"
    print("imgfilename ",imgfilename)
    return imgfilename

def fetch_selfie_bbox(target_image_id):
    select_image_ids_query = (select(ImagesBackground.image_id,ImagesBackground.selfie_bbox,ImagesBackground.is_left_shoulder, ImagesBackground.is_right_shoulder).filter(ImagesBackground.image_id == target_image_id))

    result = session.execute(select_image_ids_query).fetchall()
    image_id,selfie_bbox,is_left_shoulder,is_right_shoulder=result[0]
    # print("before json selie bbox",selfie_bbox,type(selfie_bbox))
    if type(selfie_bbox)==str:
        selfie_bbox=json.loads(selfie_bbox)
    # print("after json selie bbox",selfie_bbox,type(selfie_bbox))
    ##making cutoffs##
    if selfie_bbox:
        selfie_bbox["left"]=np.minimum(selfie_bbox["left"],BLUR_THRESH_MAX["left"])
        selfie_bbox["right"]=np.minimum(selfie_bbox["right"],BLUR_THRESH_MAX["right"])
        selfie_bbox["bottom"]=np.minimum(selfie_bbox["bottom"],BLUR_THRESH_MAX["bottom"])
        selfie_bbox["top"]=np.minimum(selfie_bbox["top"],BLUR_THRESH_MAX["top"])

        selfie_bbox["left"]=np.maximum(selfie_bbox["left"],BLUR_THRESH_MIN["left"])
        selfie_bbox["right"]=np.maximum(selfie_bbox["right"],BLUR_THRESH_MIN["right"])
        selfie_bbox["bottom"]=np.maximum(selfie_bbox["bottom"],BLUR_THRESH_MIN["bottom"])
        selfie_bbox["top"]=np.maximum(selfie_bbox["top"],BLUR_THRESH_MIN["top"])

    else:
        print("selfie bbox calculation not done")
    return selfie_bbox, is_left_shoulder,is_right_shoulder


def merge_inpaint(inpaint_image,img,extended_img,extension_pixels,selfie_bbox,blur_radius=BLUR_RADIUS):
    is_consistent = is_ext_UL_consistent = is_ext_top_consistent = is_inpaint_UL_consistent = is_inpaint_top_consistent = False
    height, width = img.shape[:2]
    top, bottom, left, right = extension_pixels["top"], extension_pixels["top"]+height, extension_pixels["left"],extension_pixels["left"]+width
    print("top, bottom, left, right", top, bottom, left, right)
    try: 
        selfie_top, selfie_bottom, selfie_left, selfie_right = selfie_bbox["top"], selfie_bbox["top"]+height, selfie_bbox["left"],selfie_bbox["left"]+width
    except: 
        print("selfie_bbox is None, returning None,None")
        return None, None
    # test to see if top strip is consistent -- eg a seamless background
    area = [0,selfie_top],[0,width]
    if area[0][1] > 0 and area[1][1] > 0:
        is_consistent = sort.test_consistency(img,area)
    print("is_consistent", is_consistent)

    corners = sort.define_corners(extension_pixels,img.shape)
    if corners["top_left"]:
        # doubling test area, to compare it to areas around it
        test_corner = [[corners["top_left"][0][0],io.oddify(corners["top_left"][0][1]*1.5)],[corners["top_left"][1][0],io.oddify(corners["top_left"][1][1]*1.5)]]
        if test_corner[0][1] > 0 and test_corner[1][1] > 0:
            is_ext_UL_consistent = sort.test_consistency(extended_img,test_corner,10)
            is_inpaint_UL_consistent = sort.test_consistency(inpaint_image,test_corner,10)
        test_top = [[0,top+selfie_top],[0,inpaint_image.shape[1]]]
        if test_top[0][1] > 0 and test_top[1][1] > 0:                        
            is_ext_top_consistent = sort.test_consistency(extended_img,test_top,10)
            is_inpaint_top_consistent = sort.test_consistency(inpaint_image,test_top,10)
    print("is_ext_UL_consistent", is_ext_UL_consistent)

    mask_top = np.zeros(np.shape(inpaint_image))
    mask_left = np.zeros(np.shape(inpaint_image))
    mask_bottom = np.zeros(np.shape(inpaint_image))
    mask_right = np.zeros(np.shape(inpaint_image))

    mask_top[:top,:] = [255,255,255]
    mask_left[:,:left] = [255,255,255]
    mask_bottom[bottom:,:] = [255,255,255]
    mask_right[:,right:] = [255,255,255]

    blur_radius_left=io.oddify(selfie_left*blur_radius)
    blur_radius_right=io.oddify(selfie_right*blur_radius)
    blur_radius_top=io.oddify(extension_pixels['top']*blur_radius)
    blur_radius_bottom=io.oddify(extension_pixels['bottom']*blur_radius)
    
    mask_left = cv2.blur(mask_left, (blur_radius_left, 1))
    mask_right = cv2.blur(mask_right, (blur_radius_right, 1))
    mask_top = cv2.blur(mask_top, (1, blur_radius_top))
    mask_bottom = cv2.blur(mask_bottom, (1, blur_radius_bottom))

    # print("extension_pixels", extension_pixels)
    # print("selfie_bbox", selfie_bbox)

    # add the masks, keeping whites white, and allowing blacks to get full black
    mask=np.maximum(mask_left+mask_right,mask_top+mask_bottom)
    # cv2.imshow('mask', mask)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # correction mask
    # if top is all same color, then don't use inpaint, leave mask black and use CV2
    if is_consistent and is_ext_UL_consistent and is_ext_top_consistent:
        if top <= 10:
            print("small top", top)
            invert_dist = selfie_top
            invert_blur = io.oddify(invert_dist/2)
        else: 
            invert_dist = top*2
            invert_blur = blur_radius_top
        print("invert_dist, invert_blur", invert_dist, invert_blur)
        mask_top_invert = np.zeros(np.shape(inpaint_image))
        mask_top_invert[:invert_dist,:] = [255,255,255]
        mask_top_invert = cv2.blur(mask_top_invert, (1, invert_blur))
        # mask_top_invert = cv2.bitwise_not(mask_top_invert) 
        # cv2.imshow("mask_top_invert",mask_top_invert)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # mask=np.minimum(mask,mask_top_invert)
        mask=mask-mask_top_invert
        mask = np.where(mask < 0, 0, mask) # zero out any negative numbers
    elif not is_inpaint_UL_consistent and not is_inpaint_top_consistent:
        return None, None
    # increase the white values by 4x, while keeping the black at 0
    # did this get lost???????
    
    # Expand the mask dimensions to match the image
    inpaint_merge = extended_img * (1 - mask / 255) + (mask / 255) * inpaint_image
    inpaint_merge=np.array(inpaint_merge,dtype=np.uint8)
    return inpaint_merge, mask

def extend_cv2(extended_img,mask,iR=3,method="NS"):
    if method=="NS":
        flags=cv2.INPAINT_NS
    elif method=="TELEA":
        flags=cv2.INPAINT_TELEA
    else:print("BRO!!! chose either NS or TELEA ")
    inpaint = cv2.inpaint(extended_img, mask, flags=flags, inpaintRadius=iR)
    return inpaint

def shift_bbox(bbox, extension_pixels):
    # if sort.VERBOSE:print("extension_pixelssssssssssssssssssssssssss",extension_pixels)
    x0,y0=extension_pixels["left"],extension_pixels["top"]
    print("before shifting",bbox)
    bbox['left']   = bbox['left']   + x0
    bbox['right']  = bbox['right']  + x0
    bbox['top']    = bbox['top']    + y0
    bbox['bottom'] = bbox['bottom'] + y0
    # shift sort.nose_2d by the same amount
    nose_2d_list = list(sort.nose_2d)
    nose_2d_list[0] = nose_2d_list[0] + x0
    nose_2d_list[1] = nose_2d_list[1] + y0
    sort.nose_2d = tuple(nose_2d_list)
    if sort.VERBOSE:print("after shifting",bbox)
    return bbox

def format_multiplier_for_cache_path(multiplier_values, places=4):
    """Format a list of multiplier floats into a cache-path-safe string."""
    def format_one(value):
        rounded = round(float(value), places)
        text_value = f"{rounded:.{places}f}".rstrip("0").rstrip(".")
        if "." not in text_value:
            text_value += ".0"
        return text_value
    return '_'.join(format_one(value) for value in multiplier_values)




def get_cache_root_for_base_folder(base_folder):
    """Return the root for cache files, optionally redirecting to a dedicated SSD cache area."""
    print(f"[get_cache_root_for_base_folder] base_folder: {base_folder}, CACHE_ROOT_OVERRIDE: {CACHE_ROOT_OVERRIDE}")
    if not base_folder:
        return None
    if CACHE_ROOT_OVERRIDE:
        source_leaf = os.path.basename(base_folder)
        return os.path.join(CACHE_ROOT_OVERRIDE, source_leaf)
    return os.path.dirname(base_folder)


def resolve_row_io_paths(row):
    """Resolve source and cache paths for a row without mutating shared state."""
    def get_row_source_path_value(row_obj):
        path_fields = ["filepath", "file_path", "image_path", "path", "local_path", "source_path"]
        for field in path_fields:
            value = row_obj.get(field, None)
            if isinstance(value, str):
                value = value.strip()
                if value and value.lower() != "nan":
                    return value
        return None

    explicit_path = get_row_source_path_value(row)
    source_path = None
    if explicit_path:
        if os.path.isabs(explicit_path):
            source_path = explicit_path
        else:
            folder_value = row.get('folder', None)
            if isinstance(folder_value, str) and folder_value.strip() and folder_value.lower() != "nan":
                source_path = os.path.join(folder_value, explicit_path)
            else:
                source_path = explicit_path
    else:
        # fallback to legacy source path construction
        if IS_SSD and SegmentFolder is not None:
            source_path = os.path.join(SegmentFolder, os.path.basename(io.folder_list[row['site_name_id']]), row['imagename'])
        else:
            source_path = os.path.join(io.folder_list[row['site_name_id']], row['imagename'])

    source_folder = os.path.dirname(source_path) if source_path else None
    source_image_name = row.get('imagename', None)
    if not isinstance(source_image_name, str) or not source_image_name.strip() or source_image_name.lower() == "nan":
        source_image_name = os.path.basename(source_path) if source_path else None

    folder_value = row.get('folder', None)
    if isinstance(folder_value, str) and folder_value.strip() and folder_value.lower() != "nan":
        base_folder = folder_value
    elif source_folder:
        base_folder = source_folder
    else:
        base_folder = None
    print(f"[resolve_row_io_paths] source_path: {source_path}, source_folder: {source_folder}, source_image_name: {source_image_name}, base_folder: {base_folder}")
    cropped_cache_file = None
    inpaint_cache_file = None
    aspect_ratio = format_multiplier_for_cache_path(sort.image_edge_multiplier)
    if base_folder and source_image_name:
        folder_root = get_cache_root_for_base_folder(base_folder)
        folder_name = os.path.basename(base_folder)
        if folder_root is None:
            folder_root = os.path.dirname(base_folder)
        if INPAINT_COLOR:
            cropped_cache_file = os.path.join(folder_root, folder_name + "_cropped_" + INPAINT_COLOR + "_" + aspect_ratio, source_image_name)
            inpaint_cache_file = os.path.join(folder_root, folder_name + "_inpaint_" + INPAINT_COLOR + "_" + aspect_ratio, source_image_name)
        else:
            cropped_cache_file = os.path.join(folder_root, folder_name + "_cropped_" + aspect_ratio, source_image_name)
            inpaint_cache_file = os.path.join(folder_root, folder_name + "_inpaint_" + aspect_ratio, source_image_name)

    return {
        "source_path": source_path,
        "source_folder": source_folder,
        "source_image_name": source_image_name,
        "base_folder": base_folder,
        "aspect_ratio": aspect_ratio,
        "cropped_cache_file": cropped_cache_file,
        "inpaint_cache_file": inpaint_cache_file,
    }


def load_source_image_for_row(row, io_paths):
    """Load source image and preserve existing debug drawing/trim behavior."""
    open_path = io_paths["source_path"]
    img = cv2.imread(open_path)
    if img is None:
        print(f"failed to open image at {open_path}")
        return None
    print("just opened image shape", img.shape)

    if DRAW_TEST_LMS:
        print("about to draw landmarks, subset", sort.SUBSET_LANDMARKS)
        landmarks_2d = sort.get_landmarks_2d(row['left_hand_landmarks'], sort.SUBSET_LANDMARKS, "list")
        landmarks_2d2 = sort.get_landmarks_2d(row['right_hand_landmarks'], sort.SUBSET_LANDMARKS, "list")
        landmarks_2d = landmarks_2d + landmarks_2d2
        print("landmarks_2d before drawing", landmarks_2d)
        img = sort.draw_point(img, landmarks_2d, index=0)

    if row["site_name_id"] in [2, 9]:
        if VERBOSE:
            print("shutter alamy trimming at the bottom")
        img = sort.trim_bottom(img, row["site_name_id"])

    return img


def prepare_crop_context(img, row):
    """Build row-local crop context dict (Option A scaffolding)."""
    context = {
        "image": img,
        "h": img.shape[0],
        "w": img.shape[1],
        "face_landmarks": row.get('face_landmarks', None),
        "bbox": row.get('bbox', None),
        "current_image_id": row.get('image_id', None),
        "yaw": row.get('yaw', None),
        "roll": row.get('roll', None),
        "pitch": row.get('pitch', None),
        "nose_2d": None,
        "face_height": None,
        "geometry": None,
        "crop_data": None,
        "use_pure_geometry": False,
        "upscale_model": None,
        "is_valid": False,
    }

    try:
        context["is_valid"] = context["bbox"] is not None and context["face_landmarks"] is not None
        if not context["is_valid"]:
            return context

        if row.get("_cache_use_pure_geometry"):
            geometry = sort.compute_face_geometry(img, context["face_landmarks"], context["bbox"])
            context["geometry"] = geometry
            context["use_pure_geometry"] = geometry is not None and geometry.get("is_valid", False)
            if context["use_pure_geometry"]:
                context["nose_2d"] = geometry.get("nose_2d")
                context["face_height"] = geometry.get("face_height")
                if not sort.EXPAND:
                    context["crop_data"] = sort.compute_scalable_crop_data(geometry)
            else:
                context["is_valid"] = False
        else:
            # Keep sequence-mode behavior on the legacy mutating path.
            sort.get_image_face_data(img, context["face_landmarks"], context["bbox"])
            context["nose_2d"] = getattr(sort, "nose_2d", None)
            context["face_height"] = getattr(sort, "face_height", None)
    except Exception:
        print(traceback.format_exc())
        print("prepare_crop_context failed")

    return context


def linear_test_df(df_sorted, itter=None, counter_state=None, max_rows=None):

    if counter_state is not None:
        # Transitional hook: allow callers to pass explicit state while legacy
        # sort internals continue reading sort.counter_dict.
        sort.counter_dict = counter_state

    if DO_ENRICH_IMAGE_METAS: df_sorted = enrich_image_metas(df_sorted)

    linear_test_start = time.perf_counter()
    assembly_stats = {
        "rows_total": int(len(df_sorted)),
        "rows_saved": 0,
        "rows_write_failed": 0,
        "cache_hit_rows": 0,
        "cache_miss_rows": 0,
        "skip_face_rows": 0,
        "cache_hit_validate": 0.0,
        "cache_hit_read": 0.0,
        "cache_hit_paircheck": 0.0,
        "source_load": 0.0,
        "crop_generate": 0.0,
        "inpaint": 0.0,
        "cache_write": 0.0,
        "output_write": 0.0,
        "metas_write": 0.0,
    }

    def add_assembly_timing(stage, elapsed):
        assembly_stats[stage] = assembly_stats.get(stage, 0.0) + float(elapsed)

    sort.reset_face_pair_stats()

    if max_rows is not None and int(max_rows) <= 0:
        print("[MODE1 LIMIT] run-wide row limit reached; skipping assembly")
        return 0

    def resolve_source_image_path(row):
        return resolve_row_io_paths(row)["source_path"]

    def get_cropped_cache_file(row):
        return resolve_row_io_paths(row)["cropped_cache_file"]

    def validate_generated_crop_for_sequence(cropped_image, crop_status, current_image_id):
        """Apply pair validation and counter updates to generated crops."""
        is_face = None

        if sort.counter_dict["first_run"] is False and sort.counter_dict["last_image"] is None:
            print(" ><><>< YIKES, last_image is None ><><>< ")

        if crop_status == "ok" and cropped_image is not None:
            if SKIP_PAIRCHECK:
                sort.counter_dict["first_run"] = False
                sort.counter_dict["good_count"] += 1
                return cropped_image, False
            if VERBOSE:
                print("have a cropped image trying to save", cropped_image.shape)
            try:
                if sort.counter_dict["first_run"] is False:
                    if VERBOSE:
                        print("testing is_face")
                    if SORT_TYPE not in ("planar_body", "body3D"):
                        if VERBOSE:
                            print("testing is_face to see if the two make a face")
                            print("last_image shape:", sort.counter_dict["last_image"].shape)
                            print("cropped_image shape:", cropped_image.shape)
                        is_face = sort.test_or_lookup_face_pair(
                            sort.counter_dict["last_image"],
                            cropped_image,
                            current_image_id,
                        )
                    else:
                        print("skipping is_face test")
                        is_face = True
                else:
                    print("first round, skipping the pair test")
            except Exception:
                print("last_image try failed")

            if is_face or sort.counter_dict["first_run"]:
                sort.counter_dict["first_run"] = False
                sort.counter_dict["good_count"] += 1
                return cropped_image, False

            sort.counter_dict["isnot_face_count"] += 1
            print("pair do not make a face, skipping <<< [validate_generated_crop_for_sequence]")
            return None, True

        if crop_status == "needs_inpaint":
            print("bad crop, will try inpainting and try again")
            sort.counter_dict["inpaint_count"] += 1
            return None, False

        if sort.counter_dict["first_run"]:
            print("first run, but bad first image")
            sort.counter_dict["cropfail_count"] += 1
            return None, False

        print("no image or resize to great, trying next")
        sort.counter_dict["cropfail_count"] += 1
        return None, True

    def validate_cached_cropped(cached_img, current_image_id, cached_cache_file=None):
        """Run pair-test validation for a pre-cropped cache hit without recropping."""
        if SKIP_PAIRCHECK:
            sort.counter_dict["first_run"] = False
            sort.counter_dict["good_count"] += 1
            return (cached_cache_file if cached_cache_file is not None else cached_img), False

        if cached_img is None:
            return None, True

        is_face = None
        if sort.counter_dict["first_run"] is False and sort.counter_dict["last_image"] is None:
            print(" ><><>< YIKES, last_image is None ><><>< ")

        try:
            if sort.counter_dict["first_run"] is False:
                if VERBOSE:
                    print("testing is_face for cached cropped image")
                if SORT_TYPE not in ("planar_body", "body3D"):
                    is_face = sort.test_or_lookup_face_pair(
                        sort.counter_dict["last_image"],
                        cached_img,
                        current_image_id,
                    )
                else:
                    print("failed is_face test")
            else:
                print("first round, skipping the pair test")
        except Exception:
            print("last_image try failed")

        if is_face or sort.counter_dict["first_run"]:
            sort.counter_dict["first_run"] = False
            sort.counter_dict["good_count"] += 1
            return cached_img, False

        sort.counter_dict["isnot_face_count"] += 1
        print("pair do not make a face, skipping <<< [validate_cached_cropped]")
        return None, True

    def save_image_metas(row):
        # print(f'counter dict is {sort.counter_dict}')
        if sort.VERBOSE: print("row", row)
        if sort.VERBOSE: print("save_image_metas for use in TTS")
        if sort.VERBOSE: print("saving installation metas")
        installation_metas = {
            "cluster_no": sort.counter_dict["cluster_no"],
            "hsv_no": sort.counter_dict["hsv_no"],
            "pose_no": sort.counter_dict["pose_no"]
        }
        installation_metas_path = os.path.join(sort.counter_dict["outfolder"],INSTALLATION_METAS_FILE)
        io.write_csv(installation_metas_path, installation_metas)   

        # parent_row = df_segment[df_segment['image_id'] == row['image_id']]
        # image_id = parent_row['image_id'].values[0] #NON NN
        image_id = row['image_id']
        if row['description']: description = row['description']
        else: description = None
        topic_id = row.get('topic_id', None)
        topic_score = row.get('topic_score', 0)
        detection_count = row.get('detection_count', 0)    
        detections_json = row.get('detections_json', 0)   
        # use image_id to retrieve description from mysql database 
        # this is temporary until I resegment the images with description in the segment
        # try:
        #     description = session.query(Images.description).filter(Images.image_id == image_id).first()
        # except Exception as e:
        #     traceback.print_exc()
        #     print(str(e))
        # description = parent_row['description'].values[0]
        if IS_TOPICS or IS_ONE_TOPIC:
            if description is None:
                print("no description, skipping")
                description = None
            else:
                description = description
            metas = [image_id, description, topic_score, detection_count, detections_json, topic_id]
            
            metas_path = os.path.join(sort.counter_dict["outfolder"],METAS_FILE)
            io.write_csv(metas_path, metas)
            
        # print(image_id, description[0], topic_score)
        # return([image_id, description[0], topic_score])

    def in_out_paint(img, row):
        def check_extension(shape, extension_pixels, threshold):
            key = 0
            for index, (key, value) in enumerate(extension_pixels.items()):
                if index in [0,2]: dim = shape[0]
                else: dim = shape[1]
                ratio_factor = extension_pixels[key] / dim
                print("ratio_factor", ratio_factor)
                if ratio_factor > threshold[key]:
                    if VERBOSE: print("extension too big, not inpainting")
                    return False
            if VERBOSE: print("extension is big, going to be inpainting")
            return True

        cropped_image = None
        face_diff=None
        bailout=False
        extension_pixels=sort.get_extension_pixels(img)
        if sort.VERBOSE:print("extension_pixels",extension_pixels)
        # inpaint_file=os.path.join(os.path.join(os.path.dirname(row['folder']), "inpaint", os.path.basename(row['folder'])),row['filename'])
        # aspect_ratio = '_'.join(sort.image_edge_multiplier)
        aspect_ratio = format_multiplier_for_cache_path(sort.image_edge_multiplier)
        source_path = resolve_source_image_path(row)
        source_image_name = row.get('imagename', None)
        if not isinstance(source_image_name, str) or not source_image_name.strip() or source_image_name.lower() == "nan":
            source_image_name = os.path.basename(source_path)
        folder_value = row.get('folder', None)
        if isinstance(folder_value, str) and folder_value.strip() and folder_value.lower() != "nan":
            base_folder = folder_value
        else:
            base_folder = os.path.dirname(source_path)
        folder_root = os.path.dirname(base_folder)
        folder_name = os.path.basename(base_folder)
        if INPAINT_COLOR:
            inpaint_file=os.path.join(folder_root, folder_name+"_inpaint_"+INPAINT_COLOR+"_"+aspect_ratio,source_image_name)
            cropped_file=os.path.join(folder_root, folder_name+"_cropped_"+INPAINT_COLOR+"_"+aspect_ratio,source_image_name)
        else:
            inpaint_file=os.path.join(folder_root, folder_name+"_inpaint_"+aspect_ratio,source_image_name)
            cropped_file=os.path.join(folder_root, folder_name+"_cropped_"+aspect_ratio,source_image_name)
        print("inpaint_file", inpaint_file)
        print("cropped_file", cropped_file)
        if USE_PAINTED and os.path.exists(cropped_file):
            if sort.VERBOSE: print("cropped cache exists, loading image",cropped_file)
            cached_cropped_image = cv2.imread(cropped_file)
            cropped_image, skip_face = validate_cached_cropped(cached_cropped_image, row['image_id'])
            if sort.VERBOSE: print("cropped cache validated", cropped_image is not None)
            return cropped_image, face_diff
        elif USE_PAINTED and os.path.exists(inpaint_file):
            if sort.VERBOSE: print("legacy inpaint cache exists, loading image",inpaint_file)
            inpaint_image=cv2.imread(inpaint_file)
        else:
            if sort.VERBOSE: print("path doesnt exist, in_out_painting now")
            # print("maxkey", maxkey)
            # print("extension_pixels[maxkey]", extension_pixels[maxkey])
            ##################
            selfie_bbox, is_left_shoulder,is_right_shoulder=fetch_selfie_bbox(row['image_id'])
            print("selfie_bbox", selfie_bbox)
            if selfie_bbox is not None and selfie_bbox["left"]==0 and not INPAINT_COLOR: 
                if VERBOSE: print("head hits the top of the image, skipping -------------------> bailout !!!!!!!!!!!!!!!!!")
                do_inpaint = False
                bailout=True
            # no longer skipping because I trim above
            # elif row["site_name_id"] == 2 and extension_pixels["bottom"]>0: 
            #     if VERBOSE: print("shutter at the bottom, skipping -------------------> bailout !!!!!!!!!!!!!!!!!")
            #     do_inpaint = False
            #     bailout=True
            elif is_left_shoulder or is_right_shoulder: 
                # if the selfie bbox is touching the R/L side of the image
                # but doesn't reach the bottom, it means there is a shoulder in the image
                # do_inpaint, but lower the threshold on left and right
                do_inpaint = check_extension(img.shape, extension_pixels, INPAINT_MAX_SHOULDERS)
                pass
            else:
                do_inpaint = check_extension(img.shape, extension_pixels, INPAINT_MAX)
            ##################
            if do_inpaint and not bailout:
                directory = os.path.dirname(inpaint_file)
                # Only create debug inpaint directory when we are actually writing debug artifacts.
                if SAVE_IMG_PROCESS and not os.path.exists(directory):
                    os.makedirs(directory)
                # maxkey = max(extension_pixels, key=lambda y: abs(extension_pixels[y]))

                if INPAINT_COLOR:
                    print("going to inpaint black")
                    extended_img,mask,cornermask=sort.prepare_mask(img,extension_pixels,color=INPAINT_COLOR)
                    # if the image is black, then use the black image as the inpaint
                    # this is to avoid using a white image for the inpaint
                    # Fill the extended area with black instead of inpainting
                    inpaint_image = extended_img.copy()
                    # Set the masked (extended) area to black
                    # inpaint_image[mask > 0] = 0
                    print("just inpaint black", inpaint_image.shape)
                else:
                    print("inpainting small extension")
                    # extimg is 50px smaller and mask is 10px bigger
                    extended_img,mask,cornermask=sort.prepare_mask(img,extension_pixels)
                    if SAVE_IMG_PROCESS:
                        cv2.imwrite(inpaint_file+"1_prepmask.jpg",extended_img)
                        cv2.imwrite(inpaint_file+"2_mask.jpg",mask)
                        cv2.imwrite(inpaint_file+"2.5_cornermask.jpg",cornermask)
                    extended_img=extend_cv2(extended_img,mask,iR=3,method="NS")
                    if SAVE_IMG_PROCESS: cv2.imwrite(inpaint_file+"3_extendcv2.jpg",extended_img)
                    
                    extended_img=extend_cv2(extended_img,cornermask,iR=3,method="TELEA")
                    if SAVE_IMG_PROCESS: cv2.imwrite(inpaint_file+"3.5_extendcv2_corners.jpg",extended_img)

                    inpaint_image=sort.extend_lama(extended_img, mask, downsampling_scale = 8)
                    print("inpaint_image shape after black OR lama extend",np.shape(inpaint_image))
                    # inpaint_image = inpaint_image[y:y+h, x:x+w]
                    inpaint_image = inpaint_image[0:np.shape(extended_img)[0],0:np.shape(extended_img)[1]]
                    # inpaint_image = cv2.crop(inpaint_image, (np.shape(extended_img)[1],np.shape(extended_img)[0]))
                    print("inpaint_image shape after transform",np.shape(inpaint_image))
                    print("extended_img shape after transform",np.shape(extended_img))                
                    if SAVE_IMG_PROCESS: cv2.imwrite(inpaint_file+"4_premerge.jpg",inpaint_image)

                    ### use inpainting for the extended part, but use original for non extend to keep image sharp ###
                    # inpaint_image[extension_pixels["top"]:extension_pixels["top"]+np.shape(img)[0],extension_pixels["left"]:extension_pixels["left"]+np.shape(img)[1]]=img
                    # move the boundary of the blur in 50px
                    ########
                    # inpaint_image=merge_inpaint(inpaint_image,img,extended_img,extension_pixels)
                    inpaint_image, blurmask = merge_inpaint(inpaint_image,img,extended_img,extension_pixels,selfie_bbox)
                    # cv2.imwrite(inpaint_file+"5_aftmerge.jpg",inpaint_image)
                    # cv2.imshow('inpaint_image', inpaint_image)
                    # cv2.waitKey(0)
                    # cv2.destroyAllWindows()
                if inpaint_image is not None:
                    print("we have an inpaint_image")
                    if SAVE_IMG_PROCESS:  cv2.imwrite(inpaint_file+"6_blurmask.jpg",blurmask)
                    ########
                    if SAVE_IMG_PROCESS: cv2.imwrite(inpaint_file+"_inpaint.jpg",inpaint_image) #for testing out
                    print("shape of inpaint_image",np.shape(inpaint_image))
                    print("inpainting done", inpaint_file,"shape",np.shape(inpaint_image))
                else: 
                    print("inpainting failed")
                    bailout=True
            elif check_extension(img.shape, extension_pixels, OUTPAINT_MAX) and OUTPAINT:
                print("outpainting medium extension")
                inpaint_image=outpaint(img,extension_pixels,downsampling_scale=1,prompt="",negative_prompt="")
            else:
                print("too big to inpaint -- attempting to bailout")
                # inpaint_image=0
                bailout=True
        if not bailout:
            print("not bailing out, going to generate crop from inpainted image")
            bbox = shift_bbox(row['bbox'], extension_pixels)
            # Build a context for the inpainted image so generate_cropped_image can work on it.
            # Note: shift_bbox mutates sort.nose_2d as a side effect (thread-safety audit point).
            inpaint_crop_context = {
                "is_valid": True,
                "face_landmarks": row['face_landmarks'],
                "bbox": bbox,
                "current_image_id": row.get('image_id', None),
                "yaw": row.get('yaw', None),
                "roll": row.get('roll', None),
                "pitch": row.get('pitch', None),
            }
            cropped_image, crop_status = generate_cropped_image(inpaint_image, inpaint_crop_context)
            if sort.VERBOSE: print("inpainting crop done", "status:", crop_status, "shape:", np.shape(cropped_image))
            if crop_status != "ok" or cropped_image is None:
                print("still failed after inpaint crop; you're probably shifting both landmarks and bbox, only bbox needs to be shifted")
            if cropped_image is not None:
                cropped_dir = os.path.dirname(cropped_file)
                if not os.path.exists(cropped_dir):
                    os.makedirs(cropped_dir)
                cropped_write_ok = cv2.imwrite(cropped_file, cropped_image)
                if cropped_write_ok and sort.VERBOSE:
                    print("saved cropped cache", cropped_file)
                elif not cropped_write_ok:
                    print(
                        f"[write-fail] inpaint cropped cache write failed image_id={row.get('image_id', '?')} "
                        f"path={cropped_file} shape={getattr(cropped_image, 'shape', None)}"
                    )
            # Return the raw crop; caller is responsible for pair validation.
            return cropped_image, crop_status

        return None, "bailout"

    # def trim_bottom(img, site_name_id):
    #     if VERBOSE: print("trimming bottom")
    #     if site_name_id == 2: trim = 100
    #     elif site_name_id == 9: trim = 90
    #     img = img[0:img.shape[0]-trim, 0:img.shape[1]]
    #     return img
    
    #itter is a cap, to stop the process after a certain number of rounds
    print('linear_test_df writing images for this many images:', len(df_sorted))
    imgfileprefix = f"X{str(sort.XLOW)}-{str(sort.XHIGH)}_Y{str(sort.YLOW)}-{str(sort.YHIGH)}_Z{str(sort.ZLOW)}-{str(sort.ZHIGH)}_{sort.counter_dict['cluster_no']}"
    print(imgfileprefix)
    print("first row", df_sorted.iloc[0])
    if sort.ORIGIN == 6: sort.NOSE_BRIDGE_DIST = sort.calc_nose_bridge_dist(df_sorted.iloc[0]['face_landmarks'])    
    # print("nose bridge dist", sort.NOSE_BRIDGE_DIST)
    good = 0
    cluster_file_rows = []
    # img_list = []
    metas_list = []
    description = None
    cropped_image = np.array([-10])
    rows_processed = 0
    for index, row in df_sorted.iterrows():
        if max_rows is not None and rows_processed >= int(max_rows):
            break
        rows_processed += 1
        print('-- linear_test_df [-] in loop, index is', str(index))
        if sort.VERBOSE: print("row", row)
        sort.this_nose_bridge_dist = None
        try:
            # Open the Image
            imgfilename = const_imgfilename_NN(row['image_id'], df_sorted, imgfileprefix)
            outpath = os.path.join(sort.counter_dict["outfolder"],imgfilename)

            used_cached_cropped = False
            skip_face = False
            face_diff = None
            img = None

            io_paths = resolve_row_io_paths(row)
            cropped_cache_file = io_paths["cropped_cache_file"]
            if USE_PAINTED and cropped_cache_file and os.path.exists(cropped_cache_file):
                if sort.VERBOSE:
                    print("linear_test_df cache hit, loading cropped image", cropped_cache_file)
                cache_hit_t0 = time.perf_counter()
                cache_hit_read_elapsed = 0.0
                cache_hit_pair_elapsed = 0.0
                if SKIP_PAIRCHECK:
                    cropped_image, skip_face = validate_cached_cropped(
                        None,
                        row['image_id'],
                        cached_cache_file=cropped_cache_file,
                    )
                else:
                    cache_hit_read_t0 = time.perf_counter()
                    cached_cropped_image = cv2.imread(cropped_cache_file)
                    cache_hit_read_elapsed = time.perf_counter() - cache_hit_read_t0
                    cache_hit_pair_t0 = time.perf_counter()
                    cropped_image, skip_face = validate_cached_cropped(cached_cropped_image, row['image_id'])
                    cache_hit_pair_elapsed = time.perf_counter() - cache_hit_pair_t0
                cache_hit_elapsed = time.perf_counter() - cache_hit_t0
                assembly_stats["cache_hit_rows"] += 1
                add_assembly_timing("cache_hit_validate", cache_hit_elapsed)
                add_assembly_timing("cache_hit_read", cache_hit_read_elapsed)
                add_assembly_timing("cache_hit_paircheck", cache_hit_pair_elapsed)
                print(f"[timing] cache-hit load+validate {cache_hit_elapsed:.3f}s image_id={row['image_id']}")
                used_cached_cropped = True
            else:
                assembly_stats["cache_miss_rows"] += 1
                open_path = io_paths["source_path"]
                print("open_path", open_path)
                if 'site_name_id' in row and 'folder' in row:
                    print("open_path constructed from", io.folder_list[row['site_name_id']], row['folder'], row['imagename'])

            description = row['description']
            if not used_cached_cropped:
                try:
                    load_t0 = time.perf_counter()
                    img = load_source_image_for_row(row, io_paths)
                    add_assembly_timing("source_load", time.perf_counter() - load_t0)
                    if img is None:
                        continue
                except Exception:
                    print("trim failed")
                    continue

                crop_context = prepare_crop_context(img, row)
                if not crop_context["is_valid"]:
                    print("invalid crop context, skipping row")
                    continue

                print("row.keys()", row.keys())
                # control distance
                this_dist = row.get('dist', None)
                # Guard: duplicate 'dist' columns in df_sorted produce a Series instead of
                # a scalar (pandas returns all matching column values for row[name]).
                if isinstance(this_dist, pd.Series):
                    print(f"[WARN] 'dist' is a Series (duplicate columns); taking first value. Values: {this_dist.tolist()}")
                    this_dist = this_dist.iloc[0]
                if VERBOSE: print("this_dist", this_dist, "MAXD", sort.MAXD)
                if this_dist is not None and this_dist > sort.MAXD:
                    sort.counter_dict["failed_dist_count"] += 1
                    print(f"this_dist {this_dist} > MAXD" , str(sort.MAXD))
                    continue

                crop_t0 = time.perf_counter()
                cropped_image, crop_status = generate_cropped_image(img, crop_context)
                cropped_image, skip_face = validate_generated_crop_for_sequence(
                    cropped_image,
                    crop_status,
                    crop_context["current_image_id"],
                )
                add_assembly_timing("crop_generate", time.perf_counter() - crop_t0)
                print(
                    "after generate_cropped_image, status:",
                    crop_status,
                    "cropped_image shape:",
                    None if cropped_image is None else cropped_image.shape,
                )
            else:
                print("used cached cropped image, skipping resize/crop path")
            # deduping is done elsehwere now
            # # test and handle duplicates 
            # if cropped_image is None and skip_face:
            #     if VERBOSE: print("face_diff", face_diff)
            #     if face_diff == 0:
            #         is_dupe_of = True
            #     elif SORT_TYPE == "planar_body" and face_diff < 10:
            #         if VERBOSE: print("face_diff is small, so will check description")
            #         if description == sort.counter_dict["last_description"]: 
            #             if VERBOSE: print("same description, going to record as a dupe")
            #             is_dupe_of = True
            #         else:
            #             pass
            #             if VERBOSE: print("different description, not a dupe")
            #             if VERBOSE: print("description", description)
            #             if VERBOSE: print("sort.counter_dict[last_description]", sort.counter_dict["last_description"])

            #             is_dupe_of = False
            #     ## TK NEED TO ADD IN CONDITIONAL FOR FACE DUPE DIST
            #     else:
            #         is_dupe_of = False

            #     if is_dupe_of:
            #         print(f"identical image, going to record {row['image_id']} as a dupe of ", sort.counter_dict["last_image_id"])
                    
            #         session.query(Encodings).filter(Encodings.image_id == row['image_id']).update({
            #                 Encodings.is_dupe_of: sort.counter_dict["last_image_id"]
            #             }, synchronize_session=False)
            #         session.query(SegmentTable).filter(SegmentTable.image_id == row['image_id']).update({
            #                 SegmentTable.is_dupe_of: sort.counter_dict["last_image_id"]
            #             }, synchronize_session=False)
            #         session.commit()

            # handle USE_ALL and inpainting
            if skip_face and not USE_ALL:
                print("skipping face")
                assembly_stats["skip_face_rows"] += 1
                continue
            elif cropped_image is None and not used_cached_cropped and img is not None:
            # if len(cropped_image)==1 and (OUTPAINT or INPAINT):
                print("gotta paint that shizzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz")
                inpaint_t0 = time.perf_counter()
                inpaint_result, inpaint_status = in_out_paint(img, row)
                add_assembly_timing("inpaint", time.perf_counter() - inpaint_t0)
                cropped_image = inpaint_result
                # If inpaint returned a raw crop (not yet pair-validated), validate now for sequence.
                if inpaint_status not in ("bailout", None) and cropped_image is not None:
                    cropped_image, skip_face = validate_generated_crop_for_sequence(
                        cropped_image, "ok", row.get('image_id', None)
                    )
                elif inpaint_result is None:
                    skip_face = True
                face_diff = None

            # handle/debug counter_dict
            temp_first_run = sort.counter_dict["first_run"]
            if VERBOSE: print("temp_first_run", temp_first_run)
            if sort.counter_dict["first_run"]:
                sort.counter_dict["last_description"] = description
                if VERBOSE: print("first run, setting last_description")
            # elif face_diff and face_diff < sort.CHECK_DESC_DIST:
            #     # TK this doesn't seem to do anything, but maybe should be in dupe detection
            #     if VERBOSE: print("face_diff is small, so will check description:", face_diff)
            #     # temp, until resegmenting
            #     if VERBOSE: print("description", description)
            #     if VERBOSE: print("sort.counter_dict[last_description]", sort.counter_dict["last_description"])
            #     if description == sort.counter_dict["last_description"]:
            #         print("same description!!!")
                    

            # save image
            if cropped_image is not None:

                # Always persist the final cropped frame to cache for reuse across runs.
                cropped_cache_file = get_cropped_cache_file(row)
                if cropped_cache_file and not used_cached_cropped:
                    cropped_cache_dir = os.path.dirname(cropped_cache_file)
                    if not os.path.exists(cropped_cache_dir):
                        os.makedirs(cropped_cache_dir)
                    cache_write_t0 = time.perf_counter()
                    cache_write_ok = cv2.imwrite(cropped_cache_file, cropped_image)
                    cache_write_elapsed = time.perf_counter() - cache_write_t0
                    add_assembly_timing("cache_write", cache_write_elapsed)
                    print(f"[timing] cache write {cache_write_elapsed:.3f}s path={cropped_cache_file} ok={cache_write_ok}")
                    if cache_write_ok and sort.VERBOSE:
                        print("saved cropped cache", cropped_cache_file)
                    elif not cache_write_ok:
                        print(
                            f"[write-fail] cache write failed image_id={row.get('image_id', '?')} "
                            f"path={cropped_cache_file} shape={getattr(cropped_image, 'shape', None)}"
                        )
                elif cropped_cache_file and used_cached_cropped:
                    print(f"[timing] cache file already exists path={cropped_cache_file}")
                else:
                    print("skipping cropped cache save; could not resolve cache path for row")

                if ONLY_SAVE_CACHE:
                    image_number = int(sort.counter_dict["counter"])
                    if image_number < 1:
                        image_number = image_number + 1
                    cluster_file_rows.append(
                        {
                            "image_number": image_number,
                            "image_id": int(row["image_id"]),
                            "path_to_cache_file": cropped_cache_file if cropped_cache_file else "",
                        }
                    )
                    print(
                        f"[timing] output write skipped ONLY_SAVE_CACHE=True image_id={row['image_id']}"
                    )
                else:
                    output_write_t0 = time.perf_counter()
                    output_write_ok = True
                    if isinstance(cropped_image, str):
                        shutil.copy2(cropped_image, outpath)
                        output_write_ok = os.path.exists(outpath)
                    else:
                        output_write_ok = cv2.imwrite(outpath, cropped_image)
                    output_write_elapsed = time.perf_counter() - output_write_t0
                    add_assembly_timing("output_write", output_write_elapsed)
                    print(f"[timing] output write {output_write_elapsed:.3f}s path={outpath} ok={output_write_ok}")
                    if not output_write_ok:
                        print(
                            f"[write-fail] output write failed image_id={row.get('image_id', '?')} "
                            f"path={outpath} shape={getattr(cropped_image, 'shape', None)}"
                        )
                        assembly_stats["rows_write_failed"] += 1
                        continue
                good += 1
                assembly_stats["rows_saved"] += 1
                metas_write_t0 = time.perf_counter()
                save_image_metas(row)
                metas_write_elapsed = time.perf_counter() - metas_write_t0
                add_assembly_timing("metas_write", metas_write_elapsed)
                print(f"[timing] metas write {metas_write_elapsed:.3f}s image_id={row['image_id']}")
                sort.counter_dict["start_img_name"] = row['imagename']
                if ONLY_SAVE_CACHE:
                    print("saved cache-only record for image_id:", row['image_id'])
                else:
                    print("saved: ",outpath)
                sort.counter_dict["counter"] += 1
                if itter and good > itter:
                    print("breaking after this many itters,", str(good), str(itter))
                    continue
                if not isinstance(cropped_image, str):
                    sort.counter_dict["last_image"] = cropped_image  #last pair in list, second item in pair
                sort.counter_dict["last_image_id"] = row['image_id']  #last pair in list, second item in pair
            else:
                print("cropped_image is None")

        except Exception as e:
            traceback.print_exc()
            print(str(e))
        if VERBOSE: print("metas_list")
        if VERBOSE: print(metas_list)
        print(f"finished linear_test_df loop, processed {good} images")
        if ONLY_SAVE_CACHE:
            try:
                cluster_files_path = os.path.join(sort.counter_dict["outfolder"], "cluster_files.csv")
                print(f"writing cluster_files.csv with {len(cluster_file_rows)} rows to {cluster_files_path}")
                cluster_files_df = pd.DataFrame(
                    cluster_file_rows,
                    columns=["image_number", "image_id", "path_to_cache_file"],
                )
                cluster_files_df.to_csv(cluster_files_path, index=False)
                print(
                    f"[cluster_files] wrote {len(cluster_file_rows)} rows to {cluster_files_path}"
                )
            except Exception as e:
                traceback.print_exc()
                print(f"failed to write cluster_files.csv: {str(e)}")
        linear_test_elapsed = time.perf_counter() - linear_test_start
    print(
        "[MODE1 ASSEMBLY] linear_test_df summary "
        f"rows_total={assembly_stats['rows_total']} rows_saved={assembly_stats['rows_saved']} "
        f"rows_write_failed={assembly_stats['rows_write_failed']} "
        f"cache_hits={assembly_stats['cache_hit_rows']} cache_misses={assembly_stats['cache_miss_rows']} "
        f"skip_face={assembly_stats['skip_face_rows']} total={linear_test_elapsed:.2f}s"
    )
    print(
        "[MODE1 ASSEMBLY] linear_test_df timing "
        f"cache_hit_validate={assembly_stats['cache_hit_validate']:.2f}s "
        f"cache_hit_read={assembly_stats['cache_hit_read']:.2f}s "
        f"cache_hit_paircheck={assembly_stats['cache_hit_paircheck']:.2f}s "
        f"source_load={assembly_stats['source_load']:.2f}s "
        f"crop_generate={assembly_stats['crop_generate']:.2f}s "
        f"inpaint={assembly_stats['inpaint']:.2f}s "
        f"cache_write={assembly_stats['cache_write']:.2f}s "
        f"output_write={assembly_stats['output_write']:.2f}s "
        f"metas_write={assembly_stats['metas_write']:.2f}s"
    )
    record_mode1_assembly_timing("assembly_cache_hit_validate", assembly_stats["cache_hit_validate"])
    record_mode1_assembly_timing("assembly_cache_hit_read", assembly_stats["cache_hit_read"])
    record_mode1_assembly_timing("assembly_cache_hit_paircheck", assembly_stats["cache_hit_paircheck"])
    record_mode1_assembly_timing("assembly_source_load", assembly_stats["source_load"])
    record_mode1_assembly_timing("assembly_crop_generate", assembly_stats["crop_generate"])
    record_mode1_assembly_timing("assembly_inpaint", assembly_stats["inpaint"])
    record_mode1_assembly_timing("assembly_cache_write", assembly_stats["cache_write"])
    record_mode1_assembly_timing("assembly_output_write", assembly_stats["output_write"])
    record_mode1_assembly_timing("assembly_metas_write", assembly_stats["metas_write"])
    sort.print_face_pair_stats("linear_test_df cycle")
    return rows_processed


def process_row_for_cache_only(row):
    """Version A cache-mode row processor: generate and write crop to cache, skip validation.

    Thread-safe when sort.get_image_face_data is audited (Phase 5).
    Returns a result dict with status in: 'skipped', 'generated', 'failed'.
    """
    try:
        # 1. Resolve paths
        io_paths = resolve_row_io_paths(row)
        source_path = io_paths["source_path"]
        source_image_name = io_paths["source_image_name"]
        cropped_cache_file = io_paths["cropped_cache_file"]

        if not source_path:
            return {"cache_file": None, "status": "failed", "cropped_image": None, "skip_reason": "no source path"}
        if not cropped_cache_file:
            return {"cache_file": None, "status": "failed", "cropped_image": None, "skip_reason": "no cache path"}

        # 2. Skip if cache already exists
        if USE_PAINTED and os.path.exists(cropped_cache_file):
            print(f"[cache_mode] cache exists, skipping image_id={row.get('image_id', '?')} path={cropped_cache_file}")
            return {"cache_file": cropped_cache_file, "status": "skipped", "cropped_image": None, "skip_reason": "cache exists"}

        # 3. Load source image (with debug landmark drawing if enabled)
        img = load_source_image_for_row(row, io_paths)
        if img is None:
            print(f"[cache_mode] failed to open image at {source_path}")
            return {"cache_file": cropped_cache_file, "status": "failed", "cropped_image": None, "skip_reason": "imread failed"}

        # 4. Build crop context
        row = row.copy()
        row["_cache_use_pure_geometry"] = True
        context = prepare_crop_context(img, row)
        if not context["is_valid"]:
            return {"cache_file": cropped_cache_file, "status": "failed", "cropped_image": None, "skip_reason": "no face_landmarks or bbox"}
        context["upscale_model"] = get_cache_worker_upscale_model()

        # 5. Generate crop (Version A: direct expand-crop only, no inpaint fallback)
        cropped_image, crop_status = generate_cropped_image(img, context)
        if crop_status == "needs_inpaint":
            print(f"[cache_mode] needs_inpaint, skipping (Version A) image_id={row.get('image_id', '?')}")
            return {"cache_file": cropped_cache_file, "status": "skipped", "cropped_image": None, "skip_reason": "needs_inpaint (Version A)"}
        if crop_status == "failed" or cropped_image is None:
            print(f"[cache_mode] crop failed image_id={row.get('image_id', '?')}")
            return {"cache_file": cropped_cache_file, "status": "failed", "cropped_image": None, "skip_reason": "crop failed"}

        # 6. Write to cache folder only (no metas, no output JPG, no counter updates)
        cropped_cache_dir = os.path.dirname(cropped_cache_file)
        if not os.path.exists(cropped_cache_dir):
            os.makedirs(cropped_cache_dir)
        cache_write_ok = cv2.imwrite(cropped_cache_file, cropped_image)
        if not cache_write_ok:
            print(
                f"[cache_mode][write-fail] image_id={row.get('image_id', '?')} "
                f"path={cropped_cache_file} shape={getattr(cropped_image, 'shape', None)}"
            )
            return {
                "cache_file": cropped_cache_file,
                "status": "failed",
                "cropped_image": None,
                "skip_reason": "cache write failed",
            }
        print(f"[cache_mode] generated cache image_id={row.get('image_id', '?')} path={cropped_cache_file}")
        # Do not return image arrays from workers; that causes unbounded memory growth.
        return {"cache_file": cropped_cache_file, "status": "generated", "skip_reason": None}

    except Exception:
        print(traceback.format_exc())
        return {"cache_file": None, "status": "failed", "cropped_image": None, "skip_reason": "exception"}


def process_csv_cache_only(df_sorted, csv_path, num_workers=4, max_rows=None):
    """Thread pool orchestrator for MAKE_CACHE_MODE: parallel per-row cache generation."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def get_peak_rss_mb():
        # ru_maxrss units are bytes on macOS and kilobytes on Linux.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return rss / (1024 * 1024)
        return rss / 1024

    def get_current_rss_mb():
        # Use `ps` to get current RSS in KiB, then convert to MiB.
        try:
            pid = str(os.getpid())
            rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid], text=True).strip())
            return rss_kb / 1024
        except Exception:
            return -1.0

    skipped = 0
    generated = 0
    failed = 0
    total = 0
    log_every = 200
    rows = [row for _, row in df_sorted.iterrows()]
    if max_rows is not None:
        rows = rows[:max(0, int(max_rows))]
    print(f"[cache_mode] processing {len(rows)} rows from {csv_path} with {num_workers} workers")
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_row_for_cache_only, row): i for i, row in enumerate(rows)}
        for future in as_completed(futures):
            total += 1
            try:
                result = future.result()
                status = result.get("status") if isinstance(result, dict) else None
                if status == "generated":
                    generated += 1
                elif status == "skipped":
                    skipped += 1
                else:
                    failed += 1
            except Exception:
                print(traceback.format_exc())
                failed += 1
            if total % log_every == 0:
                rss_mb = get_current_rss_mb()
                peak_rss_mb = get_peak_rss_mb()
                rss_display = f"{rss_mb:.1f}" if rss_mb >= 0 else "n/a"
                print(
                    f"[cache_mode] progress {total}/{len(rows)} "
                    f"generated={generated} skipped={skipped} failed={failed} "
                    f"rss_mb={rss_display} maxrss_mb={peak_rss_mb:.1f}"
                )
    print(f"[cache_mode] done: generated={generated} skipped={skipped} failed={failed} total={total}")
    return {
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "rows_processed": len(rows),
    }




def enrich_image_metas(df):
    print("enriching image metas")
    total_start = time.perf_counter()

    KEYWORD_TO_SCORE_DIVISOR = 4
    RANDOM_DIVISOR = 5

    if "description" not in df.columns:
        df["description"] = None

    def count_keywords_in_description(description, keywords):
        print("count_keywords_in_description called with description:", description)
        keywords = [
            "banknote", "money", "dollar", "euro", "pounds", "credit", "financ",
            "card", "currenc", "cash", "rupee", "yen", "yuan", "ruble", "mark",
            "peso", "franc", "lira", "shekel", "ether", "crypto", "bitcoin"
        ]
        if not description or not isinstance(description, str):
            return 0
        description_lower = description.lower()
        count = sum(1 for keyword in keywords if keyword in description_lower)
        random_number = random() / RANDOM_DIVISOR
        raw_score = (count / KEYWORD_TO_SCORE_DIVISOR) + random_number
        return min(raw_score, 0.9)

    # normalize once
    image_ids = pd.to_numeric(df["image_id"], errors="coerce").dropna().astype("int64").unique().tolist()
    if "topic_score" not in df.columns:
        df["topic_id"] = None
        df["topic_score"] = None

    topic_query_start = time.perf_counter()
    topic_scores = {}
    if image_ids:
        try:
            if SegmentHelper_name:
                helper_table = f"`{SegmentHelper_name}`"
                bound_ids = tuple(image_ids)
                query_sql = f"""
                    SELECT it.image_id, it.topic_id, it.topic_score
                    FROM ImagesTopics it
                    JOIN {helper_table} sh ON sh.image_id = it.image_id
                    WHERE sh.image_id IN :image_ids
                      AND it.topic_score IS NOT NULL
                """
                # print(f"[enrich_image_metas] topic query SQL:\n{query_sql}")
                # print(f"[enrich_image_metas] topic query image_ids sample={bound_ids[:10]}")
                rows = session.execute(
                    text(query_sql),
                    {"image_ids": bound_ids},
                ).fetchall()
            else:
                rows = session.execute(
                    select(ImagesTopics.image_id, ImagesTopics.topic_id, ImagesTopics.topic_score)
                    .where(ImagesTopics.image_id.in_(image_ids))
                    .where(
                        or_(
                            ImagesTopics.topic_score.is_(None),
                            ImagesTopics.topic_score == 0
                        )
                    )
                ).fetchall()

            topic_scores = {
                int(image_id): (int(topic_id), float(topic_score)) if topic_id is not None else (None, None)
                for image_id, topic_id, topic_score in rows
            }
        except Exception:
            traceback.print_exc()
            topic_scores = {}
    # print(
    #     f"[enrich_image_metas] topic query elapsed={time.perf_counter() - topic_query_start:.3f}s "
    #     f"rows={len(df.index)} unique_ids={len(image_ids)} matched_rows={len(topic_scores)}"
    # )

    map_start = time.perf_counter()
    mapped_topic_scores = df["image_id"].map(topic_scores).apply(
        lambda value: value if isinstance(value, tuple) else (None, None)
    )
    df[["topic_id", "topic_score"]] = pd.DataFrame(mapped_topic_scores.tolist(), index=df.index)
    # print(f"[enrich_image_metas] topic map elapsed={time.perf_counter() - map_start:.3f}s")

    backfill_start = time.perf_counter()
    topic_score_missing_mask = df["topic_score"].isna() | (pd.to_numeric(df["topic_score"], errors="coerce") == 0)
    if topic_score_missing_mask.any():
        missing_count = int(topic_score_missing_mask.sum())
        print(f"[enrich_image_metas] backfill candidates={missing_count}")
        df.loc[topic_score_missing_mask, "topic_score"] = df.loc[
            topic_score_missing_mask, "description"
        ].apply(lambda desc: count_keywords_in_description(desc, []))
    # print(f"[enrich_image_metas] topic backfill elapsed={time.perf_counter() - backfill_start:.3f}s")

    detection_query_start = time.perf_counter()
    image_ids = df["image_id"].dropna().tolist()
    detection_payloads = {}
    if image_ids:
        try:
            detection_rows = session.query(Detections).filter(
                Detections.image_id.in_(image_ids)
            ).all()
            grouped_detections = {}
            for detection in detection_rows:
                grouped_detections.setdefault(detection.image_id, []).append({
                    "detection_id": detection.detection_id,
                    "image_id": detection.image_id,
                    "class_id": detection.class_id,
                    "obj_no": detection.obj_no,
                    "bbox": detection.bbox,
                    "conf": detection.conf,
                    "bbox_norm": detection.bbox_norm,
                    "meta_cluster_id": detection.meta_cluster_id,
                    "cluster_id": detection.cluster_id,
                })
            detection_payloads = {
                image_id: json.dumps(detections, ensure_ascii=False)
                for image_id, detections in grouped_detections.items()
            }
        except Exception:
            traceback.print_exc()
            detection_payloads = {}
    # print(
    #     f"[enrich_image_metas] detection query elapsed={time.perf_counter() - detection_query_start:.3f}s "
    #     f"rows={len(image_ids)} payload_rows={len(detection_payloads)}"
    # )

    if "detections_json" not in df.columns:
        detection_map_start = time.perf_counter()
        df["detections_json"] = df["image_id"].map(detection_payloads).fillna("[]")
        # print(f"[enrich_image_metas] detection map elapsed={time.perf_counter() - detection_map_start:.3f}s")
    else:
        df["detections_json"] = df["detections_json"].fillna("[]")

    if "detection_count" not in df.columns:
        detection_count_start = time.perf_counter()
        df["detection_count"] = df["detections_json"].apply(
            lambda value: len(json.loads(value)) if isinstance(value, str) and value else 0
        )
        # print(f"[enrich_image_metas] detection_count elapsed={time.perf_counter() - detection_count_start:.3f}s")

    total_elapsed = time.perf_counter() - total_start
    # print(f"[enrich_image_metas] total elapsed={total_elapsed:.3f}s row_count={len(df.index)}")
    return df

def _build_sorted_artifact_paths(csv_folder, file_prefix, segment_count):
    stem = f"df_sorted_{file_prefix}_ct{segment_count}"
    base_path = os.path.join(csv_folder, stem)
    return {
        "stem": stem,
        "csv": f"{base_path}.csv",
        "parquet": f"{base_path}.parquet",
        "pickle": f"{base_path}.pkl",
        "manifest": f"{base_path}.manifest.json",
    }


def write_sorted_artifacts(df_sorted, csv_folder, file_prefix, segment_count):
    paths = _build_sorted_artifact_paths(csv_folder, file_prefix, segment_count)
    if not os.path.exists(csv_folder):
        os.makedirs(csv_folder)

    write_stats = {
        "csv_written": False,
        "typed_written": False,
        "typed_format": None,
        "paths": paths,
        "timing": {
            "csv": 0.0,
            "typed": 0.0,
            "manifest": 0.0,
        },
    }

    if MODE0_WRITE_CSV_FALLBACK:
        csv_start = time.perf_counter()
        df_sorted.to_csv(paths["csv"], index=False)
        write_stats["timing"]["csv"] = time.perf_counter() - csv_start
        write_stats["csv_written"] = True

    if MODE0_WRITE_TYPED_INTERMEDIATE:
        typed_start = time.perf_counter()
        parquet_error = None
        try:
            df_sorted.to_parquet(paths["parquet"], index=False)
            write_stats["typed_written"] = True
            write_stats["typed_format"] = "parquet"
        except Exception as exc:
            parquet_error = str(exc)

        if not write_stats["typed_written"]:
            df_sorted.to_pickle(paths["pickle"])
            write_stats["typed_written"] = True
            write_stats["typed_format"] = "pickle"
        write_stats["timing"]["typed"] = time.perf_counter() - typed_start

        manifest_start = time.perf_counter()
        manifest_payload = {
            "schema_version": MODE_TYPED_SCHEMA_VERSION,
            "file_prefix": file_prefix,
            "segment_count": int(segment_count),
            "row_count": int(len(df_sorted)),
            "mode0_initial_candidate_count": int(df_sorted.attrs.get("mode0_initial_candidate_count", segment_count)),
            "mode0_retained_fraction": float(df_sorted.attrs.get("mode0_retained_fraction", len(df_sorted) / segment_count if segment_count else 0.0)),
            "mode0_termination_reason": df_sorted.attrs.get("mode0_termination_reason", "unknown"),
            "mode0_relative_cutoff_settings": {
                "enabled": MODE0_RELATIVE_DISTANCE_CUTOFF_ENABLED,
                "ratio": MODE0_RELATIVE_DISTANCE_RATIO,
                "baseline_fraction": MODE0_RELATIVE_DISTANCE_BASELINE_FRACTION,
                "minimum_fraction": MODE0_RELATIVE_DISTANCE_MIN_FRACTION,
                "sustained_rows": MODE0_RELATIVE_DISTANCE_SUSTAINED_ROWS,
            },
            "mode": MODE,
            "sort_type": getattr(sort, "SORT_TYPE", None),
            "paths": {
                "csv": os.path.basename(paths["csv"]),
                "parquet": os.path.basename(paths["parquet"]),
                "pickle": os.path.basename(paths["pickle"]),
            },
            "writer_options": {
                "csv_enabled": MODE0_WRITE_CSV_FALLBACK,
                "typed_enabled": MODE0_WRITE_TYPED_INTERMEDIATE,
                "typed_format": write_stats["typed_format"],
            },
            "created_at_epoch": time.time(),
            "parquet_error": parquet_error,
        }
        with open(paths["manifest"], "w", encoding="utf-8") as manifest_file:
            json.dump(manifest_payload, manifest_file, indent=2)
        write_stats["timing"]["manifest"] = time.perf_counter() - manifest_start

    return write_stats


def resolve_sorted_artifact_paths(csv_file_path):
    csv_dir = os.path.dirname(csv_file_path)
    csv_name = os.path.basename(csv_file_path)
    if csv_name.endswith(".csv"):
        stem = csv_name[:-4]
    else:
        stem = csv_name
    manifest_path = os.path.join(csv_dir, f"{stem}.manifest.json")
    parquet_path = os.path.join(csv_dir, f"{stem}.parquet")
    pickle_path = os.path.join(csv_dir, f"{stem}.pkl")
    info = {
        "csv": csv_file_path,
        "manifest": manifest_path,
        "parquet": parquet_path,
        "pickle": pickle_path,
        "manifest_payload": None,
    }
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as manifest_file:
                info["manifest_payload"] = json.load(manifest_file)
        except Exception:
            info["manifest_payload"] = None
    return info


def load_df_sorted_typed_or_csv(paths_info):
    if MODE1_USE_TYPED_INTERMEDIATE:
        if os.path.exists(paths_info["parquet"]):
            try:
                return pd.read_parquet(paths_info["parquet"]), "typed_parquet"
            except Exception as exc:
                if MODE1_TYPED_STRICT:
                    raise RuntimeError(f"Failed to read parquet artifact: {paths_info['parquet']} ({exc})")
        if os.path.exists(paths_info["pickle"]):
            try:
                return pd.read_pickle(paths_info["pickle"]), "typed_pickle"
            except Exception as exc:
                if MODE1_TYPED_STRICT:
                    raise RuntimeError(f"Failed to read pickle artifact: {paths_info['pickle']} ({exc})")

    return pd.read_csv(paths_info["csv"]), "csv"



def process_linear(start_img_name, df_segment, file_prefix, sort, effective_sort_type=None):
    # linear sort by encoding distance
    print("processing linear")

    # redundant I think     
    # sort.set_counters(io.ROOT,cluster_no, start_img_name, start_site_image_id)  
    # print("sort.counter_dict after sort.set_counters", sort.counter_dict)

    original_sort_type = sort.SORT_TYPE
    active_sort_type = effective_sort_type if effective_sort_type is not None else original_sort_type
    if active_sort_type != original_sort_type:
        print(f"process_linear overriding sort.SORT_TYPE from {original_sort_type} to {active_sort_type}")
    sort.SORT_TYPE = active_sort_type

    try:
        # preps the encodings for sort
        # df_enc, df_128_enc, df_33_lms = prep_encodings(df_segment)
        prep_start = time.perf_counter()
        df_enc = prep_encodings_NN(df_segment, effective_sort_type=active_sort_type)
        record_mode0_timing("prep_encodings", time.perf_counter() - prep_start)
        segment_count = df_enc.shape[0]
        # print("sort.counter_dict after prep_encodings_NN", sort.counter_dict)
        # print(f"prep_encodings_NN returned {segment_count} rows for sort_type={active_sort_type}")

        # if results in df_enc, then sort by face distance
        if not df_enc.empty:
            # # get dataframe sorted by distance
            sort_start = time.perf_counter()
            df_sorted = sort_by_face_dist_NN(df_enc)
            record_mode0_timing("process_sort", time.perf_counter() - sort_start)
        # df_sorted = sort_by_face_dist(df_enc, df_128_enc, df_33_lms)
            print("df_sorted after sort_by_face_dist_NN", df_sorted.shape[0])
        # TK this is where i save df_sorted to csv
        # check to see if CSV_FOLDER exists and create if not
            write_start = time.perf_counter()
            write_stats = write_sorted_artifacts(df_sorted, CSV_FOLDER, file_prefix, segment_count)
            record_mode0_timing("write_sorted_csv", time.perf_counter() - write_start)
            record_mode0_timing("write_sorted_csv_only", write_stats["timing"].get("csv", 0.0))
            if write_stats.get("typed_written"):
                record_mode0_timing("write_sorted_typed", write_stats["timing"].get("typed", 0.0))
                record_mode0_timing("write_sorted_manifest", write_stats["timing"].get("manifest", 0.0))

            lap_time = time.time() - start
            print(f"sorting by face distance took {lap_time:.2f} seconds for {segment_count} segments")
    finally:
        sort.SORT_TYPE = original_sort_type

def parse_cluster_no(this_cluster):
    # if this_cluster is a list, then assign the first one to cluster_no
    # temp fix, to deal with passing in two values for FUSION
    # select on both, sort on CLUSTER_NO
    # for FUSION, CLUSTER_NO is HAND_POSITION and is the first value
    pose_no = cluster_no = None
    if isinstance(this_cluster, list):
        print("cluster_no is a list", this_cluster)
        if len(this_cluster) == 2:
            cluster_no = this_cluster[0]
            pose_no = this_cluster[1]
        elif len(this_cluster) == 1:
            cluster_no = this_cluster[0]
        else:
            print(" >> SOMETHINGS WRONG: cluster_no is a list, but len > 2", this_cluster)
        print(f"cluster_no: {cluster_no}, pose_no: {pose_no}")
    else:
        cluster_no = this_cluster
        print(" >> SOMETHINGS WRONG: cluster_no is not a list", this_cluster)
    print("map_images cluster_no", cluster_no)
    return cluster_no, pose_no


def filter_mode0_fusion_pairs(
    pairs,
    full_body,
    body_exclusions,
    arms_exclusions,
    mode,
):
    if mode != 0 or not isinstance(pairs, list):
        return pairs

    exclusions = body_exclusions if full_body else arms_exclusions
    excluded_pairs = {
        tuple(pair)
        for pair in exclusions
        if isinstance(pair, (list, tuple)) and len(pair) >= 2
    }
    filtered_pairs = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            filtered_pairs.append(pair)
            continue

        cluster_id, object_cluster = pair[:2]
        if isinstance(object_cluster, (list, tuple)):
            object_cluster = [
                value for value in object_cluster
                if (cluster_id, value) not in excluded_pairs
            ]
            if object_cluster:
                updated_pair = list(pair)
                updated_pair[1] = object_cluster
                filtered_pairs.append(updated_pair if isinstance(pair, list) else tuple(updated_pair))
            continue

        if (cluster_id, object_cluster) not in excluded_pairs:
            filtered_pairs.append(pair)

    return filtered_pairs


def normalize_hsv_bins(hsv_value):
    if hsv_value is None:
        return []
    if isinstance(hsv_value, int):
        return [hsv_value]
    if isinstance(hsv_value, str):
        normalized_value = hsv_value.replace(",", "+")
        bins = []
        for chunk in normalized_value.split("+"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "-" in chunk:
                range_parts = [part.strip() for part in chunk.split("-") if part.strip()]
                if len(range_parts) == 2 and all(part.isdigit() for part in range_parts):
                    start, end = map(int, range_parts)
                    if start <= end:
                        bins.extend(range(start, end + 1))
                    else:
                        bins.extend(range(start, end - 1, -1))
                    continue
            if chunk.isdigit():
                bins.append(int(chunk))
                continue
            return []
        if bins:
            return list(dict.fromkeys(bins))
        return []
    if isinstance(hsv_value, list):
        if len(hsv_value) == 2 and isinstance(hsv_value[1], list):
            return [int(x) for x in hsv_value[1] if isinstance(x, int)]
        if len(hsv_value) == 2 and isinstance(hsv_value[1], (int, str)):
            return normalize_hsv_bins(hsv_value[1])
        if all(isinstance(x, int) for x in hsv_value):
            return hsv_value
    return []


def make_hsv_cycle_meta(this_cluster=None, this_topic=None, background_hsv=None, object_hsv=None, cycle_stage=None):
    background_bins = normalize_hsv_bins(background_hsv)
    object_bins = normalize_hsv_bins(object_hsv)
    return {
        "cluster": this_cluster,
        "topic": this_topic,
        "background_hsv_bins": background_bins,
        "background_hsv_labels": [HSV_BIN_LABELS.get(x, f"bin{x}") for x in background_bins],
        "background_hsv_preset": HSV_GROUP_PRESET_NAME if background_bins else None,
        "object_hsv_bins": object_bins,
        "object_hsv_labels": [HSV_BIN_LABELS.get(x, f"bin{x}") for x in object_bins],
        "object_hsv_preset": OBJECT_HSV_GROUP_PRESET_NAME if object_bins else None,
        "hsv_stage": cycle_stage,
    }


def is_arm_cluster(cluster_no):
    # print(f"[is_arm_cluster] checking cluster_no={cluster_no} for ADD_ARM_POSITION_AND_GESTURE {ADD_ARM_POSITION_AND_GESTURE}")
    # """True if this run's BodyPoses3D cluster_id is in ADD_ARM_POSITION_AND_GESTURE."""
    if isinstance(cluster_no, (list, tuple)):
        cluster_no = cluster_no[0] if len(cluster_no) else None
    if not ADD_ARM_POSITION_AND_GESTURE:
        return False
    try:
        return int(cluster_no) in ADD_ARM_POSITION_AND_GESTURE
    except (TypeError, ValueError):
        return False

def set_my_counter_dict(this_topic=None, cluster_no=None, pose_no=None, hsv_meta=None, start_img_name=None, start_site_image_id=None, counter_state=None):
    ### Set counter_dict ###
    print(
        "set_my_counter_dict this_topic, cluster_no, pose_no, hsv_meta, start_img_name, start_site_image_id",
        this_topic,
        cluster_no,
        pose_no,
        hsv_meta,
        start_img_name,
        start_site_image_id,
    )
    cluster_string = const_prefix(this_topic, cluster_no, pose_no, hsv_meta=hsv_meta)
    print("cluster_string", cluster_string)
    if MODE == 0 or (PURGING_DUPES and MODE == 1): mkdir = False
    else: mkdir = True
    print("mkdir", mkdir, "root", io.ROOT)
    sort.set_counters(io.ROOT,cluster_string, start_img_name,start_site_image_id, hsv_cluster=hsv_meta, pose_no=pose_no, mkdir=mkdir)
    sort.counter_dict["add_arms"] = is_arm_cluster(cluster_no)
    # if sort.counter_dict["add_arms"]: print(f"set_my_counter_dict: cluster_no {cluster_no} is in ADD_ARM_POSITION_AND_GESTURE")

    if counter_state is not None:
        counter_state.clear()
        counter_state.update(sort.counter_dict)
        # Rebind sort.counter_dict so downstream callers mutate the passed dict.
        sort.counter_dict = counter_state

    if VERBOSE: print("set sort.counter_dict:" )
    if VERBOSE: print(sort.counter_dict)
    return sort.counter_dict

def const_prefix(this_topic, cluster_no, pose_no, hsv_meta=None):
    def bins_to_fragment(hsv_bins):
        if not hsv_bins:
            return ""
        sorted_bins = sorted(dict.fromkeys(hsv_bins))
        ranges = []
        range_start = sorted_bins[0]
        range_end = sorted_bins[0]

        for value in sorted_bins[1:]:
            if value == range_end + 1:
                range_end = value
                continue
            if range_start == range_end:
                ranges.append(str(range_start))
            else:
                ranges.append(f"{range_start}-{range_end}")
            range_start = range_end = value

        if range_start == range_end:
            ranges.append(str(range_start))
        else:
            ranges.append(f"{range_start}-{range_end}")

        return "+".join(ranges)

    def append_hsv_fragment(prefix, hsv_bins, cluster_token):
        hsv_cluster_fragment = bins_to_fragment(hsv_bins)
        if hsv_cluster_fragment:
            prefix = f"{prefix}_{cluster_token}{hsv_cluster_fragment}"
        return prefix

    # topic_string = ''.join([str(x) for x in this_topic]) if this_topic is not None else "None"
    # if topic is a list, then just use the first value
    if this_topic is not None and isinstance(this_topic, list):
        if VERBOSE: print("this_topic is a list", this_topic)
        this_topic = [this_topic[0]]

    file_prefix = f"c{cluster_no}_p{pose_no}_t{this_topic}" if this_topic is not None else f"c{cluster_no}_p{pose_no}_tNone"
    print("file_prefix before hsv", file_prefix)

    if hsv_meta is None:
        hsv_meta = CURRENT_HSV_CYCLE_META
    if hsv_meta is not None and not isinstance(hsv_meta, dict):
        hsv_meta = {"background_hsv_bins": normalize_hsv_bins(hsv_meta)}

    if hsv_meta:
        background_hsv_bins = normalize_hsv_bins(hsv_meta.get("background_hsv_bins"))
        object_hsv_bins = normalize_hsv_bins(hsv_meta.get("object_hsv_bins"))
        file_prefix = append_hsv_fragment(file_prefix, background_hsv_bins, "h")
        file_prefix = append_hsv_fragment(file_prefix, object_hsv_bins, "om")
        print("file_prefix with hsv", file_prefix)
    else:
        print("file_prefix without hsv", file_prefix)
    return file_prefix


###################
#  MY MAIN CODE   #
###################

# ---------------------------------------------------------------------------
# B.2  Per-CSV multiprocessing worker — module-level so it can be pickled.
# ---------------------------------------------------------------------------

_MODE1_WORKER_CFG: dict = {}  # populated by pool initializer, read by _mode1_csv_worker
_MODE1_WORKER_DB: dict = {"engine": None, "session": None}


def _create_worker_engine():
    """Create a fresh per-process SQLAlchemy engine for worker processes."""
    if io.IS_TENCH or io.IS_MICHELLE:
        return None
    try:
        if db["unix_socket"]:
            return create_engine(
                "mysql+pymysql://{user}:{pw}@/{db}?unix_socket={socket}".format(
                    user=db["user"],
                    pw=db["pass"],
                    db=db["name"],
                    socket=db["unix_socket"],
                ),
                poolclass=NullPool,
            )
        return create_engine(
            "mysql+pymysql://{user}:{pw}@{host}/{db}".format(
                host=db["host"],
                db=db["name"],
                user=db["user"],
                pw=db["pass"],
            ),
            poolclass=NullPool,
        )
    except Exception as exc:
        print(f"[WORKER DB] failed to create worker engine: {exc}")
        return None


def _mode1_create_worker_session():
    """Create a per-process engine/session for MODE1 DB dedupe work."""
    worker_engine = _create_worker_engine()
    if worker_engine is None:
        return None, None
    try:
        worker_session = sessionmaker(bind=worker_engine)()
        return worker_engine, worker_session
    except Exception as exc:
        print(f"[MODE1 WORKER] failed to initialize DB session: {exc}")
        return worker_engine, None


def _mode0_worker_init() -> None:
    """Pool initializer for MODE0 multiprocessing workers."""
    worker_engine = _create_worker_engine()
    sort.set_face_pair_cache_engine(worker_engine)
    if worker_engine is None:
        print("[MODE0 WORKER] no DB engine available for face pair cache")
    else:
        print("[MODE0 WORKER] face pair cache engine initialized")


def _mode1_worker_init(cfg: dict) -> None:
    """Pool initializer: store worker cfg and create per-process DB session if needed."""
    global _MODE1_WORKER_CFG, _MODE1_WORKER_DB
    _MODE1_WORKER_CFG = cfg
    _MODE1_WORKER_DB = {"engine": None, "session": None}
    sort.set_face_pair_cache_engine(None)
    if cfg.get("mode1_enable_db_dedupe") and not MAKE_CACHE_MODE:
        worker_engine, worker_session = _mode1_create_worker_session()
        _MODE1_WORKER_DB = {"engine": worker_engine, "session": worker_session}
        sort.set_face_pair_cache_engine(worker_engine)


def _mode1_find_parts(parts: list) -> tuple:
    """Module-level version of find_parts; used by the top-level pool worker."""
    cluster_no = pose_no = segment_count = topic_no = background_hsv_no = object_hsv_no = leg_pose_variant = None
    for part in parts:
        if part.startswith("ct"):
            segment_count = part.split("ct")[1]
        elif part.startswith("p"):
            pose_no = part.split("p")[1]
        elif part.startswith("t"):
            topic_no = part.split("t")[1]
        elif part.startswith("c"):
            cluster_no = part.split("c")[1]
        elif part.startswith("lp"):
            leg_pose_variant = part.split("lp", 1)[1]
        elif part.startswith("oml"):
            continue
        elif part.startswith("sb"):
            object_hsv_no = part.split("sb", 1)[1]
        elif part.startswith("om"):
            object_hsv_no = part.split("om", 1)[1]
        elif part.startswith("hl"):
            continue
        elif part.startswith("h"):
            background_hsv_no = part.split("h", 1)[1]
    return segment_count, pose_no, topic_no, cluster_no, background_hsv_no, object_hsv_no, leg_pose_variant


def _mode1_normalize_token(value):
    """Standalone normalize_cluster_token for pool workers (no main() closure needed)."""
    if value is None:
        return None
    if isinstance(value, str):
        token = value.strip()
        if not token or token.lower() in ("none", "nan"):
            return None
        if token[0] in ("c", "p") and len(token) > 1:
            token = token[1:]
        value = token
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _mode1_parse_bbox_dict(value):
    """Parse bbox-like payloads into a dict with top/right/bottom/left floats.
    needs to be able to handle this format too: 
    {'detection_id': 27270362, 'class_id': 1.0, 'conf': 0.79, 'top': 2.611940298507463, 'left': -1.9440298507462688, 'right': 2.078358208955224, 'bottom': 3.3470149253731343}
    """
    if value is None:
        return None
    # print(f"_mode1_parse_bbox_dict: {value}")
    parsed = value
    if isinstance(parsed, str):
        text = parsed.strip()
        if not text or text.lower() in ("none", "nan"):
            return None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                return None

    if isinstance(parsed, (list, tuple)) and len(parsed) >= 4:
        parsed = {
            "top": parsed[0],
            "right": parsed[1],
            "bottom": parsed[2],
            "left": parsed[3],
        }

    if not isinstance(parsed, dict):
        return None

    if not all(k in parsed for k in ("top", "right", "bottom", "left")):
        return None

    try:
        bbox = {
            "top": float(parsed["top"]),
            "right": float(parsed["right"]),
            "bottom": float(parsed["bottom"]),
            "left": float(parsed["left"]),
        }
    except (TypeError, ValueError):
        return None

    if not all(np.isfinite(v) for v in bbox.values()):
        return None
    return bbox


def _mode1_collect_object_bboxes_for_row(row):
    """Collect object bbox candidates from known row payload fields."""
    object_bboxes = []

    # print("_mode1_collect_object_bboxes_for_row", row)
    # direct_cols = ["bbox_norm", "obj_bbox", "object_bbox", "obj_bbox_list"]
    for col_name in DETECTION_COLS:
        if col_name not in row.index:
            continue
        bbox = _mode1_parse_bbox_dict(row.get(col_name))
        if bbox is not None:
            object_bboxes.append(bbox)
    # if bool(object_bboxes): print("object_bboxes", object_bboxes)
    # else: print("no object bboxes found in row")
    # when obj bboxes exist, object_bboxes looks like this: 
    # object_bboxes [{'top': 3.3057851239669422, 'right': 2.347107438016529, 'bottom': 5.545454545454546, 'left': -2.6115702479338845}, {'top': 3.3057851239669422, 'right': 2.347107438016529, 'bottom': 5.545454545454546, 'left': -2.6115702479338845}]

    # detections_payload = row.get("detections_json") if "detections_json" in row.index else None
    # if isinstance(detections_payload, str) and detections_payload.strip():
    #     try:
    #         detections = json.loads(detections_payload)
    #     except Exception:
    #         detections = None
    #     if isinstance(detections, list):
    #         for detection in detections:
    #             if not isinstance(detection, dict):
    #                 continue
    #             bbox = _mode1_parse_bbox_dict(detection.get("bbox_norm"))
    #             if bbox is None:
    #                 bbox = _mode1_parse_bbox_dict(detection.get("bbox"))
    #             if bbox is not None:
    #                 object_bboxes.append(bbox)

    return object_bboxes


def _mode1_calc_dynamic_multiplier_bbox_aware(df_segment, padding=0):
    """Estimate dynamic crop multipliers using body landmarks plus object bbox extents.

    Object extents are measured from face-bbox center in face-height units and then
    unioned with body-only extents so objects can only expand the crop.
    """

    body_multiplier = sort.calc_dynamic_multiplier_from_min_max_body_landmarks(df_segment, padding, PERCENTILE)
    if df_segment is None or not isinstance(df_segment, pd.DataFrame) or df_segment.empty:
        return body_multiplier

    if "bbox" not in df_segment.columns:
        print("[mode1 bbox-aware] no face bbox column available; using body-only multiplier")
        return body_multiplier

    obj_top_extent_samples = []
    obj_right_extent_samples = []
    obj_bottom_extent_samples = []
    obj_left_extent_samples = []
    rows_with_object_bboxes = 0


    print(f"_mode1_calc_dynamic_multiplier_bbox_aware, columns:", df_segment.columns)
    for _, row in df_segment.iterrows():
        # print(f"_mode1_calc_dynamic_multiplier_bbox_aware Processing row: {row}")
        face_bbox = _mode1_parse_bbox_dict(row.get("bbox"))
        if face_bbox is None:
            continue

        face_height = abs(face_bbox["bottom"] - face_bbox["top"])
        if face_height <= 0:
            continue

        # cx = (face_bbox["left"] + face_bbox["right"]) / 2.0
        # cy = (face_bbox["top"] + face_bbox["bottom"]) / 2.0

        object_bboxes = _mode1_collect_object_bboxes_for_row(row)
        if not object_bboxes:
            continue

        rows_with_object_bboxes += 1
        for obj_bbox in object_bboxes:
            # bbox_norm values are nose-origin signed offsets in face-height units.
            # Convert to extension extents in multiplier units (always non-negative).
            obj_top_extent = max(0.0, -float(obj_bbox["top"]))
            obj_right_extent = max(0.0, float(obj_bbox["right"]))
            obj_bottom_extent = max(0.0, float(obj_bbox["bottom"]))
            obj_left_extent = max(0.0, -float(obj_bbox["left"]))

            obj_top_extent_samples.append(obj_top_extent)
            obj_right_extent_samples.append(obj_right_extent)
            obj_bottom_extent_samples.append(obj_bottom_extent)
            obj_left_extent_samples.append(obj_left_extent)

    if not obj_top_extent_samples:
        print("[mode1 bbox-aware] no usable object bbox samples; using body-only multiplier")
        return body_multiplier

    # if there are not a significant number of obj bboxes, then just return the body_multiplier
    MIN_OBJ_BBOX_PCT_FOR_MULTIPLIER = .5
    if len(obj_top_extent_samples) < MIN_OBJ_BBOX_PCT_FOR_MULTIPLIER * len(df_segment):
        print(
            f"[mode1 bbox-aware] only {len(obj_top_extent_samples)} usable object bbox samples "
            f"out of {len(df_segment)} rows ({len(obj_top_extent_samples)/len(df_segment):.2%}); "
            f"using body-only multiplier"
        )
        return body_multiplier

    # sort each list of samples:
    obj_top_extent_samples.sort()
    obj_right_extent_samples.sort()
    obj_bottom_extent_samples.sort()
    obj_left_extent_samples.sort()

    # print each list of samples:
    print(f"[mode1 bbox-aware] obj_top_extent_samples: {obj_top_extent_samples}")
    print(f"[mode1 bbox-aware] obj_right_extent_samples: {obj_right_extent_samples}")
    print(f"[mode1 bbox-aware] obj_bottom_extent_samples: {obj_bottom_extent_samples}")
    print(f"[mode1 bbox-aware] obj_left_extent_samples: {obj_left_extent_samples}")
    
    # Use a high percentile so large held objects (bike/barbell) influence framing.
    # Raw values only here; padding and the MIN_DYN_BBOX_DIM floor are applied below,
    # in the same pad -> round -> floor order the body branch uses.
    obj_multiplier_raw = [
        abs(float(np.percentile(obj_top_extent_samples, PERCENTILE))),
        abs(float(np.percentile(obj_right_extent_samples, PERCENTILE))),
        abs(float(np.percentile(obj_bottom_extent_samples, PERCENTILE))),
        abs(float(np.percentile(obj_left_extent_samples, PERCENTILE))),
    ]

    # body_multiplier is the amount that the image needs to be extended
    # negative and positive have already been accounted for in the body_multiplier calculation.

    # obj_multiplier is the relative position of each edge of the object bbox. 
    # when top is positive, it actually means that the object is below the nose, so we don't extend higher
    # when the top is negative, it means the object is above the nose, and we need to extend
    # when the bottom is is negative, it means the object is above the head, so we don't extend lower.
    # when the right side is negative, it mean we don't extend to the right
    # when the left is negative, it means the object is to the left of the nose, and we need to extend
    # when the left is positive, it mean we don't extend to the right

    # Pad+round the raw object extent first, then floor by MIN_DYN_BBOX_DIM, mirroring
    # calc_dynamic_multiplier_from_min_max_body_landmarks's pad -> round -> floor order.
    merged_multiplier = [
        max(
            sort.round_up_step(float(body_multiplier[i]), padding=0),
            max(abs(sort.round_up_step(float(obj_multiplier_raw[i]), padding=padding)), float(sort.MIN_DYN_BBOX_DIM[i])),
        )
        for i in range(4)
    ]



    print(
        "[mode1 bbox-aware] merged dynamic multiplier "
        f"rows_with_object_bboxes={rows_with_object_bboxes} "
        f"body={body_multiplier} obj_raw={obj_multiplier_raw} merged={merged_multiplier}"
    )
    return merged_multiplier


def _mode1_set_multiplier(df_segment, cluster_no, pose_no, canonical_registry, leg_pose_variant=None, canonical_1x1_keys_registry=None):
    """Standalone set_multiplier_and_dims for pool workers (no main() closures).

    Mirrors the logic of the nested set_multiplier_and_dims but reads from
    module-level globals (io, sort, MULTIPLIER_LIST, POSE_CROP_DICT, etc.)
    which are all re-initialised per worker process on spawn.
    canonical_registry is passed explicitly from the worker config dict.
    """
    cluster_no = _mode1_normalize_token(cluster_no)
    pose_no = _mode1_normalize_token(pose_no)
    normalized_leg_variant = None
    try:
        if leg_pose_variant is not None:
            normalized_leg_variant = float(str(leg_pose_variant).replace("lp", "").strip())
    except (TypeError, ValueError):
        normalized_leg_variant = None

    use_pose_crop = bool(USE_POSE_CROP_DICT and (pose_no is not None or cluster_no is not None))
    canonical_multiplier = None
    learned_record = None
    variant_registry_miss = False
    exact_variant_key = None
    if USE_BIIIIIG_FULL_BODY_MULTIPLIER:
        # override takes priority over canonical registry/pose crop dict lookups
        sort.image_edge_multiplier = BIIIIIG_FULL_BODY_MULTIPLIER
        print(
            "[MODE1 MULTIPLIER TRACE] USE_BIIIIIG_FULL_BODY_MULTIPLIER override "
            f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} "
            f"sort.image_edge_multiplier={sort.image_edge_multiplier}"
        )
        sort.face_height_output = face_height_output
        sort.set_output_dims()
        return learned_record
    if not use_pose_crop:
        if CANONICAL_MULT_1x1_GRID_MODE is not None:
            _col_map = {"1x1_horizontal": "horizontal_key", "1x1_square": "square_key", "1x1_vertical": "vertical_key"}
            _col = _col_map.get(CANONICAL_MULT_1x1_GRID_MODE)
            _csv_key = (canonical_1x1_keys_registry or {}).get((cluster_no, pose_no), {}).get(_col) if _col else None
            if _csv_key:
                if _csv_key == "exclude":
                    # I need to skip this entire cluster_no/pose_no pair, so return None and let the caller handle it
                    print(f"[1x1 keys] CSV override ({cluster_no},{pose_no}) key=exclude: skipping multiplier assignment")
                    return _csv_key
                canonical_multiplier = resolve_multiplier(_csv_key)
                print(f"[1x1 keys] CSV override ({cluster_no},{pose_no}) key={_csv_key}: {canonical_multiplier}")
            else:
                if cluster_no is not None and pose_no is not None:
                    canonical_1x1_fallback_pairs.add((cluster_no, pose_no))
                _fallback = (CANONICAL_MULT_FALLBACKS or {}).get(CANONICAL_MULT_1x1_GRID_MODE)
                if _fallback is not None:
                    canonical_multiplier = _fallback
                    print(f"[canonical multipliers] 1x1 grid fallback mode={CANONICAL_MULT_1x1_GRID_MODE}: {_fallback}")
        elif cluster_no is not None and pose_no is not None:
            if normalized_leg_variant is not None:
                exact_variant_key = (cluster_no, pose_no, normalized_leg_variant)
                if VERBOSE: print(
                    "[MODE1 MULTIPLIER TRACE] exact variant lookup start "
                    f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} "
                    f"exact_key={exact_variant_key} registry_size={len(canonical_registry or {})}"
                )
                if exact_variant_key in (canonical_registry or {}):
                    canonical_multiplier = (canonical_registry or {})[exact_variant_key]
                    if VERBOSE: print(
                        "[MODE1 MULTIPLIER TRACE] exact variant match used "
                        f"key={exact_variant_key} value={canonical_multiplier}"
                    )
                else:
                    variant_registry_miss = True
                    if VERBOSE: print(
                        "[MODE1 MULTIPLIER TRACE] exact variant miss trigger "
                        f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} "
                        f"missing_key={exact_variant_key} legacy_base_key={(cluster_no, pose_no)}"
                    )
            else:
                legacy_key = (cluster_no, pose_no)
                if VERBOSE: print(
                    "[MODE1 MULTIPLIER TRACE] legacy lookup start "
                    f"arms={cluster_no} object_signature={pose_no} key={legacy_key} "
                    f"registry_size={len(canonical_registry or {})}"
                )
                if legacy_key in (canonical_registry or {}):
                    canonical_multiplier = (canonical_registry or {})[legacy_key]
                    if VERBOSE: print(
                        "[MODE1 MULTIPLIER TRACE] legacy match used "
                        f"key={legacy_key} value={canonical_multiplier}"
                    )
    if canonical_multiplier is not None:
        sort.image_edge_multiplier = list(canonical_multiplier)
        print(
            "[canonical multipliers] using stored multiplier "
            f"for arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant}: {sort.image_edge_multiplier}"
        )
    elif use_pose_crop:
        if USE_BIIIIIG_FULL_BODY_MULTIPLIER:
            sort.image_edge_multiplier = [8, 11, 14, 11]
            print(
                f"Using BIG_FULL_BODY_MULTIPLIER override for pose_no={pose_no} cluster_no={cluster_no}: "
                f"{sort.image_edge_multiplier}"
            )
        else:
            print(f"Using POSE_CROP_DICT for pose_no={pose_no} cluster_no={cluster_no}")
            if DO_SMALL_CLUSTER_FUSION_BUCKET:
                # for small clusters, cluster is -1, so dict is keyed to pose_no
                crop_key = POSE_CROP_DICT.get(pose_no, "sq_default")
            else:
                crop_key = POSE_CROP_DICT.get(cluster_no, "sq_default")
            sort.image_edge_multiplier = resolve_multiplier(crop_key)
            print(f"POSE_CROP_DICT multiplier for pose_no={pose_no} cluster_no={cluster_no}: {sort.image_edge_multiplier}")
    elif cluster_no is not None and USE_FUSION_PAIR_DICT and not FORCE_CANONICAL_MULT_CREATION:
        print(f"Using FUSION_PAIR_DICT for cluster_no={cluster_no} pose_no={pose_no}")
        crop_dict_index = CLUSTER_CROP_DICT.get(CLUSTER1, {}).get(cluster_no, None)
        if crop_dict_index is not None:
            sort.image_edge_multiplier = resolve_multiplier(crop_dict_index)
    elif image_edge_multiplier is None or variant_registry_miss or RECALCULATE_CANONICALS:
        # Dynamic fallback with object-bbox awareness. Missing leg-pose keys in
        # MODE 1 should still trigger a fresh estimate and a registry write for
        # the variant-specific multiplier set.
        sort.image_edge_multiplier = _mode1_calc_dynamic_multiplier_bbox_aware(df_segment, MULTIPLIER_PADDING)
        print(
            "No multiplier found in canonical registry or pose crop dict; "
            "calculating dynamic multiplier with bbox-aware estimator:",
            sort.image_edge_multiplier,
        )
        if (
            MODE == 1
            and CLUSTER_TYPE in ("ArmsPoses3D_ObjectFusion", "BodyPoses3D_ObjectFusion")
            and cluster_no is not None
            and pose_no is not None
            and not use_pose_crop
        ):
            learned_record = {
                "arms_cluster_id": int(cluster_no),
                "object_signature_cluster_id": int(pose_no),
                "leg_pose_variant": normalized_leg_variant,
                "multiplier": [float(value) for value in sort.image_edge_multiplier],
            }
            print(
                "[MODE1 MULTIPLIER TRACE] dynamic multiplier created "
                f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} "
                f"mult={learned_record['multiplier']}"
            )
            print(
                "[canonical multipliers][worker] learned candidate "
                f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} mult={learned_record['multiplier']}"
            )
    print(
        "[MODE1 MULTIPLIER TRACE] implementation "
        f"arms={cluster_no} object_signature={pose_no} leg_variant={normalized_leg_variant} "
        f"sort.image_edge_multiplier={sort.image_edge_multiplier}"
    )
    sort.face_height_output = face_height_output
    sort.set_output_dims()
    return learned_record


def _mode1_load_df(csv_path: str, timing: dict):
    """Standalone df loader for pool workers.

    Mirrors load_df_sorted_from_csv but accumulates timing into the caller-
    supplied dict rather than closing over add_mode1_timing.
    Accesses io and sort as module-level globals (worker-local instances).
    Returns the parsed DataFrame or None if empty.
    """
    read_start = time.perf_counter()
    path_info = resolve_sorted_artifact_paths(csv_path)
    df, load_mode = load_df_sorted_typed_or_csv(path_info)
    read_elapsed = time.perf_counter() - read_start
    if load_mode == "csv":
        timing["csv_read"] = timing.get("csv_read", 0.0) + read_elapsed
        timing["csv_fallback_read"] = timing.get("csv_fallback_read", 0.0) + read_elapsed
    else:
        timing["typed_read"] = timing.get("typed_read", 0.0) + read_elapsed
    print("df head", df.head())
    if df.empty:
        print("dataframe is empty, skipping")
        return None
    parse_start = time.perf_counter()
    if "face_landmarks" in df.columns:
        df["face_landmarks"] = df["face_landmarks"].apply(sort.str_to_landmarks)
    if "bbox" in df.columns:
        df["bbox"] = df["bbox"].apply(lambda x: io.unstring_json(x) if isinstance(x, str) else x)
    if "bbox_norm" in df.columns:
        df["bbox_norm"] = df["bbox_norm"].apply(lambda x: io.unstring_json(x) if isinstance(x, str) else x)
    df["folder"] = df["folder"].apply(lambda x: os.path.join(io.ROOT, os.path.basename(x)))
    df["face_encodings68"] = df["face_encodings68"].apply(lambda x: eval(x) if isinstance(x, str) else x)
    df["body_landmarks_array"] = df["body_landmarks_array"].apply(lambda x: eval(x) if isinstance(x, str) else x)
    df["body_landmarks_normalized"] = df["body_landmarks_normalized"].apply(sort.str_to_landmarks)
    df["body_landmarks_normalized_array"] = df["body_landmarks_normalized"].apply(lambda x: sort.prep_enc(x, structure="list"))
    df["body_landmarks_normalized_visible_array"] = df["body_landmarks_normalized"].apply(lambda x: sort.prep_enc(x, structure="visible"))
    df["wrist_ankle_landmarks_normalized_array"] = df["body_landmarks_normalized"].apply(lambda x: sort.prep_enc(x, structure="wrists_and_ankles"))
    df["face_xyz"] = df[["face_x", "face_y", "face_z"]].apply(lambda x: [x[0], x[1], x[2]], axis=1)
    df["bbox_array"] = df["bbox"].apply(lambda x: list(x.values()))
    df["body_landmarks_normalized_visible"] = df["body_landmarks_normalized"].apply(lambda x: sort.crop_prep(x))
    if VERBOSE:
        print("list of columns", df.columns)
        print(df.iloc[0])
    columns_to_convert = ["face_x", "face_y", "face_z", "mouth_gap", "site_image_id"]
    df[columns_to_convert] = df[columns_to_convert].applymap(io.make_float)
    timing["csv_parse"] = timing.get("csv_parse", 0.0) + (time.perf_counter() - parse_start)
    return df


def _mode1_recheck_is_dupe_of(db_session, df):
    """Query Encodings.is_dupe_of and drop rows flagged as duplicates."""
    if VERBOSE:
        print("Rechecking is_dupe_of in database for potential duplicates...")
    image_id_list = df["image_id"].tolist()
    query = db_session.query(Encodings.image_id, Encodings.is_dupe_of).filter(
        Encodings.image_id.in_(image_id_list),
        Encodings.is_dupe_of.isnot(None),
    ).all()
    image_dict = {image.image_id: image.is_dupe_of for image in query}
    if bool(image_dict):
        df["is_dupe_of"] = df["image_id"].map(image_dict)
        df = df[df["is_dupe_of"] != 1]
    return df


def _mode1_get_not_dupes_sql(db_session):
    # only human-reviewed non-dupes
    query = db_session.query(IsNotDupeOf.image_id_i, IsNotDupeOf.image_id_j).filter(IsNotDupeOf.manual_check == True).all()
    return {(row.image_id_i, row.image_id_j): True for row in query}


def _mode1_filter_excluded_images(db_session, df, dedupe_cluster_id, dedupe_pose_id, timing):
    """Drop rows from the current CSV when image_id is in Exclude for c_id/p_id."""
    if dedupe_cluster_id is None or dedupe_pose_id is None:
        print(
            "[MODE1 DEDUPE][exclude] skipped: unresolved cluster/pose "
            f"cluster_no={dedupe_cluster_id} pose_no={dedupe_pose_id}"
        )
        return df

    rows_before = int(len(df.index))
    lookup_start = time.perf_counter()
    base_pair_filter = (Exclude.c_id == dedupe_cluster_id) & (Exclude.p_id == dedupe_pose_id) & (Exclude.is_good.is_(None) | (Exclude.is_good != 1))
    if INSTALLATION_VIDEO:
        exclude_filter = base_pair_filter & (
            (Exclude.looping_only.is_(None)) | (Exclude.looping_only != 1)
        )
    else:
        exclude_filter = base_pair_filter

    excluded_rows = db_session.query(Exclude.image_id).filter(
        Exclude.image_id.isnot(None),
        exclude_filter,
    ).all()
    lookup_elapsed = time.perf_counter() - lookup_start
    timing["db_exclude_lookup"] = timing.get("db_exclude_lookup", 0.0) + lookup_elapsed

    excluded_ids = {int(row.image_id) for row in excluded_rows if row.image_id is not None}
    match_count = int(len(excluded_ids))

    print(
        "[MODE1 DEDUPE][exclude] applying "
        f"c_id={dedupe_cluster_id} p_id={dedupe_pose_id} rows_before={rows_before}"
    )

    filter_start = time.perf_counter()
    if excluded_ids:
        df = df[~df["image_id"].isin(excluded_ids)]
    filter_elapsed = time.perf_counter() - filter_start
    timing["db_exclude_filter"] = timing.get("db_exclude_filter", 0.0) + filter_elapsed

    rows_after = int(len(df.index))
    rows_dropped = int(rows_before - rows_after)

    timing["db_exclude_rows_before"] = timing.get("db_exclude_rows_before", 0) + rows_before
    timing["db_exclude_rows_after"] = timing.get("db_exclude_rows_after", 0) + rows_after
    timing["db_exclude_rows_dropped"] = timing.get("db_exclude_rows_dropped", 0) + rows_dropped
    timing["db_exclude_match_count"] = timing.get("db_exclude_match_count", 0) + match_count
    timing["db_exclude_total"] = timing.get("db_exclude_total", 0.0) + (lookup_elapsed + filter_elapsed)

    print(
        "[MODE1 DEDUPE][exclude] "
        f"matched={match_count} dropped={rows_dropped} rows_after={rows_after} "
        f"lookup={lookup_elapsed:.3f}s filter={filter_elapsed:.3f}s"
    )
    return df


def _mode1_run_db_dedupe(
    df_sorted,
    db_session,
    mode1_enable_db_dedupe,
    timing,
    dedupe_cluster_id=None,
    dedupe_pose_id=None,
):
    """Apply MODE1 dedupe flow; timing is accumulated into the provided dict."""
    db_start = time.perf_counter()
    if io.IS_TENCH or io.IS_MICHELLE:
        print("[MODE1 DEDUPE] skipped dedupe: platform mode bypass")
        timing["db_dedupe"] = timing.get("db_dedupe", 0.0) + (time.perf_counter() - db_start)
        return df_sorted
    if not mode1_enable_db_dedupe:
        print("[MODE1 DEDUPE] skipped dedupe: MODE1_ENABLE_DB_DEDUPE=False")
        timing["db_dedupe"] = timing.get("db_dedupe", 0.0) + (time.perf_counter() - db_start)
        return df_sorted
    if MAKE_CACHE_MODE:
        print("[MODE1 DEDUPE] skipped dedupe: MAKE_CACHE_MODE=True")
        timing["db_dedupe"] = timing.get("db_dedupe", 0.0) + (time.perf_counter() - db_start)
        return df_sorted
    if db_session is None:
        print("[MODE1 DEDUPE] skipped dedupe: no DB session available")
        timing["db_dedupe"] = timing.get("db_dedupe", 0.0) + (time.perf_counter() - db_start)
        return df_sorted

    if VERBOSE:
        print("before recheck_is_dupe_of, df_sorted size", df_sorted.size)

    try:
        df_sorted = _mode1_filter_excluded_images(
            db_session,
            df_sorted,
            dedupe_cluster_id,
            dedupe_pose_id,
            timing,
        )
    except Exception as exclude_exc:
        print(
            "[MODE1 DEDUPE][exclude] error, continuing without exclude filter: "
            f"{exclude_exc}"
        )
        timing["db_exclude_error_count"] = timing.get("db_exclude_error_count", 0) + 1

    recheck_start = time.perf_counter()
    df_sorted = _mode1_recheck_is_dupe_of(db_session, df_sorted)
    timing["db_recheck_is_dupe_of"] = timing.get("db_recheck_is_dupe_of", 0.0) + (
        time.perf_counter() - recheck_start
    )

    get_not_dupes_start = time.perf_counter()
    not_dupe_list = _mode1_get_not_dupes_sql(db_session)
    timing["db_fetch_not_dupes"] = timing.get("db_fetch_not_dupes", 0.0) + (
        time.perf_counter() - get_not_dupes_start
    )

    remove_start = time.perf_counter()
    df_sorted = sort.remove_duplicates(
        io.folder_list,
        df_sorted,
        not_dupe_list,
        PURGING_DUPES,
        timing_callback=lambda stage, elapsed: timing.__setitem__(
            f"db_remove_{stage}",
            timing.get(f"db_remove_{stage}", 0.0) + float(elapsed),
        ),
    )
    timing["db_remove_duplicates_total"] = timing.get("db_remove_duplicates_total", 0.0) + (
        time.perf_counter() - remove_start
    )
    timing["db_dedupe"] = timing.get("db_dedupe", 0.0) + (time.perf_counter() - db_start)
    return df_sorted


def _mode1_process_one_csv_shared(csv_file: str, cfg: dict, db_session=None) -> dict:
    """Shared serial/parallel per-CSV MODE1 implementation."""
    csv_folder = cfg["CSV_FOLDER"]
    canonical_registry = cfg.get("canonical_registry", {})
    mode1_enable_db_dedupe = cfg.get("mode1_enable_db_dedupe", False)
    max_rows_per_cluster = cfg.get("max_rows_per_cluster")

    timing: dict = {}
    file_start = time.perf_counter()
    learned_multipliers = []

    try:
        parts = csv_file.replace(".csv", "").split("_")
        segment_count, pose_no, topic_no, cluster_no, background_hsv_no, object_hsv_no, leg_pose_variant = _mode1_find_parts(parts)
        if len(parts) >= 3:
            cluster_no = parts[2]

        print(
            f"assembling cluster {cluster_no}, topic {topic_no}, pose {pose_no}, "
            f"background_hsv {background_hsv_no}, object_hsv {object_hsv_no}, "
            f"leg_pose_variant {leg_pose_variant} from csv file: {csv_file}"
        )

        csv_counter_state = set_my_counter_dict(
            topic_no,
            cluster_no,
            pose_no,
            {
                "background_hsv_bins": normalize_hsv_bins(background_hsv_no),
                "object_hsv_bins": normalize_hsv_bins(object_hsv_no),
            },
        )

        dedupe_cluster_id = _mode1_normalize_token(cluster_no)
        dedupe_pose_id = _mode1_normalize_token(pose_no)

        df_sorted = _mode1_load_df(os.path.join(csv_folder, csv_file), timing)
        if df_sorted is None:
            timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
            return {
                "csv_file": csv_file,
                "success": False,
                "early_return": "empty_df",
                "error": "empty df",
                "timing": timing,
                "learned_multipliers": learned_multipliers,
            }
        df_sorted = _mode1_run_db_dedupe(
            df_sorted,
            db_session,
            mode1_enable_db_dedupe,
            timing,
            dedupe_cluster_id=dedupe_cluster_id,
            dedupe_pose_id=dedupe_pose_id,
        )

        if PURGING_DUPES:
            timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
            return {
                "csv_file": csv_file,
                "success": True,
                "early_return": "purging_dupes",
                "error": None,
                "timing": timing,
                "learned_multipliers": learned_multipliers,
            }

        multiplier_start = time.perf_counter()
        learned_multiplier = _mode1_set_multiplier(df_sorted, cluster_no, pose_no, canonical_registry, leg_pose_variant=leg_pose_variant)
        if learned_multiplier == "exclude":
            timing["multiplier_setup"] = timing.get("multiplier_setup", 0.0) + (
                time.perf_counter() - multiplier_start
            )
            timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
            return {
                "csv_file": csv_file,
                "success": True,
                "early_return": "excluded",
                "error": None,
                "timing": timing,
                "learned_multipliers": learned_multipliers,
            }
        elif learned_multiplier is not None:
            learned_multipliers.append(learned_multiplier)
        timing["multiplier_setup"] = timing.get("multiplier_setup", 0.0) + (
            time.perf_counter() - multiplier_start
        )

        if CALIBRATING:
            timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
            return {
                "csv_file": csv_file,
                "success": True,
                "early_return": "calibrating",
                "error": None,
                "timing": timing,
                "learned_multipliers": learned_multipliers,
            }

        assembly_start = time.perf_counter()
        if MAKE_CACHE_MODE:
            assembly_result = process_csv_cache_only(
                df_sorted,
                csv_file,
                num_workers=12,
                max_rows=max_rows_per_cluster,
            )
            rows_processed = int(assembly_result.get("rows_processed", 0))
        else:
            rows_processed = linear_test_df(
                df_sorted,
                counter_state=csv_counter_state,
                max_rows=max_rows_per_cluster,
            )
        timing["assembly"] = timing.get("assembly", 0.0) + (time.perf_counter() - assembly_start)
        timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
        return {
            "csv_file": csv_file,
            "success": True,
            "early_return": None,
            "error": None,
            "rows_processed": rows_processed,
            "timing": timing,
            "learned_multipliers": learned_multipliers,
        }
    except Exception as exc:
        timing["file_total"] = timing.get("file_total", 0.0) + (time.perf_counter() - file_start)
        return {
            "csv_file": csv_file,
            "success": False,
            "early_return": None,
            "error": str(exc),
            "timing": timing,
            "learned_multipliers": learned_multipliers,
        }


def _mode1_csv_worker(csv_file: str) -> dict:
    """Top-level per-CSV worker for multiprocessing.Pool.imap_unordered.

    Reads config from _MODE1_WORKER_CFG and delegates to shared implementation.
    """
    cfg = _MODE1_WORKER_CFG
    worker_session = _MODE1_WORKER_DB.get("session")
    return _mode1_process_one_csv_shared(csv_file, cfg, db_session=worker_session)


def _mode0_process_linear_worker(job: dict) -> dict:
    """Top-level worker for one MODE 0 output CSV unit.

    A job corresponds to exactly one process_linear call:
    - one partition subset (sbXXX) OR
    - one full segment
    """
    try:
        worker_start = time.perf_counter()
        set_my_counter_dict(
            job.get("this_topic"),
            job.get("cluster_no"),
            job.get("pose_no"),
            job.get("hsv_meta"),
            job.get("start_img_name"),
            job.get("start_site_image_id"),
        )
        process_linear(
            job.get("start_img_name"),
            job.get("df_segment"),
            job.get("file_prefix"),
            sort,
            effective_sort_type=job.get("effective_sort_type"),
        )
        return {
            "success": True,
            "error": None,
            "file_prefix": job.get("file_prefix"),
            "elapsed": time.perf_counter() - worker_start,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "file_prefix": job.get("file_prefix"),
            "elapsed": 0.0,
        }


def main():
    # IDK why I need to declare this a global, but it borks otherwise
    global FUSION_PAIRS
    global FUSION_PAIR_DICT
    global CURRENT_HSV_CYCLE_META

    canonical_multiplier_registry = {}
    canonical_multiplier_csv_path = None
    canonical_1x1_keys_registry = {}  # (cluster_id, pose_no) → {"horizontal_key": ..., "square_key": ..., "vertical_key": ...}
    full_body_used_image_ids = set()
    full_body_exclusion_enabled = False

    mode0_timing_enabled = ENABLE_MODE0_TIMING and MODE == 0
    mode0_run_start = time.perf_counter()
    mode0_timing_totals = {
        "sql_select": 0.0,
        "json_normalize": 0.0,
        "hydrate_precomputed": 0.0,
        "mongo_load": 0.0,
        "unpickle_and_prep": 0.0,
        "segment": 0.0,
        "partition": 0.0,
        "one_shot": 0.0,
        "process_linear": 0.0,
        "map_total": 0.0,
        "map_dispatch": 0.0,
    }
    mode0_counts = {
        "select_calls": 0,
        "map_calls": 0,
        "selected_rows": 0,
    }

    def add_mode0_timing(stage, elapsed):
        if not mode0_timing_enabled:
            return
        mode0_timing_totals[stage] = mode0_timing_totals.get(stage, 0.0) + float(elapsed)

    def add_mode0_count(name, increment=1):
        if not mode0_timing_enabled:
            return
        mode0_counts[name] = mode0_counts.get(name, 0) + int(increment)

    global MODE0_TIMING_CALLBACK
    MODE0_TIMING_CALLBACK = add_mode0_timing

    leg_pose_log_rows = []

    def record_leg_pose_result(result):
        leg_pose_log_rows.append(dict(result))
        status = "SEPARABLE" if result.get("is_separable") else "not separable"
        print(
            f"[leg-pose] {status} cluster={result.get('cluster_label')} "
            f"visible_leg_pct={result.get('visible_leg_pct')}% rows={result.get('total_rows')} "
            f"reason={result.get('reason')}"
        )

    def write_leg_pose_log():
        if not leg_pose_log_rows:
            return
        try:
            if not os.path.exists(CSV_FOLDER):
                os.makedirs(CSV_FOLDER)
            log_path = os.path.join(CSV_FOLDER, "leg_pose_separability_log.csv")
            pd.DataFrame(leg_pose_log_rows).to_csv(log_path, index=False)
            separable_count = sum(1 for r in leg_pose_log_rows if r.get("is_separable"))
            print(
                f"[leg-pose] wrote {len(leg_pose_log_rows)} cluster checks to {log_path} "
                f"({separable_count} separable, {len(leg_pose_log_rows) - separable_count} not separable)"
            )
        except Exception as exc:
            print(f"[leg-pose] failed to write log: {exc}")

    def print_mode0_timing_summary():
        if not mode0_timing_enabled:
            return
        wall_time = time.perf_counter() - mode0_run_start
        measured_time = sum(mode0_timing_totals.values())
        print("\n[MODE0 TIMING] ===== Baseline Summary =====")
        print(
            f"[MODE0 TIMING] wall_time={wall_time:.2f}s measured_stage_sum={measured_time:.2f}s "
            f"select_calls={mode0_counts.get('select_calls', 0)} map_calls={mode0_counts.get('map_calls', 0)} "
            f"selected_rows={mode0_counts.get('selected_rows', 0)}"
        )
        for stage in [
            "sql_select",
            "json_normalize",
            "hydrate_precomputed",
            "mongo_load",
            "unpickle_and_prep",
            "segment",
            "partition",
            "one_shot",
            "process_linear",
            "prep_encodings",
            "process_sort",
            "sort_by_face_dist_NN",
            "chop_first",
            "itter_sort",
            "tsp_sort",
            "write_sorted_csv",
            "write_sorted_csv_only",
            "write_sorted_typed",
            "write_sorted_manifest",
            "map_dispatch",
            "map_total",
        ]:
            stage_time = mode0_timing_totals.get(stage, 0.0)
            pct_wall = (stage_time / wall_time * 100.0) if wall_time > 0 else 0.0
            print(f"[MODE0 TIMING] {stage}: {stage_time:.2f}s ({pct_wall:.1f}% of wall)")
        print("[MODE0 TIMING] ============================\n")

    def print_mode0_timing_progress(last_map_elapsed):
        if not mode0_timing_enabled:
            return
        wall_time = time.perf_counter() - mode0_run_start
        map_calls = mode0_counts.get("map_calls", 0)
        avg_map = (mode0_timing_totals.get("map_total", 0.0) / map_calls) if map_calls > 0 else 0.0
        print(
            "[MODE0 TIMING] progress "
            f"map_calls={map_calls} selected_rows={mode0_counts.get('selected_rows', 0)} "
            f"last_map={last_map_elapsed:.2f}s avg_map={avg_map:.2f}s wall={wall_time:.2f}s"
        )
        print(
            "[MODE0 TIMING] cumulative "
            f"sql={mode0_timing_totals.get('sql_select', 0.0):.2f}s "
            f"mongo={mode0_timing_totals.get('mongo_load', 0.0):.2f}s "
            f"prep={mode0_timing_totals.get('unpickle_and_prep', 0.0):.2f}s "
            f"segment={mode0_timing_totals.get('segment', 0.0):.2f}s "
            f"partition={mode0_timing_totals.get('partition', 0.0):.2f}s "
            f"one_shot={mode0_timing_totals.get('one_shot', 0.0):.2f}s "
            f"process_linear={mode0_timing_totals.get('process_linear', 0.0):.2f}s"
        )
        print(
            "[MODE0 TIMING] linear_detail "
            f"prep_encodings={mode0_timing_totals.get('prep_encodings', 0.0):.2f}s "
            f"process_sort={mode0_timing_totals.get('process_sort', 0.0):.2f}s "
            f"sort_total={mode0_timing_totals.get('sort_by_face_dist_NN', 0.0):.2f}s "
            f"chop_first={mode0_timing_totals.get('chop_first', 0.0):.2f}s "
            f"itter_sort={mode0_timing_totals.get('itter_sort', 0.0):.2f}s "
            f"tsp_sort={mode0_timing_totals.get('tsp_sort', 0.0):.2f}s "
            f"write_csv={mode0_timing_totals.get('write_sorted_csv', 0.0):.2f}s"
        )

    mode0_parallel_enabled = MODE == 0 and PARALLEL_WORKERS > 1
    mode0_pool = None
    mode0_async_results = []

    def handle_mode0_worker_result(result):
        add_mode0_timing("process_linear", result.get("elapsed", 0.0))
        if not result.get("success"):
            print(
                f"[MODE0 WORKER] error in {result.get('file_prefix')}: "
                f"{result.get('error')}"
            )

    def submit_mode0_job(job):
        nonlocal mode0_pool
        if mode0_parallel_enabled:
            if mode0_pool is None:
                import multiprocessing as _mp
                print(f"[MODE0] opening shared pool with {PARALLEL_WORKERS} workers")
                mode0_pool = _mp.Pool(
                    processes=PARALLEL_WORKERS,
                    initializer=_mode0_worker_init,
                )
            async_result = mode0_pool.apply_async(_mode0_process_linear_worker, (job,))
            mode0_async_results.append((async_result, job))
        else:
            result = _mode0_process_linear_worker(job)
            handle_mode0_worker_result(result)

    def drain_mode0_jobs(wait_all=True):
        nonlocal mode0_async_results
        if not mode0_async_results:
            return

        remaining_results = []
        for async_result, job in mode0_async_results:
            if wait_all or async_result.ready():
                try:
                    result = async_result.get()
                except Exception as exc:
                    print(
                        f"[MODE0 WORKER] async failure for {job.get('file_prefix')}: {exc}. "
                        "Falling back to serial execution for this job."
                    )
                    result = _mode0_process_linear_worker(job)
                handle_mode0_worker_result(result)
            else:
                remaining_results.append((async_result, job))

        mode0_async_results = remaining_results

    def normalize_cluster_token(value):
        if value is None:
            return None
        if isinstance(value, str):
            token = value.strip()
            if not token or token.lower() in ("none", "nan"):
                return None
            if token[0] in ("c", "p") and len(token) > 1:
                token = token[1:]
            value = token
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    def resolve_pose_crop_key(cluster_no, pose_no):
        if cluster_no is None and pose_no is None:
            return "sq_default"

        candidates = []
        if DO_SMALL_CLUSTER_FUSION_BUCKET:
            candidates.extend([pose_no, cluster_no])
        else:
            candidates.extend([cluster_no, pose_no])

        for candidate in candidates:
            if candidate is None:
                continue
            if POSE_CROP_DICT is None:
                continue
            value = POSE_CROP_DICT.get(candidate)
            if value is not None:
                return value

        if USE_BIIIIIG_FULL_BODY_MULTIPLIER:
            return "1x1_BIGHACK_5_9_13_9"
        return "sq_default"

    def load_full_body_used_image_ids(csv_folder):
        used_image_ids = set()
        if not os.path.isdir(csv_folder):
            print(
                f"[FULL_BODY EXCLUDE] folder not found, skipping exclusion load: {csv_folder}"
            )
            return used_image_ids

        csv_files = sorted(
            [
                name
                for name in os.listdir(csv_folder)
                if name.endswith(".csv") and name.startswith("df_sorted_")
            ]
        )
        if not csv_files:
            print(f"[FULL_BODY EXCLUDE] no df_sorted CSVs found in {csv_folder}")
            return used_image_ids

        cache_file = os.path.join(csv_folder, "full_body_used_image_ids.csv")
        progress_every = 25

        latest_source_mtime = 0.0
        for csv_name in csv_files:
            csv_path = os.path.join(csv_folder, csv_name)
            try:
                latest_source_mtime = max(latest_source_mtime, os.path.getmtime(csv_path))
            except OSError:
                continue

        if os.path.exists(cache_file):
            try:
                cache_mtime = os.path.getmtime(cache_file)
            except OSError:
                cache_mtime = 0.0

            if cache_mtime >= latest_source_mtime:
                try:
                    cached_df = pd.read_csv(cache_file, usecols=["image_id"])
                    cached_ids = pd.to_numeric(cached_df["image_id"], errors="coerce").dropna().astype(int)
                    used_image_ids = set(cached_ids.tolist())
                    print(
                        "[FULL_BODY EXCLUDE] loaded cache "
                        f"{cache_file} with {len(used_image_ids)} unique image_ids"
                    )
                    return used_image_ids
                except Exception as exc:
                    print(f"[FULL_BODY EXCLUDE] cache read failed, rebuilding: {exc}")

        print(
            f"[FULL_BODY EXCLUDE] building cache from {len(csv_files)} CSVs in {csv_folder}"
        )

        readable_files = 0
        for idx, csv_name in enumerate(csv_files, start=1):
            csv_path = os.path.join(csv_folder, csv_name)
            try:
                ids_df = pd.read_csv(csv_path, usecols=["image_id"])
            except ValueError:
                print(
                    f"[FULL_BODY EXCLUDE] skipping {csv_name}: missing image_id column"
                )
                continue
            except Exception as exc:
                print(f"[FULL_BODY EXCLUDE] failed reading {csv_name}: {exc}")
                continue

            parsed_ids = pd.to_numeric(ids_df["image_id"], errors="coerce").dropna()
            if not parsed_ids.empty:
                used_image_ids.update(parsed_ids.astype(int).tolist())
            readable_files += 1
            if idx % progress_every == 0 or idx == len(csv_files):
                print(
                    "[FULL_BODY EXCLUDE] progress "
                    f"{idx}/{len(csv_files)} CSVs, current unique image_ids={len(used_image_ids)}"
                )

        cache_df = pd.DataFrame({"image_id": sorted(used_image_ids)})
        cache_tmp = cache_file + ".tmp"
        cache_df.to_csv(cache_tmp, index=False)
        os.replace(cache_tmp, cache_file)
        print(
            "[FULL_BODY EXCLUDE] wrote cache "
            f"{cache_file} with {len(used_image_ids)} unique image_ids"
        )

        print(
            "[FULL_BODY EXCLUDE] loaded "
            f"{len(used_image_ids)} unique image_ids from {readable_files}/{len(csv_files)} CSVs"
        )
        return used_image_ids

    def should_use_canonical_multiplier_registry():
        return MODE == 1 and CLUSTER_TYPE in ("ArmsPoses3D_ObjectFusion", "BodyPoses3D_ObjectFusion")

    def resolve_canonical_multiplier_csv_path():
        data_dir = os.path.join(os.getcwd(), "utilities", "data")
        arms_dim = globals().get("ARMS_CLUSTER_DIM", "unknown")
        cluster = "BodyPoses3D" if FULL_BODY else "ArmsPoses3D"
        filename = f"canonical_multipliers_{cluster}_{arms_dim}_ObjectFusion.csv"
        return os.path.join(data_dir, filename)

    def resolve_1x1_canonical_keys_csv_path():
        return os.path.join(os.getcwd(), "utilities", "1x1_grid", f"1x1_canonical_keys_{matrix_family}.csv")

    def normalize_leg_pose_variant(value):
        if value is None:
            return None
        if isinstance(value, str):
            token = value.strip()
            if not token or token.lower() in ("none", "nan"):
                return None
            value = token.replace("lp", "")
        try:
            return int(math.ceil(float(value)))
        except (TypeError, ValueError):
            return None

    def write_canonical_multiplier_registry():
        nonlocal canonical_multiplier_csv_path
        if canonical_multiplier_csv_path is None:
            canonical_multiplier_csv_path = resolve_canonical_multiplier_csv_path()

        rows = []
        for key, multipliers in sorted(canonical_multiplier_registry.items(), key=lambda item: str(item[0])):
            arms_cluster_id, object_signature_cluster_id = key[:2]
            leg_pose_variant = key[2] if len(key) > 2 else None
            rows.append(
                {
                    "arms_cluster_id": int(arms_cluster_id),
                    "object_signature_cluster_id": int(object_signature_cluster_id),
                    "leg_pose_variant": None if leg_pose_variant is None else int(leg_pose_variant),
                    "mult_top": float(multipliers[0]),
                    "mult_right": float(multipliers[1]),
                    "mult_bottom": float(multipliers[2]),
                    "mult_left": float(multipliers[3]),
                }
            )

        os.makedirs(os.path.dirname(canonical_multiplier_csv_path), exist_ok=True)
        temp_path = canonical_multiplier_csv_path + ".tmp"
        pd.DataFrame(rows).to_csv(temp_path, index=False)
        os.replace(temp_path, canonical_multiplier_csv_path)
        print(
            f"[canonical multipliers] wrote {len(rows)} rows to {canonical_multiplier_csv_path}"
        )

    def load_canonical_multiplier_registry_once():
        nonlocal canonical_multiplier_csv_path
        if not should_use_canonical_multiplier_registry():
            return

        canonical_multiplier_csv_path = resolve_canonical_multiplier_csv_path()
        if not os.path.exists(canonical_multiplier_csv_path):
            print(
                f"[canonical multipliers] no existing file, will create: {canonical_multiplier_csv_path}"
            )
            return

        canonical_df = pd.read_csv(canonical_multiplier_csv_path)
        required_columns = {
            "arms_cluster_id", "object_signature_cluster_id",
            "mult_top", "mult_right", "mult_bottom", "mult_left",
        }
        missing_columns = required_columns - set(canonical_df.columns)
        if missing_columns:
            raise ValueError(
                f"Invalid canonical multiplier file {canonical_multiplier_csv_path}: "
                f"missing columns {sorted(missing_columns)}"
            )

        loaded_count = 0
        loaded_registry = {}
        for row_index, row in canonical_df.iterrows():
            arms_cluster_id = normalize_cluster_token(row.get("arms_cluster_id"))
            object_signature_cluster_id = normalize_cluster_token(row.get("object_signature_cluster_id"))
            if arms_cluster_id is None or object_signature_cluster_id is None:
                raise ValueError(f"Invalid cluster ID in {canonical_multiplier_csv_path} row {row_index + 2}")

            leg_value = row.get("leg_pose_variant")
            leg_pose_variant = normalize_leg_pose_variant(leg_value)
            if (
                pd.notna(leg_value)
                and str(leg_value).strip().lower() not in ("", "none", "nan")
                and leg_pose_variant is None
            ):
                raise ValueError(f"Invalid leg pose variant in {canonical_multiplier_csv_path} row {row_index + 2}")
            multiplier_values = [
                row.get("mult_top", None),
                row.get("mult_right", None),
                row.get("mult_bottom", None),
                row.get("mult_left", None),
            ]
            try:
                parsed_values = [float(value) for value in multiplier_values]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid multiplier in {canonical_multiplier_csv_path} row {row_index + 2}"
                ) from error
            if not all(math.isfinite(value) for value in parsed_values):
                raise ValueError(f"Invalid multiplier in {canonical_multiplier_csv_path} row {row_index + 2}")

            key = (arms_cluster_id, object_signature_cluster_id)
            if leg_pose_variant is not None:
                key = (arms_cluster_id, object_signature_cluster_id, leg_pose_variant)
            if key in loaded_registry:
                raise ValueError(f"Duplicate canonical multiplier key {key} in {canonical_multiplier_csv_path}")
            loaded_registry[key] = parsed_values
            loaded_count += 1

        canonical_multiplier_registry.update(loaded_registry)
        print(
            f"[canonical multipliers] loaded {loaded_count} rows from {canonical_multiplier_csv_path}"
        )

    def load_1x1_canonical_keys_once():
        if CANONICAL_MULT_1x1_GRID_MODE is None:
            return
        csv_path = resolve_1x1_canonical_keys_csv_path()
        if not os.path.exists(csv_path):
            print(f"[1x1 keys] no CSV at {csv_path}, using fallbacks only")
            return
        try:
            df = pd.read_csv(csv_path, dtype=str).fillna("")
        except Exception as e:
            print(f"[1x1 keys] failed to read {csv_path}: {e}")
            return
        loaded = 0
        for _, row in df.iterrows():
            cluster_id = normalize_cluster_token(row.get("arms_cluster_id"))
            pose_no = normalize_cluster_token(row.get("object_signature_cluster_id"))
            if cluster_id is None or pose_no is None:
                continue
            canonical_1x1_keys_registry[(cluster_id, pose_no)] = {
                "horizontal_key": row.get("horizontal_key", ""),
                "square_key":     row.get("square_key", ""),
                "vertical_key":   row.get("vertical_key", ""),
            }
            loaded += 1
        print(f"[1x1 keys] loaded {loaded} rows from {csv_path}")

    def get_canonical_multiplier(cluster_no, pose_no, leg_pose_variant=None):
        if not should_use_canonical_multiplier_registry():
            return None
        arms_cluster_id = normalize_cluster_token(cluster_no)
        object_signature_cluster_id = normalize_cluster_token(pose_no)
        if arms_cluster_id is None or object_signature_cluster_id is None:
            return None

        normalized_variant = normalize_leg_pose_variant(leg_pose_variant)
        if normalized_variant is not None:
            variant_key = (arms_cluster_id, object_signature_cluster_id, normalized_variant)
            candidate = canonical_multiplier_registry.get(variant_key)
            if candidate is not None:
                print(
                    "[MODE1 MULTIPLIER TRACE] exact variant key selected "
                    f"key={variant_key} value={candidate}"
                )
                return candidate
            print(
                "[MODE1 MULTIPLIER TRACE] exact variant key missing; legacy fallback forbidden "
                f"key={variant_key} legacy_key={(arms_cluster_id, object_signature_cluster_id)}"
            )
            return None

        legacy_key = (arms_cluster_id, object_signature_cluster_id)
        candidate = canonical_multiplier_registry.get(legacy_key)
        if candidate is not None:
            print(
                "[MODE1 MULTIPLIER TRACE] legacy key used (no leg variant present) "
                f"key={legacy_key} value={candidate}"
            )
        return candidate

    def register_canonical_multiplier(cluster_no, pose_no, multiplier_values, leg_pose_variant=None):
        if not should_use_canonical_multiplier_registry():
            return
        arms_cluster_id = normalize_cluster_token(cluster_no)
        object_signature_cluster_id = normalize_cluster_token(pose_no)
        if arms_cluster_id is None or object_signature_cluster_id is None:
            return
        if multiplier_values is None or len(multiplier_values) != 4:
            return

        normalized_variant = normalize_leg_pose_variant(leg_pose_variant)
        key = (arms_cluster_id, object_signature_cluster_id)
        if normalized_variant is not None:
            key = (arms_cluster_id, object_signature_cluster_id, normalized_variant)
        if key in canonical_multiplier_registry:
            print(
                "[MODE1 MULTIPLIER TRACE] registration skipped existing key "
                f"key={key} existing={canonical_multiplier_registry[key]}"
            )
            return

        canonical_multiplier_registry[key] = [float(value) for value in multiplier_values]
        print(
            "[MODE1 MULTIPLIER TRACE] register canonical multiplier "
            f"key={key} value={canonical_multiplier_registry[key]}"
        )
        print(
            "[canonical multipliers] learned new combo "
            f"arms={arms_cluster_id} object_signature={object_signature_cluster_id} "
            f"leg_variant={normalized_variant} mult={canonical_multiplier_registry[key]}"
        )
        write_canonical_multiplier_registry()

    def log_fusion_pairs_summary(label, pairs):
        if not isinstance(pairs, list):
            print(f"{label}: {pairs}")
            return
        preview = pairs[:8]
        suffix = " ..." if len(pairs) > len(preview) else ""
        print(f"{label}: count={len(pairs)} preview={preview}{suffix}")

    def populate_image_dims(df_segment):
        """
        Pre-pass for DYN_BBOX_FROM_IMAGE_DIMS mode.
        Loads each image from disk to obtain pixel dimensions, nose position,
        and face_height via sort.get_image_face_data.
        Adds columns to df_segment:
            image_w, image_h        -- original image pixel dims
            face_height_px          -- face height in pixels
            nose_x_px, nose_y_px    -- nose anchor position in original image pixels
        Rows that cannot be loaded are stored as None and skipped during median.
        """
        total_rows = len(df_segment)
        print(f"populate_image_dims: starting pre-pass for {total_rows} rows")
        ws, hs, fhs, nose_xs, nose_ys = [], [], [], [], []
        for idx, (_, row) in enumerate(df_segment.iterrows()):
            # print("row columns:", row.index.tolist())
            image_id = row.get('image_id', '?')
            try:
                if io.IS_TENCH:
                    sort.this_nose_bridge_dist = None
                    if IS_SSD and SegmentFolder is not None:
                        open_path = os.path.join(SegmentFolder, os.path.basename(io.folder_list[row['site_name_id']]), row['imagename'])
                    else:
                        open_path = os.path.join(io.folder_list[row['site_name_id']], row['imagename'])
                    # print(f"populate_image_dims [{idx+1}/{total_rows}] image_id={image_id} path={open_path}")
                    img = cv2.imread(open_path)
                    if img is None:
                        raise ValueError(f"cv2.imread returned None for {open_path}")
                    h, w = img.shape[:2]
                    # print(f"populate_image_dims [{idx+1}/{total_rows}] image shape h={h} w={w}")
                    sort.get_image_face_data(img, row['face_landmarks'], row['bbox'])
                    fh = sort.face_height
                    nx, ny = sort.nose_2d[0], sort.nose_2d[1]
                else:
                    # I need to get the data from the db directly
                    # query MySQL for images.h, images.w, encodings.face_height, encodings.nose_pixel_x, encodings.nose_pixel_y
                    sql = text(
                        """
                        SELECT images.w, images.h, encodings.face_height, encodings.nose_pixel_x, encodings.nose_pixel_y
                        FROM images
                        JOIN encodings ON images.image_id = encodings.image_id
                        WHERE images.image_id = :image_id
                        """
                    )
                    result = session.execute(sql, {"image_id": image_id}).fetchone()
                    if result is None:
                        raise ValueError(f"No database record found for image_id {image_id}")
                    w, h, fh, nx, ny = result

                # print(f"populate_image_dims [{idx+1}/{total_rows}] face_height={fh:.2f}  nose=({nx:.1f},{ny:.1f})  above={ny:.0f}px  below={h-ny:.0f}px  left={nx:.0f}px  right={w-nx:.0f}px")
                ws.append(w)
                hs.append(h)
                fhs.append(fh)
                nose_xs.append(nx)
                nose_ys.append(ny)
            except Exception as e:
                print(f"populate_image_dims: skipping {image_id}: {e}")
                ws.append(None)
                hs.append(None)
                fhs.append(None)
                nose_xs.append(None)
                nose_ys.append(None)
        n_ok = sum(1 for v in ws if v is not None)
        print(f"populate_image_dims: pre-pass complete — {n_ok}/{total_rows} rows succeeded")
        df_segment = df_segment.copy()
        df_segment['image_w'] = ws
        df_segment['image_h'] = hs
        df_segment['face_height_px'] = fhs
        df_segment['nose_x_px'] = nose_xs
        df_segment['nose_y_px'] = nose_ys
        return df_segment, n_ok
    
    def build_route_counts_from_fusion_matrix(folder_path):
        matrix_path = os.path.join(folder_path, f"{matrix_family}_all.csv")
        if not os.path.exists(matrix_path):
            raise FileNotFoundError(f"Missing fusion matrix CSV: {matrix_path}")

        matrix_df = pd.read_csv(matrix_path)
        if "arms_cluster_id" not in matrix_df.columns:
            raise ValueError(f"Expected arms_cluster_id in {matrix_path}")

        object_cols = [col for col in matrix_df.columns if col.startswith("object_cluster_")]
        if not object_cols:
            raise ValueError(f"No object cluster columns found in {matrix_path}")

        route_counts = {}
        object_column_totals = {}
        for col in object_cols:
            object_cluster_id = int(col.replace("object_cluster_", ""))
            object_column_totals[object_cluster_id] = int(pd.to_numeric(matrix_df[col], errors="coerce").fillna(0).sum())

        for _idx, row in matrix_df.iterrows():
            from_cluster = int(row["arms_cluster_id"])
            cluster_counts = route_counts.setdefault(from_cluster, {})
            for col in object_cols:
                object_cluster_id = int(col.replace("object_cluster_", ""))
                numeric_val = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(numeric_val):
                    numeric_val = 0
                cell_count = int(numeric_val)
                cluster_counts[object_cluster_id] = cell_count

        print(
            f"Loaded fusion matrix routing stats: rows={len(route_counts)}, "
            f"object_columns={len(object_column_totals)}"
        )
        return route_counts, object_column_totals

    def load_arms_to_meta_cluster_map():
        map_sql = text(
            """
            SELECT cluster_id, meta_cluster_id
            FROM ClustersMetaBodyPoses3D
            WHERE meta_cluster_id IS NOT NULL
            """
        )
        rows = session.execute(map_sql).fetchall()
        mapping = {}
        for row in rows:
            try:
                mapping[int(row.cluster_id)] = int(row.meta_cluster_id)
            except (TypeError, ValueError):
                continue
        print(f"Loaded Arms->MetaBody map rows: {len(mapping)}")
        return mapping

    def classify_fusion_pair_route(cluster_topic_no, route_counts, object_column_totals, arms_to_meta_map):
        print(f"[classify_fusion_pair_route] for {cluster_topic_no} with MULTIPOLICY={MULTIPOLICY}, HSV_SOURCE_MODE={HSV_SOURCE_MODE}, USE_HSV={USE_HSV}")
        default_policy = {
            "bucket": "legacy_single_policy",
            "hsv_source": "object" if HSV_SOURCE_MODE == "object" else "background",
            "use_hsv": USE_HSV,
            "allow_object_none": False,
            "use_meta_cluster": False,
            "meta_cluster_id": None,
            "cycle_stage": "object" if HSV_SOURCE_MODE == "object" else "background",
            "cell_count": None,
            "column_total": None,
            "reason": "legacy single-policy mode",
        }
        if not MULTIPOLICY:
            print("MULTIPOLICY is False, applying default policy to all pairs")
            return default_policy

        if not (isinstance(cluster_topic_no, list) and len(cluster_topic_no) >= 2):
            out = default_policy.copy()
            out.update({
                "bucket": "unclassified_nonpair",
                "reason": "cluster_topic_no is not a [arms_cluster, object_cluster] pair",
            })
            return out

        try:
            arms_cluster_id = int(float(cluster_topic_no[0]))
            object_cluster_id = int(float(cluster_topic_no[1]))
        except (TypeError, ValueError):
            out = default_policy.copy()
            out.update({
                "bucket": "invalid_pair",
                "reason": f"cannot parse pair ids: {cluster_topic_no}",
            })
            return out

        cell_count = int(route_counts.get(arms_cluster_id, {}).get(object_cluster_id, 0))
        column_total = int(object_column_totals.get(object_cluster_id, 0))

        print(f"Classifying fusion pair: arms_cluster={arms_cluster_id}, object_cluster={object_cluster_id}, cell_count={cell_count}, column_total={column_total}")
        # Bucket 4 first: low-support object columns route to MetaBody fallback.
        if (
            DO_SMALL_CLUSTER_FUSION_BUCKET
            and object_cluster_id not in OBJECT_NONE_CLUSTERS
            and column_total < int(OBJ_CLUSTER_COLUMN_MIN_FOR_FUSION_SORT)
        ):
            print(
                f"Routing arms_cluster {arms_cluster_id} and object_cluster {object_cluster_id} "
                f"to Bucket 4 object MetaBody fallback due to low column support: column_total {column_total}"
                )
            return {
                "bucket": "small_column_meta_fallback",
                "hsv_source": "background",
                "use_hsv": False,
                "allow_object_none": object_cluster_id in OBJECT_NONE_CLUSTERS,
                # "use_meta_cluster": True, # my original idea was to use meta clusters, but that isn't patched in for SQL, and was working fine with a full select
                "use_meta_cluster": False,
                "meta_cluster_id": arms_to_meta_map.get(arms_cluster_id),
                "cycle_stage": "meta_fallback",
                "cell_count": cell_count,
                "column_total": column_total,
                "reason": (
                    f"column_total {column_total} < OBJ_CLUSTER_COLUMN_MIN_FOR_FUSION_SORT "
                    f"{OBJ_CLUSTER_COLUMN_MIN_FOR_FUSION_SORT}"
                ),
            }

        # Object-none override: always route to non-HSV fusion policy.
        # This keeps large OBJECT_NONE_CLUSTERS on the standard non-HSV
        # path (including CHOP_FIRST + iterative sorting behavior).
        print("OBJECT_KEEP_CLUSTERS:", OBJECT_KEEP_CLUSTERS)
        if (object_cluster_id in OBJECT_NONE_CLUSTERS or KNN_LARGE_CLUSTERS):
            if cell_count >= int(MIN_VIDEO_FUSION_COUNT):
                print(
                    f"Routing arms_cluster {arms_cluster_id} and object_cluster {object_cluster_id} "
                    f"to Bucket 3 default non-HSV (object-none override) with cell count {cell_count}"
                )
                return {
                    "bucket": "default_nonhsv_fusion",
                    "hsv_source": "background",
                    "use_hsv": False,
                    "allow_object_none": True,
                    "use_meta_cluster": False,
                    "meta_cluster_id": None,
                    "cycle_stage": "default_nonhsv",
                    "cell_count": cell_count,
                    "column_total": column_total,
                    "reason": (
                        f"object cluster {object_cluster_id} in OBJECT_NONE_CLUSTERS "
                        f"is forced to non-HSV route"
                    ),
                }
            print(
                f"Skipping object-none pair arms_cluster={arms_cluster_id}, object_cluster={object_cluster_id}: "
                f"cell_count {cell_count} < MIN_VIDEO_FUSION_COUNT {MIN_VIDEO_FUSION_COUNT}"
            )
            return None

        # Bucket 2: object columns with large cells -> HSV object.
        if object_cluster_id not in OBJECT_NONE_CLUSTERS and cell_count >= int(CLUSTER_MIN_HSV_OBJ):
            print(
                f"Routing arms_cluster {arms_cluster_id} and object_cluster {object_cluster_id} "
                f"to Bucket 2 HSV object due to large cell count {cell_count} in object column"
            )
            bucket2_hsv_source = "object" if HSV_SOURCE_MODE == "object" else "background"
            bucket2_cycle_stage = "object" if bucket2_hsv_source == "object" else "background"
            return {
                "bucket": "object_column_large_cell_hsv_object",
                "hsv_source": bucket2_hsv_source,
                "use_hsv": True,
                "allow_object_none": False,
                "use_meta_cluster": False,
                "meta_cluster_id": None,
                "cycle_stage": bucket2_cycle_stage,
                "cell_count": cell_count,
                "column_total": column_total,
                "reason": (
                    f"object cluster {object_cluster_id} not in OBJECT_NONE_CLUSTERS and "
                    f"cell_count {cell_count} >= CLUSTER_MIN_HSV_OBJ {CLUSTER_MIN_HSV_OBJ}"
                ),
            }

        if cell_count >= int(MIN_VIDEO_FUSION_COUNT):
            # Bucket 3: medium/default bucket -> non-HSV fusion sort.
            print(
                f"Routing arms_cluster {arms_cluster_id} and object_cluster {object_cluster_id} "
                f"to Bucket 3 default non-HSV due to cell count {cell_count} in object column"
            )
            return {
                "bucket": "default_nonhsv_fusion",
                "hsv_source": "background",
                "use_hsv": False,
                "allow_object_none": object_cluster_id in OBJECT_NONE_CLUSTERS,
                "use_meta_cluster": False,
                "meta_cluster_id": None,
                "cycle_stage": "default_nonhsv",
                "cell_count": cell_count,
                "column_total": column_total,
                "reason": "passes column floor and does not qualify for large-cell HSV buckets",
            }
        return None

    def expand_hsv_query_groups(preset_groups):
        expanded = []
        if not isinstance(preset_groups, list):
            return expanded

        for item in preset_groups:
            if isinstance(item, list) and item and all(isinstance(x, int) for x in item):
                expanded.append(item)
                continue

            if isinstance(item, list):
                for sub_item in item:
                    if isinstance(sub_item, list) and sub_item and all(isinstance(x, int) for x in sub_item):
                        expanded.append(sub_item)

        return expanded

    # I think this is deprecated???
    def set_multiplier_and_dims(df_segment, cluster_no=None, pose_no=None):
        print(f"set_multiplier_and_dims cluster_no: {cluster_no}, pose_no: {pose_no}")
        cluster_no = normalize_cluster_token(cluster_no)
        pose_no = normalize_cluster_token(pose_no)
        use_pose_crop = bool(USE_POSE_CROP_DICT and (pose_no is not None or cluster_no is not None))

        canonical_multiplier = None
        if not use_pose_crop:
            if CANONICAL_MULT_1x1_GRID_MODE is not None:
                _col_map = {"1x1_horizontal": "horizontal_key", "1x1_square": "square_key", "1x1_vertical": "vertical_key"}
                _col = _col_map.get(CANONICAL_MULT_1x1_GRID_MODE)
                _csv_key = canonical_1x1_keys_registry.get((cluster_no, pose_no), {}).get(_col) if _col else None
                if _csv_key:
                    canonical_multiplier = resolve_multiplier(_csv_key)
                    print(f"[1x1 keys] CSV override ({cluster_no},{pose_no}) key={_csv_key}: {canonical_multiplier}")
                else:
                    canonical_multiplier = (CANONICAL_MULT_FALLBACKS or {}).get(CANONICAL_MULT_1x1_GRID_MODE)
            else:
                canonical_multiplier = get_canonical_multiplier(cluster_no, pose_no)
        if canonical_multiplier is not None:
            sort.image_edge_multiplier = list(canonical_multiplier)
            print(
                "[canonical multipliers] using stored multiplier "
                f"for arms={cluster_no} object_signature={pose_no}: {sort.image_edge_multiplier}"
            )

        if TOPIC_NO is not None and isinstance(TOPIC_NO, list):
            FOCUS_CLUSTER_HACK_LIST = FOCUS_CLUSTER_DICT.get(CLUSTER1, {}).get(int(math.floor(TOPIC_NO[0])), None)

        crop_dict_index = CLUSTER_CROP_DICT.get(CLUSTER1, {}).get(cluster_no, None)
        # if pose_no, overide sort.image_edge_multiplier based on pose_no
        if canonical_multiplier is None and use_pose_crop:
            if USE_BIIIIIG_FULL_BODY_MULTIPLIER:
                sort.image_edge_multiplier = [8, 11, 14, 11]
                print(
                    f"using BIG_FULL_BODY_MULTIPLIER override cluster_no={cluster_no} pose_no={pose_no} "
                    f"-> {sort.image_edge_multiplier}"
                )
            else:
                crop_key = resolve_pose_crop_key(cluster_no, pose_no)
                print(
                    f"using pose crop lookup cluster_no={cluster_no} pose_no={pose_no} "
                    f"resolved_key={crop_key}"
                )
                sort.image_edge_multiplier = resolve_multiplier(crop_key)
                if VERBOSE: print(f"using crop lookup on {cluster_no}/{pose_no}; POSE_CROP_DICT value {crop_key} -> {sort.image_edge_multiplier}")
        elif canonical_multiplier is None and cluster_no is not None and crop_dict_index is not None and USE_FUSION_PAIR_DICT:
            print("using cluster_no to set image_edge_multiplier", cluster_no)
            # for ArmsPoses etc
            print("crop_dict_index", crop_dict_index)
            if crop_dict_index is not None: sort.image_edge_multiplier = resolve_multiplier(crop_dict_index)
            else: print(" ><>< PROBLEM!! no crop_dict_index found for cluster_no ", cluster_no)
            if VERBOSE: print(f"using cluster_no {cluster_no} for image_edge_multiplier", sort.image_edge_multiplier)

        elif canonical_multiplier is None and image_edge_multiplier is None:
            print("dynamic image_edge_multiplier called here")
            if sort.DYN_BBOX_FROM_IMAGE_DIMS:
                print("DYN_BBOX_FROM_IMAGE_DIMS enabled: computing multiplier from image pixel dimensions")
                df_segment, n_ok = populate_image_dims(df_segment)
                if n_ok > 10:
                    sort.image_edge_multiplier = sort.calc_dynamic_multiplier_from_image_dims(df_segment, 0, PERCENTILE)
                else:
                    print(f"Not enough valid image dimensions ({n_ok}) to compute dynamic multiplier; using default {sort.image_edge_multiplier}")
            else:
                print(f"DYN_BBOX_FROM_IMAGE_DIMS disabled: computing multiplier from body landmarks")
                sort.image_edge_multiplier = sort.calc_dynamic_multiplier_from_min_max_body_landmarks(df_segment, 0, PERCENTILE)

        if canonical_multiplier is None and not use_pose_crop:
            register_canonical_multiplier(cluster_no, pose_no, sort.image_edge_multiplier)

        # reset face_height_output for each round, in case it gets redefined inside loop
        sort.face_height_output = face_height_output
        # use image_edge_multiplier to crop for each
        sort.set_output_dims()

    def compute_partition_cluster_count(row_count, max_rows_per_csv):
        if row_count <= 0:
            return 1
        return max(1, int(math.ceil(float(row_count) / float(max_rows_per_csv)))-DEFAULT_LARGE_CLUSTER_SPLIT_CONSTANT)

    def partition_segment_with_kmeans(df_segment, max_rows_per_csv, use_arm_gesture=False):
        row_count = len(df_segment.index)
        if row_count <= max_rows_per_csv:
            return [df_segment]

        # chop the df down to the key dimensions to send that in to kmeans for partitioning
        # print(f"first row of df_segment:", df_segment.iloc[0]['body_landmarks_array'])
        # create an is_feet bool column and set it to True if any of the feet lms [27-32] have a visibility greater than .5
        feet_vis_items = [(i*4+3) for i in range(27, 33)]
        # for item in feet_vis_items:
        #     print(f"checking feet visibility item index {item} for row 0: {df_segment.iloc[0]['body_landmarks_array'][item]}")
        df_segment['is_feet'] = df_segment.apply(lambda row: any(row['body_landmarks_array'][i] > 0.5 for i in feet_vis_items), axis=1)
        
        n_clusters = compute_partition_cluster_count(row_count, max_rows_per_csv)
        if n_clusters >= row_count:
            # Degenerate case fallback: one-row groups in deterministic index order.
            return [df_segment.iloc[[idx]].copy().reset_index(drop=True) for idx in range(row_count)]

        print(
            f"[partition] running KMeans for row_count={row_count} with n_clusters={n_clusters} "
            f"and max_rows_per_csv={max_rows_per_csv}"
        )

        if use_arm_gesture and "hand_gesture_array" in df_segment.columns:
            # already standardized + group weighted, so bypass any cluster-type feature prep
            kmeans_input = build_arm_partition_features(df_segment)
            prepare_fn = lambda d, fit_scaler=False: d
            print(f"[partition] arm cluster: partitioning on head pose + hand position + hand gesture ({kmeans_input.shape[1]} dims)")
        else:
            kmeans_input = build_basic_partition_features(df_segment)
            prepare_fn = lambda d, fit_scaler=False: d

        labels = cl.kmeans_cluster(
            kmeans_input,
            prepare_fn=prepare_fn,
            n_clusters=n_clusters,
            fit_scaler=True,
            random_state=42,
            max_iter=300,
            n_init=10,
            verbose=0,
            drop_image_id=True,
            return_model=False,
        )

        partition_df = df_segment.copy()
        partition_df["_partition_label"] = labels

        partition_groups = []
        unique_labels = sorted(partition_df["_partition_label"].dropna().astype(int).unique().tolist())
        for label in unique_labels:
            group_df = partition_df[partition_df["_partition_label"] == label].copy()
            if "image_id" in group_df.columns:
                group_df = group_df.sort_values("image_id", kind="mergesort")
            group_df = group_df.drop(columns=["_partition_label"]).reset_index(drop=True)
            partition_groups.append(group_df)

        print(
            f"[partition] produced {len(partition_groups)} groups with sizes "
            f"{[len(group.index) for group in partition_groups]}"
        )
        return partition_groups

    def leg_variant_for_subset(subset_df):
        """Leg multiplier variant for a subset that wasn't split by leg pose: 0 if mostly legless, else ceil(median leg length)."""
        visible = pd.to_numeric(subset_df["visible_leg_count"], errors="coerce").fillna(0) > 0
        if visible.mean() < 0.5:
            return 0
        return cl.derive_leg_pose_multiplier_variant("legs_visible", subset_df.loc[visible, "leg_extension_max"])

    def partition_segment_by_leg_pose(df_segment, leg_pose_check):
        """Split df_segment into (label, subset_df) groups using label_by_leg_pose.

        Ordered largest-group-first so sbNNN numbering in logs stays stable/readable.
        """
        if leg_pose_check.get("split_mode") == "presence":
            labels = cl.label_by_leg_presence(df_segment)
            # leg-visible rows may still hold seated vs standing; run the valley test on them alone
            legs_df = df_segment[labels == "legs_visible"]
            sub_check = cl.assess_leg_pose_separability(
                legs_df,
                floor_pct=0.0,
                min_bucket_size=LEG_POSE_MIN_BUCKET_SIZE,
                min_gap_ratio=LEG_POSE_MIN_GAP_RATIO,
            )
            if sub_check["is_separable"]:
                sub_labels = cl.label_by_leg_pose(
                    legs_df, sub_check["boundary"], asymmetry_threshold=LEG_POSE_ASYMMETRY_THRESHOLD
                )
                labels = labels.astype(object)
                labels.loc[sub_labels.index] = sub_labels
        else:
            labels = cl.label_by_leg_pose(
                df_segment,
                leg_pose_check["boundary"],
                asymmetry_threshold=LEG_POSE_ASYMMETRY_THRESHOLD,
            )
        partition_df = df_segment.copy()
        partition_df["_leg_pose_label"] = labels

        groups = []
        for label, group_df in partition_df.groupby("_leg_pose_label"):
            if group_df.empty:
                continue
            variant = cl.derive_leg_pose_multiplier_variant(
                label,
                group_df.get("leg_extension_max", pd.Series(dtype=float)),
            )
            group_df = group_df.drop(columns=["_leg_pose_label"]).reset_index(drop=True)
            if variant is not None:
                group_df["_leg_pose_multiplier_variant"] = variant
            groups.append((label, group_df))

        groups.sort(key=lambda item: len(item[1].index), reverse=True)
        print(
            f"[leg-pose] partitioned into {len(groups)} buckets: "
            f"{[(label, len(g.index), g.get('_leg_pose_multiplier_variant').iloc[0] if '_leg_pose_multiplier_variant' in g.columns and not g.empty else None) for label, g in groups]}"
        )
        return groups

    def one_shot_sort_dataframe(df_segment):
        global ONE_SHOT, TSP_SORT, CHOP_ITTER_TSP_SORT, CHOP_FIRST

        df_enc = prep_encodings_NN(df_segment)
        if df_enc.empty:
            return df_enc

        prev_one_shot = ONE_SHOT
        prev_tsp_sort = TSP_SORT
        prev_chop_itter_tsp_sort = CHOP_ITTER_TSP_SORT
        prev_chop_first = CHOP_FIRST

        try:
            ONE_SHOT = True
            TSP_SORT = False
            CHOP_ITTER_TSP_SORT = False
            CHOP_FIRST = False
            df_sorted = sort_by_face_dist_NN(df_enc)
        finally:
            ONE_SHOT = prev_one_shot
            TSP_SORT = prev_tsp_sort
            CHOP_ITTER_TSP_SORT = prev_chop_itter_tsp_sort
            CHOP_FIRST = prev_chop_first

        return df_sorted

    ###################
    #  MAP THE IMGS   #
    ###################

    # this is the key function, which is called for each cluster
    # or only once if no clusters
    def map_images(resultsjson, this_cluster=None, this_topic=None, this_hsv_meta=None):
        map_start = time.perf_counter()
        add_mode0_count("map_calls", 1)
        try:
        
        # get cluster and pose from this_cluster
            cluster_no, pose_no = parse_cluster_no(this_cluster)



        # read the csv and construct dataframe
            try:
                normalize_start = time.perf_counter()
                df = pd.json_normalize(resultsjson)
                add_mode0_timing("json_normalize", time.perf_counter() - normalize_start)
                add_mode0_count("selected_rows", len(df.index))
                print(df)
            except:
                print('you forgot to change the filename DUH')
                df = pd.DataFrame()

            if df.empty:
                if IS_CLUSTER:
                    print('dataframe empty, but IS_CLUSTER so continuing to next cluster_no')
                else:
                    print('dataframe empty, and not IS_CLUSTER so probably bad path or bad SQL')
                    sys.exit()
                return

            if full_body_exclusion_enabled and full_body_used_image_ids:
                before_exclusion_count = len(df.index)
                image_ids = pd.to_numeric(df["image_id"], errors="coerce")
                df = df.loc[~image_ids.isin(full_body_used_image_ids)].copy()
                excluded_count = before_exclusion_count - len(df.index)
                if excluded_count > 0:
                    print(
                        "[FULL_BODY EXCLUDE] filtered "
                        f"{excluded_count} rows from cluster={this_cluster} topic={this_topic}; "
                        f"remaining={len(df.index)}"
                    )
                if df.empty:
                    print(
                        "[FULL_BODY EXCLUDE] all rows removed for "
                        f"cluster={this_cluster} topic={this_topic}; skipping"
                    )
                    return

            is_fusion_sort = (
                SORT_TYPE == "object_fusion"
                or ("fusion" in SORT_TYPE)
                or (CLUSTER_TYPE == "ArmsPoses3D_ObjectFusion" and SORT_TYPE == "obj_bbox")
            )

            if is_fusion_sort:
                simple_crop = int(sort.CUTOFF * CROP_MULTIPLIER)
                if 'cluster_dist' in df.columns:
                    original_len = len(df)
                    df['cluster_dist'] = pd.to_numeric(df['cluster_dist'], errors='coerce')
                    df = df.sort_values('cluster_dist', ascending=True).head(simple_crop).reset_index(drop=True)
                    print(f"[object_fusion] cluster_dist crop: kept {len(df)} of {original_len} rows (simple_crop={simple_crop})")
                else:
                    print("[object_fusion] cluster_dist not found in SELECT results; skipping pre-crop")

            # MODE 0 fast path: load precomputed hand positions + detection assignments from ImagesDetections
            # to avoid re-processing detections from Mongo
            if MODE == 0 and is_fusion_sort:
                print("[MODE 0] Checking ImagesDetections for precomputed data...")
                hydrate_start = time.perf_counter()
                df, missing_image_ids = cl.hydrate_detections_from_precomputed_table(df)
                add_mode0_timing("hydrate_precomputed", time.perf_counter() - hydrate_start)
                print(f"[MODE 0] Found {len(df) - len(missing_image_ids)} images in ImagesDetections; {len(missing_image_ids)} need Mongo load")

            # Load all encoding/landmark fields from Mongo so MODE 0 CSV contains full data for MODE 1
            print(f"Loading all encodings from Mongo for all {len(df)} images...")
            print("size",df.size)
            mongo_start = time.perf_counter()
            df[['face_encodings68', 'face_landmarks', 'body_landmarks', 'body_landmarks_normalized', 'body_landmarks_3D', 'hand_results']] = df['image_id'].apply(io.get_encodings_mongo)
            add_mode0_timing("mongo_load", time.perf_counter() - mongo_start)
            print("got mongo encodings", df.columns)
            if VERBOSE: print("first row", df.iloc[0])

            # drop all rows where face_encodings68 is None TK revist this after migration to mongo
            df = df.dropna(subset=['face_encodings68'])
            print("size",df.size)
            # print the first row value for 'face_encodings68' column
            # print("face_encodings68")
            # print(df['face_encodings68'][0])

            # Apply the unpickling function to the Mongo fields
            print("[MODE] Unpickling Mongo fields from database...")
            prep_start = time.perf_counter()
            df['face_encodings68'] = df['face_encodings68'].apply(io.unpickle_array)
            df['face_landmarks'] = df['face_landmarks'].apply(io.unpickle_array)
            df['body_landmarks'] = df['body_landmarks'].apply(io.unpickle_array)
            df['body_landmarks_3D'] = df['body_landmarks_3D'].apply(io.unpickle_array)
            df['body_landmarks_normalized'] = df['body_landmarks_normalized'].apply(io.unpickle_array)
            
            # if hand_results has any values
            # if not df['hand_results'].isnull().all():
            # print("body_landmarks_3D", df['body_landmarks_3D'][0])
            df[['left_hand_landmarks', 'left_hand_world_landmarks', 'left_hand_landmarks_norm', 'right_hand_landmarks', 'right_hand_world_landmarks', 'right_hand_landmarks_norm']] = pd.DataFrame(df['hand_results'].apply(sort.prep_hand_landmarks).tolist(), index=df.index)
            # Get pointer knuckle positions from body landmarks (now returns 4 values including source tracking)
            df[["left_pointer_knuckle_norm","right_pointer_knuckle_norm","left_source","right_source"]] = pd.DataFrame(
                df.apply(lambda row: sort.prep_knuckle_landmarks(row['hand_results'], row['body_landmarks_normalized']), axis=1).tolist(), 
                index=df.index)
            # if VERBOSE: print("about to split_landmarks_to_columns_or_list,", df.iloc[0])
            # df = sort.split_landmarks_to_columns_or_list(df, left_col="left_hand_world_landmarks", right_col="right_hand_world_landmarks", structure="list")
            df = sort.split_landmarks_to_columns_or_list(df, first_col="left_hand_landmarks_norm", second_col="right_hand_landmarks_norm", structure="list")
            # gesture = mediapipe world landmarks (3D, wrist-relative), kept in its own column
            df = sort.split_landmarks_to_columns_or_list(df, first_col="left_hand_world_landmarks", second_col="right_hand_world_landmarks", structure="list", dest_col="hand_gesture_array")
            add_arms_for_cluster = getattr(sort, "counter_dict", {}).get("add_arms", is_arm_cluster(cluster_no))
            if add_arms_for_cluster:
                df["hand_gesture_array"] = df.apply(
                    lambda row: _compact_gesture_array_from_world_landmarks(
                        row.get("left_hand_world_landmarks"),
                        row.get("right_hand_world_landmarks"),
                    ),
                    axis=1,
                )
            df = sort.split_landmarks_to_columns_or_list(df, first_col="body_landmarks_3D", second_col=None, structure="list")
            # if VERBOSE: print("after split_landmarks_to_columns_or_list, ", df.iloc[0])
            if VERBOSE: print("df len after unpickling and split columns,", len(df))
            df['bbox'] = df['bbox'].apply(lambda x: io.unstring_json(x))
            # if VERBOSE: print("df before bboxing,", df.columns)
            if VERBOSE: print("df len before bboxing,", len(df))

            if OBJ_CLS_ID > 0 and not is_fusion_sort:
                obj_bbox_col = "bbox_norm"
                if obj_bbox_col in df.columns:
                    print("before unstringed obj_bbox_col", obj_bbox_col)
                    print("df[obj_bbox_col] example", df[obj_bbox_col].to_string())
                    df[obj_bbox_col] = df[obj_bbox_col].apply(lambda x: io.unstring_json(x))
                else:
                    print(f"WARNING: {obj_bbox_col} not present in SELECT results; skipping bbox preprocessing")
                # # convert obj_bbox_col to list using convert_bbox_to_list
                # df[obj_bbox_col] = df[obj_bbox_col].apply(lambda x: sort.convert_bbox_to_list(x))
                # print("unstringed obj_bbox_col", obj_bbox_col)
                # print("df[obj_bbox_col] example", df[obj_bbox_col].to_string())





            columns_to_convert = ['face_x', 'face_y', 'face_z', 'mouth_gap', 'pitch', 'yaw', 'roll']
            df[columns_to_convert] = df[columns_to_convert].applymap(io.make_float)
            add_mode0_timing("unpickle_and_prep", time.perf_counter() - prep_start)

            ### SEGMENT THE DATA ###

            # make the segment based on settings
            print("c - current len(df):", len(df))
            # need to make sure has HSV here
            segment_start = time.perf_counter()
            df_segment = sort.make_segment(df)
            add_mode0_timing("segment", time.perf_counter() - segment_start)
            if len(df_segment) == 0:
                print("segment is empty, skipping this segment")
                return
            print("made segment - len(df_segment):", len(df_segment))


            # this is to save files from a segment to the SSD
            if VERBOSE: print("will I save segment to SSD? ", SAVE_SEGMENT)
            if SAVE_SEGMENT:
                Base.metadata.create_all(engine)
                print(df_segment.size)
                save_segment_DB(df_segment)
                print("saved segment to segmentTable")
                quit()

            if MODE == 1:
                set_multiplier_and_dims(df_segment, cluster_no, pose_no)

            effective_hsv_meta = this_hsv_meta
            if effective_hsv_meta is None and CURRENT_HSV_CYCLE_META is not None:
                effective_hsv_meta = CURRENT_HSV_CYCLE_META

            ### Set counter_dict with current HSV cluster when available ###
            set_my_counter_dict(this_topic, cluster_no, pose_no, effective_hsv_meta, start_img_name, start_site_image_id)

            ### Get cluster_median encodings for cluster_no ###

            if cluster_no is not None and cluster_no !=0 and (IS_CLUSTER) and not ONLY_ONE:
                # skips cluster 0 for pulling median because it was returning NULL
                # cluster_median = select_cluster_median(cluster_no)
                # image_id = insert_dict['image_id']
                # can I filter this by site_id? would that make it faster or slower? 

                # temp fix
                results = session.query(Clusters).filter(Clusters.cluster_id==cluster_no).first()


                if VERBOSE: print(results)
                cluster_median = io.unpickle_array(results.cluster_median)
                sort.counter_dict["last_image_enc"]=cluster_median


            ### SORT THE LIST OF SELECTED IMAGES ###
            ###    THESE ARE THE VARIATIONS      ###

            else:   
                # hard coding override to just start from median
                # sort.counter_dict["start_img_name"] = "median"
                base_file_prefix = const_prefix(this_topic, cluster_no, pose_no, effective_hsv_meta)

                leg_pose_check = None
                leg_pose_partition_groups = None
                if MODE == 0 and is_fusion_sort and INCLUDE_LEG_POSE_FEATURES:
                    leg_pose_check = cl.assess_leg_pose_separability(
                        df_segment,
                        floor_pct=LEG_POSE_FLOOR_PCT,
                        min_bucket_size=LEG_POSE_MIN_BUCKET_SIZE,
                        min_gap_ratio=LEG_POSE_MIN_GAP_RATIO,
                        cluster_label=base_file_prefix,
                        presence_min_pct=LEG_POSE_PRESENCE_MIN_PCT,
                        presence_min_count=LEG_POSE_PRESENCE_MIN_COUNT,
                    )
                    record_leg_pose_result(leg_pose_check)
                    if leg_pose_check["is_separable"]:
                        leg_pose_partition_groups = partition_segment_by_leg_pose(df_segment, leg_pose_check)

                should_partition_before_sort = (
                    MODE == 0
                    and is_fusion_sort
                    and leg_pose_partition_groups is None
                    and len(df_segment.index) > MAX_ROWS_PER_OUTPUT_CSV
                )

                mode0_jobs = []
                # (label_or_none, subset_df) pairs driving sbNNN CSV output; populated
                # either from leg-pose buckets or from size-based KMeans partitioning
                partition_units = None

                if leg_pose_partition_groups is not None:
                    print(
                        f"[leg-pose] {base_file_prefix}: routing {len(leg_pose_partition_groups)} "
                        "leg-pose buckets through sbNNN partition plumbing"
                    )
                    # leg buckets still over the row cap get a second-stage KMeans split (keeps leg label + multiplier variant)
                    partition_units = []
                    for leg_label, leg_df in leg_pose_partition_groups:
                        if len(leg_df.index) > MAX_ROWS_PER_OUTPUT_CSV:
                            print(
                                f"[partition] leg-pose bucket {leg_label} oversized ({len(leg_df.index)} rows); "
                                "sub-partitioning with KMeans"
                            )
                            for sub_df in partition_segment_with_kmeans(
                                leg_df, MAX_ROWS_PER_OUTPUT_CSV, use_arm_gesture=is_arm_cluster(cluster_no)
                            ):
                                partition_units.append((leg_label, sub_df))
                        else:
                            partition_units.append((leg_label, leg_df))
                elif should_partition_before_sort:
                    print(
                        f"[partition] oversized segment detected ({len(df_segment.index)} rows); "
                        "partitioning before process_linear"
                    )
                    partition_start = time.perf_counter()
                    partition_groups = partition_segment_with_kmeans(
                        df_segment, MAX_ROWS_PER_OUTPUT_CSV, use_arm_gesture=is_arm_cluster(cluster_no)
                    )
                    add_mode0_timing("partition", time.perf_counter() - partition_start)
                    partition_units = [(None, group_df) for group_df in partition_groups]

                # clusters with meaningful leg presence that weren't split by leg pose still need a per-output leg
                # variant, otherwise MODE 1 gives legless and leg-visible outputs the same legacy crop multiplier
                tag_leg_variants = (
                    leg_pose_check is not None
                    and leg_pose_partition_groups is None
                    and (leg_pose_check["visible_leg_pct"] >= LEG_POSE_FLOOR_PCT or leg_pose_check["visible_leg_rows"] >= LEG_POSE_PRESENCE_MIN_COUNT)
                )
                if tag_leg_variants and partition_units is not None:
                    for _, unit_df in partition_units:
                        unit_df["_leg_pose_multiplier_variant"] = leg_variant_for_subset(unit_df)
                elif tag_leg_variants:
                    base_file_prefix = f"{base_file_prefix}_lp{leg_variant_for_subset(df_segment)}"

                if partition_units is not None:
                    for subset_idx, (subset_label, subset_df) in enumerate(partition_units, start=1):
                        if subset_df.empty:
                            continue

                        subset_suffix = f"sb{subset_idx:03d}"
                        subset_prefix = f"{base_file_prefix}_{subset_suffix}"
                        subset_variant = None
                        if "_leg_pose_multiplier_variant" in subset_df.columns:
                            unique_variants = subset_df["_leg_pose_multiplier_variant"].dropna().unique().tolist()
                            if len(unique_variants) == 1:
                                subset_variant = unique_variants[0]
                        if subset_variant is not None:
                            subset_prefix = f"{subset_prefix}_lp{subset_variant}"
                        if subset_label is not None:
                            print(
                                f"[partition] {subset_suffix} -> leg-pose label={subset_label} "
                                f"rows={len(subset_df.index)} variant={subset_variant}"
                            )

                        if len(subset_df.index) > MAX_ROWS_PER_OUTPUT_CSV:
                            print(
                                f"[partition] subset {subset_suffix} still oversized "
                                f"({len(subset_df.index)} rows); applying ONE_SHOT sort and trim"
                            )
                            one_shot_start = time.perf_counter()
                            one_shot_sorted = one_shot_sort_dataframe(subset_df)
                            add_mode0_timing("one_shot", time.perf_counter() - one_shot_start)
                            subset_df = one_shot_sorted.head(MAX_ROWS_PER_OUTPUT_CSV).reset_index(drop=True)

                        _none_obj_sort = SORT_TYPE_NONEOBJECT if (pose_no is not None and pose_no in OBJECT_NONE_CLUSTERS) else None
                        mode0_jobs.append(
                            {
                                "this_topic": this_topic,
                                "cluster_no": cluster_no,
                                "pose_no": pose_no,
                                "hsv_meta": effective_hsv_meta,
                                "start_img_name": start_img_name,
                                "start_site_image_id": start_site_image_id,
                                "df_segment": subset_df,
                                "file_prefix": subset_prefix,
                                "effective_sort_type": _none_obj_sort,
                            }
                        )
                else:
                    # build file prefix for cluster, pose, and topic
                    _none_obj_sort = SORT_TYPE_NONEOBJECT if (pose_no is not None and pose_no in OBJECT_NONE_CLUSTERS) else None
                    mode0_jobs.append(
                        {
                            "this_topic": this_topic,
                            "cluster_no": cluster_no,
                            "pose_no": pose_no,
                            "hsv_meta": effective_hsv_meta,
                            "start_img_name": start_img_name,
                            "start_site_image_id": start_site_image_id,
                            "df_segment": df_segment,
                            "file_prefix": base_file_prefix,
                            "effective_sort_type": _none_obj_sort,
                        }
                    )

                if mode0_parallel_enabled and mode0_jobs:
                    print(
                        f"[MODE0] queued process_linear jobs: {len(mode0_jobs)} "
                        f"(shared pool size {PARALLEL_WORKERS})"
                    )
                for job in mode0_jobs:
                    submit_mode0_job(job)

                # Non-blocking harvest so progress reflects finished jobs during long runs.
                drain_mode0_jobs(wait_all=False)
        finally:
            map_elapsed = time.perf_counter() - map_start
            add_mode0_timing("map_total", map_elapsed)
            print_mode0_timing_progress(map_elapsed)


    def save_images_from_csv_folder():

        mode1_timing_enabled = ENABLE_MODE1_TIMING
        mode1_run_start = time.perf_counter()
        mode1_timing_totals = {
            "csv_read": 0.0,
            "csv_parse": 0.0,
            "typed_read": 0.0,
            "csv_fallback_read": 0.0,
            "db_dedupe": 0.0,
            "db_recheck_is_dupe_of": 0.0,
            "db_fetch_not_dupes": 0.0,
            "db_remove_duplicates_total": 0.0,
            "db_remove_total": 0.0,
            "db_remove_pass1": 0.0,
            "db_remove_notdupe_filter": 0.0,
            "db_remove_pass2": 0.0,
            "db_remove_pass3": 0.0,
            "db_remove_ssim": 0.0,
            "db_remove_finalize": 0.0,
            "multiplier_setup": 0.0,
            "assembly": 0.0,
            "assembly_cache_hit_validate": 0.0,
            "assembly_cache_hit_read": 0.0,
            "assembly_cache_hit_paircheck": 0.0,
            "assembly_source_load": 0.0,
            "assembly_crop_generate": 0.0,
            "assembly_inpaint": 0.0,
            "assembly_cache_write": 0.0,
            "assembly_output_write": 0.0,
            "assembly_metas_write": 0.0,
            "file_total": 0.0,
        }
        mode1_processed_files = 0
        mode1_learned_multiplier_new = 0
        mode1_learned_multiplier_duplicates = 0

        def add_mode1_timing(stage, elapsed):
            if not mode1_timing_enabled:
                return
            mode1_timing_totals[stage] = mode1_timing_totals.get(stage, 0.0) + float(elapsed)

        def print_mode1_timing_summary(total_csv_candidates):
            if not mode1_timing_enabled:
                return
            wall_time = time.perf_counter() - mode1_run_start
            measured_time = sum(mode1_timing_totals.values())
            print("\n[MODE1 TIMING] ===== Baseline Summary =====")
            print(
                f"[MODE1 TIMING] csv_candidates={total_csv_candidates} processed_files={mode1_processed_files} "
                f"wall_time={wall_time:.2f}s measured_stage_sum={measured_time:.2f}s"
            )
            for stage in [
                "typed_read",
                "csv_read",
                "csv_fallback_read",
                "csv_parse",
                "db_dedupe",
                "db_recheck_is_dupe_of",
                "db_fetch_not_dupes",
                "db_remove_duplicates_total",
                "db_remove_total",
                "db_remove_pass1",
                "db_remove_notdupe_filter",
                "db_remove_pass2",
                "db_remove_pass3",
                "db_remove_ssim",
                "db_remove_finalize",
                "multiplier_setup",
                "assembly",
                "assembly_cache_hit_validate",
                "assembly_cache_hit_read",
                "assembly_cache_hit_paircheck",
                "assembly_source_load",
                "assembly_crop_generate",
                "assembly_inpaint",
                "assembly_cache_write",
                "assembly_output_write",
                "assembly_metas_write",
                "file_total",
            ]:
                stage_time = mode1_timing_totals.get(stage, 0.0)
                pct_wall = (stage_time / wall_time * 100.0) if wall_time > 0 else 0.0
                print(f"[MODE1 TIMING] {stage}: {stage_time:.2f}s ({pct_wall:.1f}% of wall)")
            print("[MODE1 TIMING] ============================\n")

        def merge_mode1_learned_multiplier_records(records, source_csv):
            nonlocal mode1_learned_multiplier_new
            nonlocal mode1_learned_multiplier_duplicates

            if not records:
                return

            for record in records:
                arms_cluster_id = normalize_cluster_token(record.get("arms_cluster_id"))
                object_signature_cluster_id = normalize_cluster_token(record.get("object_signature_cluster_id"))
                multiplier_values = record.get("multiplier")
                leg_pose_variant = normalize_leg_pose_variant(record.get("leg_pose_variant"))

                if arms_cluster_id is None or object_signature_cluster_id is None:
                    continue
                if not isinstance(multiplier_values, (list, tuple)) or len(multiplier_values) != 4:
                    continue

                try:
                    parsed_values = [float(value) for value in multiplier_values]
                except (TypeError, ValueError):
                    continue

                key = (arms_cluster_id, object_signature_cluster_id)
                if leg_pose_variant is not None:
                    key = (arms_cluster_id, object_signature_cluster_id, leg_pose_variant)
                existing = canonical_multiplier_registry.get(key)
                if existing is not None:
                    try:
                        existing_values = [float(value) for value in existing]
                    except (TypeError, ValueError):
                        existing_values = existing
                    if existing_values != parsed_values:
                        mode1_learned_multiplier_duplicates += 1
                        print(
                            "[canonical multipliers][mode1] duplicate learned key ignored (first-write-wins) "
                            f"csv={source_csv} arms={arms_cluster_id} object_signature={object_signature_cluster_id} "
                            f"leg_variant={leg_pose_variant} existing={existing_values} candidate={parsed_values}"
                        )
                    continue

                canonical_multiplier_registry[key] = parsed_values
                mode1_learned_multiplier_new += 1
                print(
                    "[canonical multipliers][mode1] accepted learned key "
                    f"csv={source_csv} arms={arms_cluster_id} object_signature={object_signature_cluster_id} "
                    f"leg_variant={leg_pose_variant} mult={parsed_values}"
                )

        load_canonical_multiplier_registry_once()
        load_1x1_canonical_keys_once()
        mode1_enable_db_dedupe = bool(globals().get("MODE1_ENABLE_DB_DEDUPE", True))
        print(f"[MODE1 DEDUPE] MODE1_ENABLE_DB_DEDUPE={mode1_enable_db_dedupe}")

        global MODE1_ASSEMBLY_TIMING_CALLBACK
        MODE1_ASSEMBLY_TIMING_CALLBACK = add_mode1_timing

        parent_session = globals().get("session") if not io.IS_TENCH else None
        mode1_shared_cfg = {
            "CSV_FOLDER": CSV_FOLDER,
            "mode1_enable_db_dedupe": mode1_enable_db_dedupe,
            "canonical_registry": canonical_multiplier_registry,
            "canonical_1x1_keys_registry": canonical_1x1_keys_registry,
        }

        cluster_no = pose_no = segment_count = topic_no = background_hsv_no = object_hsv_no = None
        # list the files in the the CSV_FOLDER
        files_in_folder = os.listdir(CSV_FOLDER)
        # sort files alphabetically
        files_in_folder.sort()
        total_csv_candidates = len([f for f in files_in_folder if f.endswith(".csv") and f.startswith("df_sorted_")])
        print("files in folder", files_in_folder)
        csv_files_to_process = [
            f for f in files_in_folder
            if f.endswith(".csv") and f.startswith("df_sorted_")
        ]

        if FILTER_1x1_CROP_KEY:
            if CANONICAL_MULT_1x1_GRID_MODE is None:
                raise RuntimeError(
                    f"--crop-key '{FILTER_1x1_CROP_KEY}' requires CANONICAL_MULT_1x1_GRID_MODE to be set"
                )
            _col_map = {"1x1_horizontal": "horizontal_key", "1x1_square": "square_key", "1x1_vertical": "vertical_key"}
            _filter_col = _col_map.get(CANONICAL_MULT_1x1_GRID_MODE)
            _csv_re = re.compile(r"df_sorted_c(-?\d+)_p(\d+)")
            def _csv_has_key(fname):
                m = _csv_re.search(fname)
                if not m:
                    return False
                pair = (int(m.group(1)), int(m.group(2)))
                return canonical_1x1_keys_registry.get(pair, {}).get(_filter_col) == FILTER_1x1_CROP_KEY
            before = len(csv_files_to_process)
            csv_files_to_process = [f for f in csv_files_to_process if _csv_has_key(f)]
            print(f"[crop-key filter] key='{FILTER_1x1_CROP_KEY}' col='{_filter_col}': {len(csv_files_to_process)}/{before} CSVs match")

        if MODE1_MIN_CLUSTER_ROWS is not None:
            eligible_csv_files = []
            for csv_file in csv_files_to_process:
                segment_count, *_ = _mode1_find_parts(csv_file.replace(".csv", "").split("_"))
                try:
                    cluster_rows = int(segment_count)
                except (TypeError, ValueError):
                    print(f"[MODE1 LIMIT] cannot read cluster row count from {csv_file}; skipping")
                    continue
                if cluster_rows <= int(MODE1_MIN_CLUSTER_ROWS):
                    print(
                        f"[MODE1 LIMIT] skipping {csv_file}: cluster_rows={cluster_rows} "
                        f"must be > {MODE1_MIN_CLUSTER_ROWS}"
                    )
                    continue
                eligible_csv_files.append(csv_file)
            csv_files_to_process = eligible_csv_files

        max_rows_per_cluster = MODE1_MAX_ROWS_PER_CLUSTER
        if max_rows_per_cluster is not None:
            try:
                max_rows_per_cluster = max(0, int(max_rows_per_cluster))
            except (TypeError, ValueError):
                print(
                    f"[MODE1 LIMIT] invalid MODE1_MAX_ROWS_PER_CLUSTER={MODE1_MAX_ROWS_PER_CLUSTER}; "
                    "disabling run-wide limit"
                )
                max_rows_per_cluster = None
        mode1_shared_cfg["max_rows_per_cluster"] = max_rows_per_cluster

        if PARALLEL_WORKERS > 1:
            import multiprocessing as _mp
            worker_cfg = dict(mode1_shared_cfg)
            mode1_processed_files += len(csv_files_to_process)
            print(
                f"[MODE1] parallel dispatch: {len(csv_files_to_process)} CSVs "
                f"across {PARALLEL_WORKERS} workers"
            )
            with _mp.Pool(
                processes=PARALLEL_WORKERS,
                initializer=_mode1_worker_init,
                initargs=(worker_cfg,),
            ) as pool:
                for result in pool.imap_unordered(_mode1_csv_worker, csv_files_to_process):
                    for stage, elapsed in result.get("timing", {}).items():
                        add_mode1_timing(stage, elapsed)
                    merge_mode1_learned_multiplier_records(
                        result.get("learned_multipliers", []),
                        result.get("csv_file"),
                    )
                    mode1_shared_cfg["canonical_registry"] = canonical_multiplier_registry
                    if not result.get("success"):
                        print(
                            f"[MODE1 WORKER] error in {result.get('csv_file')}: "
                            f"{result.get('error')}"
                        )
        else:
            for csv_file in csv_files_to_process:
                print("csv_file", csv_file)
                mode1_processed_files += 1
                result = _mode1_process_one_csv_shared(
                    csv_file,
                    mode1_shared_cfg,
                    db_session=parent_session,
                )
                for stage, elapsed in result.get("timing", {}).items():
                    add_mode1_timing(stage, elapsed)
                merge_mode1_learned_multiplier_records(
                    result.get("learned_multipliers", []),
                    result.get("csv_file"),
                )
                mode1_shared_cfg["canonical_registry"] = canonical_multiplier_registry
                if not result.get("success"):
                    print(
                        f"[MODE1 SERIAL] error in {result.get('csv_file')}: "
                        f"{result.get('error')}"
                    )

        if should_use_canonical_multiplier_registry() and mode1_learned_multiplier_new > 0:
            print(
                "[canonical multipliers][mode1] persisting learned registry updates "
                f"new={mode1_learned_multiplier_new} duplicate_ignored={mode1_learned_multiplier_duplicates}"
            )
            write_canonical_multiplier_registry()
        elif should_use_canonical_multiplier_registry():
            print(
                "[canonical multipliers][mode1] no new learned keys to persist "
                f"duplicate_ignored={mode1_learned_multiplier_duplicates}"
            )

        print_mode1_timing_summary(total_csv_candidates)
        MODE1_ASSEMBLY_TIMING_CALLBACK = None

        if CANONICAL_MULT_1x1_GRID_MODE is not None:
            _fb_path = os.path.join(os.getcwd(), "utilities", "1x1_grid", "1x1_unassigned_pairs.csv")
            _keys_path = resolve_1x1_canonical_keys_csv_path()
            _keys_df = pd.read_csv(_keys_path, dtype=str).fillna("") if os.path.exists(_keys_path) else pd.DataFrame()
            _fb_rows = sorted(canonical_1x1_fallback_pairs)
            _fb_df = pd.DataFrame(_fb_rows, columns=["arms_cluster_id", "object_signature_cluster_id"])
            _fb_df["arms_cluster_id"] = _fb_df["arms_cluster_id"].astype(str)
            _fb_df["object_signature_cluster_id"] = _fb_df["object_signature_cluster_id"].astype(str)
            if not _keys_df.empty:
                _fb_df = _fb_df.merge(_keys_df[["arms_cluster_id", "object_signature_cluster_id", "horizontal_key", "square_key", "vertical_key"]], on=["arms_cluster_id", "object_signature_cluster_id"], how="left").fillna("")
            else:
                _fb_df["horizontal_key"] = ""
                _fb_df["square_key"] = ""
                _fb_df["vertical_key"] = ""
            _fb_df.to_csv(_fb_path, index=False)
            print(f"[1x1 keys] {len(_fb_rows)} unassigned pairs written to {_fb_path}")


    # this is the start of the main part of main()

    if MODE == 1:
        print("MODE 1, assembling from CSV_FOLDER", CSV_FOLDER)
        save_images_from_csv_folder()

    else:
        full_body_exclusion_enabled = MODE == 0 and not FULL_BODY
        if full_body_exclusion_enabled:
            full_body_used_image_ids = load_full_body_used_image_ids(FULL_BODY_CSV_FOLDER)

        # mode zero (and 2, though 2 isn't really functional
        first_loop = this_topic = this_cluster = n_cluster_topics = second_cluster_topic = None

        # make a list out of the topic no for looping
        if FUSION_PAIR_DICT is None:
            if IS_ONE_TOPIC:
                if GENERATE_FUSION_PAIRS:
                    print("doing GENERATE_FUSION_PAIRS and storing in FUSION_PAIR_DICT")
                    n_cluster_topics, small_fusion_columns = sort.find_sorted_suitable_indices(
                        TOPIC_NO,
                        MIN_VIDEO_FUSION_COUNT,
                        FUSION_FOLDER,
                        hsv_cluster_groups=HSV_GROUP_PRESETS[OBJECT_HSV_GROUP_PRESET_NAME if HSV_SOURCE_MODE == "object" else HSV_GROUP_PRESET_NAME],
                        manifest_file=FUSION_MANIFEST_FILE,
                        multipolicy = MULTIPOLICY,
                    )
                    log_fusion_pairs_summary("generated fusion_pairs", n_cluster_topics)
                    print(f"small_fusion_columns (for fusion pair classification): {small_fusion_columns}")
                    if bool(small_fusion_columns):
                        small_fusion_columns_as_pairs = [[-1, col] for col in small_fusion_columns]
                        n_cluster_topics = small_fusion_columns_as_pairs + n_cluster_topics
                        print(f"prepended small_fusion_columns as pairs to n_cluster_topics: {n_cluster_topics}")
                    if N_HSV > 0:
                        print("N_HSV > 0, so making FUSION_PAIR_DICT with keyword: [metacluster, hsv] structure")
                        FUSION_PAIR_DICT = {str(TOPIC_NO[0]): n_cluster_topics}
                    else:
                        print(f"N_HSV == 0, so keeping generated fusion pairs for {TOPIC_NO} without HSV")
                        # Non-HSV fusion runs still need the [arms_cluster, object_cluster] pairs.
                        FUSION_PAIR_DICT = {str(TOPIC_NO[0]): n_cluster_topics}
                    
                    if len(FUSION_PAIR_DICT) < 2000:
                        print("FUSION_PAIR_DICT", FUSION_PAIR_DICT)
                else:
                    # doing GENERATE_FUSION_PAIRS where no actual fusion document 
                    print(f"setting SELECT for IS_ONE_TOPIC {TOPIC_NO}")
                    this_topic = TOPIC_NO[0] if isinstance(TOPIC_NO, list) else TOPIC_NO
                    FUSION_PAIR_DICT = {this_topic: "no_pairs"}
        else: 
            print("FUSION_PAIR_DICT is not None")
        # pulls keys from the FUSION_PAIR_DICT, which are the topics/keywords
        # topic_keyword_list = FUSION_PAIR_DICT.keys()
        topic_keyword_list = []
        for key, value in FUSION_PAIR_DICT.items():
            topic_keyword_list.append(key)
        print("topic_keyword_list type", type(topic_keyword_list))
        print("topic_keyword_list[0]", topic_keyword_list[0])
        for this_topic in topic_keyword_list:

            ###          THE MAIN PART OF MAIN()           ###
            ### QUERY SQL BASED ON CLUSTERS AND MAP_IMAGES ###
    
            print(f"MODE 0 or 2, for this_topic {this_topic} sorting and saving CSV", CSV_FOLDER)
            #creating my objects

            # to loop or not to loop that is the cluster
            print(f"doing {CURRENT_MODE}: SORT_TYPE {SORT_TYPE}, IS_HAND_POSE_FUSION {IS_HAND_POSE_FUSION}, GENERATE_FUSION_PAIRS {GENERATE_FUSION_PAIRS}, MIN_VIDEO_FUSION_COUNT {MIN_VIDEO_FUSION_COUNT}, IS_TOPICS {IS_TOPICS}, IS_ONE_TOPIC {IS_ONE_TOPIC}, this_topic {this_topic}, USE_AFFECT_GROUPS {USE_AFFECT_GROUPS}")
            if IS_HAND_POSE_FUSION or IS_CLUSTER or IS_TOPICS: first_loop = True
            if VERBOSE: print("first_loop", first_loop)

            if IS_ONE_CLUSTER:
                print(f"setting SELECT for IS_ONE_CLUSTER {CLUSTER_NO}")
                this_cluster = CLUSTER_NO

            # selectSQL takes a cluster_no and this_topic
            if IS_HAND_POSE_FUSION and ONLY_ONE:
                print("IS_HAND_POSE_FUSION is True")
                # select on both, sort on CLUSTER_NO 
                # this sends pose and gesture in as a list, and an empty topic
                this_cluster = [CLUSTER_NO, HAND_POSE_NO]
            
            if IS_HAND_POSE_FUSION and not ONLY_ONE:
                # print("IS_HAND_POSE_FUSION and not ONLY_ONE")
                if GENERATE_FUSION_PAIRS and FUSION_PAIR_DICT is None:
                    print("FUSION_PAIR_DICT is None so doing GENERATE_FUSION_PAIRS and storing in FUSION_PAIR_DICT")
                    n_cluster_topics = sort.find_sorted_suitable_indices(
                        this_topic,
                        MIN_VIDEO_FUSION_COUNT,
                        FUSION_FOLDER,
                        hsv_cluster_groups=HSV_GROUP_PRESETS[HSV_GROUP_PRESET_NAME],
                        manifest_file=FUSION_MANIFEST_FILE,
                    )
                elif GENERATE_FUSION_PAIRS and FUSION_PAIR_DICT is not None:
                    print("FUSION_PAIR_DICT is not None so using existing FUSION_PAIR_DICT")
                    n_cluster_topics = FUSION_PAIR_DICT[this_topic]
                    log_fusion_pairs_summary("set n_cluster_topics from FUSION_PAIR_DICT", n_cluster_topics)
                    print(f"small_fusion_columns (for fusion pair classification): {small_fusion_columns}")
                elif USE_FUSION_PAIR_DICT:
                    print("using USE_FUSION_PAIR_DICT to generate n_cluster_topics: ", FUSION_PAIR_DICT)
                    n_cluster_topics = FUSION_PAIR_DICT[this_topic]
                else: 
                    print("generate n_cluster_topics from FUSION_PAIRS,", FUSION_PAIRS)
                    n_cluster_topics = FUSION_PAIRS
                unfiltered_fusion_pair_count = (
                    len(n_cluster_topics) if isinstance(n_cluster_topics, list) else None
                )
                n_cluster_topics = filter_mode0_fusion_pairs(
                    n_cluster_topics,
                    FULL_BODY,
                    FUSION_PAIR_LIST_EXCLUDE_BODY,
                    FUSION_PAIR_LIST_EXCLUDE_ARMS,
                    MODE,
                )
                if (
                    unfiltered_fusion_pair_count is not None
                    and len(n_cluster_topics) != unfiltered_fusion_pair_count
                ):
                    exclusion_list_name = (
                        "FUSION_PAIR_LIST_EXCLUDE_BODY"
                        if FULL_BODY
                        else "FUSION_PAIR_LIST_EXCLUDE_ARMS"
                    )
                    print(
                        f"[FUSION PAIR EXCLUDE] topic={this_topic} list={exclusion_list_name} "
                        f"removed={unfiltered_fusion_pair_count - len(n_cluster_topics)} "
                        f"remaining={len(n_cluster_topics)}"
                    )
                log_fusion_pairs_summary(
                    f"IS_HAND_POSE_FUSION and not ONLY_ONE topic={this_topic} fusion_pairs",
                    n_cluster_topics,
                )
            elif IS_CLUSTER:
                n_cluster_topics = range(N_CLUSTERS)
                if IS_ONE_TOPIC: second_cluster_topic = this_topic
                print(f"IS_CLUSTER is {IS_CLUSTER} with {n_cluster_topics}, and second_cluster_topic {second_cluster_topic}")
            elif IS_TOPICS:
                if USE_AFFECT_GROUPS: n_cluster_topics = len(AFFECT_GROUPS_LISTS) # redefine for affect groups
                else: n_cluster_topics = range(N_TOPICS)
                if this_cluster is not None: second_cluster_topic = this_cluster
                # if USE_AFFECT_GROUPS: N_CLUSTERS = len(AFFECT_GROUPS_LISTS) # redefine for affect groups
                print(f"IS_TOPICS is {IS_TOPICS} with {n_cluster_topics}")

            # Compute per-topic object signature collapse mapping so that small bins are merged
            # into larger canonical ones before iterating fusion pairs.
            global _collapse_discarded_set, _collapse_sources_map, _collapse_targets_to_sources
            _collapse_discarded_set = set()
            _collapse_sources_map = {}
            _collapse_targets_to_sources = {}
            if DO_OBJECT_COLLAPSE and IS_HAND_POSE_FUSION:
                try:
                    if SegmentHelper_name is not None:
                        if not SegmentHelper_name.replace('_', '').isalnum():
                            raise ValueError(f"Invalid SegmentHelper_name: {SegmentHelper_name!r}")
                        _sig_rows = session.execute(text(
                            f"SELECT ios.cluster_id, COUNT(*) AS cnt"
                            f" FROM ImagesObjectSignatures ios"
                            f" JOIN `{SegmentHelper_name}` sh ON ios.image_id = sh.image_id"
                            f" GROUP BY ios.cluster_id"
                        )).fetchall()
                    else:
                        _topic_id_for_collapse = int(float(this_topic)) if this_topic is not None else None
                        if _topic_id_for_collapse is None:
                            raise ValueError("DO_OBJECT_COLLAPSE requires SegmentHelper_name or a numeric this_topic")
                        _sig_rows = session.execute(text(
                            "SELECT ios.cluster_id, COUNT(*) AS cnt"
                            " FROM ImagesObjectSignatures ios"
                            " JOIN ImagesTopics it ON ios.image_id = it.image_id"
                            " WHERE it.topic_id = :topic_id"
                            " GROUP BY ios.cluster_id"
                        ), {'topic_id': _topic_id_for_collapse}).fetchall()

                    _topic_sig_counts = {int(r.cluster_id): int(r.cnt) for r in _sig_rows}
                    _collapse_result = cl.compute_topic_collapse_mapping(_topic_sig_counts, OBJECT_COLLAPSE_MIN)
                    _collapse_discarded_set = set(_collapse_result['discarded'])
                    _collapse_sources_map = _collapse_result['mapping']
                    for _src, _tgt in _collapse_sources_map.items():
                        _collapse_targets_to_sources.setdefault(_tgt, []).append(_src)
                    print(f"[COLLAPSE] mapping ready for topic={this_topic}: {_collapse_result['stats']}")
                except Exception as _collapse_err:
                    print(f"[COLLAPSE] WARNING: collapse mapping failed, running without collapse: {_collapse_err}")
                    _collapse_discarded_set = set()
                    _collapse_sources_map = {}
                    _collapse_targets_to_sources = {}

            if N_HSV > 0:
                n_hsv_clusters = range(0,N_HSV+1)
            else:
                n_hsv_clusters = [0]

            def select_map_images(
                this_cluster,
                this_topic,
                hsv_cluster=None,
                hsv_source="background",
                cycle_stage="background",
                background_hsv_cluster=None,
                use_hsv_override=None,
                allow_object_none=False,
                use_meta_cluster=False,
                meta_cluster_id=None,
            ):
                global CURRENT_HSV_CYCLE_META
                if (
                    IS_HAND_POSE_FUSION
                    and not filter_mode0_fusion_pairs(
                        [this_cluster],
                        FULL_BODY,
                        FUSION_PAIR_LIST_EXCLUDE_BODY,
                        FUSION_PAIR_LIST_EXCLUDE_ARMS,
                        MODE,
                    )
                ):
                    exclusion_list_name = (
                        "FUSION_PAIR_LIST_EXCLUDE_BODY"
                        if FULL_BODY
                        else "FUSION_PAIR_LIST_EXCLUDE_ARMS"
                    )
                    print(
                        f"[FUSION PAIR EXCLUDE] skipping pair={this_cluster} "
                        f"topic={this_topic} list={exclusion_list_name}"
                    )
                    return
                resolved_hsv_source = hsv_source
                effective_use_hsv = USE_HSV if use_hsv_override is None else bool(use_hsv_override)
                if resolved_hsv_source == "object":
                    CURRENT_HSV_CYCLE_META = make_hsv_cycle_meta(
                        this_cluster,
                        this_topic,
                        background_hsv=background_hsv_cluster,
                        object_hsv=hsv_cluster,
                        cycle_stage=cycle_stage,
                    )
                else:
                    CURRENT_HSV_CYCLE_META = make_hsv_cycle_meta(
                        this_cluster,
                        this_topic,
                        background_hsv=hsv_cluster,
                        cycle_stage=cycle_stage,
                    )
                print("CURRENT_HSV_CYCLE_META", CURRENT_HSV_CYCLE_META)

                # TEMP HACK FIX
                if FOCUS_CLUSTER_HACK_LIST is not None and this_cluster not in FOCUS_CLUSTER_HACK_LIST:
                    print(f"skipping cluster {this_cluster} b/c not in hack list")
                    return
                if VERBOSE: print("select_map_images this_cluster", this_cluster)
                if VERBOSE: print("select_map_images this_topic", this_topic)
                if VERBOSE: print("select_map_images hsv_cluster", hsv_cluster)
                add_mode0_count("select_calls", 1)
                select_start = time.perf_counter()
                resultsjson = selectSQL(
                    this_cluster,
                    this_topic,
                    hsv_cluster,
                    hsv_source=resolved_hsv_source,
                    use_hsv_override=effective_use_hsv,
                    allow_object_none=allow_object_none,
                    use_meta_cluster=use_meta_cluster,
                    meta_cluster_id=meta_cluster_id,
                )
                add_mode0_timing("sql_select", time.perf_counter() - select_start)
                print(f"DEBUG - Got {len(resultsjson)} results from selectSQL with cluster={this_cluster}, topic={this_topic}, hsv={hsv_cluster}")
                if len(resultsjson) < MIN_CYCLE_COUNT:
                    print(f"less than {MIN_CYCLE_COUNT} resultsjson, skipping this {this_cluster} and {this_topic}")
                    return
                else:
                    print(f"Got {len(resultsjson)} results from selectSQL for cluster {this_cluster}, topic {this_topic}, hsv {hsv_cluster} - proceeding to map_images")
                    # folder_name = this_topic[0] if this_topic else this_cluster
                    map_dispatch_start = time.perf_counter()
                    map_images(resultsjson, this_cluster, this_topic, CURRENT_HSV_CYCLE_META)
                    add_mode0_timing("map_dispatch", time.perf_counter() - map_dispatch_start)

            def sub_select_clusters_by_hsv(cluster_topic_no, n_cluster_topics):
                # N_HSV
                # make a list where the first value matches cluster_topic_no and the second value is assigned from range(1,N_HSV+1)
                if USE_HSV: all_potential_hsv_clusters = [[cluster_topic_no, i] for i in range(1, N_HSV + 1)]
                else: all_potential_hsv_clusters = [[cluster_topic_no, 0]]
                # print(f"all_potential_hsv_clusters for cluster_topic_no {cluster_topic_no} is {all_potential_hsv_clusters}")
                this_n_hsv_clusters = []
                all_other_hsv_clusters = []
                this_cluster_topics = [x for x in n_cluster_topics if x[0] == cluster_topic_no]
                # print(f"this_cluster_topics for cluster_topic_no {cluster_topic_no} is {this_cluster_topics}")
                if any(isinstance(x, list) and x[0] == cluster_topic_no for x in n_cluster_topics):
                    # print(f"n_cluster_topics contains lists with cluster_topic_no {cluster_topic_no}")
                    this_n_hsv_clusters = this_cluster_topics
                else:
                    for this_cluster in all_potential_hsv_clusters:
                        # print(f"checking cluster_topic_no {this_cluster} against hsv cluster {all_potential_hsv_clusters}")
                        if this_cluster in n_cluster_topics:
                            this_n_hsv_clusters.append(this_cluster)
                        else:
                            all_other_hsv_clusters.append(this_cluster[1])
                    # if VERBOSE: print(f"all_other_hsv_clusters for cluster_topic_no {cluster_topic_no} is {all_other_hsv_clusters}")
                    # if VERBOSE: print(f"all_potential_hsv_clusters for cluster_topic_no {cluster_topic_no} is {all_potential_hsv_clusters}")
                    all_other_pair_list = [cluster_topic_no, all_other_hsv_clusters]
                    this_n_hsv_clusters.append(all_other_pair_list)
                # if VERBOSE: print(f"this_n_hsv_clusters for cluster_topic_no {cluster_topic_no} is {this_n_hsv_clusters}")

                # for this_cluster in n_cluster_topics:
                #     # print(f"checking cluster_topic_no {cluster_topic_no} against hsv cluster {this_cluster[0]}")
                #     if this_cluster[0] == cluster_topic_no:
                #         # print(f"appending cluster_topic_no {this_cluster} to this_n_hsv_clusters")
                #         this_n_hsv_clusters.append(this_cluster)
                # # print(f"this_n_hsv_clusters for cluster_topic_no {cluster_topic_no} is {this_n_hsv_clusters}")
                return this_n_hsv_clusters

            def do_first_select_map_images(cluster_topic_no, second_cluster_topic, hsv_cluster=None, route_policy=None):
                if route_policy is None:
                    route_policy = {
                        "hsv_source": "object" if HSV_SOURCE_MODE == "object" else "background",
                        "cycle_stage": "object" if HSV_SOURCE_MODE == "object" else "background",
                        "use_hsv": USE_HSV,
                        "allow_object_none": False,
                        "use_meta_cluster": False,
                        "meta_cluster_id": None,
                    }

                hsv_source = route_policy.get("hsv_source", "background")
                cycle_stage = route_policy.get("cycle_stage", "background")
                use_hsv_override = bool(route_policy.get("use_hsv", USE_HSV))
                allow_object_none = bool(route_policy.get("allow_object_none", False))
                use_meta_cluster = bool(route_policy.get("use_meta_cluster", False))
                meta_cluster_id = route_policy.get("meta_cluster_id")
                print(f"cluster_topic_no: {cluster_topic_no}, hsv_cluster: {hsv_cluster}")
                if isinstance(cluster_topic_no, list):
                    print(f"cluster_topic_no[0]: {cluster_topic_no[0]}, START_CLUSTER: {START_CLUSTER} IS_CLUSTER: {IS_CLUSTER}")
                if IS_CLUSTER and cluster_topic_no < START_CLUSTER: 
                    print(f"skipping cluster_topic_no {cluster_topic_no} because it is less than START_CLUSTER {START_CLUSTER}")
                    return
                if isinstance(cluster_topic_no, list) and cluster_topic_no[0] < START_CLUSTER and cluster_topic_no[0] != -1: 
                    # cluster_topic_no[0] != -1 avoids letting this derail the small clusters that get -1 for pose
                    print(f"skipping fusion pair {cluster_topic_no} because it is less than START_CLUSTER {START_CLUSTER}")
                    return # for fusion pairs, IS_CLUSTER is False
                if (
                    isinstance(cluster_topic_no, list)
                    and len(cluster_topic_no) >= 2
                    and cluster_topic_no[1] in SKIP_OBJECT_NONE_CLUSTERS
                ):
                    print(
                        f"skipping fusion pair {cluster_topic_no} because object cluster is in "
                        f"SKIP_OBJECT_NONE_CLUSTERS {SKIP_OBJECT_NONE_CLUSTERS[:5]}"
                    )
                    return
                if DO_OBJECT_COLLAPSE and isinstance(cluster_topic_no, list) and len(cluster_topic_no) >= 2:
                    print(f"[COLLAPSE] checking fusion pair {cluster_topic_no} for pose_no {_pose_val} against collapse mapping")
                    try:
                        _pose_val = int(float(cluster_topic_no[1]))
                    except (TypeError, ValueError):
                        _pose_val = None
                    if _pose_val is not None and _pose_val in _collapse_discarded_set:
                        print(f"[COLLAPSE] skipping pair {cluster_topic_no}: pose_no {_pose_val} discarded by collapse mapping")
                        return
                    if _pose_val is not None and _pose_val in _collapse_sources_map:
                        print(f"[COLLAPSE] skipping pair {cluster_topic_no}: pose_no {_pose_val} is a collapse source → target {_collapse_sources_map[_pose_val]}")
                        return
                if USE_AFFECT_GROUPS: 
                    cluster_topic_no = AFFECT_GROUPS_LISTS[cluster_topic_no] # redefine cluster_no with affect group list
                if IS_TOPICS and not IS_HAND_POSE_FUSION: 
                    print(f"IS_TOPICS and not IS_HAND_POSE_FUSION, passing in second_cluster_topic: {second_cluster_topic}, cluster_topic_no: {cluster_topic_no}, hsv_cluster: {hsv_cluster}")
                    select_map_images(
                        second_cluster_topic,
                        cluster_topic_no,
                        hsv_cluster,
                        hsv_source=hsv_source,
                        cycle_stage=cycle_stage,
                        use_hsv_override=use_hsv_override,
                        allow_object_none=allow_object_none,
                        use_meta_cluster=use_meta_cluster,
                        meta_cluster_id=meta_cluster_id,
                    )
                elif IS_CLUSTER: 
                    print(f"IS_CLUSTER, passing in cluster_topic_no: {cluster_topic_no}, second_cluster_topic: {second_cluster_topic}, hsv_cluster: {hsv_cluster}")
                    select_map_images(
                        cluster_topic_no,
                        second_cluster_topic,
                        hsv_cluster,
                        hsv_source=hsv_source,
                        cycle_stage=cycle_stage,
                        use_hsv_override=use_hsv_override,
                        allow_object_none=allow_object_none,
                        use_meta_cluster=use_meta_cluster,
                        meta_cluster_id=meta_cluster_id,
                    )
                elif IS_HAND_POSE_FUSION: 
                    # I think this is for one topic with pose/gesture fusion
                    print(f"IS_HAND_POSE_FUSION, passing in cluster_topic_no: {cluster_topic_no}, this_topic: {this_topic}, hsv_cluster: {hsv_cluster}")
                    select_map_images(
                        cluster_topic_no,
                        this_topic,
                        hsv_cluster,
                        hsv_source=hsv_source,
                        cycle_stage=cycle_stage,
                        use_hsv_override=use_hsv_override,
                        allow_object_none=allow_object_none,
                        use_meta_cluster=use_meta_cluster,
                        meta_cluster_id=meta_cluster_id,
                    )

            if CURRENT_MODE == 'heft_torso_keywords' and IS_HAND_POSE_FUSION and not USE_HSV:
                print("doing heft_torso_keywords without HSV: iterating fusion pairs directly")
                if first_loop:
                    if isinstance(n_cluster_topics, list):
                        cluster_topic_iter = n_cluster_topics
                        print("cluster_topic_iter is a list:", type(cluster_topic_iter), cluster_topic_iter)
                    else:
                        print("cluster_topic_iter is not a list, exiting:", type(cluster_topic_iter), cluster_topic_iter)
                        exit()
                        cluster_topic_iter = []
                    route_counts = object_column_totals = arms_to_meta_map = None
                    route_bucket_stats = {}
                    object_none_bucket_stats = {}
                    object_none_pair_count = 0
                    if MULTIPOLICY:
                        try:
                            route_counts, object_column_totals = build_route_counts_from_fusion_matrix(FUSION_FOLDER)
                        except Exception as route_e:
                            print(f"Failed to load fusion matrix routing stats: {route_e}")
                            route_counts, object_column_totals = {}, {}
                        try:
                            arms_to_meta_map = load_arms_to_meta_cluster_map()
                        except Exception as meta_e:
                            print(f"Failed to load Arms->MetaBody map, disabling meta fallback: {meta_e}")
                            arms_to_meta_map = {}
                    print("about to itterate cluster_topic_iter:", cluster_topic_iter)
                    for cluster_topic_no in cluster_topic_iter:
                        print(f"cluster_topic_no {cluster_topic_no}")
                        route_policy = None
                        if MULTIPOLICY:
                            route_policy = classify_fusion_pair_route(
                                cluster_topic_no,
                                route_counts or {},
                                object_column_totals or {},
                                arms_to_meta_map or {},
                            )
                            if route_policy is None:
                                print(f"No route policy for pair {cluster_topic_no}, skipping this pair")
                                continue

                            route_bucket = route_policy.get("bucket", "unknown")
                            route_bucket_stats[route_bucket] = route_bucket_stats.get(route_bucket, 0) + 1

                            object_cluster_id = None
                            if isinstance(cluster_topic_no, list) and len(cluster_topic_no) >= 2:
                                try:
                                    object_cluster_id = int(float(cluster_topic_no[1]))
                                except (TypeError, ValueError):
                                    object_cluster_id = None
                            if object_cluster_id in OBJECT_NONE_CLUSTERS:
                                object_none_pair_count += 1
                                object_none_bucket_stats[route_bucket] = object_none_bucket_stats.get(route_bucket, 0) + 1

                            print(
                                f"[MULTIPOLICY] pair={cluster_topic_no} bucket={route_bucket} "
                                f"cell={route_policy.get('cell_count')} col_total={route_policy.get('column_total')} "
                                f"hsv={route_policy.get('use_hsv')} source={route_policy.get('hsv_source')} "
                                f"meta={route_policy.get('use_meta_cluster')} reason={route_policy.get('reason')}"
                            )

                        if route_policy and route_policy.get("use_hsv"):
                            preset_name = (
                                OBJECT_HSV_GROUP_PRESET_NAME
                                if route_policy.get("hsv_source") == "object"
                                else HSV_GROUP_PRESET_NAME
                            )
                            hsv_groups = expand_hsv_query_groups(HSV_GROUP_PRESETS.get(preset_name, []))
                            if not hsv_groups:
                                print(
                                    f"[MULTIPOLICY] No HSV groups found for preset {preset_name}; "
                                    f"falling back to non-HSV for pair {cluster_topic_no}"
                                )
                                fallback_policy = dict(route_policy)
                                fallback_policy["use_hsv"] = False
                                print(f"[MULTIPOLICY - do_first_select_map_images] pair={cluster_topic_no} falling back to non-HSV route")
                                do_first_select_map_images(cluster_topic_no, second_cluster_topic, None, route_policy=fallback_policy)
                            else:
                                for hsv_cluster in hsv_groups:
                                    print(f"[MULTIPOLICY - do_first_select_map_images] pair={cluster_topic_no} using HSV cluster {hsv_cluster} from preset {preset_name}")   
                                    do_first_select_map_images(
                                        cluster_topic_no,
                                        second_cluster_topic,
                                        hsv_cluster,
                                        route_policy=route_policy,
                                    )
                        else:
                            print(f"[MULTIPOLICY - do_first_select_map_images] pair={cluster_topic_no} using [else] non-HSV route")
                            do_first_select_map_images(cluster_topic_no, second_cluster_topic, None, route_policy=route_policy)

                    if MULTIPOLICY and route_bucket_stats:
                        print(f"[MULTIPOLICY] bucket summary: {route_bucket_stats}")
                        print(
                            f"[MULTIPOLICY] object-none summary: total_pairs={object_none_pair_count} "
                            f"bucket_counts={object_none_bucket_stats}"
                        )
                else:
                    print("doing regular linear")
                    select_map_images(this_cluster, this_topic, None)

            elif CURRENT_MODE == 'heft_torso_keywords' and USE_HSV and N_HSV > 0:
                print("doing heft_torso_keywords with N_HSV > 0, so Keyword -> MetaClusters -> HSV")
                for cluster_topic_no in range(N_CLUSTERS):
                    # print(f"cluster_topic_no range(N_CLUSTERS): {cluster_topic_no}, n_hsv_clusters: {n_hsv_clusters}")
                    if isinstance(n_cluster_topics, list) and len(n_cluster_topics) > 1:
                        # print(f"cluster_topic_no: {cluster_topic_no}, len this_n_hsv_clusters: {len(n_cluster_topics)}")
                        this_n_hsv_clusters = sub_select_clusters_by_hsv(cluster_topic_no, n_cluster_topics)
                    elif not isinstance(n_cluster_topics, list) and n_cluster_topics is not None:
                        this_n_hsv_clusters = n_cluster_topics
                    else:
                        # when there are no hsv from fusion pairs, make a list containing one entry for all hsv values
                        this_n_hsv_clusters = [list(n_hsv_clusters)]
                    print(f"cluster_topic_no: {cluster_topic_no}, this_n_hsv_clusters: {this_n_hsv_clusters}")

                    if first_loop:
                        print("first loop is ", first_loop)
                        # for cluster_topic_no in this_n_cluster_topics:
                        for hsv_cluster in this_n_hsv_clusters:
                            do_first_select_map_images(cluster_topic_no, second_cluster_topic, hsv_cluster)
                    else:
                        print("doing regular linear")
                        select_map_images(this_cluster, this_topic, hsv_cluster)
            else:
                print("not finding the hooks to start select_map_images() ")
            if "3D" in CURRENT_MODE:
                # do 3D bodies processing
                print("doing 3D bodies specific processing")
                if first_loop:
                    print("first loop is ", first_loop)
                    for cluster_topic_no in n_cluster_topics:
                        do_first_select_map_images(cluster_topic_no, second_cluster_topic)
                    else:
                        print("doing regular linear")
                        select_map_images(this_cluster, this_topic)

            if "paris" in CURRENT_MODE:
                print("doing Paris specific processing")
                if first_loop:
                    print("first loop is ", first_loop)
                    for cluster_topic_no in n_cluster_topics:
                        do_first_select_map_images(cluster_topic_no, second_cluster_topic)
                else:
                    print("doing regular linear")
                    select_map_images(this_cluster, this_topic)

            if MODE == 2:
                print("MODE 2, now assembling from CSV_FOLDER", CSV_FOLDER)
                save_images_from_csv_folder()

        if mode0_parallel_enabled:
            print("[MODE0] draining remaining process_linear jobs")
            drain_mode0_jobs(wait_all=True)
            if mode0_pool is not None:
                mode0_pool.close()
                mode0_pool.join()

        print_mode0_timing_summary()
        write_leg_pose_log()


if __name__ == '__main__':
    main()