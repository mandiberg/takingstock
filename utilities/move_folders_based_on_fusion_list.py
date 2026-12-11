import os

'''
This script is for moving folders (and files I think) based on the fusion list. 
It moves files with the fusion cluster pairs into a a subfolder in that directory
I believe it is designed to work with make_video MODES 0 and 1:
It parses clustercc and clusterc_ filenames
'''
# FOLDER = "/Volumes/LaCie/segment_images_theoffice/output_folder/_ARMS_Thoma_nolimit/_4check"
# FOLDER = "/Volumes/LaCie/output_folder/_ARMS_T15_prints_oct17_round1"
FOLDER = "/Users/michaelmandiberg/Documents/projects-active/facemap_production/_ARMS_Thoma_Nov28merged/"
MOVED_FOLDERS = "moved_folders"
NEW_FOLDER = os.path.join(FOLDER, MOVED_FOLDERS)
os.makedirs(NEW_FOLDER, exist_ok=True)

FUSION_PAIR_DICT_DETECTIONS_TOMOVE = {
    0: [

# exclude

# fkipped
[110, 1],
[167, 1],
[167, 15],
[172, 1],
[310, 1],
[324, 1],
[513, 1],
[513, 15],
[555, 1],
[605, 1],
[609, 1],
[609, 15],
[81, 1],
[81, 15],
[90, 1],
[137, 11],
[184, 11],
[188, 11],
[290, 11],
[301, 11],
[359, 11],
[37, 11],
[425, 11],
[432, 11],
[45, 11],
[462, 11],
[516, 11],
[574, 11],
[580, 11],
[655, 11],
[662, 11],
[734, 11],
[77, 11],
[106, 2341],
[129, 15],
[129, 2263],
[129, 2341],
[129, 586],
[129, 7],
[129, 727],
[140, 2341],
[140, 734],
[153, 727],
[164, 2263],
[173, 2341],
[173, 734],
[174, 1],
[174, 1],
[174, 2341],
[174, 734],
[176, 1],
[176, 15],
[176, 2341],
[252, 15],
[252, 15],
[252, 2263],
[252, 2341],
[252, 586],
[252, 727],
[252, 734],
[254, 1],
[254, 1],
[254, 15],
[254, 15],
[294, 727],
[299, 1],
[299, 15],
[299, 2341],
[299, 586],
[329, 727],
[329, 733],
[410, 15],
[410, 15],
[410, 2263],
[410, 2341],
[410, 734],
[460, 727],
[472, 2341],
[487, 15],
[487, 2263],
[487, 2341],
[487, 727],
[490, 1],
[490, 1],
[490, 15],
[490, 15],
[490, 2263],
[490, 2341],
[490, 727],
[490, 733],
[490, 960],
[490, 960],
[566, 2341],
[579, 2341],
[612, 15],
[701, 1685],
[701, 258],
[701, 58],
[718, 2341],
[718, 734],
[720, 2341],
[720, 727],
[749, 2341],
[749, 727],
[749, 733],
[752, 1685],
[752, 1685],
[752, 2263],
[752, 2341],
[752, 586],
[752, 727],
[752, 733],
[752, 960],
[752, 960],
[757, 2341],
[764, 2263],

    ]
}

def extract_fustion_cluster(name):
    name = name.replace("_ct", "_")
    folder_arms_pose = folder_signature = None
    print(f"extracting fusion cluster from name {name}")
    if "wav" in name:
        # handle audio file format: multitrack_mixdown_offset_cc183_p1_t0_1781177644.763904.wav
        folder_arms_pose = name.split("cc")[1].split("_")[0]
        folder_signature = name.split("p")[1].split("_")[0]
    elif "cluster-" in name:
        folder_arms_pose = name.split("cluster-")[1].split("_")[0]
    elif "clustercc" in name:
        folder_arms_pose = name.split("clustercc")[1].split("_")[0]
    elif "merged_cluster" in name:
        folder_arms_pose = name.split("merged_cluster")[1].split("_")[0]
    elif "_c" in name:    
        folder_arms_pose = name.split("_c")[1].split("_")[0]
    if "_p" in name:
        folder_signature = name.split("_p")[1].split("_")[0]
    if folder_arms_pose is not None and folder_signature is not None:
        print(f"extracted fusion cluster {folder_arms_pose} and {folder_signature} from name {name}")
        folder_arms_pose = int(folder_arms_pose)
        folder_signature = int(folder_signature)
    else:
        print(f"Failed to extract fusion cluster from name {name}")
    return folder_arms_pose, folder_signature

def move_folder(folderpath, new_folderpath):
    # foldername = os.path.basename(folderpath)
    # new_folderpath = os.path.join(new_root, foldername)
    os.makedirs(new_folderpath, exist_ok=True)
    for filename in os.listdir(folderpath):
        old_file = os.path.join(folderpath, filename)
        new_file = os.path.join(new_folderpath, filename)
        os.rename(old_file, new_file)
    # delete old folder
    os.rmdir(folderpath)
    print(f"Moved folder {folderpath} to {new_folderpath}")

def move_file(filename):
    if filename.endswith("manifest.json"):
        # allow it to proceed
        pass
    elif filename.startswith(".") or filename.startswith("_") or filename.startswith("image_ids.txt") or filename.endswith(".sql") or filename.endswith(".json"):
        print(f"Skipping file {filename} because it is a hidden file or an output file")
        return
    filepath = os.path.join(FOLDER, filename)
    new_filepath = os.path.join(NEW_FOLDER, filename)
    # check to see if filename already exists at new_filepath
    if os.path.exists(new_filepath):
        print("the new_filepath already exists")
        return
    os.rename(filepath, new_filepath)
    print(f"Moved file {filepath} to {new_filepath}")


def get_list(folderpath):
        # folders and files may be mixed (e.g. clustercc folders and merged_cluster jpgs),
    # so decide per item in main() rather than from the first entry
    return os.listdir(folderpath)

def main():
    filelist = get_list(FOLDER)
    for name in filelist:
        print(f"Processing file: {name}")
        if MOVED_FOLDERS in name:
            print(f"Skipping folder {name} because it is in the moved folders")
            continue
        folderpath = os.path.join(FOLDER, name)
        this_arms_pose, this_signature = extract_fustion_cluster(name)
        if this_arms_pose is not None and this_signature is not None:
            for dict_arms, dict_sig in FUSION_PAIR_DICT_DETECTIONS_TOMOVE[0]:
                if dict_arms == this_arms_pose and dict_sig == this_signature:
                    print(f"FOUND {name} is in cluster {this_arms_pose} and p {this_signature}")
                    if os.path.isdir(folderpath):
                        new_root = os.path.join(NEW_FOLDER, os.path.basename(folderpath))
                        move_folder(folderpath, new_root)
                    else:
                        move_file(name)
                    break


if __name__ == "__main__":
    main()