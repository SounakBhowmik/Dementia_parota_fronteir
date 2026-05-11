import os
import random
from collections import defaultdict
from data.dataset import *

def build_patient_index(root_dir):
    """
    Returns:
        patient_dict[patient_id] = list of (img_path, label)
    """
    patient_dict = defaultdict(list)

    label_map = {
        "NonDemented": 0,
        "Demented": 1 # ,let's work only with the Demented and Non-demented patients
        # "Converted": 1
    }

    for class_name, label in label_map.items():
        class_dir = os.path.join(root_dir, class_name)

        for file in os.listdir(class_dir):
            # if not file.lower().endswith(".jpg"):
            #     continue

            patient_id = extract_patient_id(file)
            img_path = os.path.join(class_dir, file)

            patient_dict[patient_id].append((img_path, label))

    return patient_dict

def patient_wise_split(
    patient_dict,
    train_ratio=0.65,
    val_ratio=0.35,
    seed=42
):
    # Using no Test set, only train and validation set
    random.seed(seed)

    patient_ids = list(patient_dict.keys())
    random.shuffle(patient_ids)

    n_total = len(patient_ids)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_ids = patient_ids[:n_train]
    val_ids = patient_ids[n_train:]   #n_train + n_val]
    # test_ids = patient_ids[n_train + n_val:]

    def collect(ids):
        samples = []
        for pid in ids:
            samples.extend(patient_dict[pid])
        return samples

    return (
        collect(train_ids),
        collect(val_ids)  #,
        # collect(test_ids),
    )
