import os
import shutil
import random
from tqdm import tqdm

def prepare_cvc_clinicdb(raw_dir, processed_dir, split_ratio=0.8):
    img_src = os.path.join(raw_dir, "CVC-ClinicDB", "TIF", "Original")
    mask_src = os.path.join(raw_dir, "CVC-ClinicDB", "TIF", "Ground Truth")
    return process_generic(img_src, mask_src, processed_dir, split_ratio, "cvc")

def prepare_kvasir_seg(raw_dir, processed_dir, split_ratio=0.8):
    # Fixed path based on listing
    base = os.path.join(raw_dir, "kvasir-sessile", "kvasir-seg", "Kvasir-SEG")
    img_src = os.path.join(base, "images")
    mask_src = os.path.join(base, "masks")
    return process_generic(img_src, mask_src, processed_dir, split_ratio, "kvasir")

def process_generic(img_src, mask_src, processed_dir, split_ratio, prefix):
    dirs = {
        "train_images": os.path.join(processed_dir, "train_images"),
        "train_masks": os.path.join(processed_dir, "train_masks"),
        "val_images": os.path.join(processed_dir, "val_images"),
        "val_masks": os.path.join(processed_dir, "val_masks")
    }
    for d in dirs.values(): os.makedirs(d, exist_ok=True)
    
    all_images = [f for f in os.listdir(img_src) if f.lower().endswith((".tif", ".png", ".jpg"))]
    random.seed(42)
    random.shuffle(all_images)
    
    split_idx = int(len(all_images) * split_ratio)
    train_imgs, val_imgs = all_images[:split_idx], all_images[split_idx:]
    
    def copy_files(file_list, target_img_dir, target_mask_dir):
        for f in tqdm(file_list):
            shutil.copy(os.path.join(img_src, f), os.path.join(target_img_dir, f"{prefix}_{f}"))
            shutil.copy(os.path.join(mask_src, f), os.path.join(target_mask_dir, f"{prefix}_{f}"))

    copy_files(train_imgs, dirs["train_images"], dirs["train_masks"])
    copy_files(val_imgs, dirs["val_images"], dirs["val_masks"])

if __name__ == "__main__":
    print("Processing CVC-ClinicDB...")
    prepare_cvc_clinicdb("data/raw", "data/processed")
    print("Processing Kvasir-SEG...")
    try:
        prepare_kvasir_seg("data/raw", "data/processed")
    except Exception as e:
        print(f"Kvasir-SEG skipped or failed: {e}")
    print("All datasets processed!")
