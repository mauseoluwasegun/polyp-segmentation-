import torch
import torch.nn as nn
import torch.optim as optim
from models.unet import UNET
from models.attention_unet import AttentionUNET
from datasets.polyp_dataset import PolypDataset
from utils.transforms import get_transforms
from training.train import train_fn
from training.evaluate import check_accuracy
from torch.utils.data import DataLoader

from utils.loss import DiceBCELoss
from training.train import save_checkpoint

# --- Configuration ---
class Config:
    LEARNING_RATE = 1e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 16
    NUM_EPOCHS = 20
    IMAGE_HEIGHT = 256 # Increased for research quality
    IMAGE_WIDTH = 256
    NUM_WORKERS = 2
    PIN_MEMORY = True
    TRAIN_IMG_DIR = "data/processed/train_images"
    TRAIN_MASK_DIR = "data/processed/train_masks"
    VAL_IMG_DIR = "data/processed/val_images"
    VAL_MASK_DIR = "data/processed/val_masks"
    USE_HYBRID_LOSS = True

def main():
    train_transform, val_transforms = get_transforms(Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH)

    # model = UNET(in_channels=3, out_channels=1).to(Config.DEVICE)
    model = AttentionUNET(in_channels=3, out_channels=1).to(Config.DEVICE)
    
    if Config.USE_HYBRID_LOSS:
        loss_fn = DiceBCELoss()
    else:
        loss_fn = nn.BCEWithLogitsLoss()
        
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)

    train_ds = PolypDataset(image_dir=Config.TRAIN_IMG_DIR, mask_dir=Config.TRAIN_MASK_DIR, transform=train_transform)
    val_ds = PolypDataset(image_dir=Config.VAL_IMG_DIR, mask_dir=Config.VAL_MASK_DIR, transform=val_transforms)

    train_loader = DataLoader(
        train_ds, 
        batch_size=Config.BATCH_SIZE, 
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        shuffle=True
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=Config.BATCH_SIZE, 
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        shuffle=False
    )

    scaler = torch.cuda.amp.GradScaler()
    best_dice = 0

    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{Config.NUM_EPOCHS} ---")
        train_fn(train_loader, model, optimizer, loss_fn, scaler, Config.DEVICE)
        
        # Check accuracy & Get Dice
        current_dice = check_accuracy(val_loader, model, device=Config.DEVICE)

        if current_dice > best_dice:
            best_dice = current_dice
            checkpoint = {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            save_checkpoint(checkpoint, filename="best_model.pth.tar")
            print(f"New Best Dice: {best_dice:.4f}")

    print("\nTraining finished! Best Model saved as 'best_model.pth.tar'")

if __name__ == "__main__":
    main()
