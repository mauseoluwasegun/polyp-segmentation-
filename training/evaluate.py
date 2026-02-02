import torch
from datasets.polyp_dataset import PolypDataset
from torch.utils.data import DataLoader
from utils.metrics import dice_coeff, iou_score, hausdorff_distance

def check_accuracy(loader, model, device="cuda"):
    dice_score = 0
    iou = 0
    hd = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)
            preds = torch.sigmoid(model(x))
            
            dice_score += dice_coeff(preds, y)
            iou += iou_score(preds, y)
            hd += hausdorff_distance(preds, y)

    num_batches = len(loader)
    avg_dice = dice_score / num_batches
    avg_iou = iou / num_batches
    avg_hd = hd / num_batches

    print(f"Dice Score: {avg_dice:.4f}")
    print(f"IoU Score: {avg_iou:.4f}")
    print(f"Hausdorff Distance: {avg_hd:.4f}")
    
    model.train()
    return avg_dice
