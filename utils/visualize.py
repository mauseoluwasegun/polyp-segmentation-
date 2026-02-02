import os
import torch
import torchvision
import matplotlib.pyplot as plt

def save_predictions_as_imgs(loader, model, folder="saved_images/", device="cuda"):
    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
        torchvision.utils.save_image(
            preds, os.path.join(folder, f"pred_{idx}.png")
        )
        torchvision.utils.save_image(y, os.path.join(folder, f"{idx}.png"))

    model.train()

def plot_examples(image, mask, prediction):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(image.permute(1, 2, 0))
    plt.title("Image")
    
    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth")
    
    plt.subplot(1, 3, 3)
    plt.imshow(prediction, cmap="gray")
    plt.title("Prediction")
    
    plt.show()
