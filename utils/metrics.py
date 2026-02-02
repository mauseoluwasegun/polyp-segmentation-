from scipy.spatial.distance import directed_hausdorff
import numpy as np

def dice_coeff(pred, target, threshold=0.5, epsilon=1e-6):
    pred = (pred > threshold).float()
    inter = torch.sum(pred * target)
    union = torch.sum(pred) + torch.sum(target)
    return (2. * inter + epsilon) / (union + epsilon)

def iou_score(pred, target, threshold=0.5, epsilon=1e-6):
    pred = (pred > threshold).float()
    inter = torch.sum(pred * target)
    union = torch.sum(pred) + torch.sum(target) - inter
    return (inter + epsilon) / (union + epsilon)

def hausdorff_distance(pred, target, threshold=0.5):
    """
    Computes Directed Hausdorff Distance. 
    Note: Requires scipy. This is a simplified version for 2D.
    """
    pred = (pred > threshold).float().cpu().numpy()
    target = target.cpu().numpy()
    
    # Extract coordinates of foreground pixels
    res = []
    for i in range(pred.shape[0]): # Batch loop
        p_coords = np.argwhere(pred[i, 0] > 0)
        t_coords = np.argwhere(target[i, 0] > 0)
        
        if len(p_coords) == 0 or len(t_coords) == 0:
            res.append(100.0) # Penalty for empty predictions
            continue
            
        d1 = directed_hausdorff(p_coords, t_coords)[0]
        d2 = directed_hausdorff(t_coords, p_coords)[0]
        res.append(max(d1, d2))
        
    return np.mean(res)
