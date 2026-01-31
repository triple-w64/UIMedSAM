import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: (B, 1, H, W) logits
        target: (B, 1, H, W) binary mask (0 or 1)
        """
        # Apply sigmoid to convert logits to probabilities
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        
        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice.mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        """
        pred: (B, 1, H, W) logits
        target: (B, 1, H, W) binary mask
        """
        # BCEWithLogitsLoss handles the sigmoid internally for numerical stability
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        pt = torch.exp(-bce_loss) # pt is the probability of being classified correctly
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class EntropyLoss(nn.Module):
    """
    Minimizing entropy encourages the model to be confident (predictions close to 0 or 1).
    This helps in generating sharper uncertainty maps where high uncertainty 
    is truly concentrated at boundaries or ambiguous regions.
    """
    def __init__(self):
        super(EntropyLoss, self).__init__()

    def forward(self, pred):
        """
        pred: (B, 1, H, W) logits
        """
        v = torch.sigmoid(pred)
        # H(p) = -p*log(p) - (1-p)*log(1-p)
        entropy = -v * torch.log(v + 1e-6) - (1 - v) * torch.log(1 - v + 1e-6)
        return entropy.mean()

class UILoss(nn.Module):
    """
    Composite Loss for UIMedSAM:
    Loss = lambda_dice * DiceLoss + lambda_focal * FocalLoss + lambda_ent * EntropyLoss
    """
    def __init__(self, lambda_dice=1.0, lambda_focal=1.0, lambda_ent=0.01):
        super(UILoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss()
        self.entropy_loss = EntropyLoss()
        
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.lambda_ent = lambda_ent

    def forward(self, pred_masks, true_masks):
        """
        Args:
            pred_masks: (B, 1, H, W) logits from UIMedSAM
            true_masks: (B, 1, H, W) ground truth binary masks
        """
        loss_dice = self.dice_loss(pred_masks, true_masks)
        loss_focal = self.focal_loss(pred_masks, true_masks)
        
        total_loss = (self.lambda_dice * loss_dice) + (self.lambda_focal * loss_focal)
        
        # Optional: Add entropy regularization
        if self.lambda_ent > 0:
            loss_ent = self.entropy_loss(pred_masks)
            total_loss += self.lambda_ent * loss_ent
            
        return total_loss