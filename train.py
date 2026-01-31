import os
import argparse
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# 导入自定义模型和损失函数
from segment_anything import sam_model_registry
from model.UIMedSAM import UIMedSAM
from model.uiloss import UILoss

def parse_args():
    parser = argparse.ArgumentParser(description="Train UIMedSAM")
    parser.add_argument("--dataset_path", type=str, default="./dataset/sessile-Kvasir/train", help="Path to training dataset (containing images/ and masks/ subdirs)")
    parser.add_argument("--sam_checkpoint", type=str, default="./checkpoint/sam_vit_b_01ec64.pth", help="Path to SAM checkpoint")
    parser.add_argument("--model_type", type=str, default="vit_b", help="SAM model type (vit_b, vit_l, vit_h)")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loading workers")
    parser.add_argument("--lora_rank", type=int, default=4, help="Rank of LoRA")
    parser.add_argument("--image_size", type=int, default=1024, help="Input image size for SAM")
    parser.add_argument("--no_uncertainty", action="store_true", help="Disable uncertainty (entropy) loss term")
    parser.add_argument("--save_every", type=int, default=10, help="Save checkpoint every N epochs")
    return parser.parse_args()

class SegmentationDataset(Dataset):
    def __init__(self, root_dir, image_size=1024, bbox_shift=20):
        self.root_dir = root_dir
        self.image_size = image_size
        self.bbox_shift = bbox_shift
        
        self.image_dir = os.path.join(root_dir, 'images')
        self.mask_dir = os.path.join(root_dir, 'masks')
        
        # 支持常见的图像扩展名
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.images = [f for f in os.listdir(self.image_dir) if os.path.splitext(f)[1].lower() in valid_exts]
        
        # 预处理转换
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])
        
        # Mask 只需要 Resize，不需要 Normalize，且保持为 Tensor
        self.mask_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name) # 假设掩码文件名与图像相同

        # 如果掩码文件名不同（例如 png vs jpg），尝试寻找对应文件
        if not os.path.exists(mask_path):
            base_name = os.path.splitext(img_name)[0]
            for ext in ['.png', '.jpg', '.tif']:
                temp_path = os.path.join(self.mask_dir, base_name + ext)
                if os.path.exists(temp_path):
                    mask_path = temp_path
                    break

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") # 灰度图

        # 记录原始尺寸
        original_size = image.size # (W, H) -> PIL uses (W, H)

        # Transform: Resize and ToTensor (scales to [0, 1])
        image = self.transform(image)
        
        # FIX: Scale back to [0, 255] for SAM preprocess
        image = image * 255.0

        mask = self.mask_transform(mask)
        
        # 二值化掩码
        mask = (mask > 0.5).float()

        # 从掩码生成边界框 (Bounding Box)
        y_indices, x_indices = torch.where(mask[0] > 0)
        if len(y_indices) > 0:
            x_min, x_max = torch.min(x_indices), torch.max(x_indices)
            y_min, y_max = torch.min(y_indices), torch.max(y_indices)
            
            # 添加随机扰动以模拟不完美的提示
            H, W = mask.shape[1], mask.shape[2]
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            
            bbox = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
        else:
            # 如果没有前景，给一个全图框或者空框（视策略而定，这里给全图）
            bbox = torch.tensor([0, 0, self.image_size, self.image_size], dtype=torch.float32)

        return image, mask, bbox

def train(args):
    # 1. 设置设备和目录
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using device: {device}")

    # 2. 加载数据集
    dataset = SegmentationDataset(args.dataset_path, image_size=args.image_size)
    # FIX: Set num_workers to 0 for stability in WSL
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    print(f"Dataset size: {len(dataset)}")

    # 3. 初始化 SAM 和 UIMedSAM
    print(f"Loading SAM model from {args.sam_checkpoint}...")
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint)
    
    model = UIMedSAM(sam, r=args.lora_rank).to(device)
    model.train()

    # 4. 优化器和损失函数
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    lambda_ent = 0.0 if args.no_uncertainty else 0.01
    criterion = UILoss(lambda_dice=1.0, lambda_focal=1.0, lambda_ent=lambda_ent).to(device)

    # 5. 训练循环
    best_loss = float('inf')
    epoch_losses = []
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for images, masks, boxes in pbar:
            images = images.to(device)
            masks = masks.to(device)
            boxes = boxes.to(device)

            # SAM 需要 boxes 形状为 (B, N, 4)，这里 N=1
            boxes = boxes.unsqueeze(1) 

            optimizer.zero_grad()

            # 前向传播
            # original_size expects (H, W), PIL size is (W, H). 
            # Since we resized to (1024, 1024), it's symmetric.
            preds = model(images, box_torch=boxes, original_size=(args.image_size, args.image_size))
            
            # 计算损失
            loss = criterion(preds, masks)
            
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / len(dataloader)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

        # 保存 Checkpoint
        if (args.save_every > 0 and (epoch + 1) % args.save_every == 0) or avg_loss < best_loss:
            save_path = os.path.join(args.output_dir, f"uimedsam_epoch_{epoch+1}.pth")
            # 使用 UIMedSAM 特有的保存方法保存 LoRA 和 Decoder 参数
            torch.save(model.save_lora_parameters(), save_path)
            print(f"Saved checkpoint to {save_path}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_path = os.path.join(args.output_dir, "uimedsam_best.pth")
                torch.save(model.save_lora_parameters(), best_path)
                print(f"Saved best model to {best_path}")

    # 6. 训练日志绘图并保存
    if epoch_losses:
        plt.figure(figsize=(8, 5))
        epochs = list(range(1, len(epoch_losses) + 1))
        plt.plot(epochs, epoch_losses, marker='o', linewidth=1.5)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.grid(True, linestyle='--', alpha=0.5)

        dataset_name = os.path.basename(os.path.normpath(args.dataset_path))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_name = f"UIMedSAM_{dataset_name}_epoch{args.epochs}_{timestamp}.png"
        plot_path = os.path.join(args.output_dir, plot_name)
        plt.savefig(plot_path, bbox_inches='tight', dpi=200)
        plt.close()
        print(f"Saved training log plot to {plot_path}")

if __name__ == "__main__":
    args = parse_args()
    train(args)