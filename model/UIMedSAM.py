import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything.modeling import Sam

# --- Integrated IMedSAM classes to avoid external import ---

class LoRA_qkv(nn.Module):
    def __init__(
            self,
            qkv: nn.Module,
            q_lora_a: nn.Module,
            q_lora_b: nn.Module,
            k_lora_a: nn.Module,
            k_lora_b: nn.Module,
            v_lora_a: nn.Module,
            v_lora_b: nn.Module,
            w_gate: nn.Module,
            mode: str = "qv",
    ):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.w_gate = w_gate
        self.mode = mode
        self.q_lora_a = q_lora_a
        self.q_lora_b = q_lora_b
        self.k_lora_a = k_lora_a
        self.k_lora_b = k_lora_b
        self.v_lora_a = v_lora_a
        self.v_lora_b = v_lora_b

    def forward(self, x):
        qkv = self.qkv(x)
        
        f = x.mean(dim=1).mean(dim=1)
        g = self.w_gate(f)
        
        if 'q' in self.mode:
            q_lora = [self.q_lora_b[0](self.q_lora_a[0](x))]
            q_lora = torch.stack(q_lora, dim=1)
            q_lora = torch.einsum('bemnc,be->bemnc', q_lora, g).sum(dim=1)
            qkv[:, :, :, :self.dim] += q_lora
        if 'k' in self.mode:
            k_lora = [self.k_lora_b[0](self.k_lora_a[0](x))]
            k_lora = torch.stack(k_lora, dim=1)
            k_lora = torch.einsum('bemnc,be->bemnc', k_lora, g).sum(dim=1)
            qkv[:, :, :, self.dim:2*self.dim] += k_lora
        if 'v' in self.mode:
            v_lora = [self.v_lora_b[0](self.v_lora_a[0](x))]
            v_lora = torch.stack(v_lora, dim=1)
            v_lora = torch.einsum('bemnc,be->bemnc', v_lora, g).sum(dim=1)
            qkv[:, :, :, -self.dim:] += v_lora
        
        return qkv

class IMedSAM(nn.Module):
    """Applies low-rank adaptation to a SAM's image encoder.

    Args:
        sam: segment anything model, see 'segment_anything' dir
        r: rank of LoRA
        pos: which layer to apply LoRA
    """

    def __init__(self, sam: Sam, r: int=4, mode: str='qv', pos=None):
        super(IMedSAM, self).__init__()

        self.r = r
        self.mode = mode
        
        # assign LoRA layer position (all layers by default)
        if pos:
            self.pos = pos
        else:
            self.pos = list(range(len(sam.image_encoder.blocks)))
        
        # freeze SAM image encoder and prompt encoder
        for name, param in sam.image_encoder.named_parameters():
            if "adapter" not in name:
                param.requires_grad = False
        for param in sam.prompt_encoder.parameters():
            param.requires_grad = True
        for name, param in sam.mask_decoder.named_parameters():
            if "seg_field" in name or "output_upscaling" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        # create LoRA layers for storage, then we can init them or load weights
        self.w_As = []
        self.w_Bs = []
        self.w_Gs = []
        
        # apply LoRA to SAM image encoder
        for idx, blk in enumerate(sam.image_encoder.blocks):
            if idx not in self.pos:
                continue
            
            qkv = blk.attn.qkv
            self.dim = qkv.in_features
            
            if 'q' in mode:
                q_lora_a = [nn.Linear(self.dim, r, bias=False)]
                q_lora_b = [nn.Linear(r, self.dim, bias=False)]
                self.w_As += q_lora_a
                self.w_Bs += q_lora_b
            else:
                q_lora_a = None
                q_lora_b = None
            if 'k' in mode:
                k_lora_a = [nn.Linear(self.dim, r, bias=False)]
                k_lora_b = [nn.Linear(r, self.dim, bias=False)]
                self.w_As += k_lora_a
                self.w_Bs += k_lora_b
            else:
                k_lora_a = None
                k_lora_b = None
            if 'v' in mode:
                v_lora_a = [nn.Linear(self.dim, r, bias=False)]
                v_lora_b = [nn.Linear(r, self.dim, bias=False)]
                self.w_As += v_lora_a
                self.w_Bs += v_lora_b
            else:
                v_lora_a = None
                v_lora_b = None

            gate = nn.Linear(self.dim, 1, bias=False)
            self.w_Gs.append(gate)
            
            blk.attn.qkv = LoRA_qkv(
                qkv,
                nn.ModuleList(q_lora_a),
                nn.ModuleList(q_lora_b),
                nn.ModuleList(k_lora_a),
                nn.ModuleList(k_lora_b),
                nn.ModuleList(v_lora_a),
                nn.ModuleList(v_lora_b),
                gate,
                mode=mode,
            )
        
        # init LoRA layer parameters
        self.reset_parameters()
        self.sam = sam
        
    def reset_parameters(self) -> None:
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)

    def save_lora_parameters(self) -> dict:
        r"""save both lora and mask decoder parameters.
        """

        # save lora parameters
        num_lora_weight = len(self.w_As)
        num_gate_weight = len(self.w_Gs)
        a_tensors = {f"w_a_{i:03d}": self.w_As[i].weight for i in range(num_lora_weight)}
        b_tensors = {f"w_b_{i:03d}": self.w_Bs[i].weight for i in range(num_lora_weight)}
        g_tensors = {f"w_g_{i:03d}": self.w_Gs[i].weight for i in range(num_gate_weight)}
        
        # save mask decoder parameters
        mask_decoder_tensors = {}
        image_freq_tensors = {}
        if isinstance(self.sam, torch.nn.DataParallel) or isinstance(self.sam, torch.nn.parallel.DistributedDataParallel):
            state_dict = self.sam.module.state_dict()
        else:
            state_dict = self.sam.state_dict()
        for key, value in state_dict.items():
            if 'mask_decoder' in key:
                mask_decoder_tensors[key] = value
            if 'freq' in key:
                image_freq_tensors[key] = value
            if 'prompt_encoder' in key:
                image_freq_tensors[key] = value

        merged_dict = {**a_tensors, **b_tensors, **g_tensors, **mask_decoder_tensors, **image_freq_tensors}
        return merged_dict

    def load_lora_parameters(self, state_dict) -> None:
        r"""load both lora and mask decoder parameters.
        """

        # load lora parameters
        for i, w_A_linear in enumerate(self.w_As):
            saved_key = f"w_a_{i:03d}"
            saved_tensor = state_dict[saved_key]
            w_A_linear.weight = nn.Parameter(saved_tensor)
        for i, w_B_linear in enumerate(self.w_Bs):
            saved_key = f"w_b_{i:03d}"
            saved_tensor = state_dict[saved_key]
            w_B_linear.weight = nn.Parameter(saved_tensor)
        for i, w_G_linear in enumerate(self.w_Gs):
            saved_key = f"w_g_{i:03d}"
            saved_tensor = state_dict[saved_key]
            w_G_linear.weight = nn.Parameter(saved_tensor)

        sam_dict = self.sam.state_dict()
        sam_keys = sam_dict.keys()

        # load mask decoder parameters
        image_freq_keys = [k for k in sam_keys if 'freq' in k]
        image_freq_values = [state_dict[k] for k in image_freq_keys]
        mask_decoder_keys = [k for k in sam_keys if 'mask_decoder' in k]
        mask_decoder_values = [state_dict[k] for k in mask_decoder_keys]

        prompt_encoder_keys = [k for k in sam_keys if 'prompt_encoder' in k]
        prompt_encoder_values = [state_dict[k] for k in prompt_encoder_keys]

        image_freq_new_state_dict = {k: v for k, v in zip(image_freq_keys, image_freq_values)}
        mask_decoder_new_state_dict = {k: v for k, v in zip(mask_decoder_keys, mask_decoder_values)}
        
        sam_dict.update(mask_decoder_new_state_dict)
        sam_dict.update(image_freq_new_state_dict)

        prompt_encoder_new_state_dict = {k: v for k, v in zip(prompt_encoder_keys, prompt_encoder_values)}
        sam_dict.update(prompt_encoder_new_state_dict)
        
        self.sam.load_state_dict(sam_dict)

    def forward(self, img, box_torch=None, epoch_T=1.0, original_size=[], cls=0):
        
        # LoRA image encoder
        input_image = self.sam.preprocess(img) # (1, 3, 1024, 1024)
        image_embedding = self.sam.image_encoder(input_image) # (1, 256, 64, 64)

        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None,
            boxes=box_torch,
            masks=None
        )

        if len(original_size) <= 0:
            original_size = img.shape[2:4]
        mask_predictions = self.sam.mask_decoder.predict_masks_field(
            image_embeddings=image_embedding, # (B, 256, 64, 64)
            image_pe=self.sam.prompt_encoder.get_dense_pe(), # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings, # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings, # (B, 256, 64, 64)
            original_size=original_size,
            epoch_T=epoch_T,
            cls=cls
        )
        return mask_predictions

# --- UIMedSAM specific classes ---

class GaborLayer(nn.Module):
    """
    Gabor Filter Layer for extracting frequency features.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(GaborLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Learnable Gabor parameters
        self.mu = nn.Parameter(torch.rand(out_channels, in_channels, 1, 1))
        self.theta = nn.Parameter(torch.rand(out_channels, in_channels, 1, 1) * math.pi)
        self.sigma = nn.Parameter(torch.rand(out_channels, in_channels, 1, 1) + 1.0)
        self.psi = nn.Parameter(torch.rand(out_channels, in_channels, 1, 1) * math.pi)
        
        # Grid for generating filters
        x_coord = torch.arange(kernel_size) - (kernel_size - 1) / 2
        y_coord = torch.arange(kernel_size) - (kernel_size - 1) / 2
        y_grid, x_grid = torch.meshgrid(y_coord, x_coord, indexing='ij')
        self.register_buffer('x_grid', x_grid)
        self.register_buffer('y_grid', y_grid)

    def forward(self, x):
        # Generate Gabor kernels on the fly
        # x_grid, y_grid: (K, K)
        # params: (Out, In, 1, 1)
        
        x_grid = self.x_grid.to(x.device)
        y_grid = self.y_grid.to(x.device)
        
        # Expand grids to match parameter shape
        x_g = x_grid.unsqueeze(0).unsqueeze(0).expand(self.out_channels, self.in_channels, -1, -1)
        y_g = y_grid.unsqueeze(0).unsqueeze(0).expand(self.out_channels, self.in_channels, -1, -1)
        
        # Rotate coordinates
        x_prime = x_g * torch.cos(self.theta) + y_g * torch.sin(self.theta)
        y_prime = -x_g * torch.sin(self.theta) + y_g * torch.cos(self.theta)
        
        # Gabor formula
        gabor_kernel = torch.exp(-(x_prime**2 + y_prime**2) / (2 * self.sigma**2)) * \
                       torch.cos(2 * math.pi * x_prime * self.mu + self.psi)
        
        return F.conv2d(x, gabor_kernel, stride=self.stride, padding=self.padding)

class GaborLoRA_qkv(nn.Module):
    """
    LoRA module with Gabor-enhanced gating mechanism.
    """
    def __init__(
            self,
            qkv: nn.Module,
            q_lora_a: nn.Module,
            q_lora_b: nn.Module,
            k_lora_a: nn.Module,
            k_lora_b: nn.Module,
            v_lora_a: nn.Module,
            v_lora_b: nn.Module,
            w_gate: nn.Module,
            gabor_net: nn.Module,
            mode: str = "qv",
    ):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.w_gate = w_gate
        self.gabor_net = gabor_net
        self.mode = mode
        self.q_lora_a = q_lora_a
        self.q_lora_b = q_lora_b
        self.k_lora_a = k_lora_a
        self.k_lora_b = k_lora_b
        self.v_lora_a = v_lora_a
        self.v_lora_b = v_lora_b

    def forward(self, x):
        # x shape: (B, H, W, C) or (B, N, C) depending on SAM version
        # Assuming x is (B, H, W, C) for standard ViT implementation in SAM
        
        qkv = self.qkv(x)
        
        # Gabor Frequency Branch for Gating
        # Reshape to (B, C, H, W) for Conv2d
        if len(x.shape) == 4:
            B, H, W, C = x.shape
            x_spatial = x.permute(0, 3, 1, 2)
        else:
            # If (B, N, C), assume square grid
            B, N, C = x.shape
            H = W = int(math.sqrt(N))
            x_spatial = x.view(B, H, W, C).permute(0, 3, 1, 2)

        # Apply Gabor Filter
        gabor_feat = self.gabor_net(x_spatial) # (B, C, H, W)
        
        # Global Average Pooling on Gabor features
        f = gabor_feat.mean(dim=[2, 3]) # (B, C)
        
        # Calculate Gate
        g = self.w_gate(f) # (B, 1)
        
        # Apply LoRA with Gabor-guided gate
        if 'q' in self.mode:
            q_lora = [self.q_lora_b[0](self.q_lora_a[0](x))]
            q_lora = torch.stack(q_lora, dim=1)
            q_lora = torch.einsum('bemnc,be->bemnc', q_lora, g).sum(dim=1)
            qkv[:, :, :, :self.dim] += q_lora
        if 'k' in self.mode:
            k_lora = [self.k_lora_b[0](self.k_lora_a[0](x))]
            k_lora = torch.stack(k_lora, dim=1)
            k_lora = torch.einsum('bemnc,be->bemnc', k_lora, g).sum(dim=1)
            qkv[:, :, :, self.dim:2*self.dim] += k_lora
        if 'v' in self.mode:
            v_lora = [self.v_lora_b[0](self.v_lora_a[0](x))]
            v_lora = torch.stack(v_lora, dim=1)
            v_lora = torch.einsum('bemnc,be->bemnc', v_lora, g).sum(dim=1)
            qkv[:, :, :, -self.dim:] += v_lora
        
        return qkv

class UIMedSAM(IMedSAM):
    """
    Uncertainty-guided Interactive MedSAM with Gabor Frequency Tuning.
    """
    def __init__(self, sam: Sam, r: int = 4, mode: str = 'qv', pos=None):
        # Initialize parent IMedSAM (this sets up standard LoRA, which we will overwrite)
        super().__init__(sam, r, mode, pos)
        
        # Overwrite LoRA layers with GaborLoRA layers
        self.w_Gabors = []
        
        for idx, blk in enumerate(self.sam.image_encoder.blocks):
            if idx not in self.pos:
                continue
            
            # Retrieve existing LoRA components created by IMedSAM init
            # Note: IMedSAM replaces blk.attn.qkv with LoRA_qkv. 
            # We need to extract the original qkv and LoRA weights from it.
            old_lora_layer = blk.attn.qkv
            original_qkv = old_lora_layer.qkv
            
            # Create Gabor Net
            # Reducing channels for efficiency: C -> C/4 -> C
            dim = original_qkv.in_features
            gabor_net = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 1),
                GaborLayer(dim // 4, dim // 4, kernel_size=3, padding=1),
                nn.Conv2d(dim // 4, dim, 1),
                nn.ReLU()
            )
            self.w_Gabors.append(gabor_net)
            
            # Create new GaborLoRA_qkv
            blk.attn.qkv = GaborLoRA_qkv(
                original_qkv,
                old_lora_layer.q_lora_a,
                old_lora_layer.q_lora_b,
                old_lora_layer.k_lora_a,
                old_lora_layer.k_lora_b,
                old_lora_layer.v_lora_a,
                old_lora_layer.v_lora_b,
                old_lora_layer.w_gate,
                gabor_net,
                mode=mode
            )
            
        # Re-init parameters if needed (Gabor net needs init)
        for net in self.w_Gabors:
            for m in net.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def compute_uncertainty(self, mask_logits):
        """
        Compute uncertainty map using Entropy.
        H(p) = -p*log(p) - (1-p)*log(1-p)
        """
        probs = torch.sigmoid(mask_logits)
        entropy = -probs * torch.log(probs + 1e-6) - (1 - probs) * torch.log(1 - probs + 1e-6)
        return entropy

    def get_next_point_from_uncertainty(self, uncertainty_map, ground_truth_mask, existing_points=None):
        """
        Simulate interactive training: Select the point with highest uncertainty 
        that corresponds to an error region.
        """
        # This is a helper for the training loop
        # 1. Focus on error regions (False Positives or False Negatives)
        # 2. Select max uncertainty in those regions
        pass 

    def forward(self, img, box_torch=None, points_torch=None, epoch_T=1.0, original_size=[], cls=0, return_uncertainty=False):
        """
        Forward pass with optional uncertainty return.
        """
        # LoRA image encoder (now with Gabor)
        input_image = self.sam.preprocess(img)
        image_embedding = self.sam.image_encoder(input_image)

        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=points_torch,
            boxes=box_torch,
            masks=None
        )

        if len(original_size) <= 0:
            original_size = img.shape[2:4] # (H, W)
            
        # 使用标准的 mask_decoder forward 方法
        low_res_masks, iou_predictions = self.sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        
        # 将低分辨率掩码插值回原始图像尺寸
        # low_res_masks shape: (B, 1, 256, 256)
        mask_predictions = F.interpolate(
            low_res_masks,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )
        
        if return_uncertainty:
             # ...existing code...
            pass # 保持原有逻辑
            
        return mask_predictions