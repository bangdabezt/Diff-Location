import torch
import torch.nn as nn
from models.vision_encoder import SpatialVisualEncoder
from models.text_encoder import CLIPTextEncoder 
from models.noise_pred_net import ConditionalUnet1D # <--- Using your new class

class ObjectPlacementPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        # --- READ FROM CONFIG ---
        vis_dim = cfg['vision_encoder']['output_dim']
        text_dim = cfg['text_encoder']['output_dim']
        
        unet_dims = cfg['noise_net']['down_dims']
        unet_kernel = cfg['noise_net']['kernel_size']
        cond_dim = vis_dim + text_dim
        
        # 1. Encoders (Using config values)
        self.vision_encoder = SpatialVisualEncoder(output_dim=vis_dim)
        
        self.text_encoder = CLIPTextEncoder(
            model_name=cfg['text_encoder']['model_name'],
            output_dim=text_dim,
            freeze_backbone=cfg['text_encoder']['freeze']
        )
        
        # 2. U-Net (Using config values)
        self.noise_net = ConditionalUnet1D(
            input_dim=cfg['noise_net']['input_dim'], 
            global_cond_dim=cond_dim,
            down_dims=unet_dims,
            kernel_size=unet_kernel,
            n_groups=cfg['noise_net']['n_groups']
        )
        
        self.num_timesteps = 100 # This usually comes from diffusion config

    def compute_loss(self, rgb, density, text, gt_bbox):
        # gt_bbox shape: [Batch, 4]
        
        # 1. Encode Conditions
        vis_emb = self.vision_encoder(rgb, density) # [B, 128]
        text_emb = self.text_encoder(text)          # [B, 128]
        global_cond = torch.cat([vis_emb, text_emb], dim=-1) # [B, 256]
        
        # 2. Sample Noise
        B = rgb.shape[0]
        t = torch.randint(0, self.num_timesteps, (B, ), device=rgb.device) # Shape (B,)
        noise = torch.randn_like(gt_bbox)
        
        # 3. Add noise (Forward Process)
        # Note: You need your alpha_bar scheduler here
        alpha_bar_t = self.get_alpha_bar(t)
        noisy_bbox = torch.sqrt(alpha_bar_t) * gt_bbox + torch.sqrt(1 - alpha_bar_t) * noise
        
        # 4. Predict Noise
        # IMPORTANT: Reshape for U-Net. 
        # The U-Net expects (Batch, Horizon, Dim). Here Horizon=1.
        noisy_bbox_input = noisy_bbox.unsqueeze(1) # [B, 1, 4]
        
        noise_pred = self.noise_net(
            sample=noisy_bbox_input, 
            timestep=t, 
            global_cond=global_cond
        )
        
        # Remove the extra Horizon dimension for loss calculation
        noise_pred = noise_pred.squeeze(1) # [B, 4]
        
        # 5. Loss
        return torch.nn.functional.mse_loss(noise_pred, noise)