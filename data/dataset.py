import torch
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from PIL import Image

class ObjectPlacementDataset(Dataset):
    def __init__(self, data_list, target_size=512):
        self.data = data_list
        self.target_size = target_size

    def resize_and_pad(self, img, density):
        # 1. Calculate scaling factor to fit inside target_size
        w, h = img.size
        scale = min(self.target_size / w, self.target_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # 2. Resize maintaining aspect ratio
        img = img.resize((new_w, new_h), resample=Image.BILINEAR)
        # Resize density map (use NEAREST or BILINEAR depending on density type)
        density = density.resize((new_w, new_h), resample=Image.NEAREST) 
        
        # 3. Create a blank canvas (black padding)
        # For RGB: (3, H, W), For Density: (1, H, W)
        padded_img = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
        padded_img.paste(img, (0, 0)) # Paste at top-left (or center)
        
        padded_density = Image.new("L", (self.target_size, self.target_size), (0))
        padded_density.paste(density, (0, 0))

        return padded_img, padded_density, scale

    def __getitem__(self, idx):
        # ... load your raw image and density ...
        raw_img = Image.open(...) 
        raw_density = Image.open(...)
        
        # Apply strict resizing
        img, density, scale = self.resize_and_pad(raw_img, raw_density)
        
        # Convert to Tensor [0, 1] range
        img_t = F.to_tensor(img)
        density_t = F.to_tensor(density)
        
        # !!! CRITICAL: TRANSFORM YOUR BOUNDING BOX !!!
        # If you resize the image, you must resize the ground truth box too.
        # Original: [x, y, w, h]
        # New: [x*scale, y*scale, w*scale, h*scale]
        bbox = self.load_bbox(idx) 
        bbox = bbox * scale 
        
        # Normalize BBox to [-1, 1] relative to TARGET SIZE (512)
        # This makes the diffusion model independent of pixel count
        bbox_norm = bbox / self.target_size 
        bbox_norm = (bbox_norm * 2) - 1 

        return {
            "pixel_values": img_t,
            "density_map": density_t, 
            "bbox": torch.tensor(bbox_norm, dtype=torch.float32)
        }