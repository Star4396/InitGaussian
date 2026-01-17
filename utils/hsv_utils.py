import torch
import torch.nn.functional as F

def hsv_consistency_loss(view1, view2, hue_weight=0.3):
    # view1/view2: [B,3,H,W], 已归一化
    hsv1 = rgb_to_hsv(view1)
    hsv2 = rgb_to_hsv(view2)
    
    # 色相差异（考虑圆形特性）
    hue_diff = torch.abs(hsv1[:,0] - hsv2[:,0])
    hue_loss = torch.mean(torch.min(hue_diff, 1.0 - hue_diff))  # 圆周最短距离
    
    # 饱和度与明度差异
    sat_loss = F.l1_loss(hsv1[:,1], hsv2[:,1])
    val_loss = F.l1_loss(hsv1[:,2], hsv2[:,2])
    
    return hue_weight*hue_loss + (1-hue_weight)*(sat_loss + val_loss)

def rgb_to_hsv(image):
    # image: [B, C, H, W] 且值域[0,1]
    r, g, b = image[:,0], image[:,1], image[:,2]
    
    maxc = image.max(1)[0]
    minc = image.min(1)[0]
    delta = maxc - minc
    
    # 计算Hue
    h = torch.zeros_like(maxc)
    cond = (maxc == r) & (delta != 0)
    h[cond] = (g[cond] - b[cond]) / (delta[cond] + 1e-6) % 6
    cond = (maxc == g) & (delta != 0)
    h[cond] = (b[cond] - r[cond]) / (delta[cond] + 1e-6) + 2
    cond = (maxc == b) & (delta != 0)
    h[cond] = (r[cond] - g[cond]) / (delta[cond] + 1e-6) + 4
    h = h / 6.0  # 归一化到[0,1]
    
    # 计算Saturation
    s = torch.where(maxc != 0, delta / (maxc + 1e-6), 0.0)
    
    # Value即maxc
    v = maxc
    
    return torch.stack([h, s, v], dim=1)
