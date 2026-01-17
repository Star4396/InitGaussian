import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from diffusers import DDIMScheduler
from mvdream.camera_utils import normalize_camera
from mvdream.model_zoo import build_model

class MVDream(nn.Module):
    def __init__(self, device, model_name='sd-v2.1-base-4view', ckpt_path=None, opt=None):
        super().__init__()

        self.opt = opt
        self.device = device
        self.model_name = model_name
        self.ckpt_path = ckpt_path

        self.model = build_model(self.model_name, ckpt_path=self.ckpt_path).eval().to(self.device)
        self.model.device = device

        self.dtype = torch.float32

        model_key = "/home/lab929/.cache/huggingface/hub/models--stabilityai--stable-diffusion-2-1-base/snapshots/5ede9e4bf3e3fd1cb0ef2f7a3fff13ee514fdf06/"
        self.scheduler = DDIMScheduler.from_pretrained(
            model_key, subfolder="scheduler", torch_dtype=self.dtype
        )

        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.min_step = int(self.num_train_timesteps * opt.t_sampling[0])
        self.max_step = int(self.num_train_timesteps * opt.t_sampling[1])

        self.embeddings = {}

        self.alphas = self.scheduler.alphas_cumprod.to(self.device)

    @torch.no_grad()
    def get_text_embeds(self, prompts, negative_prompts):
        pos_embeds = self.encode_text(prompts).repeat(4,1,1)
        neg_embeds = self.encode_text(negative_prompts).repeat(4,1,1)
        self.embeddings['pos'] = pos_embeds
        self.embeddings['neg'] = neg_embeds
    
    def encode_text(self, prompt):
        # prompt: [str]
        embeddings = self.model.get_learned_conditioning(prompt).to(self.device)
        return embeddings
    
    def train_step(self, pred_rgb, camera, steps, as_latent=False):
        '''
        pred_rgb: [B, C, H, W]
        camera: [B, 4, 4]
        steps: iter, a number
        '''
        batch_size = pred_rgb.shape[0]
        ## 4 views per images
        real_batch_size = batch_size // 4
        pred_rgb = pred_rgb.to(self.dtype)

        if as_latent:
            latents = F.interpolate(pred_rgb, (32, 32), mode="bilinear", align_corners=False) * 2 - 1
        else:
            # interp to 256x256 to be fed into vae.
            pred_rgb_256 = F.interpolate(pred_rgb, (256, 256), mode="bilinear", align_corners=False)
            # encode image into latents with vae, requires grad!
            latents = self.encode_imgs(pred_rgb_256)

            # Anneal Timestep
            step_ratio = min(1, steps / self.opt.iters)
            t = np.round((1 - step_ratio) * self.num_train_timesteps).clip(self.min_step, self.max_step)
            t = torch.full((batch_size,), t, dtype=torch.long, device=self.device)

            # CFG Scale decay curves
            cfg_ratio = min(1, steps / self.opt.position_lr_max_steps)
            guidance_scale = np.round((1 - cfg_ratio) * (self.opt.max_guidance_scale - self.opt.min_guidance_scale)) + self.opt.min_guidance_scale

            edge_weight = calculate_weight(steps)

        camera = camera[:, [0, 2, 1, 3]] # to blender convention (flip y & z axis)
        camera[:, 1] *= -1
        camera = normalize_camera(camera).view(batch_size, 16)

        camera = camera.repeat(2, 1)
        embeddings = torch.cat([self.embeddings['neg'].repeat(real_batch_size, 1, 1), self.embeddings['pos'].repeat(real_batch_size, 1, 1)], dim=0)
        context = {"context": embeddings, "camera": camera, "num_frames": 4}

        # predict the noise residual with unet, NO grad!
        with torch.no_grad():
            # add noise
            noise = torch.randn_like(latents)
            latents_noisy = self.model.q_sample(latents, t, noise)
            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2)
            tt = torch.cat([t] * 2)
            
            noise_pred = self.model.apply_model(latent_model_input, tt, context)

            # perform guidance (high scale from paper!)
            noise_pred_uncond, noise_pred_pos = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_pos - noise_pred_uncond)

        grad = (noise_pred - noise)
        grad = torch.nan_to_num(grad)

        target = (latents - grad).detach()
        loss = 0.5 * F.mse_loss(latents.float(), target, reduction='sum') / latents.shape[0]

        # Compute edge_loss
        loss += edge_weight * rgb_edge_sharpness_loss(pred_rgb)

        return loss

    def decode_latents(self, latents):
        imgs = self.model.decode_first_stage(latents)
        imgs = ((imgs + 1) / 2).clamp(0, 1)
        return imgs

    def encode_imgs(self, imgs):
        # imgs: [B, 3, 256, 256]
        imgs = 2 * imgs - 1
        latents = self.model.get_first_stage_encoding(self.model.encode_first_stage(imgs))

        # latents: [B, 4, 32, 32]
        return latents


def rgb_edge_sharpness_loss(rendered_rgb_views, edge_threshold=0.15):
    """
    输入: 
        rendered_rgb_views - RGB渲染图像 [4, 3, 256, 256] (0-1范围)
        edge_threshold - 边缘掩码阈值(0-1)
    """
    # 参数检查
    assert rendered_rgb_views.dim() == 4 and rendered_rgb_views.shape[1] == 3, "输入须为[4,3,H,W]的RGB图像"
    
    # 步骤1：RGB转灰度 (BTCHW格式)
    gray_coeffs = torch.tensor([0.2989, 0.5870, 0.1140], 
                              device=rendered_rgb_views.device).view(1, 3, 1, 1)
    gray_views = torch.sum(rendered_rgb_views * gray_coeffs, dim=1, keepdim=True)  # [4,1,256,256]
    
    # 步骤2：Sobel边缘检测（优化版本）
    sobel_x = torch.tensor([[-1, 0, 1], 
                            [-2, 0, 2], 
                            [-1, 0, 1]], 
                          dtype=gray_views.dtype, device=gray_views.device).view(1,1,3,3)
    sobel_y = torch.tensor([[-1,-2,-1], 
                            [ 0, 0, 0], 
                            [ 1, 2, 1]], 
                          dtype=gray_views.dtype, device=gray_views.device).view(1,1,3,3)
    
    # 梯度计算（自动处理填充）
    grad_x = F.conv2d(gray_views, sobel_x, padding='same')  # [4,1,256,256]
    grad_y = F.conv2d(gray_views, sobel_y, padding='same')
    edge_maps = torch.sqrt(grad_x**2 + grad_y**2)           # 边缘强度图
    
    # 步骤3：单视图边缘锐度强化
    sharpness_loss = -torch.mean(edge_maps)  # 鼓励整体边缘强度提升
    
    # 步骤4：高频区域聚焦（动态掩码）
    mask = (edge_maps > edge_threshold).float()
    masked_loss = -torch.mean(edge_maps * mask)  # 仅强化显著边缘
    
    # 组合损失
    total_loss = sharpness_loss + masked_loss
    
    return total_loss

# edge loss weight decay curves
def calculate_weight(step):
    if 200 <= step <= 400:
        # 阶段一：线性增长到500 (每step增加1.25)
        return 300 * (step - 200) / 200
    elif 400 < step <= 550:
        # 阶段二：缓慢线性下降 (每step减少0.6667)
        return 300
    else:
        # 阶段四：固定200
        return 50

