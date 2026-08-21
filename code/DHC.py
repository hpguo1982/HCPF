import torch
import torch.nn as nn
import torch.nn.functional as F

class DHC(nn.Module):

    def __init__(self, in_channels, mid_channels=None):
        super(DHC, self).__init__()
        if mid_channels is None:
            mid_channels = in_channels

        self.channel_fuse = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.spatial_fuse = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.out_conv = nn.Conv2d(mid_channels + in_channels, in_channels, kernel_size=1)

    def forward(self, feat1, feat2):
        # Align spatial sizes
        if feat1.shape[2:] != feat2.shape[2:]:
            feat2 = F.interpolate(feat2, size=feat1.shape[2:], mode='bilinear', align_corners=False)

        # Channel Fusion Branch
        cat = torch.cat([feat1, feat2], dim=1)
        ch_out = self.channel_fuse(cat)

        # Spatial Fusion Branch
        sp_out = self.spatial_fuse(feat1 + feat2)

        # Concatenate and reduce
        fused = torch.cat([ch_out, sp_out], dim=1)


        out = self.out_conv(fused)  # ✅ 维度匹配
        return out

