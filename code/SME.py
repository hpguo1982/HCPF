


import torch
import torch.nn as nn
import torch.nn.functional as F


def cus_sample(feat, **kwargs):
    """
    :param feat: 输入特征
    :param kwargs: size或者scale_factor
    """
    assert len(kwargs.keys()) == 1 and list(kwargs.keys())[0] in ["size", "scale_factor"]
    return F.interpolate(feat, **kwargs, mode="bilinear", align_corners=False)


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class SME(nn.Module):
    def __init__(self, in_c):
        super(SME, self).__init__()
        self.conv_0 = nn.Conv2d(in_c, in_c, kernel_size=1)
        self.SA = SpatialAttention()
        self.avg_pool = nn.AvgPool2d((3, 3), stride=1, padding=1)
        self.max_pool = nn.MaxPool2d((3, 3), stride=1, padding=1)
        self.maxdown = nn.MaxPool2d(2, 2, 0)
        self.avgdown2 = nn.AvgPool2d(2, 2, 0)
        self.avgdown4 = nn.AvgPool2d(4, 4, 0)
        self.upsample = cus_sample
        ratio = 8
        self.eps = 1e-5
        self.fusion = BasicConv2d(in_c, in_c, 3, padding=1)
        self.conv2 = nn.Conv2d(in_c, in_c, kernel_size=3, stride=1, padding=1)
        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(in_c, in_c // ratio, kernel_size=1),
            nn.LayerNorm([in_c // ratio, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c // ratio, in_c, kernel_size=1)
        )
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.conv_cat = BasicConv2d(2 * in_c, in_c, 3, padding=1)
        # self.bn1 = nn.BatchNorm2d(in_c)
        # self.conv_1 = nn.Conv2d(in_c, in_c, kernel_size=1, stride=1, padding=0)

    def forward(self, ftr):
        # ftr: [B, C, H, W]

        # 最大池化分支
        ftr_max = self.max_pool(ftr)
        context_max = (ftr_max.pow(2).sum((2, 3), keepdim=True) + self.eps).pow(0.5)
        context_max = self.channel_add_conv(context_max)
        ftr_max = ftr_max * context_max

        # 平均池化分支
        ftr_avg = self.avg_pool(ftr)
        context_avg = (ftr_avg.pow(2).sum((2, 3), keepdim=True) + self.eps).pow(0.5)
        context_avg = self.channel_add_conv(context_avg)
        ftr_avg = ftr_avg * context_avg

        # 注意力权重
        ftr_att = self.sigmoid(self.conv2(self.fusion(ftr)))

        # 应用注意力
        ftr_avg = ftr_avg * ftr_att
        ftr_max = ftr_max * ftr_att

        # 特征融合
        out = self.conv_cat(torch.cat((ftr_max, ftr_avg), 1))

        return out