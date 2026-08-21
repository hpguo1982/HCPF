

import torch
import torch.nn as nn
import torch.nn.functional as F

class LowRankPointwise(nn.Module):
    """
    低秩点卷积：C_in → rank → C_out
    rank控制参数量，默认用较小的值保持轻量
    """

    def __init__(self, c_in, c_out, rank=32, act=True, bn=True):
        super().__init__()
        # rank不能太大，保持轻量
        rank = min(rank, c_in, c_out)
        self.a = nn.Conv2d(c_in, rank, 1, bias=False)
        self.b = nn.Conv2d(rank, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out) if bn else nn.Identity()
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        x = self.b(self.a(x))
        x = self.bn(x)
        return self.act(x)


class LightMB_DSConv(nn.Module):
    """
    轻量多分支深度可分离卷积
    只保留两个核心分支：3x3和5x5
    """

    def __init__(self, c, act=True, bn=True):
        super().__init__()
        self.dw3 = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.dw5 = nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False)

        # Pointwise mixing
        self.pw = nn.Conv2d(c, c, 1, 1, 0, bias=False)

        self.bn = nn.BatchNorm2d(c) if bn else nn.Identity()
        self.act = nn.SiLU() if act else nn.Identity()

        # 可学习系数（初始化让3x3占主导）
        self.alpha = nn.Parameter(torch.tensor(0.3))

    def forward(self, x):
        y = self.dw3(x) + self.alpha * self.dw5(x)
        y = self.pw(y)
        return self.act(self.bn(y))


class LightGatedAdd(nn.Module):
    """
    轻量门控加法
    使用2C统计量（低层+差异）
    """

    def __init__(self, c, reduction=8, init_bias=-2.0):
        super().__init__()
        hid = max(4, c // reduction)

        self.fc1 = nn.Conv2d(3 * c, hid, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hid, c, 1, bias=True)

        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(self, low, high_rs):
        s_low = F.adaptive_avg_pool2d(low, 1)
        s_high = F.adaptive_avg_pool2d(high_rs, 1)
        s_diff = F.adaptive_avg_pool2d((low - high_rs).abs(), 1)

        z = torch.cat([s_low,s_high,s_diff], dim=1)
        g = torch.sigmoid(self.fc2(self.act(self.fc1(z))))

        return (1. - g) * low + g * high_rs


class DiffGuidedFusionBlock(nn.Module):

    def __init__(self, c, is_downsample=False):
        super().__init__()
        self.is_downsample = is_downsample


        self.align1 = LowRankPointwise(c, c, rank=32, act=True)
        self.align2 = LowRankPointwise(c, c, rank=32, act=True)


        self.gate = LightGatedAdd(c, reduction=8, init_bias=-2.0)


        self.refine = LightMB_DSConv(c)


        if is_downsample:
            self.down = nn.Sequential(
                nn.Conv2d(c, c, 3, 2, 1, groups=c, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(),
            )


        self.res_scale = nn.Parameter(torch.tensor(0.8))

    def forward(self, feat_main, feat_aux, need_downsample=False):

        x_main = self.align1(feat_main)
        x_aux = self.align2(feat_aux)

        if need_downsample:

            if x_main.shape[-2] > x_aux.shape[-2] and x_main.shape[-1] > x_aux.shape[-1]:

                h_ratio = x_main.shape[-2] // x_aux.shape[-2]
                w_ratio = x_main.shape[-1] // x_aux.shape[-1]

                if h_ratio == 2 and w_ratio == 2:

                    x_main_processed = self.down(x_main)
                else:

                    x_main_processed = F.interpolate(
                        x_main, size=x_aux.shape[-2:],
                        mode='bilinear', align_corners=False
                    )
            elif x_main.shape[-2] == x_aux.shape[-2] and x_main.shape[-1] == x_aux.shape[-1]:

                x_main_processed = x_main
            else:

                x_main_processed = F.interpolate(
                    x_main, size=x_aux.shape[-2:],
                    mode='bilinear', align_corners=False
                )

            # 确保尺寸一致
            assert x_main_processed.shape[-2:] == x_aux.shape[-2:], \
                f"Shape mismatch: x_main_processed {x_main_processed.shape}, x_aux {x_aux.shape}"


            fused = self.gate(x_main_processed, x_aux)
            refined = self.refine(fused)


            return refined + self.res_scale * x_main_processed
        else:

            if x_aux.shape[-2:] != x_main.shape[-2:]:
                x_aux_up = F.interpolate(x_aux, size=x_main.shape[-2:],
                                         mode='bilinear', align_corners=False)
            else:
                x_aux_up = x_aux


            fused = self.gate(x_main, x_aux_up)
            refined = self.refine(fused)


            return refined + self.res_scale * x_main


class LightDGA(nn.Module):

    def __init__(self, channels_list, hidden_dim=64):
        super().__init__()
        self.num_levels = len(channels_list)

        # 1. 通道对齐
        self.input_proj = nn.ModuleList([
            nn.Conv2d(c, hidden_dim, 1) for c in channels_list
        ])

        # 2. 自底向上融合块
        self.bottom_up_blocks = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.bottom_up_blocks.append(
                DiffGuidedFusionBlock(hidden_dim, is_downsample=True)
            )

        # 3. 自顶向下融合块
        self.top_down_blocks = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.top_down_blocks.append(
                DiffGuidedFusionBlock(hidden_dim, is_downsample=False)
            )

    def forward(self, features):
        """
        完整的双向融合流程
        """
        # 1. 通道对齐
        proj_feats = [proj(feat) for proj, feat in zip(self.input_proj, features)]


        # 2. 自底向上融合（浅→深）
        bottom_up = [proj_feats[0]]
        for i in range(1, self.num_levels):
            feat_low = bottom_up[-1]  # 浅层特征
            feat_high = proj_feats[i]  # 深层特征


            # 判断是否需要下采样（如果浅层尺寸大于深层尺寸）
            need_down = (feat_low.shape[-2] > feat_high.shape[-2] or
                         feat_low.shape[-1] > feat_high.shape[-1])


            fused = self.bottom_up_blocks[i - 1](
                feat_low, feat_high, need_downsample=need_down
            )
            bottom_up.append(fused)

        # 3. 自顶向下融合（深→浅）
        top_down = [bottom_up[-1]]
        for i in range(self.num_levels - 2, -1, -1):
            feat_low = proj_feats[i]  # 浅层特征
            feat_high = top_down[0]  # 深层特征


            fused = self.top_down_blocks[self.num_levels - 2 - i](
                feat_low, feat_high, need_downsample=False
            )
            top_down.insert(0, fused)

        return top_down


class LightAMF(nn.Module):

    def __init__(self, channels_list, hidden_dim=64):
        super().__init__()
        self.num_levels = len(channels_list)


        self.weight_nets = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, 4, 1, bias=False),
                nn.BatchNorm2d(4),
                nn.ReLU(inplace=True),
                nn.Conv2d(4, 1, 3, 1, 1, bias=False),
                nn.BatchNorm2d(1),
                nn.Sigmoid()
            ) for _ in range(self.num_levels)
        ])

        self.output_proj = nn.Conv2d(hidden_dim, channels_list[0], 1)

    def forward(self, features):
        # 1. 统一到最大尺寸
        max_h = max([f.shape[2] for f in features])
        max_w = max([f.shape[3] for f in features])

        aligned = []
        for feat in features:
            if feat.shape[-2:] != (max_h, max_w):
                feat = F.interpolate(feat, size=(max_h, max_w),
                                     mode='bilinear', align_corners=False)
            aligned.append(feat)

        # 2. 加权融合
        fused = torch.zeros_like(aligned[0])
        for i, feat in enumerate(aligned):
            weight = self.weight_nets[i](feat)
            fused += weight * feat

        # 3. 输出投影
        return self.output_proj(fused)


class CompleteLightFusion(nn.Module):

    def __init__(self, channels_list, hidden_dim=64):
        super().__init__()
        # DGA（双向融合）
        self.dga = LightDGA(channels_list, hidden_dim)
        # AMF（自适应多尺度融合）
        self.amf = LightAMF([hidden_dim] * len(channels_list), hidden_dim)

    def forward(self, features):
        # 1. DGA双向融合
        dga_outputs = self.dga(features)

        # 2. AMF自适应融合
        final_output = self.amf(dga_outputs)

        return final_output


