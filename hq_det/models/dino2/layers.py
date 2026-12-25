from mmengine.model import BaseModule
from mmdet.models.losses.focal_loss import FocalLoss

import torch
import torch.nn as nn
from mmdet.models import SwinTransformer, ResNet

class LearnableResize(BaseModule):
    def __init__(self, channels=3, scale_factor=2):
        super().__init__()
        # 这是一个标准的卷积，不是 Depthwise
        self.conv = nn.Conv2d(
            in_channels=channels, 
            out_channels=channels, 
            kernel_size=scale_factor, 
            stride=scale_factor, 
            bias=False
        )
        
        # --- 精确的初始化逻辑 ---
        with torch.no_grad():
            # 1. 先把所有权重设为 0（包括跨通道的连接）
            self.conv.weight.zero_()
            
            # 2. 只对对角线上的通道（in_ch == out_ch）进行 Resize 初始化
            init_value = 1.0 / (scale_factor ** 2)
            for i in range(channels):
                # 每一个对应通道的卷积核设为平均分布
                self.conv.weight[i, i, :, :] = init_value
                
    def forward(self, x):
        return self.conv(x)


class ResizeSwinTransformer(SwinTransformer):
    def __init__(self, image_size, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 在 backbone 之前添加一个可学习的 Resize 模块
        assert image_size % 1024 == 0
        self.learnable_resize = LearnableResize(scale_factor=image_size // 1024)
        print(image_size // 1024, "x Resize applied in ResizeSwinTransformer")

    def forward(self, x):
        # 先通过可学习的 Resize 模块调整输入特征图的尺寸
        x = self.learnable_resize(x)
        # 然后再通过 SwinTransformer 的前向传播
        return super().forward(x)


class ResizeResNet(ResNet):
    def __init__(self, image_size, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert image_size % 1024 == 0
        # 在 backbone 之前添加一个可学习的 Resize 模块
        self.learnable_resize = LearnableResize(scale_factor=image_size // 1024)
        print(image_size // 1024, "x Resize applied in ResizeResNet")

    def forward(self, x):
        # 先通过可学习的 Resize 模块调整输入特征图的尺寸
        x = self.learnable_resize(x)
        # 然后再通过 SwinTransformer 的前向传播
        return super().forward(x)

class ClassWeightFocalLoss(FocalLoss):

    def __init__(self, positive_weights, **kwargs):
        super().__init__(**kwargs)

        if not self.use_sigmoid or self.activated:
            raise ValueError(
                "ClassWeightFocalLoss requires sigmoid logits."
            )

        factors = torch.tensor(
            positive_weights,
            dtype=torch.float32
        )

        if (
                factors.ndim != 1
                or factors.numel() == 0
                or not torch.isfinite(factors).all()
                or (factors < 0).any()
        ):
            raise ValueError("Invalid positive class weights.")

        self.register_buffer(
            "factors",
            factors,
            persistent=False
        )

        self.register_buffer(
            "ids",
            torch.arange(len(positive_weights)),
            persistent=False
        )

    def forward(
            self,
            pred,
            target,
            weight=None,
            avg_factor=None,
            reduction_override=None
    ):
        if (
                pred.ndim != 2
                or pred.shape[1] != self.factors.numel()
                or target.ndim != 1
                or target.shape[0] != pred.shape[0]
                or target.dtype != torch.long
        ):
            raise ValueError(
                "Expected logits [N,C] and int64 targets [N]."
            )

        scale = torch.where(
            target[:, None] == self.ids,
            self.factors,
            1.0
        )

        if weight is not None:
            if weight.ndim == 1:
                weight = weight[:, None]

            if weight.shape not in (
                    (pred.shape[0], 1),
                    pred.shape
            ):
                raise ValueError("Invalid label weight shape.")

            scale = scale * weight

        return super().forward(
            pred,
            target,
            weight=scale,
            avg_factor=avg_factor,
            reduction_override=reduction_override
        )