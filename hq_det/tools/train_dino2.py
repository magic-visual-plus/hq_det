import math
from collections.abc import Mapping
from numbers import Integral, Real
from torch import nn
from mmdet.models.losses.focal_loss import FocalLoss
import sys
from hq_det.models import dino2 as dino
from hq_det.trainer import HQTrainer, HQTrainerArguments
from hq_det.dataset import CocoDetection
from hq_det import augment
import os
import torch
import torch.optim
from . import tools_mmdet

class PositiveClassFocalLoss(nn.Module):

    def __init__(
        self,
        original,
        class_id2names,
        num_classes,
        class_weights
    ):
        super().__init__()

        if (
            type(original) is not FocalLoss
            or not original.use_sigmoid
            or original.activated
        ):
            raise TypeError(
                "Expected standard MMDetection FocalLoss with sigmoid logits."
            )

        if not isinstance(class_weights, Mapping):
            raise TypeError(
                "class_weights must map integer category IDs to weights."
            )

        values = [1.0] * num_classes

        for cid, factor in class_weights.items():

            if (
                isinstance(cid, bool)
                or not isinstance(cid, Integral)
                or cid not in class_id2names
                or not 0 <= cid < num_classes
            ):
                raise ValueError(
                    f"Unknown or invalid category ID: {cid!r}"
                )

            if (
                isinstance(factor, bool)
                or not isinstance(factor, Real)
                or not math.isfinite(factor)
                or factor < 0
            ):
                raise ValueError(
                    f"Invalid weight for category {cid}: {factor!r}"
                )

            values[cid] = float(factor)

        self.original = original
        self.use_sigmoid = True

        self.register_buffer(
            "factors",
            torch.tensor(values, dtype=torch.float32),
            persistent=False
        )

        self.register_buffer(
            "ids",
            torch.arange(num_classes),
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
            or not isinstance(target, torch.Tensor)
            or target.ndim != 1
            or target.shape[0] != pred.shape[0]
            or target.dtype != torch.long
        ):
            raise ValueError(
                "DINO2 expects logits [N,C] and int64 target IDs [N]."
            )

        scale = torch.where(
            target[:, None] == self.ids,
            self.factors,
            1.0
        )

        if weight is not None:

            if weight.shape == target.shape:
                weight = weight[:, None]

            if weight.shape not in (
                (pred.shape[0], 1),
                pred.shape
            ):
                raise ValueError(
                    "Expected label weights [N], [N,1] or [N,C]."
                )

            scale = scale * weight

        return self.original(
            pred,
            target,
            weight=scale,
            avg_factor=avg_factor,
            reduction_override=reduction_override
        )


def apply_class_weights(head, class_id2names, class_weights):

    if class_weights is None:
        return

    head.loss_cls = PositiveClassFocalLoss(
        head.loss_cls,
        class_id2names,
        head.num_classes,
        class_weights
    )

    print(
        "DINO2 positive-only class weights (unspecified=1.0):",
        dict(class_weights)
    )


class Dino2Trainer(HQTrainer):
    def __init__(self, args: HQTrainerArguments):
        super().__init__(args)
        pass

    def build_model(self):
        # Load the YOLO model using the specified path and device
        id2names = self.args.class_id2names
        model_args = dict(self.args.model_argument)
        class_weights = model_args.pop('class_weights', None)
        model = dino.HQDINO(class_id2names=id2names, **model_args)
        apply_class_weights(model.model.bbox_head, id2names, class_weights)
        return model
    
    def collate_fn(self, batch):
        return tools_mmdet.collate_fn(batch)

    def build_train_transforms(self, image_size, proba):
        transforms = super().build_train_transforms(image_size, proba)
        transforms.extend([augment.Pad(min_size=256)])
        return transforms
    
    def build_valid_transforms(self, image_size):
        transforms = super().build_valid_transforms(image_size)
        transforms.extend([augment.Pad(min_size=256)])
        return transforms



def run(
        output_path, num_epoches, lr0, load_checkpoint, dataset_provider="roboflow", data_path="", 
        data_path_list=[], data_path_weight_list=[], data_path_valid="", eval_class_names=None, batch_size=4, image_size=1024,
        gradient_update_interval=1, devices=[0], lr_backbone_mult=0.1, num_data_workers=12, checkpoint_name='ckpt.pth',
        augment_split_size=-1, augment_split_proba=0.5, augment_foreground_path="",
        augment_foreground_proba=0.8,
        dino_config_name=None,
        focal_loss_alpha=None, focal_loss_gamma=None,
        focal_loss_gamma_pos=None, focal_loss_gamma_neg=None,class_weights=None,
    ):
    model_argument = {"model": load_checkpoint, "image_size": image_size}
    if dino_config_name:
        model_argument["config_name"] = dino_config_name
    if class_weights is not None:
        model_argument["class_weights"] = class_weights
    for key in ('focal_loss_alpha', 'focal_loss_gamma', 'focal_loss_gamma_pos', 'focal_loss_gamma_neg'):
        if locals()[key] is not None:
            model_argument[key] = locals()[key]
            pass
        pass

    trainer = Dino2Trainer(
        HQTrainerArguments(
            data_path=data_path,
            dataset_provider=dataset_provider,
            data_path_list=data_path_list,
            data_path_weight_list=data_path_weight_list,
            data_path_valid=data_path_valid,
            num_epoches=num_epoches,
            warmup_epochs=0,
            num_data_workers=num_data_workers,
            lr0=lr0,
            lr_min=1e-6,
            lr_backbone_mult=lr_backbone_mult,
            batch_size=batch_size,
            device='cuda:0',
            checkpoint_path=output_path,
            output_path=output_path,
            checkpoint_interval=-1,
            image_size=image_size,
            model_argument=model_argument,
            eval_class_names=eval_class_names,
            gradient_update_interval=gradient_update_interval,
            devices=devices,
            checkpoint_name=checkpoint_name,
            augment_split_size=augment_split_size,
            augment_split_proba=augment_split_proba,
            augment_foreground_path=augment_foreground_path,
            augment_foreground_proba=augment_foreground_proba,
            augment_force_resize=True,
            # ms_deform_attn CUDA kernel supports neither bf16 (not implemented)
            # nor fp16 on this business data (NaN in the matcher cost matrix);
            # keep DINO2 training in plain fp32.
            enable_amp=False,
        )
    )
    trainer.run()
    pass