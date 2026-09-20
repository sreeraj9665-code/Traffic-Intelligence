"""
Build RT-DETRv2 and load the UVH-26 checkpoint.

Every architecture parameter below was read off the checkpoint's own tensor
shapes, not copied from the shipped YAML - that YAML declares
`active_model_variant: r50vd` and `num_classes: 16`, and both are wrong for this
checkpoint:

    backbone blocks per stage  3,4,23,3   -> ResNet-101, not the R50 the YAML names
    encoder input_proj out ch  384        -> the r101vd widths, not r50vd's 256
    dec_score_head rows        15         -> num_classes 15, not 16
    denoising_class_embed rows 16         -> num_classes + 1, confirming 15

Building from the YAML as written produces shape mismatches on essentially every
tensor, so the parameters are pinned here and verified against the checkpoint at
load time instead.
"""
from typing import Any, Dict, List, Optional

import torch

from .hybrid_encoder import HybridEncoder
from .presnet import PResNet
from .rtdetr import RTDETR
from .rtdetr_postprocessor import RTDETRPostProcessor
from .rtdetrv2_decoder import RTDETRTransformerv2

# UVH-26 RT-DETRv2-X, verified against UVH-26-MV-RT-DETRv2-X.pt
NUM_CLASSES = 15            # 14 real classes + unused index 0 (COCO convention)
EVAL_SPATIAL_SIZE = [640, 640]   # from the shipped config; DETR position
                                 # embeddings are generated for this size, so
                                 # running at another resolution degrades output

BACKBONE_KWARGS: Dict[str, Any] = dict(
    depth=101, variant="d", freeze_at=0, return_idx=[1, 2, 3],
    num_stages=4, freeze_norm=True, pretrained=False,
)
ENCODER_KWARGS: Dict[str, Any] = dict(
    in_channels=[512, 1024, 2048], feat_strides=[8, 16, 32],
    hidden_dim=384, use_encoder_idx=[2], num_encoder_layer=1, nhead=8,
    dim_feedforward=2048, dropout=0.0, enc_act="gelu",
    expansion=1.0, depth_mult=1, act="silu",
    eval_spatial_size=EVAL_SPATIAL_SIZE,
)
DECODER_KWARGS: Dict[str, Any] = dict(
    num_classes=NUM_CLASSES,
    feat_channels=[384, 384, 384], feat_strides=[8, 16, 32],
    hidden_dim=256, num_levels=3, num_layers=6, num_queries=300,
    num_denoising=100, label_noise_ratio=0.5, box_noise_scale=1.0,
    eval_idx=-1, num_points=[4, 4, 4],
    cross_attn_method="default", query_select_method="default",
    eval_spatial_size=EVAL_SPATIAL_SIZE,
)


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop arguments this upstream revision does not accept.

    Upstream renames constructor arguments occasionally (num_encoder_layer vs
    num_encoder_layers, for one). Silently passing an unknown keyword would be a
    TypeError at build time; silently dropping a known one would change the
    architecture. So we drop only what the signature genuinely lacks, and the
    caller verifies the result against the checkpoint's tensor shapes.
    """
    import inspect
    sig = inspect.signature(cls.__init__)
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    accepted = set(sig.parameters) - {"self"}
    return {k: v for k, v in kwargs.items() if k in accepted}


def build_model(num_classes: int = NUM_CLASSES) -> RTDETR:
    """Assemble the network with no weights loaded."""
    dec = dict(DECODER_KWARGS, num_classes=num_classes)
    backbone = PResNet(**_filter_kwargs(PResNet, BACKBONE_KWARGS))
    encoder = HybridEncoder(**_filter_kwargs(HybridEncoder, ENCODER_KWARGS))
    decoder = RTDETRTransformerv2(**_filter_kwargs(RTDETRTransformerv2, dec))
    return RTDETR(backbone=backbone, encoder=encoder, decoder=decoder)


def extract_state_dict(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    Pull the inference weights out of a training checkpoint.

    Prefer the EMA weights: they are what the authors evaluate with and what the
    reported mAP refers to. Fall back to the raw `model` entry only if no EMA is
    present.
    """
    sd = None
    ema = ckpt.get("ema")
    if isinstance(ema, dict) and "module" in ema:
        sd = ema["module"]
    elif isinstance(ckpt.get("model"), dict):
        sd = ckpt["model"]
    if sd is None:
        raise ValueError("checkpoint contains neither ema.module nor model")
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


def load_checkpoint(path: str, map_location: str = "cpu") -> RTDETR:
    """
    Build and load, refusing anything that does not fit exactly.

    A partial load is the failure mode that matters here: it produces a model
    that runs and returns confident nonsense. Missing or unexpected keys are
    therefore fatal, not a warning.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    sd = extract_state_dict(ckpt)

    # num_classes comes from the weights, never from a config file
    head = sd.get("decoder.dec_score_head.0.weight")
    n_cls = int(head.shape[0]) if head is not None else NUM_CLASSES
    model = build_model(num_classes=n_cls)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(
            "RT-DETRv2 checkpoint does not match the built architecture: "
            "%d missing, %d unexpected. First missing: %s. First unexpected: %s"
            % (len(missing), len(unexpected),
               missing[0] if missing else "-", unexpected[0] if unexpected else "-")
        )
    model.eval()
    return model


def build_postprocessor(num_classes: int = NUM_CLASSES,
                        num_top_queries: int = 300) -> RTDETRPostProcessor:
    kw = _filter_kwargs(RTDETRPostProcessor, dict(
        num_classes=num_classes, use_focal_loss=True,
        num_top_queries=num_top_queries, remap_mscoco_category=False))
    return RTDETRPostProcessor(**kw)
