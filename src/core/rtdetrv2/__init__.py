"""
RT-DETRv2 inference modules, vendored from lyuwenyu/RT-DETR (Apache-2.0).

Only the files needed for a forward pass are carried here, unchanged apart from
their `register` import, which is redirected to a local no-op shim. See NOTICE
for attribution. builder.py holds our own construction and loading code.
"""
from .builder import (NUM_CLASSES, EVAL_SPATIAL_SIZE, build_model,
                      build_postprocessor, load_checkpoint)

__all__ = ["NUM_CLASSES", "EVAL_SPATIAL_SIZE", "build_model",
           "build_postprocessor", "load_checkpoint"]
