"""Minimal NumPy-backed reverse-mode autograd and analytical Transformer ops."""

from tiny_lm_lab.microtensor.gradcheck import (
    assert_grad_close,
    numerical_gradient,
)
from tiny_lm_lab.microtensor.ops import (
    CrossEntropyCache,
    LinearCache,
    LinearGrads,
    RMSNormCache,
    RMSNormGrads,
    SDPACache,
    SDPAGrads,
    SwiGLUCache,
    SwiGLUGrads,
    linear_backward,
    linear_forward,
    log_softmax_cross_entropy_backward,
    log_softmax_cross_entropy_forward,
    rmsnorm_backward,
    rmsnorm_forward,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    swiglu_backward,
    swiglu_forward,
)
from tiny_lm_lab.microtensor.tensor import Tensor, unbroadcast_grad

__all__ = [
    "CrossEntropyCache",
    "LinearCache",
    "LinearGrads",
    "RMSNormCache",
    "RMSNormGrads",
    "SDPACache",
    "SDPAGrads",
    "SwiGLUCache",
    "SwiGLUGrads",
    "Tensor",
    "assert_grad_close",
    "linear_backward",
    "linear_forward",
    "log_softmax_cross_entropy_backward",
    "log_softmax_cross_entropy_forward",
    "numerical_gradient",
    "rmsnorm_backward",
    "rmsnorm_forward",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "swiglu_backward",
    "swiglu_forward",
    "unbroadcast_grad",
]
