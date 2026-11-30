# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""incoai/Inkling-2-Mini-DFlash2 draft (HF safetensors) -> dflash_weight.q4nx, big matrices in bfp16.

The draft is a 5-layer Qwen3-style block-diffusion model (hidden 2304, sliding window 2048, block 8) with two-tap
dynamic convolutions and a low-rank candidate selector. It shares the target's token embedding and lm_head, so the
package carries neither.

bfp16 block (the format of detail/inkling2_npu/inkling2_bfp16.hpp, here along the input dimension K of a weight row):
8 consecutive values share one exponent byte e and carry 8 int8 mantissas q; value = q * 2^(e - 133), where e is the
largest biased fp32 exponent of the 8 values. Round to nearest even, saturating at +-127/-128; a block whose e is
below 6 is zero. 9 bytes per 8 values (1.125 B/weight). A matrix [N, K] is stored row-major as uint8 [N, K/8, 9]
(byte 0 = e, bytes 1..8 = q as int8); the engine repacks it into the order its kernel consumes at load, exactly as
inkling2_bfp16::pack_group does for activations.

Everything else stays BF16 in its HF layout:
  * norms and q/k head norms (vectors)
  * attention_conv / mlp_conv base_kernel [2, 2, 2304] and kernel_projection [576, 2304] (the engine runs these on the
    host; 576 is not a multiple of the array tile)
  * candidate_selector hidden_projection [256, 2304] and the two codebooks [201024, 256] (a few rows are gathered per
    step, the table is never streamed, so it is a read-only mmap)
Tensor names get a "model." prefix, like the base model's.
"""
import os

import numpy as np
import torch
from safetensors import safe_open

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch

BFP16_GROUP = 8
BFP16_BYTES = 9
BFP16_BIAS = 133
BFP16_MIN_EXP = 6


def bfp16_pack(w):
    """[N, K] bf16/fp32 -> uint8 [N, K/8, 9] (see the module doc)."""
    n, k = w.shape
    assert k % BFP16_GROUP == 0, k
    x = np.ascontiguousarray(w.to(torch.float32).numpy()).reshape(n, k // BFP16_GROUP, BFP16_GROUP)
    e = ((x.view(np.int32) >> 23) & 0xFF).max(axis=-1)                       # [n, k/8] biased exponent of the block
    live = e >= BFP16_MIN_EXP
    scale = np.ldexp(np.float32(1.0), BFP16_BIAS - e).astype(np.float32)     # exact: a power of two
    q = np.clip(np.rint(x * np.where(live, scale, np.float32(0.0))[..., None]), -128, 127).astype(np.int8)
    out = np.empty((n, k // BFP16_GROUP, BFP16_BYTES), np.uint8)
    out[..., 0] = np.where(live, e, 0).astype(np.uint8)
    out[..., 1:] = q.view(np.uint8)
    return torch.from_numpy(out)


def bfp16_unpack(blob):
    """uint8 [N, K/8, 9] -> fp32 [N, K] (inverse of bfp16_pack; also the reference the engine loader is checked against)."""
    b = blob.view(torch.uint8).numpy()
    e = b[..., 0].astype(np.int32)
    q = b[..., 1:].view(np.int8).astype(np.float32)
    s = np.where(e > 0, np.ldexp(np.float32(1.0), e - BFP16_BIAS), np.float32(0.0)).astype(np.float32)
    return torch.from_numpy((q * s[..., None]).reshape(b.shape[0], -1))


class Inkling2DFlash2(__Q4NX_Converter, model_arch=ModelArch.INKLING2_DFLASH2):
    """Not driven by a GGUF: build with `Inkling2DFlash2(hf_dir)` and call `convert(out_dir)`."""

    def __init__(self, hf_dir, ggml_lib=None):
        self.hf_dir = hf_dir
        self.gguf_tensors = {}
        self.q4nx_tensors = {}
        self._load_config()

    def _create_name_maps(self):
        self.forward_name_map = {}
        self.backward_name_map = {}
        self.tensor_q4nx_type_map = {}

    @staticmethod
    def q4nx_name(hf_name):
        return "model." + hf_name

    @staticmethod
    def is_matmul(hf_name):
        return hf_name == "fc.weight" or hf_name.endswith(
            ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
             "gate_proj.weight", "up_proj.weight", "down_proj.weight"))

    def convert(self, q4nx_path, weights_type="language", only=None):
        f = safe_open(os.path.join(self.hf_dir, "model.safetensors"), "pt")
        for name in sorted(f.keys()):
            if only and not only(name):
                continue
            w = f.get_tensor(name)
            qname = self.q4nx_name(name)
            if self.is_matmul(name):
                print(f"[bfp16] {name} {tuple(w.shape)}", flush=True)
                self.q4nx_tensors[qname] = bfp16_pack(w)
            else:
                print(f"[BF16] {name} {tuple(w.shape)}", flush=True)
                self.q4nx_tensors[qname] = w.to(torch.bfloat16).contiguous()
        self.q4nx_metadata = {"format": "inkling2-dflash2-bfp16-v1",
                              "bfp16": "uint8 [N, K/8, 9]: e, 8 x int8 q; value q * 2^(e-133); e < 6 -> zero"}
        self._export_q4nx_tensors(q4nx_path, filename="dflash_weight.q4nx")
