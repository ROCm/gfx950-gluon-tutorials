##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################

"""MXFP4 GEMM inputs drawn like the other GEMMs' inputs: ``randn``, then quantized to MXFP4.

The quantization follows the OCP Microscaling (MX) v1.0 spec: each block of 32 values along K
shares an e8m0 scale ``2^(floor(log2(amax)) - 2)`` (2 is the largest exponent of e2m1), and each
value divided by the scale is rounded to the nearest e2m1 value (ties to even), saturating at 6.
This matches Triton's ``triton_kernels`` ``downcast_to_mxfp`` with
``DequantScaleRoundingMode.ROUND_DOWN`` (its default, ``ROUND_UP``, picks a larger scale for some
blocks).
A power-bound kernel's speed depends on its data (docs/benchmarking.md), so the a4w4 GEMMs time
the same distribution as the fp16/bf16 (``randn``) and fp8 (``randn`` cast to e5m2) ones.
"""

import torch

SCALE_GROUP_SIZE = 32  # set by the hardware
FILL = "randn->mxfp4"

# e2m1 magnitudes by code: 0, 0.5, 1, 1.5, 2, 3, 4, 6. Midpoints between neighbours; a value on a
# midpoint goes to the even code (zero mantissa bit): down at 0.25, 1.25, 2.5, 5 and up at the rest.
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_TIES_UP = (0.75, 1.75, 3.5)


def quantize_mxfp4(x):
    """Quantize ``x`` (rows, K) to packed e2m1 codes (rows, K // 2) and e8m0 scales (rows, K // 32).

    Byte ``j`` of a row holds element ``2j`` in its low nibble and element ``2j + 1`` in its high
    nibble, the layout the kernels and the dequantizing references in bench.py read.
    """
    rows, k = x.shape
    blocks = x.float().reshape(rows, k // SCALE_GROUP_SIZE, SCALE_GROUP_SIZE)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    exp = torch.floor(torch.log2(amax.clamp_min(2.0**-125))) - 2
    exp = exp.clamp(-127, 127)
    mag = (blocks / torch.exp2(exp)).abs()
    mids = torch.tensor(_MIDPOINTS, device=x.device)
    code = torch.bucketize(mag, mids)  # a value on a midpoint goes down
    for t in _TIES_UP:
        code += mag == t
    code = code.to(torch.uint8)
    code |= ((blocks < 0) & (code > 0)).to(torch.uint8) << 3
    code = code.reshape(rows, k)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    scales = (exp.reshape(rows, k // SCALE_GROUP_SIZE) + 127).to(torch.uint8)
    return packed.contiguous(), scales


def randn_mxfp4(rows, k, device, pad_rows_to=1):
    """``randn`` (rows, k) quantized to MXFP4.

    Returns the packed codes (rows, k // 2) and the e8m0 scales as a (rows, k // 32) view of a
    (k // 32, rows padded to ``pad_rows_to``) buffer: the scale layout the kernels expect.
    """
    packed, scales = quantize_mxfp4(torch.randn((rows, k), device=device, dtype=torch.float32))
    rows_pad = (rows + pad_rows_to - 1) // pad_rows_to * pad_rows_to
    buf = torch.empty((k // SCALE_GROUP_SIZE, rows_pad), dtype=torch.uint8, device=device)
    buf[:, :rows] = scales.T
    buf[:, rows:] = 127  # padding: scale 1.0, never read for the real rows
    return packed, buf.T[:rows]
