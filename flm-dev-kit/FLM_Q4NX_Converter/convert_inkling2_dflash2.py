#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""incoai/Inkling-2-Mini-DFlash2 -> <out>/dflash_weight.q4nx (big matrices in bfp16) + config.json copied.

usage: convert_inkling2_dflash2.py <hf_dir> <out_dir>
"""
import argparse
import os
import shutil

from q4nx.models.inkling2_dflash2 import Inkling2DFlash2

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("out_dir")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
Inkling2DFlash2(a.hf_dir).convert(a.out_dir)
shutil.copy(os.path.join(a.hf_dir, "config.json"), os.path.join(a.out_dir, "config.json"))
