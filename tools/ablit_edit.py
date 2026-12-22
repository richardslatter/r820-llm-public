#!/usr/bin/env python3
"""ablit_edit.py basis.npy strengths.json out.bin: a published rank-k refusal edit W' = W - Q diag(s) Q^T W as a flat file for project_shard.

The basis and strengths of D-Voss/deepseek-v4.1-flash-1214-abliterated-ara (MIT), repro/ara_basis_k8.npy and trial_03_strengths.json. It
changes 62 dense matrices: attn.wo_b (attn_output_b) of layers 0-31 and shared_experts.w2 (ffn_down_shexp) of layers 10-39."""
import json, re, struct, sys
import numpy as np
Q = np.load(sys.argv[1], allow_pickle=False).astype("f8")
print("columns off orthonormal by", abs(Q.T @ Q - np.eye(Q.shape[1])).max())
U, R = np.linalg.qr(Q); Q = U*np.sign(np.diag(R))
T = json.load(open(sys.argv[2]))["targets"]
with open(sys.argv[3], "wb") as f:
    f.write(struct.pack("<3i", len(T), *Q.shape)); f.write(Q.astype("<f4").tobytes())
    for name, s in T.items():
        l, a, w = re.fullmatch(r"layers\.(\d+)\.(?:(attn\.wo_b)|(ffn\.shared_experts\.w2))\.weight", name).groups()
        g = f"blk.{l}.{'attn_output_b' if a else 'ffn_down_shexp'}.weight".encode()
        assert len(s) == Q.shape[1]
        f.write(struct.pack("<64s", g)); f.write(np.array(s, "<f4").tobytes())
print(len(T), "tensors")
