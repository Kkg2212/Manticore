"""Write the play network (GenericNet: batch norm and player id 0 folded in) as the flat
weight file the WebAssembly engine embeds.

usage:
  uv run python wasm/export_weights.py [--model models/best/model.pt] [--out wasm/build/weights.bin]

Layout (little endian): magic b"HNW1", seven int32 (in_planes, filters, blocks, se_hidden,
policy_planes, value_channels, value_hidden), then every tensor as float16 in PyTorch's own
memory order:

  conv_in.w [F,Cin,3,3] conv_in.b [F]
  per block: conv1.w [F,F,3,3] conv1.b [F] conv2.w conv2.b se.fc1.w [H,F] se.fc1.b [H]
             se.fc2.w [F,H] se.fc2.b [F]
  policy_conv.w [F,F,3,3] policy_conv.b [F] policy_out.w [73,F] policy_out.b [73]
  value_conv.w [32,F] value_conv.b [32] value_fc.w [128,2048] value_fc.b [128]
  value_out.w [3,128] value_out.b [3]
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from manticore.engine.evaluator import GenericNet
from manticore.model.checkpoint import load_model


def tensors(net: GenericNet) -> list[torch.Tensor]:
    out = [net.conv_in.weight, net.conv_in.bias]
    for block in net.blocks:
        out += [block.conv1.weight, block.conv1.bias, block.conv2.weight, block.conv2.bias]
        out += [block.se.fc1.weight, block.se.fc1.bias, block.se.fc2.weight, block.se.fc2.bias]
    out += [
        net.policy_conv.weight,
        net.policy_conv.bias,
        net.policy_out.weight,
        net.policy_out.bias,
    ]
    out += [net.value_conv.weight, net.value_conv.bias, net.value_fc.weight, net.value_fc.bias]
    out += [net.value_out.weight, net.value_out.bias]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("models/best/model.pt"))
    ap.add_argument("--out", type=Path, default=Path("wasm/build/weights.bin"))
    args = ap.parse_args()
    model, payload = load_model(args.model, torch.device("cpu"), safe=False)
    shape = model.shape
    assert shape.se and shape.history_plies == 0 and not shape.rating_conditioning
    net = GenericNet(model).eval()
    for t in [net.conv_in.bias] + [b.conv1.bias for b in net.blocks]:
        assert t is not None
    hidden = net.blocks[0].se.fc1.out_features
    header = b"HNW1" + struct.pack(
        "<7i",
        shape.in_planes,
        shape.filters,
        shape.blocks,
        hidden,
        net.policy_out.out_channels,
        net.value_conv.out_channels,
        net.value_fc.out_features,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(args.out, "wb") as fh:
        fh.write(header)
        for t in tensors(net):
            a = t.detach().float().contiguous().numpy().astype(np.float16)
            assert np.isfinite(a).all()
            fh.write(a.tobytes())
            count += a.size
    print(
        f"{args.model} (step {payload.get('step', '?')}): {count:,} weights -> {args.out} "
        f"({args.out.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
