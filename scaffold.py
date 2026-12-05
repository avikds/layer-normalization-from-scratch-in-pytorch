"""
Layer Normalization from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Layer Normalization from Scratch in PyTorch (Ba, Kiros and Hinton, 2016).

Story: show that batch normalization ties each case to its batchmates and erases a case at batch
size 1, while layer normalization does neither; rebuild the paper's invariance summary from the
code; watch a plain recurrent layer's hidden state vanish or saturate as its weights grow while the
layer-normalized one stays the same; check the layer-normalized GRU against nn.GRUCell; then train
character-level language models on a stream of names with and without layer normalization, from
the same start and on the same batches. Takes about a minute on a CPU.
"""
import math
import torch
import torch.nn as nn


def main():
    torch.manual_seed(0)

    # ---- 1. Batch statistics against layer statistics ----
    case, mates_a, mates_b = torch.randn(8), torch.randn(15, 8), torch.randn(15, 8) * 3 + 1
    ln, bn = LayerNorm(8), BatchNorm(8)
    print("[1] one case, normalized together with two different sets of batchmates")
    for name, norm in (("layer norm", ln), ("batch norm", bn)):
        change = (case_output(norm, case, mates_a) - case_output(norm, case, mates_b)).abs().max().item()
        alone = case_output(norm, case, mates_a[:0])
        print(f"    {name}: output change {change:.4f}; alone (batch size 1) mean |output| {alone.abs().mean().item():.4f}")
    print("    batch norm at batch size 1 outputs its bias for every input, so it cannot learn online")

    # ---- 2. The invariance summary ----
    X, W = torch.randn(32, 10, dtype=torch.float64), torch.randn(12, 10, dtype=torch.float64)
    table = invariance_table(X, W)
    print("\n[2] invariant to ...  (computed, not typed)")
    for kind in TRANSFORMS:
        print(f"    {kind:28s}" + "".join(f"{m}: {'yes' if table[m][kind] else 'no ':3s}   " for m in ("batch", "weight", "layer")))

    # ---- 3. Hidden-state dynamics as the weights grow ----
    torch.manual_seed(1)
    plain, normed = RNNCell(4, 32, ln=False), RNNCell(4, 32)
    Xs = torch.randn(4, 60, 4)
    print("\n[3] mean |h_t| at steps 1, 20, 40, 60 after multiplying both weight matrices by a scale")
    for scale in (0.1, 1.0, 10.0):
        p, q = hidden_dynamics(plain, Xs, scale), hidden_dynamics(normed, Xs, scale)
        print(f"    scale {scale:>4}: plain " + " ".join(f"{p[t]:.3f}" for t in (0, 19, 39, 59))
              + "   layer norm " + " ".join(f"{q[t]:.3f}" for t in (0, 19, 39, 59)))

    # ---- 4. The layer-normalized GRU ----
    d, h = 5, 6
    ours, ref = GRUCell(d, h, ln=False), nn.GRUCell(d, h)
    with torch.no_grad():
        ref.weight_ih.copy_(torch.cat([ours.Wx.weight[h:], -ours.Wx.weight[:h], ours.W.weight]))
        ref.weight_hh.copy_(torch.cat([ours.Wh.weight[h:], -ours.Wh.weight[:h], ours.U.weight]))
        ref.bias_ih.zero_()
        ref.bias_hh.zero_()
    xg, hg = torch.randn(3, d), torch.randn(3, h)
    print(f"\n[4] GRU without layer norm vs nn.GRUCell: max |difference| {(ours(xg, hg) - ref(xg, hg)).abs().max().item():.1e}; "
          f"parameters plain {sum(p.numel() for p in ours.parameters())}, layer-normalized "
          f"{sum(p.numel() for p in GRUCell(d, h).parameters())}")

    # ---- 5. Training: plain against layer-normalized, same start, same batches ----
    data, chars = load_names_stream()
    print(f"\n[5] character-level language model on {len(data):,} characters of names; batch 8, windows of 32, Adam")
    print("    tanh RNN, 64 units, recurrent weights drawn with std scale/sqrt(64); mean loss over the last 50 of 300 steps")
    results = compare_init_scales(data, len(chars), [1.0, 2.0, 4.0], steps=300)
    for scale in (1.0, 2.0, 4.0):
        p, q = results[("plain", scale)], results[("layer norm", scale)]
        print(f"    scale {scale}: plain {p:.3f}   layer norm {q:.3f}   gap {p - q:+.3f}")
    gru = {}
    for use_ln in (False, True):
        torch.manual_seed(0)
        losses = train_lm(CharRNN(len(chars), GRUCell(16, 64, ln=use_ln)), data, steps=300)
        gru[use_ln] = sum(losses[-50:]) / 50
    print(f"    GRU, 64 units, default start: plain {gru[False]:.3f}   layer norm {gru[True]:.3f}")
    torch.manual_seed(0)
    online = train_lm(CharRNN(len(chars), RNNCell(16, 64)), data, steps=400, batch_size=1, T=32)
    print(f"    layer-normalized RNN at batch size 1: loss {sum(online[:50]) / 50:.3f} over the first 50 steps, "
          f"{sum(online[-50:]) / 50:.3f} over the last 50 (uniform guess {math.log(len(chars)):.3f})")


if __name__ == "__main__":
    main()

