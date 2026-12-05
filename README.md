# Layer Normalization from Scratch in PyTorch

Layer Normalization (Ba, Kiros and Hinton, 2016), rebuilt in PyTorch. Batch normalization takes its mean and variance over the cases in a mini-batch, so one case's output depends on the others, it cannot work at batch size 1, and a recurrent network would need separate statistics for every time step. Layer normalization takes the statistics over the hidden units of one layer for one case instead. You write both normalizers and show the difference at batch size 1, then reproduce the paper's invariance analysis numerically: which of batch, weight and layer normalization ignore re-scaling and re-centering of the weights and of the data. Next you build the paper's layer-normalized recurrent network, which normalizes the summed inputs again at every time step with one shared gain and bias, and its layer-normalized GRU, checked against nn.GRUCell. You run sequences of different lengths, measure how a plain recurrent network's hidden state vanishes or saturates as the weights grow while the normalized one stays put, and finish with a small version of the paper's experiments: character-level language models on a stream of names, trained with and without layer normalization from the same start.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** batch_norm
- [x] **2.** layer_norm
- [x] **3.** LayerNorm
- [x] **4.** case_output
- [x] **5.** normalized_summed_inputs
- [x] **6.** invariance_table
- [x] **7.** RNNCell
- [x] **8.** unroll
- [x] **9.** hidden_dynamics
- [x] **10.** GRUCell
- [x] **11.** get_batch
- [x] **12.** CharRNN
- [x] **13.** train_lm
- [x] **14.** compare_init_scales

---

Built on Deep-ML.
