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

## Results

```
[1] one case, normalized together with two different sets of batchmates
    layer norm: output change 0.0000; alone (batch size 1) mean |output| 0.8772
    batch norm: output change 1.4937; alone (batch size 1) mean |output| 0.0000
    batch norm at batch size 1 outputs its bias for every input, so it cannot learn online

[2] invariant to ...  (computed, not typed)
    weight matrix re-scaling    batch: yes   weight: yes   layer: yes
    weight matrix re-centering  batch: no    weight: no    layer: yes
    weight vector re-scaling    batch: yes   weight: yes   layer: no
    dataset re-scaling          batch: yes   weight: no    layer: yes
    dataset re-centering        batch: yes   weight: no    layer: no
    single case re-scaling      batch: no    weight: no    layer: yes

[3] mean |h_t| at steps 1, 20, 40, 60 after multiplying both weight matrices by a scale
    scale  0.1: plain 0.047 0.039 0.047 0.038   layer norm 0.598 0.556 0.588 0.551
    scale  1.0: plain 0.391 0.384 0.419 0.366   layer norm 0.598 0.557 0.589 0.551
    scale 10.0: plain 0.913 0.931 0.930 0.911   layer norm 0.598 0.557 0.589 0.551

[4] GRU without layer norm vs nn.GRUCell: max |difference| 1.2e-07; parameters plain 198, layer-normalized 270

[5] character-level language model on 228,147 characters of names; batch 8, windows of 32, Adam
    tanh RNN, 64 units, recurrent weights drawn with std scale/sqrt(64); mean loss over the last 50 of 300 steps
C:\Users\avikd\AppData\Roaming\Python\Python314\site-packages\triton\windows_utils.py:465: UserWarning: Failed to find CUDA. Install CUDA Toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME / CUDA_PATH environment variable.
  warnings.warn("Failed to find CUDA."
    scale 1.0: plain 2.325   layer norm 2.324   gap +0.001
    scale 2.0: plain 2.428   layer norm 2.349   gap +0.079
    scale 4.0: plain 2.822   layer norm 2.396   gap +0.425
    GRU, 64 units, default start: plain 2.260   layer norm 2.222
    layer-normalized RNN at batch size 1: loss 2.887 over the first 50 steps, 2.491 over the last 50 (uniform guess 3.296)
```
