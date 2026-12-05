# Results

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
    scale 10.0: plain 0.913 0.931 0.925 0.912   layer norm 0.598 0.557 0.589 0.551

[4] GRU without layer norm vs nn.GRUCell: max |difference| 1.2e-07; parameters plain 198, layer-normalized 270

[5] character-level language model on 228,147 characters of names; batch 8, windows of 32, Adam
    tanh RNN, 64 units, recurrent weights drawn with std scale/sqrt(64); mean loss over the last 50 of 300 steps
    scale 1.0: plain 2.325   layer norm 2.324   gap +0.001
    scale 2.0: plain 2.423   layer norm 2.349   gap +0.074
    scale 4.0: plain 2.887   layer norm 2.396   gap +0.490
    GRU, 64 units, default start: plain 2.260   layer norm 2.222
    layer-normalized RNN at batch size 1: loss 2.887 over the first 50 steps, 2.491 over the last 50 (uniform guess 3.296)
```
