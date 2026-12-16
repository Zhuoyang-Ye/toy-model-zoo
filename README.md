# Toy Model Zoo

Small neural networks trained on tasks simple enough to explain completely. Each entry
trains a model from scratch, finds the algorithm it learned, and tests that explanation
by breaking it.

**Site: [zhuoyang-ye.github.io/toy-model-zoo](https://zhuoyang-ye.github.io/toy-model-zoo/)**

## Entries

| # | Entry | Task | Status |
|---|---|---|---|
| 01 | [Grokking Mod 113](https://zhuoyang-ye.github.io/grokking-mod113/) ([code](https://github.com/Zhuoyang-Ye/grokking-mod113)) | (a + b) mod 113, 1-layer transformer | Published |
| 02 | [Grokking Phase Diagram](entries/02-phase-diagram/) | Same model, 25 runs over weight decay × training fraction | In progress |
| 03 | [Clock or Pizza](https://zhuoyang-ye.github.io/toy-model-zoo/03-clock-or-pizza/) ([code](entries/03-clock-or-pizza/)) | (a + b) mod 59, attention from uniform to learned, 10 runs | Published |
| 04 | [Group Composition in S₅](https://zhuoyang-ye.github.io/toy-model-zoo/04-s5-composition/) ([code](entries/04-s5-composition/)) | Composition of permutations of 5 elements, 3 seeds | Published |
| 05 | [Sparse Parity](https://zhuoyang-ye.github.io/toy-model-zoo/05-sparse-parity/) ([code](entries/05-sparse-parity/)) | XOR of k hidden bits among n, 180 runs | Published |

Entry 01 lives in its own repository; everything from entry 02 on lives here.

## Three ways to read it

Every entry is tagged on three lenses:

- **Method**: model organisms, circuit discovery, progress measures
- **Training phenomenon**: delayed generalization (grokking), phase transitions, simplicity bias
- **Task**: algorithmic reasoning, group representations

## Layout

```
zoo/                      shared code (the entry 01 transformer and dataset)
entries/NN-name/          one folder per entry: training, analysis, page build, results
docs/                     the GitHub Pages site (hub + one folder per entry page)
```

## Protocol

1. Train from scratch on a synthetic task with a known answer, small enough for a laptop CPU.
2. Find the algorithm in the embeddings, neurons and logits.
3. Ablate the parts the explanation names, against random parts as a control.
4. Run a control or a sweep that tests what the explanation predicts.
5. Publish code, numbers and an interactive write-up.

## References

- Power et al. (2022). Grokking: Generalization beyond overfitting on small algorithmic datasets. arXiv:2201.02177
- Nanda et al. (2023). Progress measures for grokking via mechanistic interpretability. ICLR 2023. arXiv:2301.05217
- Liu et al. (2022). Towards understanding grokking: an effective theory of representation learning. NeurIPS 2022. arXiv:2205.10343
- Varma et al. (2023). Explaining grokking through circuit efficiency. arXiv:2309.02390
- Thilak et al. (2022). The slingshot mechanism. arXiv:2206.04817
- Zhong et al. (2023). The clock and the pizza. NeurIPS 2023. arXiv:2306.17844
- Chughtai, Chan & Nanda (2023). A toy model of universality. ICML 2023. arXiv:2302.03025
- Barak et al. (2022). Hidden progress in deep learning: SGD learns parities near the computational limit. NeurIPS 2022. arXiv:2207.08799
