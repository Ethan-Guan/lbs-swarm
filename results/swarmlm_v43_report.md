# SwarmLM v4.3 Developmental Scaffold Pruning & Logit Lens Summary

Raw JSON: `results/swarmlm_v43_scaffold_pruning_mps.json`

- **Pre-Prune Quad (4 ep, 4,963,650 params)**: Test PPL `111.26` | Throughput `85,147 tok/s` | `Explorer` retired to `3.86%` bid weight.
- **Zero-Shot Physical Pruning (`model.prune_agent("Explorer")`)**: Freed `248,960` params (`→ 4,714,690`), Test PPL `111.37` (**Δ = +0.11 PPL zero-shot!**), Throughput `89,568 tok/s` (**+5.2% end-to-end speedup**).
- **2-Epoch Recovery (`4.71M` pruned Triad)**: Test PPL `93.86` (beats init-pruned `v4.2_Triad_T1` `96.66` by **-2.80 PPL** with 222K fewer params), LOO PPL drops: `Memory +0.94`, `Critic +0.28`, `Formalizer +0.09`.
- **Logit Lens Probe**: Distinct emergent concept roles (`Critic`: clause connectives; `Formalizer`: structural/compound markers; `Memory`: sentence boundaries, tense, entity anchors) with stable `max_norm_ratio ∈ [1.41, 1.59]`.
