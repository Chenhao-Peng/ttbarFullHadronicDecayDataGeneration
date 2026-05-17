# ttbar 数据生成流程整理

## 第一次生成数据

第一次生成的是：

```text
ttbar_generation_1/ttbar_prod_1
ttbar_generation_1/ttbar_prod_2
...
ttbar_generation_1/ttbar_prod_10
```

每个目录对应一份 `pp -> t t~` 样本，约 1,000,000 events。事件先由 MadGraph 生成，再用 MadSpin 做全强子衰变：

```text
t  -> b  w+, w+ -> j j
t~ -> b~ w-, w- -> j j
```

随后运行 Pythia shower 和 Delphes，主要输出包括：

```text
Events/run_01_decayed_1/tag_2_pythia8_events.hepmc.gz
Events/run_01_decayed_1/tag_2_delphes_events.root
```

对应的生成脚本保存在：

```text
Code/ttbar/generation/generate_ttbar_chunk.sh
Code/ttbar/generation/generate_ttbar_10x.sh
```

其中 `generate_ttbar_10x.sh` 循环调用 `generate_ttbar_chunk.sh`，生成 10 个独立样本。

## 第二次生成数据

第二次生成的是：

```text
ttbar_generation_2/ttbar_prod_R03_1
ttbar_generation_2/ttbar_prod_R03_2
...
ttbar_generation_2/ttbar_prod_R03_10
```

当时的目标是生成 jet radius 为 `R = 0.3` 的样本，因此目录名使用了 `ttbar_prod_R03_*`。不过后续检查发现，这一批目录里的原始 Delphes card / banner 中：

```text
GenJetFinder  ParameterR 0.5
FastJetFinder ParameterR 0.5
```

也就是说，虽然目录名带有 `R03`，但原始 Delphes ROOT 很可能仍然是 `R = 0.5` 的 jet 设置。因此不能直接把这些原始 `tag_2_delphes_events.root` 当作最终的 R=0.3 样本使用。

这批样本仍然保留了 Pythia shower 后的 HepMC 文件：

```text
Events/run_01_decayed_1/tag_2_pythia8_events.hepmc.gz
```

这些 HepMC 文件后来被用于重新运行 Delphes。

## Redelphes

为了得到真正的 `R = 0.3` Delphes ROOT，之后使用：

```text
Code/ttbar/generation/redelphes_R03_series.sh
```

对两批样本的 HepMC 文件重新运行 Delphes。输入来自：

```text
ttbar_generation_1/ttbar_prod_*/Events/run_01_decayed_1/tag_2_pythia8_events.hepmc.gz
ttbar_generation_2/ttbar_prod_R03_*/Events/run_01_decayed_1/tag_2_pythia8_events.hepmc.gz
```

脚本会复制 Delphes CMS card，并把 `GenJetFinder` 和 `FastJetFinder` 的 `ParameterR` 改为：

```text
0.3
```

重新处理后的 ROOT 文件保存在：

```text
R03Series_ReDelphes/
```

该目录中包含两批样本重新 Delphes 后的 ROOT：

```text
ttbar_prod_1_delphes_R03.root
...
ttbar_prod_10_delphes_R03.root

ttbar_prod_R03_1_delphes_R03.root
...
ttbar_prod_R03_10_delphes_R03.root
```

这些 `R03Series_ReDelphes/*_delphes_R03.root` 才是后续构造 `R03_FromF-OldSet_GNN_13dim*.npz` 数据集的 R=0.3 输入。
