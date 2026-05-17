# ttbar CMS preselection pipeline

本文件只记录 ttbar 的 CMS-style preselection 数据，不包含普通 ttbar preselection，也不包含 QCD multijet 背景数据。

相关代码位置：

- `Code/ttbar/cms_preselection/data_loader_CMS_for_GNN_parallel.py`
- `Code/ttbar/cms_preselection/utils/data_loader_CMS_forGNN.py`
- shared utils: `Code/ttbar/preselection/utils/`

相关数据位置：

- `Data_ttbar/ttbar_cms_preselection/jet13dimWithConstitute/ttbar_dataset_gnn_CMS.npz`
- `Data_ttbar/ttbar_cms_preselection/jet13dimWithConstitute/ttbar_dataset_gnn_CMS_CantReconstruct.npz`

### cmsSelectionRules

这条 pipeline 直接从 `Data_ttbar/R03Series_ReDelphes/*.root` 读取 R=0.3 的 Delphes ROOT，不是把普通 preselection 的成品文件再次合成。

事件先按普通 GNN pipeline 重聚类 PF candidates，并通过 shared utils 传播 Delphes b-tag 信息。随后额外施加 CMS-style selection：

- HLT-like multijet：前 4 个 jet `pt > 50`，第 5 个 jet `pt > 40`；或者前 4 个 `pt > 50`，第 5 个 `pt > 40`，第 6 个 `pt > 30`
- HLT eta：`abs(eta) < 3.0`
- offline 6-jet：`abs(eta) < 2.4`
- offline pT：前 4 个 jet `pt > 60`，第 5 个 `pt > 50`，第 6 个 `pt > 40`
- b-tag：至少 2 个传播后的 b-tagged jets
- kinematic fit：能量尺度拟合，约束两个 W 质量到 `mw = 80.4`，并要求 `P(chi2) > 0.09`

输出仍是 GNN 格式：13 维 jet features，加每个 jet 最多 40 个 constituents，每个 constituent 10 维。

### truthMatching

CMS-style cuts 通过后，脚本继续做 ttbar fully-hadronic truth matching。目标标签仍是：

`b1, b2, up1, up2, down1, down2, others`

6 个 parton 都能匹配到 jet 的事件进入：

`ttbar_dataset_gnn_CMS.npz`

通过 CMS-style cuts 但不能完整 truth match 的事件进入：

`ttbar_dataset_gnn_CMS_CantReconstruct.npz`

当前成品数据结构：

- `ttbar_dataset_gnn_CMS.npz`: `jet_features (21209, 13, 13)`, `jet_labels (21209, 13, 7)`, `constituent_features (21209, 13, 40, 10)`
- `ttbar_dataset_gnn_CMS_CantReconstruct.npz`: `jet_features (41053, 16, 13)`, `constituent_features (41053, 16, 40, 10)`, 无 `jet_labels`

主要计数：总事件 `20000000`，通过 HLT-like `4214227`，通过 offline 6-jet `1133039`，通过 >=2 b-tag `655702`，通过 kinfit `62262`，fully matched `21209`。

### practice

输入 ROOT：

```text
Data_ttbar/R03Series_ReDelphes/ttbar_prod_*_delphes_R03.root
Data_ttbar/R03Series_ReDelphes/ttbar_prod_R03_*_delphes_R03.root
```

并行入口：

```text
Code/ttbar/cms_preselection/data_loader_CMS_for_GNN_parallel.py
```

默认输出：

```text
Data_ttbar/ttbar_cms_preselection/jet13dimWithConstitute/ttbar_dataset_gnn_CMS.npz
Data_ttbar/ttbar_cms_preselection/jet13dimWithConstitute/ttbar_dataset_gnn_CMS_CantReconstruct.npz
```

示例运行方式：

```bash
cd /home/pengch-pku/project/EntanglementAI
python3 Code/ttbar/cms_preselection/data_loader_CMS_for_GNN_parallel.py \
  --input Data_ttbar/R03Series_ReDelphes/*_delphes_R03.root
```

临时 shard 默认保存在：

```text
Data_ttbar/ttbar_cms_preselection/tmp_parallel_gnn_cms/
```

QCD CMS preselection 是另一条背景样本 pipeline，目前保留在 `Datas/`，不要和本文件描述的 ttbar-CMS pipeline 混在一起。
