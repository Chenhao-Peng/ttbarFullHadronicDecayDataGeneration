# QCD CMS preselection pipeline

本文件记录 QCD/background 的 CMS-style preselection-only GNN 数据。它不是 ttbar-CMS 数据，也不做 ttbar truth matching。

相关代码：

- `Code/qcd/cms_preselection/data_loader_CMS_forGNN_preselection.py`
- `Code/qcd/cms_preselection/data_loader_CMS_forGNN_preselection_parallel.py`
- frozen utils: `Code/qcd/utils/`

相关数据：

- `Data_QCD/qcd_cms_preselection/jet13dimWithConstitute/qcd_dataset_gnn_cms_preselection.pkl`

### cmsSelectionRules

输入是 QCD R=0.3 Delphes ROOT：

```text
Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/*.root
```

CMS-style selection 规则来自 `CMSSelectionConfig`：

- HLT-like multijet：前 4 个 jet `pt > 50`，第 5 个 jet `pt > 40`；或者再要求第 6 个 jet `pt > 30`
- HLT eta：`abs(eta) < 3.0`
- offline 6-jet：`abs(eta) < 2.4`
- offline pT：前 4 个 jet `pt > 60`，第 5 个 `pt > 50`，第 6 个 `pt > 40`
- b-tag：至少 2 个传播后的 b-tagged jets
- kinematic fit：能量尺度拟合，约束两个 W 质量到 `mw = 80.4`，并要求 `P(chi2) > 0.09`

该数据仍然是 background/preselection-only 数据，没有 ttbar truth matching。`jet_labels` 全部设为 `others`。

### dataFormat

当前成品：

```text
qcd_dataset_gnn_cms_preselection.pkl
```

结构：

- `jet_features`: `(194, 11, 13)`
- `jet_labels`: `(194, 11, 7)`, 全部为 `others`
- `constituent_features`: `(194, 11, 40, 10)`
- `metadata`: 包含 feature names、CMS selection 和 counters

主要计数：总事件 `615887`，通过 HLT-like `231279`，通过 offline 6-jet `104179`，通过 >=2 b-tag `13951`，通过 kinfit/current CMS preselection `194`。

### practice

并行入口：

```text
Code/qcd/cms_preselection/data_loader_CMS_forGNN_preselection_parallel.py
```

示例运行：

```bash
cd /home/pengch-pku/project/EntanglementAI
python3 Code/qcd/cms_preselection/data_loader_CMS_forGNN_preselection_parallel.py   --input Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/*.root
```

默认输出到：

```text
Data_QCD/qcd_cms_preselection/jet13dimWithConstitute/qcd_dataset_gnn_cms_preselection.pkl
```

临时 shard 默认保存在：

```text
Data_QCD/qcd_cms_preselection/tmp_parallel_gnn_cms_preselection/
```
