# QCD preselection pipeline

本文件记录 QCD/background 的普通 preselection-only GNN 数据，不包含 CMS-style preselection，也不包含 CERN Open Data。

相关代码：

- `Code/qcd/preselection/data_loader_forGNN_preselection.py`
- frozen utils: `Code/qcd/utils/`

相关数据：

- `Data_QCD/qcd_preselection/jet13dimWithConstitute/qcd_dataset_gnn_preselection.pkl`


QCD 数据的的解链方式和 ttbar 数据的解链方式是一样的，所以这里只做简单介绍，

### preselectionRules

输入是 QCD R=0.3 Delphes ROOT：

```text
Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/*.root
```

脚本复用 ttbar GNN 特征构造逻辑：从 EFlowTrack、EFlowPhoton、EFlowNeutralHadron，以及可用时的 EFlowMuon 构造 PF candidates，重新聚类 jet，并通过 Delphes `Jet.BTag` 传播 b-tag 信息。

普通 preselection 使用 `SelectionConfig` 中的规则：

- jet pT 下限：`min_jet_pt = 30.0`
- jet eta 范围：`abs(eta) < 2.4`
- 至少 6 个高 pT jet：`pt > 40.0` 的 jet 数量不少于 6
- HT 要求：preselected jets 的 `HT > 450.0`
- b-tag 要求：至少一个传播后的 b-tag 分数大于 `0.5`

这是 background/preselection-only 数据，没有 ttbar truth matching。`jet_labels` 全部设为 `others`。

### dataFormat

当前成品：

```text
qcd_dataset_gnn_preselection.pkl
```

结构：

- `jet_features`: `(44455, 17, 13)`
- `jet_labels`: `(44455, 17, 7)`, 全部为 `others`
- `constituent_features`: `(44455, 17, 40, 10)`
- `metadata`: 包含 feature names、selection 和 counters

主要计数：总事件 `615887`，通过普通 preselection `44455`。

### practice

示例运行：

```bash
cd /home/pengch-pku/project/EntanglementAI
python3 Code/qcd/preselection/data_loader_forGNN_preselection.py   --input Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/*.root
```

默认输出到：

```text
Data_QCD/qcd_preselection/jet13dimWithConstitute/qcd_dataset_gnn_preselection.pkl
```
