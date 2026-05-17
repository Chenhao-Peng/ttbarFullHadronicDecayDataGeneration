# ttbar preselection pipeline

本文件只记录当前整理的 ttbar 核心 preselection 数据，不包含 CMS-style ttbar 数据，也不包含 QCD multijet 背景数据。

相关代码位置：

- `Code/ttbar/preselection/data_loader_13_parallel.py`
- `Code/ttbar/preselection/data_loader_for_GNN_parallel.py`
- `Code/ttbar/preselection/merge_gnn_tmp.py`
- `Code/ttbar/preselection/utils/`

相关数据位置：

- `Data_ttbar/ttbar_preselection/jet13dimNoConstitute/`
- `Data_ttbar/ttbar_preselection/jet3dimWithConstitute/`
- `Data_ttbar/ttbar_preselection/jet13dimWithConstitute/`

### jet-matching

输入使用 `Data_ttbar/R03Series_ReDelphes/*.root` 中重新 Delphes 得到的 R=0.3 ROOT 文件。处理时从 Delphes tree 读取 EFlowTrack、EFlowPhoton、EFlowNeutralHadron，以及可用时的 EFlowMuon，构造成 PF candidates。

PF candidates 使用 anti-kt 重新聚类成 jet，当前核心配置是 `jet_R = 0.3`。由于重新聚类的 jet 本身没有 Delphes `Jet.BTag`，所以通过 `utils/bTag_utils.py` 将 reclustered jets 和 Delphes `Jet` 做 greedy DeltaR matching，再把 Delphes b-tag 信息传播到 reclustered jets。

truth matching 使用 ttbar fully-hadronic 的 6 个 parton 标签：`b1, b2, up1, up2, down1, down2`，其他 jet 标为 `others`。只有 6 个 parton 都能和 jet 匹配成功的事件进入 fully matched 数据；不能完整匹配但已经通过 preselection 的事件进入 `CantReconstruct` 数据。

### preselectionRules

核心 preselection 来自 `SelectionConfig`：

- jet pT 下限：`min_jet_pt = 30.0`
- jet eta 范围：`abs(eta) < 2.4`
- 至少 6 个高 pT jet：`pt > 40.0` 的 jet 数量不少于 6
- HT 要求：preselected jets 的 `HT > 450.0`
- b-tag 要求：至少一个传播后的 b-tag 分数大于 `0.5`
- truth matching 半径：`parton_match_dr = 0.3`
- b-tag 传播匹配半径：`btag_match_dr = 0.25`

当前 jet 特征的 13 维为：`pt, eta, phi, pt_over_ht, btag_score, ptd, s1, s2, frac_charged_had, frac_photon, frac_neutral_had, frac_electron, frac_muon`。

GNN constituent 特征的 10 维为：`delta_eta, delta_phi, pt, energy, charge, is_electron, is_muon, is_photon, is_charged_hadron, is_neutral_hadron`。



### practice

实际操作以 `Data_ttbar/R03Series_ReDelphes/` 中的 20 个 R=0.3 ROOT 文件为输入。这些 ROOT 文件来自两批 ttbar 生成样本的重新 Delphes：`ttbar_prod_i` 和 `ttbar_prod_R03_i`。

第一条输出线是 jet-only 13 维数据：运行 `Code/ttbar/preselection/data_loader_13_parallel.py`，得到 `R03_FromOldSet.pkl` 和 `R03_FromOldSet_CantReconstruct.pkl`，目前整理在 `Data_ttbar/ttbar_preselection/jet13dimNoConstitute/`。

第二条输出线是 GNN 数据的旧成品：`R03_FromF-OldSet_GNN.npz` 和 `R03_FromF-OldSet_GNN_CantReconstruct.npz`，目前整理在 `Data_ttbar/ttbar_preselection/jet3dimWithConstitute/`。这两个文件的 `jet_features` shape 分别是 `(157950, 17, 3)` 和 `(1095676, 17, 3)`，因此 jet feature 确认为 3 维；同时带有 `constituent_features (..., 40, 10)`。当前整理后的 `Code/ttbar/preselection/` 中没有保留这一版 3 维 GNN 产物的明确生成脚本，不能再把当前 `data_loader_for_GNN_parallel.py` 说成 3 维版本。

第三条输出线是当前保留代码可复现的 GNN 13 维版本：运行 `Code/ttbar/preselection/data_loader_for_GNN_parallel.py`，或如果生成失败先保留临时 shard 后用 `merge_gnn_tmp.py` 手动合并，得到 `R03_FromF-OldSet_GNN_13dim.npz` 和 `R03_FromF-OldSet_GNN_13dim_CantReconstruct.npz`，目前整理在 `Data_ttbar/ttbar_preselection/jet13dimWithConstitute/`。这两个文件的 `jet_features` shape 分别是 `(157950, 17, 13)` 和 `(1095676, 17, 13)`；constituent feature 仍是 `(..., 40, 10)`。

最核心的代码是上一段 import 的代码 `data_loader_forGNN.py` ，实现了对root 数据对处理

之前在做解链的时候递归深度不够深，导致通过 preselection 的只有 13% 解链成功，在提高递归深度之后，应该有 20% 解链成功。 



当前没有看到保留下来的代码把 `jet13dimNoConstitute` 和 `jet3dimWithConstitute` 两套成品文件再自动合成为 `ttbar_dataset_gnn_CMS.npz`。CMS-style ttbar 数据应视为另一条 pipeline，本轮先不整理。若之后需要统一训练输入，应该单独写明合并脚本和输入输出规则。
