# QCD generation pipeline

本文件记录 MG5/Pythia8 生成的 QCD HT-binned multijet 样本，以及后续 R=0.3 Delphes 处理。CERN Open Data QCD 样本另见 `qcd_opendata.md`。

相关代码：

- `Code/qcd/generation/generate_qcd_multijet_htbins_hepmc.sh`
- `Code/qcd/generation/redelphes_QCD_HTbins_R03.sh`
- `Code/qcd/generation/run_qcd_1e8_R03.sh`
- `Code/qcd/generation/qcd_multijet_cards/`

### generation

`generate_qcd_multijet_htbins_hepmc.sh` 使用 MG5 生成 QCD multijet HT-binned 样本。默认 HT bins 为：

```text
200-300, 300-500, 500-700, 700-1000, 1000-1500, 1500-2000, 2000-Inf
```

默认输出目录：

```text
Data_QCD/qcd_generation/QCD_HTbins/
```

每个 bin 是一个 MG5 process directory，例如：

```text
QCD_HTbin_200_300/
QCD_HTbin_300_500/
...
QCD_HTbin_2000_Inf/
```

当前已有每个 HT bin 的 `run_01` HepMC：

```text
Data_QCD/qcd_generation/QCD_HTbins/QCD_HTbin_*/Events/run_01/*pythia8_events.hepmc.gz
```

### redelphes

`redelphes_QCD_HTbins_R03.sh` 从上述 HepMC 文件重新运行 Delphes，并把 Delphes CMS card 中 `GenJetFinder` 和 `FastJetFinder` 的 `ParameterR` 改成 `0.3`。

默认输入：

```text
Data_QCD/qcd_generation/QCD_HTbins/
```

默认输出：

```text
Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/
```

当前 R=0.3 ROOT 文件为 7 个，每个 HT bin 一个：

```text
QCD_HTbin_200_300_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_300_500_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_500_700_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_700_1000_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_1000_1500_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_1500_2000_run_01_pythia8_events_delphes_R03.root
QCD_HTbin_2000_Inf_run_01_pythia8_events_delphes_R03.root
```

### largeScaleDriver

`run_qcd_1e8_R03.sh` 是扩展生产的 driver，用于把每个 HT bin 拆成多个 group 和多个 run，目标是更大统计量。默认工作区：

```text
Data_QCD/qcd_generation/Prod_QCD_1e8_R03/
```

该 driver 仍然调用 `generate_qcd_multijet_htbins_hepmc.sh` 和 `redelphes_QCD_HTbins_R03.sh`，只是通过环境变量覆盖输出位置、run 数和并行度。
