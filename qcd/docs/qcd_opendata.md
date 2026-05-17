# QCD Open Data

本文件记录 `opendata_qcd` 目录。它和 MG5/Pythia8 生成的 `QCD_HTbins` 不是同一条 pipeline。

相关代码：

- `Code/qcd/open_data/download_opendata_https.py`
- `Code/qcd/open_data/download_opendata_https_parallel.py`

相关数据：

- `Data_QCD/opendata_qcd/`

### content

当前 open data 目录按 HT bin 分组：

```text
Data_QCD/opendata_qcd/HT300_500/
Data_QCD/opendata_qcd/HT500_700/
Data_QCD/opendata_qcd/HT700_1000/
```

每个目录中是从 CERN Open Data 下载的 ROOT 文件，并保留 `files_<recid>.txt` 下载列表。

### download

下载脚本通过 `cernopendata_client` 获取 record 文件列表，再用 HTTPS 下载 ROOT 文件。并行脚本支持断点续传、限制文件数和限制每个文件大小。

示例：

```bash
python3 Code/qcd/open_data/download_opendata_https_parallel.py   --recid 63121   --out Data_QCD/opendata_qcd/HT300_500   --workers 6
```

### note

这些 ROOT 是外部 Open Data 样本，不是 `Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes/` 的 MG5+Delphes 输出。后续如果要用于训练或比较，应单独写处理脚本和数据格式说明，不要和当前 MG5 QCD preselection 成品混为一条线。
