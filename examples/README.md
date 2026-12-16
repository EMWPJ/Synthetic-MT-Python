# Test recipes · 测试示例

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Installation / 安装](../INSTALL.md)

Run from the repository root after installing the package. The two [MTA](mta.XMLSITE) and [MTB](mtb.XMLSITE) files are synthetic input models. Keep them unchanged to reproduce the examples.

请从仓库根目录运行。MTA 和 MTB 是随附的两个合成测点模型。复现实验时请保留原始输入文件，使用新的输出目录。

## 1. Check the two acquisition modes · 检查两种采集模式

```sh
python -m synthts -model examples/mta.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/mt
python -m synthts -model examples/mtb.XMLSITE -mode AMT -source lines -dur 120 -seed 42 -out runs/amt
```

| Summary field / 摘要字段 | MT | AMT |
| --- | --- | --- |
| `sites` | `["MTA"]` | `["MTB"]` |
| `schemas` (any order / 不限顺序) | TS3, TS4, TS5 | TS2, TS3, TS4 |
| `calibration_routing` | `acquisition_sample_rate` | `legacy_anchor_frequency` |
| `n_files` | 5 | 5 |

Read the last line beginning with `SYNTHTS_SUMMARY ` and parse the remaining text as JSON. The two examples deliberately use different stations, durations and source types. To compare engines, keep all other parameters fixed and use separate directories.

取最后一行以 `SYNTHTS_SUMMARY ` 开头的输出，将后面的文本按 JSON 解析。两个例子使用了不同的测点、时长和激励源。如需比较引擎，请固定其余参数并分别输出到新目录。

## 2. Generate a coherent pair · 双站同源合成

```sh
python -m synthts -model examples/mta.XMLSITE examples/mtb.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/pair
```

Pass both models in one command to share the excitation. Expect **10 files** in `runs/pair`, five per station. Check the station names and calibration route in the summary before comparing the records.

同一条命令同时传入两个模型，两个测点将共享激励源。`runs/pair` 应有 **10 个文件**，每站 5 个。对比时序前，先核对摘要中的测点名称和标定方式。

## 3. Inspect the response · 查看响应质量

```sh
python -m synthts -qc runs/pair
```

Open `runs/pair/qc_summary.json` and inspect the `XY` and `YX` metrics for both stations. With Matplotlib installed, look for `qc_MTA.png` and `qc_MTB.png`. QC reports diagnostics. A successful exit means the report was generated. It does not impose an accuracy threshold.

打开 `runs/pair/qc_summary.json`，查看两站的 `XY` 与 `YX` 指标。安装 Matplotlib 后还会生成 `qc_MTA.png` 和 `qc_MTB.png`。命令成功表示报告已生成，误差是否可接受需要结合记录时长、可用窗口和实验目的判断。

## 4. Repeat the checks · 重复验证

```sh
python -m pytest -q tests/test_examples.py
```

The tests use temporary directories. They verify that all three guides agree, check the output files and parse the summaries. The full suite also checks repeatability with a fixed seed in the same environment.

测试在临时目录运行，核对三份文档中的示例命令、输出文件和摘要。完整测试还会在同一环境下核对固定种子的可复现性。
