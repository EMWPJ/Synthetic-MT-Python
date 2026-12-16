# SynthTS v2.0.2

[English](README.md) · **简体中文** · [安装指南](INSTALL.md) · [测试示例](examples/README.md)

SynthTS 根据 XMLSITE 正演模型生成 **Phoenix 格式的大地电磁（MT）和音频大地电磁（AMT）时间序列**。你可以用随附测点测试时序文件读取程序，对照已知模型检查阻抗估计结果，也可以让两个测点共享同一激励源，生成双站数据。

合成只需要 Python 和 NumPy，MT、AMT 的标定模板均已内置。安装包名为 `smtts`，命令和 Python 模块名均为 `synthts`。

## 首次运行

克隆仓库后，在仓库根目录打开终端。建议使用 **Python 3.10 或更高版本**，并创建独立虚拟环境。[安装指南](INSTALL.md) 提供 Windows、macOS 和 Linux 的完整命令，也说明了如何只安装合成功能。

```sh
python -m pip install ".[dev]"
python -m synthts -selftest
```

看到 **`SELFTEST PASS`** 即表示自检通过。程序分别用两种引擎生成已知模型的时序，再回算 1 Hz 处的视电阻率。最后一行以 `SYNTHTS_SUMMARY ` 开头，后接 JSON。自检通过时，`passed` 为 `true`。

## 生成第一组数据

以下命令都从仓库根目录运行。每次运行请使用新的输出目录。`-dur` 的单位是秒，表示合成记录的时长。

### MT · 连续谱噪声源

```sh
python -m synthts -model examples/mta.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/mt
```

### AMT · 离散线谱源

```sh
python -m synthts -model examples/mtb.XMLSITE -mode AMT -source lines -dur 120 -seed 42 -out runs/amt
```

| 输出目录 | 测点参数表 | 时间序列 | 频率加密后的模型 |
| --- | --- | --- | --- |
| `runs/mt` | `MTA.TBL` | `MTA.TS3`、`MTA.TS4`、`MTA.TS5` | `MTA_dense.XMLSITE` |
| `runs/amt` | `MTB.TBL` | `MTB.TS2`、`MTB.TS3`、`MTB.TS4` | `MTB_dense.XMLSITE` |

每个示例生成五个文件。短记录适合检查安装和读写流程。评估低频阻抗时，请增加 `-dur` 并检查可用窗口数。下一步可以试跑[双站同源合成与质量检查](examples/README.md)。

## 选择合成源

| 选项 | 适用场景 | 摘要中的标定方式 |
| --- | --- | --- |
| `-source noise`（默认） | 能量随时间变化的连续谱记录 | `acquisition_sample_rate` |
| `-source lines` | 在指定频率网格上做可控的线谱试验 | `legacy_anchor_frequency` |

`-mode` 决定采集频段，`-source` 决定激励源。噪声引擎按每档记录的实际采样率选择标定响应。与历史实验对比时，请核对摘要中的 `calibration_routing`。用实测 EDI 回放时，合成数据已经包含原测点响应，不能用来独立验证同一批实测数据的处理结果。

**v2.0.2** · 更新文档和命令行示例，默认模板采用合成站名。波形和仪器标定数据保持不变。

**v2.0.1** · 滤波器组在计算对数时跳过零频点，保留其零权重。正频率响应保持不变。运行 `python -W error::RuntimeWarning -m synthts -selftest` 可将数值警告视为错误，严格检查两个引擎。

## 运行测试

```sh
python -m pytest -q
```

测试覆盖两种采集模式、固定种子复现、错误处理、响应格式、质量检查及文档中的命令。可用 `python -m synthts -info` 查看频段信息，用 `python -m synthts -h` 查看全部参数。

反馈问题时，请提供 `git rev-parse HEAD` 输出的提交号、Python 和 NumPy 版本、完整命令与末行摘要。摘要可能包含本机路径，公开前请隐去个人目录信息，尽量使用随附模型复现。

## 引用与许可

Wang P., Chen X. 和 Zhang Y.（2023）。[Synthesizing magnetotelluric time series based on forward modeling](https://doi.org/10.3389/feart.2023.1086749)。*Frontiers in Earth Science*, 11, 1086749。

[软件引用信息](CITATION.cff) · [GNU GPL v3 许可证](LICENSE)
