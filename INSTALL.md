# Install SynthTS · 安装 SynthTS

[English README](README.md) · [中文说明](README.zh-CN.md) · [Examples / 示例](examples/README.md)

Use Git and Python 3.10 or newer. The commands below install SynthTS from this checkout. NumPy is the runtime dependency. The `dev` extra installs pytest and Matplotlib for testing and figures.

准备 Git 和 Python 3.10 或更高版本。以下命令从本次克隆的源码安装。运行时依赖 NumPy，`dev` 选项额外安装 pytest 和 Matplotlib，用于测试和绘图。

## Install a release wheel · 安装发行包

For the command-line program, download `smtts-2.0.2-py3-none-any.whl` and `SHA256SUMS` from [v2.0.2](https://github.com/EMWPJ/Synthetic-MT-Python/releases/tag/v2.0.2). Check the SHA-256 digest, activate a clean environment as shown in step 2, and run these commands in the download directory.

只需运行命令行程序时，可从上述发布页下载 wheel 和校验清单。核对 SHA-256 后，按第 2 步创建并激活独立环境，在下载目录运行以下命令。

```sh
python -m pip install ./smtts-2.0.2-py3-none-any.whl
python -W error::RuntimeWarning -m synthts -selftest
```

For the example models and test suite, use the source archive or follow steps 1–4 below. 如需示例模型和完整测试，请下载源码包，或按以下步骤克隆并安装。

## 1. Clone · 克隆

```sh
git clone https://github.com/EMWPJ/Synthetic-MT-Python.git
cd Synthetic-MT-Python
git rev-parse HEAD
```

## 2. Create an environment · 创建虚拟环境

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, replace `python` below with `.\.venv\Scripts\python.exe`. If `py` is unavailable, create the environment with `python -m venv .venv`.

无法激活时，直接用 `.\.venv\Scripts\python.exe` 代替后续命令中的 `python`。如果系统没有 `py` 命令，改用 `python -m venv .venv` 创建虚拟环境。

**Linux / macOS**

```sh
python3 -m venv .venv
. .venv/bin/activate
```

## 3. Install and check · 安装与验证

Run the following commands from the cloned directory with the environment active. The installation may download dependencies. The included examples run offline after installation.

激活环境后，在克隆目录运行以下命令。安装时可能需要下载依赖，安装完成后可离线运行随附示例。

```sh
python --version
python -m pip install ".[dev]"
python -m synthts -selftest
python -m pytest -q
```

Expect `SELFTEST PASS` and zero failed tests. To install only the runtime use `python -m pip install .`. To work on the source locally, use `python -m pip install -e ".[dev]"` instead of the regular installation.

应看到 `SELFTEST PASS` 且测试无失败。只需合成时使用 `python -m pip install .`。若要修改源码并实时试跑，可用 `python -m pip install -e ".[dev]"` 进行可编辑安装。

## 4. Verify the installed package · 确认加载位置

Run this check in isolated mode so the repository directory cannot shadow a missing installation. It prints the package version, imported file and NumPy version.

隔离模式能避免当前目录中的源码掩盖安装问题。以下命令依次打印包版本、实际加载的文件和 NumPy 版本。

```sh
python -I -c "import synthts, numpy; print(synthts.__version__, synthts.__file__, numpy.__version__)"
python -I -m synthts -selftest
```

| Symptom / 现象 | Action / 处理 |
| --- | --- |
| `No module named synthts` | Check the interpreter with `python -m pip show smtts` and reinstall in the active environment. 用同一解释器检查安装位置并重装。 |
| `synthts` command unavailable / 找不到命令 | Run `python -m synthts` with the same arguments. 改用模块入口并保留原参数。 |
| Cannot find XMLSITE / 找不到模型 | Run examples from the repository root. Check filename case. 回到仓库根目录并检查文件名大小写。 |
| Output contains mixed station files / 输出混杂 | Select a new `-out` directory for each experiment. 各次实验使用不同的新目录。 |
| Garbled characters / 终端乱码 | Use a UTF-8 terminal and `python -X utf8 -m synthts -info`. 使用 UTF-8 终端及 Python 的 UTF-8 模式。 |

For CI or scripted use, record the commit, the final JSON line, and the environment from `python -m pip freeze`. 自检与合成命令均以进程退出码表示运行是否成功，批量运行时请同时保存提交号、末行 JSON 和依赖版本。
