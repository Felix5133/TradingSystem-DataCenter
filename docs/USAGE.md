# TradingSystem-DataCenter · 离线运行

本项目使用已授权的沪深历史档案检查数据可用性与版本证据，不提供行情下载、账户访问或策略执行功能。公开检出可直接运行合成演练和离线单元测试。查看 [D1.1 规格](SPEC/D1.md) 和[脱敏验收汇总](ACCEPTANCE.md)。

## 环境和公开自检

使用 Windows x64 CPython 3.10.4 和受信任的本地 wheel 目录。依赖版本详见 [requirements.lock](../requirements.lock)。PowerShell 在项目根目录执行下列命令，WHEELHOUSE 指向已核准的本地包目录。

```powershell
py -3.10 -m venv .venv
$py = './.venv/Scripts/python.exe'
& $py -m pip --isolated --disable-pip-version-check install --no-index --no-cache-dir --only-binary=:all: --require-hashes --find-links $env:WHEELHOUSE -r requirements.lock
& $py -m pip --disable-pip-version-check check
& $py -B -W error -m unittest discover -s tests -v
& $py -B -m datacenter synthetic
```

正常退出码为 0。命令失败返回 2，错误类型与执行时刻写入标准错误，不回显本地路径、响应或原始行情。成功摘要和确定性 digest 写标准输出，运行时钟不参与摘要。合成演练不代表真实历史质量。

锁文件列出 7 个指定 wheel 的文件名、版本和 SHA256。请在全新虚拟环境中使用上述离线命令，已安装包可能被 pip 视作已满足，无法借此验证原始安装包。公开仓库未分发 wheel。准备离线介质时可在获准联网的包准备机使用下列命令，仅下载 Python 依赖。

```powershell
& $py -m pip --isolated --disable-pip-version-check download --no-cache-dir --only-binary=:all: --require-hashes --index-url https://pypi.org/simple -d $env:WHEELHOUSE -r requirements.lock
```

## 内存投影

使用原始批次并保留其治理字段。下例只用公开合成输入。

```python
from datacenter.model import Window, projection
from datacenter.replay import synthetic_batch

window = Window(mode="SYNTHETIC")
batch = synthetic_batch("dividends")
view = projection("dividends", batch, window)
assert view.attrs["delivery"] is False
```

本机历史模式使用 `read(kind, window)` 返回的 Batch。不要预先选列、复制批次、手填模式或将统计用的 asof 结果重新包装为已核投影输入。原始时点或事件证据不足时保留失败，不能以补零或改标志代替复核。

## 本机档案复核

以下命令需要本机既有的可信基线，不能在空白检出中直接回放。私有输入不随库发布。缺档、摘要不符或窗口非法时停止，无联网回退。

```powershell
& $py -B -m datacenter summary calendar --start 2024-01-01 --end 2024-12-31
& $py -B -m datacenter summary dividends --start 2023-04-01 --end 2023-04-30
& $py -B -m datacenter governance
& $py -B -W error -m tools.check_adapters -v
& $py -B -m datacenter audit > .local/audit-1.json
& $py -B -m datacenter audit > .local/audit-2.json
& $py -B -W error tools/verify_history.py
```

上述重定向示例适用于新的复核副本及 PowerShell 7.4 以上，保留原始 UTF-8 字节。不要覆盖已有证据。独立复核工具比较两次结果，并通过另一路读取算法重算重要统计。命令 summary 支持的种类见 [D1 规格](SPEC/D1.md)。Python API 的 bars 每次读一年以内，CLI 可跨年并逐年统计。

- .local/sources.json 为预先核准的本机配置。data 与 panel 为已见档案绝对根路径。checksums 按 data/ 或 panel/ 加相对文件名索引 SHA256。直接核准的输入为历史清单、基准、三份历史 ETF 缓存、执行面板及市值核对表。其余文件由固定清单继续验证。具体路径与清单分派见 [archive.py](../datacenter/archive.py)。禁止从未知输入自动信任首份摘要。
- .local/governance.json 单独绑定冻结项目根目录 frozen、三套历史项目根目录 roots、公开锁 lock、登记表摘要 inventory 及已审增量 delta。每批只核协议、终态和目录集合，不读取新增实验结果。发现未审增量只报告数量，holdout_allowed 永远为 false。
- 本机配置、运行日志和完整摘要必须保留在 Git 外。报告中的统计仅适用于本次固定档案。复现历史异常与证明数据可交付是不同的验收事项。
