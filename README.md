# Enveda_CASMI_2026

[Enveda CASMI 2026 Kaggle 比赛](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)的实验项目，用于质谱数据探索、清洗、结构分组、绘图和基础谱图匹配。目前主要处理 `enveda-180` 和 `pluskal_ms2` 两个来源的数据。

主要文件：

- `Scripts/data_cleaning.ipynb`：数据清洗、分组与保存的主要入口。
- `Scripts/tools/cleaning.py`：数据清洗与按结构、adduct 分组的函数。
- `Scripts/tools/plotting.py`：质谱图绘制。
- `Scripts/tools/spectral_matcher.py`：特征峰选择、匹配峰计数与谱库搜索。
- `Scripts/enveda-casmi.ipynb`、`Scripts/spectral_matcher.ipynb`：数据探索与匹配实验。

将比赛文件 `train.parquet`、`test.parquet` 和 `sample_submission.csv` 放入 `Data/`。数据和本地虚拟环境不纳入 Git 版本管理。

在 VS Code 中选择项目 `.venv` 作为 Notebook 内核。可在 Notebook 单元格中安装依赖：

```python
%pip install pandas numpy matplotlib pyarrow ipykernel
```

以下示例假设 Notebook 的工作目录为 `Scripts/`：

```python
import pandas as pd
import tools

df = pd.read_parquet("../Data/train.parquet")
df_cleaned, info_list = tools.clean_enveda_pluskal_data(
    df.loc[df["ingest_lib"].isin(["enveda-180", "pluskal_ms2"])]
)
df_grouped = tools.group_spectra_by_structure(df_cleaned)
print("\n".join(info_list))
display(df_grouped.head())
```

`clean_enveda_pluskal_data()` 的默认规则：仅对 `enveda-180` 要求原始基峰强度至少为 `1000`；`pluskal_ms2` 跳过基峰检查，允许该值为 `NaN`。两个来源均保留归一化强度至少为 `0.001`（0.1%）、m/z 不超过前体 m/z 加 `2` 的峰，并要求过滤后至少剩余 `5` 个峰。各阈值设为 `None` 可关闭对应过滤。函数返回清洗后的 DataFrame 和日志列表，保留原索引，不修改输入。

`group_spectra_by_structure()` 按 `inchikey14 + adduct` 分组，返回以下列：

```text
inchikey14 | adduct | precursor_mz | spectrum_indices | num_spectra | precursor_mz_range_ppm
```

其中 `precursor_mz` 为去重后升序排列的列表，`spectrum_indices` 为全部原始谱图索引，`num_spectra` 为该组谱图总数。ppm 列表示组内 m/z 相对跨度，计算式为 `(最大值 - 最小值) / ((最大值 + 最小值) / 2) × 10⁶`，只有一个不同的 m/z 时为 `0`。

结果保存至 `Data/cleaned/YYYYMMDD/`，包括清洗后的 Parquet、清洗日志和分组后的 Parquet。清洗单元格使用当天日期；分组及后续读取单元格中的日期路径需要在运行前检查。Notebook 中的探索单元格可按需运行。
