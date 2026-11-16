# Enveda_CASMI_2026

[Enveda CASMI 2026 Kaggle 比赛](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)的质谱数据处理项目。目前主要处理 `enveda-180` 和 `pluskal_ms2`，通过两个 Notebook 完成数据清洗、结构规范化、分子指纹生成，以及训练集和本地测试集的准备。

**运行准备**

将比赛的 `train.parquet` 放入项目的 `Data` 目录，在 VS Code 中选择项目 Python 环境作为 Notebook 内核。主要依赖可以在 Notebook 中安装：

```python
%pip install pandas numpy matplotlib pyarrow tqdm ipykernel "rdkit==2026.3.3"
```

`canonicalize_smiles()` 要求 `rdBase.rdkitVersion` 为 `2026.03.3`，对应上述 RDKit 安装版本。两个 Notebook 均位于 `Scripts` 目录；运行时工作目录也应为该目录，才能正确执行 `import tools` 和 `../Data/...` 相对路径。

多数保存单元格使用运行当天的日期，但部分读取路径及分组结果的保存路径仍固定为 `20261116`。运行前先将这些路径统一到同一批次目录，避免读取其他批次的数据。

**两个 Notebook 的运行顺序**

| 顺序 | Notebook | 主要工作 |
| --- | --- | --- |
| 1 | `data_cleaning.ipynb` | 读取比赛训练数据，筛选两个来源，清洗谱图并保存日志；按结构和 adduct 汇总谱图索引与前体 m/z 分布。 |
| 2 | `cleaned_to_trainingtest_sets.ipynb` | 读取清洗结果，依次规范化 SMILES、生成指纹、将标签回填到谱图表，最后按结构划分训练集和本地测试集。 |

第一个 Notebook 的前 5 个单元格是主要处理流程，后续为数据探索。探索部分有再次对已分组表调用分组函数的单元格，应按需调整后运行：该函数需要逐谱数据，不能接收 `precursor_mz` 已变成列表的汇总表。

第二个 Notebook 保存各阶段的中间结果，便于分阶段读取和继续处理。其中 `df_issues` 会显示在 Notebook 中，但目前没有单独保存到文件。本地测试集来自训练数据的结构划分，与比赛提供的 `test.parquet` 不同。

**`tools` 函数说明**

所有下列函数均已通过包入口导出，可使用 `import tools` 后调用 `tools.函数名(...)`。函数返回处理结果；文件保存由 Notebook 完成。

数据处理函数位于 `tools.cleaning`：

| 函数 | 用途与主要返回值 |
| --- | --- |
| `clean_enveda_pluskal_data(df_spectra, ...)` | 根据 `ingest_lib` 区分来源，过滤谱图和碎片峰。返回 `(df_cleaned, info_list)`，分别为清洗表和日志列表；更新 `num_peaks`，保留原始索引。 |
| `group_spectra_by_structure(df_spectra)` | 按原始 `inchikey14 + adduct` 分组，返回结构键、adduct、去重升序的 `precursor_mz` 列表、`spectrum_indices`、`num_spectra` 和 `precursor_mz_range_ppm`。只汇总元数据，不合并峰数组。 |
| `canonicalize_smiles(df_spectra)` | 按原始 `normalized_smiles` 分组，保留 `indices`，枚举并选择规范互变异构体，再移除立体化学信息。返回规范 SMILES、`canonicalized_inchikey14`、处理状态及错误信息。不同原始写法即使得到相同规范结构，仍各保留一行。 |
| `build_structure_fingerprints(df_index)` | 为规范 SMILES 生成 Morgan 指纹，仅当结构键和完整指纹都相同时合并记录。返回 `(df_fingerprints, df_issues)`；成功表包含指纹、结构键、去重 SMILES 列表和关联谱图索引。 |
| `merge_fingerprints(df_clean, df_fingerprint)` | 根据标签表中的 `indices` 将指纹及结构标签回填到逐谱数据。返回新表，保留原始行序和索引；未匹配的标签为空，已有同名标签列会被替换。 |
| `split_by_structure(df_merge, test_size=0.05)` | 按 `canonicalized_inchikey14` 划分，返回 `(df_train, df_test, df_split)`。同结构的不同来源、adduct 和碰撞能谱图归入同一集合；划分表记录每个结构属于 `train` 还是 `test`。 |

主要规则：

- **清洗阈值**：仅对 Enveda 要求原始基峰强度至少为 `1000`；Pluskal 跳过该项。两个来源均保留归一化强度至少为 `0.001`、m/z 不超过 `precursor_mz + 2` 的峰，并要求至少剩余 `5` 个峰。各阈值设为 `None` 可关闭对应过滤；过滤后不重新归一化强度。
- **分组 ppm**：`(最大 m/z - 最小 m/z) / ((最大 m/z + 最小 m/z) / 2) × 10⁶`，表示组内跨度，不是相对于理论质量的误差。去重后的 m/z 列表与谱图索引列表不保证一一对应。
- **规范化状态**：`ok` 表示成功，`failed` 表示输入或处理失败，`needs_review` 表示互变异构枚举未完成。后两者不输出正式规范结构。
- **指纹配置**：Morgan、`radius=2`、`2048` 位、`includeChirality=False`、`countSimulation=False`，返回一维 `uint8` 二进制数组。输入若有 `status` 列，只处理 `ok` 行；其他状态不会进入本阶段的 `df_issues`。
- **标签回填**：谱图表索引必须唯一，每个索引在标签映射中最多出现一次；支持完整的 MultiIndex 标签。空索引列表被忽略。
- **结构划分**：固定随机种子 `42`，先排序结构键再抽样。`test_size` 是结构比例，测试结构数向上取整，因此谱图比例可能不同。缺少结构键或指纹的行被排除；至少需要两个可用结构，并为训练集保留至少一个结构。此处只检查标签单元格是否缺失，不校验指纹内容。

绘图和基础匹配函数位于 `tools.plotting` 与 `tools.spectral_matcher`：

| 函数 | 用途与主要返回值 |
| --- | --- |
| `plot_mass_spectrum(ms2_mzs, ms2_normalized_intensities, ...)` | 绘制竖线质谱图，返回 `(fig, ax)`。输入为配对的一维数组，强度范围为 `[0, 1]`；不筛峰或归一化，可用 `plt.show()` 显示。 |
| `select_spaced_peaks(ms2_mzs, ms2_normalized_intensities, ...)` | 按强度贪心选择峰，返回所选 m/z 和强度数组。默认最多 `20` 个峰，邻近排除半径为 `3` m/z，剩余候选的强度阈值为 `0.02`。 |
| `count_matched_peaks(query_mzs, reference_mzs, ...)` | 返回 `(匹配查询峰数, 查询峰总数)`。默认绝对 m/z 容差为 `0.5`；不使用强度，一个参考峰可以匹配多个查询峰。 |
| `search_enveda_spectra(...)` | 按相同 adduct 和严格小于 `1` 的前体 m/z 差筛选参考谱，使用上述默认选峰与匹配参数，返回按 `match_count` 降序排列的候选表，同时包含 `total_count`。 |

基础匹配采用 m/z 绝对差，不是 ppm 容差。`search_enveda_spectra()` 的 `base_peak_intensity` 和 `collision_energy_ev` 参数目前不参与筛选或评分。

**主要调用流程**

以下代码在 `Scripts` 工作目录中运行。结构/adduct 分组用于汇总检查；规范化和指纹生成继续使用逐谱清洗表。

```python
import pandas as pd
import tools

df = pd.read_parquet("../Data/train.parquet")
source = df.loc[df["ingest_lib"].isin(["enveda-180", "pluskal_ms2"])]

df_cleaned, info_list = tools.clean_enveda_pluskal_data(source)
df_grouped = tools.group_spectra_by_structure(df_cleaned)

df_canonicalized = tools.canonicalize_smiles(df_cleaned)
df_fingerprints, df_issues = tools.build_structure_fingerprints(df_canonicalized)
df_merged = tools.merge_fingerprints(df_cleaned, df_fingerprints)
df_train, df_test, df_split = tools.split_by_structure(df_merged, test_size=0.05)
```

**Notebook 保存的文件**

```text
Data/cleaned/YYYYMMDD/
├── enveda_pluskal_cleaned.parquet         # 清洗后的逐谱数据
├── enveda_pluskal_cleaned_log.txt         # 清洗日志
├── enveda_pluskal_grouped.parquet         # 原始结构与 adduct 的汇总
├── enveda_pluskal_canonicalized.parquet   # 规范结构与状态报告
├── enveda_pluskal_fingerprints.parquet    # 结构指纹及关联谱图索引
├── enveda_pluskal_merged.parquet          # 回填结构标签后的逐谱数据
└── training/
    ├── enveda_pluskal_train.parquet      # 本地训练集
    ├── enveda_pluskal_test.parquet       # 本地测试集
    └── enveda_pluskal_split.parquet      # 结构划分映射
```

这些 Parquet 保存时包含索引。后续标签关联依赖原始索引，处理中应保持一致。`Data`、`.venv` 和本地 `tests` 目录已在 `.gitignore` 中排除。
