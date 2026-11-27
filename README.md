# Enveda_CASMI_2026

质谱到 Morgan 指纹的处理与训练项目。当前流程覆盖 `enveda-180`、`pluskal_ms2`、`riken`、`gnps`、`massbank`、`mona`、`spectraverse`、`msdial` 八个来源，统一使用 `cleaning.py` 产生的逐谱 DataFrame，训练准备由独立的 `spectrum_preparation.py` 负责。

## 模块与数据格式

| 模块 | 职责 |
| --- | --- |
| `Scripts/tools/cleaning.py` | 八库谱图清洗、SMILES 规范化、打包指纹、额外过滤、结构划分和 COCONUT 候选结构处理。 |
| `Scripts/tools/spectrum_preparation.py` | DataFrame 训练准备、输入审计、标签统计和候选池构建。 |
| `Scripts/tools/spectrum_inputs.py` | 从训练 DataFrame 拟合特征配置、检查逐谱输入、解包当前 batch 标签、组批和全局结构抽样。 |
| `Scripts/tools/spectrum_fourier.py` | 对碎片 m/z、前体与碎片差值、前体 m/z 做 Fourier 编码。 |
| `Scripts/tools/spectrum_transformer.py` | 两个投影 MLP、384 维六层 Transformer、2048 位 logits 输出头。 |
| `Scripts/tools/spectrum_training.py` | BCE + 排序损失训练、按结构验证、按非平凡查询 MRR@25 选最佳权重、早停和自动保存。 |
| `Scripts/tools/spectrum_checkpoints.py` | 创建独立实验目录，原子写入模型状态、配置和表格。 |
| `Scripts/tools/spectrum_candidates.py`、`spectrum_ranking.py`、`spectrum_mass.py` | 质量候选检索、排序损失与名次计算、adduct/质量工具。 |
| `Scripts/tools/plotting.py` | 谱图绘图工具。旧 `spectral_matcher.py` 已在本地归档。 |
| `Scripts/tools/spectrum_similarity.py` | 独立的谱库检索：按已有分子质量筛选，以加权谱熵和平方根 cosine 比较谱图。 |

新表每行仍是一张谱图，主要列如下：

| 列 | 内容 |
| --- | --- |
| `ms2_mzs`、`ms2_normalized_intensities` | 长度一致的逐峰数组。 |
| `precursor_mz`、`adduct`、`ionization_mode`、`collision_energy_ev` | 测量条件；碰撞能为列表或缺失值。 |
| `canonicalize_smiles` | 单个规范化 SMILES 字符串。 |
| `canonicalize_inchikey14` | 单个 14 位结构键；注意这里没有 `canonicalized` 的 `d`。 |
| `canonicalize_exact_mass` | 规范化步骤已经计算的分子精确质量。 |
| `fingerprint` | Morgan 2048 位，按 `bitorder='big'` 打包成一个长度为 256 的 `bytes`。 |

指纹参数固定为 radius=2、fpSize=2048、不使用手性、不使用 count simulation。准备和训练不接受旧版每行 2048 元素的指纹数组。只有当前 batch 的标签才解包为 `[B, 2048]` 的 float32 tensor；表和标签缓存保持打包形式。

结构规范化要求 RDKit `2026.03.3`。其余运行依赖包括 pandas、NumPy、PyArrow、PyTorch、tqdm；绘图还需 matplotlib。以下示例在 `Scripts` 目录执行，使用 `import tools`。若从项目根目录运行，可用 `from Scripts import tools`，并相应调整相对路径。

## 从原始数据开始

```python
import pandas as pd
import tools

# 完整读取；不再提供 Parquet 流式读取接口。
df_raw = pd.read_parquet('../Data/train.parquet')
df_cleaned, df_cleaning_issues, info_list = tools.clean_all_libs_data(df_raw)

df_canonicalized, df_canonicalization_issues = tools.canonicalize_all_libs_smiles(
    df_cleaned,
    mass_range=(100.0, 1500.0),
    precursor_ppm_threshold=10.0,
    return_issues=True,
)
df_fingerprinted, df_fingerprint_issues = tools.build_all_libs_fingerprints(
    df_canonicalized,
)
df_extra_cleaned, df_extra_issues, extra_summary = tools.extra_cleaning(
    df_fingerprinted,
)
df_train, df_test = tools.split_all_libs_by_structure(
    df_extra_cleaned, test_size=0.05, seed=42,
)
```

清洗默认保留原谱最高强度 0.1% 及以上的峰，去掉高于前体 +2 Da 的峰，要求至少 5 峰，最多保留 127 个最强峰，并对保留峰重新归一化。可调整各阈值。清洗本身不计算结构质量；质量计算、质量范围和前体误差检查在后续规范化函数中完成。

规范化会排除同位素、自由基、非零净电荷、多片段等不符合当前规则的结构；互变异构枚举未完成时保留 Canonicalize 的输出并记录 `needs_review`。指纹按唯一 SMILES 缓存计算结果，直接加回逐谱表。划分以结构键为单位，随后分别打乱训练和测试谱图行；相同键不会跨集合。

上述函数只返回结果/问题表或打印统计，不自动保存数据、审计文件或模型。文件保存由调用者明确执行。

## 指纹生成后的额外清洗

`tools.extra_cleaning(df)` 接收已经清洗、规范化和生成指纹的逐谱表，返回 `(df_extra_cleaned, df_issues, summary)`。保留行的顺序、原索引（允许重复/MultiIndex）、峰数组、结构标签、256 字节指纹、其他列和 attrs。只修改需要统一的 `adduct` 以及需要清空的 `collision_energy_ev`；没有重新计算质量或指纹。

```python
df_extra_cleaned, df_extra_issues, summary = tools.extra_cleaning(
    df_fingerprinted,
    show_progress=True,
    verbose=True,
)
print(pd.Series(summary))
print(df_extra_issues.to_string(index=False))
```

规则如下：

1. 删除已有 `is_low_resolution=True` 的行；不重新根据仪器或小数位数判定分辨率。该列必须是非缺失布尔值，错误类型直接报错，避免把字符串 `"False"` 当成真。
2. 按分子倍数、电荷和净元素增减解析 adduct，删除所有多电荷、多聚体以及裸单体 `[M]+`/`[M]-`。缺失或无法解析的 adduct 删除并登记。
3. 仅把十种等价 adduct 统一为 `[M+H]+`、`[M+NH4]+`、`[M-H2O+H]+`、`[M-2H2O+H]+`、`[M+Na]+`、`[M+K]+`、`[M-H]-`、`[M-H2O-H]-`、`[M+CH2O2-H]-`、`[M+Cl]-`。例如 `[M-H3O]-` 改为 `[M-H2O-H]-`。其他可解析的单电荷、非裸单体按用户规则保留原写法，不把十种列表当作白名单。
4. 对最终保留行，按下表处理碰撞能。缺失统一写为标量 `np.nan`，不填零，不从原始能量文字推算 eV。

| 判定优先级 | 条件 | `collision_energy_ev` |
| --- | --- | --- |
| 1 | `collision_energy_orig` 明确含 HCD，包括 `35HCD` | 保留现有值，即使仪器带离子阱，或同串还含 CID |
| 2 | 没有 HCD，但明确含 CID，包括 SORI CID | 任意仪器均设为 NaN |
| 3 | 都没写；仪器明确含 ITFT、QIT-FT、IT-TOF/ITTOF、LTQ、Ion Trap 或独立 IT/QIT/LIT | 设为 NaN |
| 4 | 都没写；仅有 Orbitrap、Hybrid FT、QFT、Q-Exactive、QTOF 或其他/未知仪器名称 | 保留现有值 |

仪器名称回退是用户选择的处理规则，不代表已确认每张谱的碎裂方式。`collision_energy_orig` 为可选列，仅用于识别 HCD/CID 文字；缺列时使用仪器回退规则。`collision_energy_orig_units` 不参与判断。必要列为 `is_low_resolution`、`adduct`、`instrument_type`、`collision_energy_ev`；缺列或非法参数直接报错。

`df_issues` 沿用清洗模块的行位置、原索引、来源、字段、问题码、严重级别、动作、说明字段。记录每个删除原因、保留行的 adduct 改写和能量修改；明确 HCD 覆盖离子阱/CID 证据时也登记保留例外。普通未修改行不逐行写日志。

`summary` 的 `input_spectra/output_spectra/dropped_spectra` 是输入、输出和去重后的删除张数。`dropped_low_resolution/dropped_multicharged_adduct/dropped_multimer_adduct/dropped_bare_molecular_ion/dropped_invalid_adduct` 按全部输入独立计数，原因可以重叠，不能相加当作删除总数。`adduct_renamed`、`collision_energy_cleared` 等修改数只统计最终保留的谱图。`cid_spectra` 包含本来就缺失的记录，`collision_energy_cleared` 仅统计非缺失值转 NaN，`collision_energy_missing_normalized` 统计 None/空列表等缺失表示转为 NaN。

建议在结构划分之前调用。若对已有训练/验证表分别调用，应随后重新生成 `config` 和 `prepared`；删除数据或改写类别/条件后不要继续使用此前的准备结果。函数不修改传入表，不自动保存文件、不启动训练。

## COCONUT 候选结构处理

`tools.coconut_processing(df)` 接收 COCONUT CSV Lite 的 DataFrame，返回 `df_processed, df_issues`。该函数不需要谱图、adduct、前体 m/z 或模型，也不会自动保存文件。

```python
import pandas as pd
import tools

df_coconut = pd.read_csv(
    '../Data/coconut_csv_lite-11-2026.csv',
    usecols=['id', 'identifier', 'canonical_smiles', 'standard_inchi_key'],
)
df_processed, df_issues = tools.coconut_processing(
    df_coconut,
    mass_range=(100.0, 1500.0),
    show_progress=True,
    verbose=True,
)
print(df_processed.attrs['coconut_processing_summary'])
print(df_processed[['identifier', 'canonicalize_smiles', 'canonicalize_exact_mass', 'source_count']].head())
print(df_issues['issue_code'].value_counts())
```

也可直接传入已经读取的 `df_coconut`。函数只保留四个原始字段：`id`、`identifier`、`canonical_smiles`、`standard_inchi_key`。其中原始结构与键保留用于追溯，派生标签均来自处理后的结构；不要把原始 `canonical_smiles` 与处理后的质量/指纹混用。

处理规则：

1. 检查必需列、参数与 RDKit `2026.03.3`；缺失/非法 SMILES、虚拟原子或原始任一片段含自由基的记录删除并登记。
2. 去除同位素标记并保留分子；显式氘/氚转为普通氢后按正常氢处理。清除原子映射编号。无对应标记时这些操作不改变结构。
3. 多片段记录选择重原子数最多的含碳片段，去掉其余片段；并列使用固定 RDKit 版本的确定性规则。没有含碳片段则删除。这里的“有机”采用 RDKit 含碳启发式，不是另一个化学分类或盐字典。
4. 单片段和选出的母体，只要净电荷非零，都用 `Uncharger(canonicalOrder=True, force=False, protonationOnly=True)` 尝试通过加/减质子中和；仍带电或仍多片段则删除。净零两性离子不额外中和。
5. 复用训练标签的互变异构体处理，之后移除立体信息。枚举未完成时使用 `Canonicalize` 回退并保留，记录 `needs_review`。
6. 从处理后的同一个结构计算 InChIKey14 和 `CalcExactMolWt` 精确质量，仅保留闭区间 `[100,1500]` Da；可以调整 `mass_range`，或用 `None` 禁用范围过滤。按唯一处理后 SMILES 缓存生成同规格的 2048 位 Morgan 指纹，以 `bitorder='big'` 打包成 256 字节 `bytes`。失败记录删除并审计，不填零标签。
7. 仅合并 `(InChIKey14, fingerprint, exact_mass)` 都相同的记录，保留字典序最小的处理后 SMILES；再以原始 SMILES、原始行位置打破并列。质量也参与合并键，防止同键同指纹却质量不同的变体丢失。同一键下的不同指纹和质量变体全部保留，并登记到问题表；此函数不运行候选打分。

输出新增列：

| 列 | 含义 |
| --- | --- |
| `canonicalize_smiles` | 去标记、去盐、中和、互变异构体处理和去立体后的结构 |
| `canonicalize_inchikey14` | 由处理后结构重新计算的 14 位键，不直接截取原始 `standard_inchi_key` |
| `canonicalize_exact_mass` | 处理后中性母体精确质量，Da |
| `fingerprint` | 256 字节打包 Morgan 指纹，与训练配置一致 |
| `status` | 组内均成功为 `ok`；任一合并来源需枚举回退时为 `needs_review` |
| `tautomer_status`、`num_tautomers` | 所选代表记录的枚举状态与枚举数量 |
| `source_records` | 合并来源列表，每项有原始 `row_position` 及上述四个原始字段，重复来源也保留 |
| `source_count` | 来源列表长度 |

输出四个原始字段和 DataFrame 索引取自所选代表记录；各组按在输入中首次出现的顺序输出。非合并记录的来源列表也有一项。输入表不修改，重复索引和 MultiIndex 通过原始行位置区别。

`df_issues` 包括原始行位置/索引、四个来源字段、处理阶段、问题码、动作、说明及可用的派生结构信息。`drop_structure` 表示过滤；`transform_structure` 记录去标记/去盐/中和；`keep_structure` 用于保留的枚举回退或同键变体；`merge_structure` 表示来源并入代表记录。每条来源可以有多条日志，问题表行数不是删除数量。质量冲突会逐来源登记，不覆盖质量或默默选第一条。

统计保存在 `df_processed.attrs['coconut_processing_summary']`：`dropped_rows` 是真正过滤的来源行数，`merged_rows` 是并入其他代表的来源行数，`output_rows` 是最终候选变体数，满足 `input_rows = dropped_rows + merged_rows + output_rows`。`source_count` 总和等于所有未过滤的来源行数。另有各原因计数、缓存处理数量、保留待复核变体数、质量冲突键数及指纹变体键数。`fingerprint_config` 属性保存指纹定义。

处理时额外缓存最近一次相同 SMILES 的解析结果，向后续步骤提供独立的分子副本；不同字符串仍重新解析，保留原子顺序。该缓存只保留一个 RDKit 分子，不随库大小增长。最终合并改为读取列数组，单条记录的组不再重复选代表。互变异构体枚举及回退、去立体和质量过滤的顺序、最终指纹的解析方式均保持不变，调用参数和输出格式也不变。复杂分子的枚举仍可能占主要运行时间。

需要检查某条合并来源或解包指纹时：

```python
import numpy as np

# 仅在结果非空时查看第一条。
if not df_processed.empty:
    print(df_processed.iloc[0]['source_records'])
    bits = np.unpackbits(
        np.frombuffer(df_processed.iloc[0]['fingerprint'], dtype=np.uint8),
        bitorder='big',
    )
    print(bits.shape)  # (2048,)
```

## 合并 COCONUT 与官方候选结构

`merge_candidate_structures` 接收**处理后的** COCONUT 表和官方 `df_extra_cleaned`，直接使用已有标签，不重新运行 RDKit。原始 COCONUT CSV 尚不具备所需的派生列，应先运行 `coconut_processing`。

```python
df_candidates, df_merge_issues = tools.merge_candidate_structures(
    df_coconut=df_coconut,  # coconut_processing 返回的已处理表
    df_extra_cleaned=df_extra_cleaned,
    show_progress=True,
    verbose=True,
)

print(df_candidates.attrs['candidate_merge_summary'])
print(df_merge_issues['issue_code'].value_counts())
```

输出只保留六列：`canonicalize_smiles`、`canonicalize_inchikey14`、`canonicalize_exact_mass`、`fingerprint`、`coconut_sources`、`official_sources`。只有结构键、256 字节指纹和精确质量**三项完全相同**才合并，质量不四舍五入、不使用 ppm 容差。SMILES 不参与合并键，同一组选择字典序最小的处理后 SMILES。不同指纹或不同质量的同键变体全部保留。先读取 COCONUT，再读取官方表，输出组按首次出现排序并使用新的 RangeIndex。

- `coconut_sources`：展开并保留原 COCONUT `source_records`。每项有本次表的 `input_row_position` / `input_row_index`、原始 CSV 的 `row_position`，以及原始 `id`、`identifier`、`canonical_smiles`、`standard_inchi_key`。ID 和索引统一为文本，缺失原始字段为 `None`。如果输入没有历史来源两列，则每个输入行作为一条来源；只缺 `source_records` / `source_count` 之一会报错。
- `official_sources`：每个来源库一项，包含 `ingest_lib`、`row_positions`、`row_indices`。同库的所有关联谱图位置保存在列表里，避免为每张谱重复创建完整来源字典。索引文字用于查看，整数位置用于准确回查。

没有某类来源时，对应单元格为 `[]`。COCONUT 原始 CSV 的位置与本次输入表位置不是同一层；不要混用。回查官方谱图示例：

```python
row = df_candidates.iloc[0]
if len(row['official_sources']):
    source = row['official_sources'][0]
    spectra = df_extra_cleaned.iloc[source['row_positions']]
if len(row['coconut_sources']):
    source = row['coconut_sources'][0]
    original_candidate = df_coconut.iloc[source['input_row_position']]
```

位置引用要求输入表内容和行顺序不变；重排或换表后需要重新生成合并结果。来源中的重复记录仍保留；输入表与内部来源列表不会被修改。

调用层面检查 DataFrame 类型、重复列名、必需列和已有 `fingerprint_config` 是否兼容，不符合会明确报错。行级检查非空 SMILES、14 位大写结构键、有限正质量、256 字节 `bytes`、官方库名、COCONUT 来源列表及计数；异常行跳过并返回 `df_merge_issues`，损坏历史来源的整条输入候选跳过。问题表包含输入表名、行位置、索引文字、字段、问题码、动作和原因；同一行可以有多个问题，统计按输入行计数。

这些是格式与追溯检查，不重新校验 SMILES、键、质量和指纹之间的化学一致性。已有 `needs_review` 记录仍可参与。缺少指纹配置的非空输入允许使用，但会记录在 `unverified_fingerprint_config_inputs`；只有全部非空输入配置均通过检查才向输出写入 `fingerprint_config`。函数不自动保存文件，不包含训练操作。

## 独立模块：检索相似谱图

`spectrum_similarity.py` 接收已经清洗的谱库 DataFrame 和一行目标谱图 Series，返回 `df_matches, df_issues`。不调用模型、不计算质量或指纹、不导入其他 tools 模块，不写文件。直接依赖 NumPy、pandas、SciPy 和 tqdm，不需要 RDKit 或 matchms。

下面直接导入独立文件，不执行 `tools/__init__.py`。`df_extra_cleaned` 是你已读入的官方谱库：

```python
import sys
from pathlib import Path

tools_dir = Path(r'C:\Users\Administrator\Documents\kaggle\Enveda_CASMI_2026\Scripts\tools')
if str(tools_dir) not in sys.path:
    sys.path.insert(0, str(tools_dir))
from spectrum_similarity import search_spectral_library

# 例子：从库中取一张谱作为查询，并显式排除它自身的行位置。
query_position = 0
target = df_extra_cleaned.iloc[query_position]
df_matches, df_issues = search_spectral_library(
    df_extra_cleaned,
    target,
    exclude_row_positions=[query_position],
    mass_tolerance_ppm=10.0,
    fragment_tolerance_da=0.02,
)
display(df_matches.head(20))
display(df_issues)
print(df_matches.attrs['search_summary'])

# row_position 是原始 df 的 iloc 位置；索引可能重复，不用 row_index 回填。
if not df_matches.empty:
    best_reference = df_extra_cleaned.iloc[int(df_matches.iloc[0]['row_position'])]
```

如果目标来自另一个表，通常不传 `exclude_row_positions`。函数不凭 `Series.name` 推测来源，也不自动删除其他完全相同的复制谱图。做检索评估时应自行排除自匹配及复制谱图，避免虚高结果。质量默认从双方的 `canonicalize_exact_mass` 读取；若目标使用不同列名，传 `query_mass_col='你的质量列名'`。可以用 `library_mass_col` 更改谱库的质量列名。传入的必须是已计算的中性分子质量，不能直接把 precursor_mz 当作中性质量。

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `mass_tolerance_ppm` | `10.0` | 质量预筛选：`abs(库质量−目标质量)/目标质量 × 1e6`，包含边界。 |
| `fragment_tolerance_da` | `0.02` | 两个碎片峰 m/z 的绝对匹配容差，单位 Da；独立于质量筛选的 ppm。 |
| `score_method` | `'entropy'` | 用加权谱熵排序；`'cosine'` 改为平方根强度 cosine。两种分数始终同时返回。 |
| `match_adduct` | `True` | 要求相同的已统一 adduct 写法；False 允许同极性、不同 adduct，仍是直接碎片匹配。 |
| `precursor_exclusion_da` | `1.6` | 只保留 `m/z < precursor_mz - 1.6`；None 关闭。这也会去除非常靠近前体的真实碎片。 |
| `relative_intensity_floor` | `0.001` | 移除低于剩余最高峰 0.1% 的峰；0 关闭额外的弱峰过滤。 |
| `max_peaks` | `127` | 保留最强的 127 个峰；None 不再限峰。强度并列优先保留较低 m/z。 |
| `min_matched_peaks` | `3` | 只产生 `passes_min_matches` 标记，不删行、不改分数。 |
| `show_progress`、`verbose` | `True` | 分别控制候选打分进度和最终计数输出。 |

始终要求相同离子模式，接受 positive/negative、pos/neg、+/- 的常用写法。adduct 只去空白和统一负号字符，不重新进行化学标准化；应输入清洗后统一的写法。碰撞能只读取 `collision_energy_ev`，输出两组 eV 数值之间的最小绝对差；不硬性过滤、不加分，不读取或混用原始 NCE。缺失能量保留为缺失。

峰处理在私有副本上完成：验证一维、等长、有限值、正 m/z 和非负强度，去零强度峰，把完全相同 m/z 的强度相加，去前体区域和弱峰，限峰，再按总强度归一化。其他靠近的峰保持独立，不分箱。不能用于比较的库谱跳过并登记，目标关键数据不合法直接报错；质量不命中或条件不相同属于正常筛选，只统计数量。库质量列全表检查；峰数组与碰撞能仅检查进入比较的谱图。正常前处理计数可查看 `search_summary['query_processing']`。

默认分数采用 [Li 等的加权 spectral entropy 公式](https://www.nature.com/articles/s41592-021-01331-z)：先计算 `p=I/sum(I)`，谱熵 `H=-sum(p*ln(p))`；H<3 时用幂指数 `0.25+0.25*H` 重加权并再次总和归一化，H>=3 不变。匹配峰对贡献为 `0.5*((p+q)*log2(p+q)-p*log2(p)-q*log2(q))`。未匹配峰依然留在归一化分母中。辅助 cosine 使用原始 L1 强度的平方根，不把开方结果再送进 entropy。两者范围 0–1，越大越相似，分数不是“结构正确的概率”。

两种方法分别以各自的贡献矩阵求最优一对一匹配，任何峰最多使用一次，避免贪心匹配或多对一重复计分。这里采用 entropy 公式配合最优匹配，与 [MS Entropy 官方的 centroid 后合并匹配](https://msentropy.readthedocs.io/en/latest/classical_entropy_similarity.html) 不完全相同，不保证与该包数值逐位一致。[matchms 的 CosineHungarian 文档](https://matchms.readthedocs.io/en/latest/api/matchms.similarity.CosineHungarian.html) 解释了全局一对一匹配。0.02 Da 和上述预处理是起点，尚未在本项目上验证为最优；不要未经验证混合不同分数或设通用“可信阈值”。

`df_matches` 每行对应一张库谱，不按结构合并，不截断候选数。同分按原行位置排序，只为了稳定显示。它包括两种分数、当前主分数、匹配峰数、双方匹配强度占比、峰数、带符号质量误差、结构键/SMILES/来源和碰撞能差异。诊断中的匹配峰数和强度占比对应 `score_method` 的匹配方案。`passes_min_matches=False` 表示匹配峰不足，仍返回这条结果；可用 `df_matches.loc[df_matches['passes_min_matches']]` 自行选取。单峰谱也可能获得 1 分，不能只看相似度而忽略证据数量。

`df_issues` 包含 `row_position, row_index, field, issue_code, message`。无效质量、条件和谱图分别标为 `invalid_mass/invalid_condition/invalid_spectrum`；非法碰撞能标为 `invalid_energy`，仍正常打分，能量距离缺失。目标能量问题使用 `row_position=-1`。空命中返回同样列结构的空表。

## 独立模块：生成候选排序提交

`Scripts/tools/spectrum_submission.py` 自包含模型、编码、checkpoint 加载、中性质量换算、谱图相似度和候选排序实现，不导入其他 tools 模块。纯 Transformer 运行只依赖 Python 标准库和项目已有的 NumPy、Pandas、PyTorch、tqdm、Parquet 引擎；开启非零相似度融合额外使用 SciPy，**无需安装 RDKit**。七种元素的单同位素原子质量固定为训练使用的 RDKit 2026.03.3 的精确浮点值，质量运算顺序及电子修正保持一致。候选配置里的 `rdkit_version` 仍用于核对指纹生成来源，只是元数据，不是推理环境的安装要求。使用下面的直接导入方式也不会先执行 `tools/__init__.py`：

```python
from pathlib import Path
import sys

project = Path(r'C:\Users\Administrator\Documents\kaggle\Enveda_CASMI_2026')
sys.path.insert(0, str(project / 'Scripts' / 'tools'))
from spectrum_submission import predict_submission

checkpoint = (
    project / 'Checkpoints' / 'transformer_run03'
    / 'run_20261123T001549_094360Z_e6956eed0b42421ea1af4a12c1fe610e'
    / 'best.pt'
)

dfresult = predict_submission(
    df_candidate=df_candidate,
    test_path=project / 'Data' / 'test.parquet',
    checkpoint_path=checkpoint,
    mass_tolerance_ppm=10.0,
    batch_size=32,
    device=None,                 # 自动选择 CUDA；不可用时使用 CPU
    mass_aggregation='median',   # 或 'union'：任意单谱质量窗口命中即可
    on_insufficient='error',     # 或 'allow'：允许不足 25 个，零候选为 ''
    filter_peaks=True,           # 默认开启训练时的峰过滤、截断和重新归一化
    show_progress=True,
    verbose=True,
)
```

默认严格要求每个分子有 25 个质量匹配的不同结构键；不足时明确报错，不自动扩大窗口或用重复结构补齐。选择 `on_insufficient='allow'` 才会返回实际候选数，并登记到 `dfresult.attrs['issues']`。这是一种明确的短名单策略，实际提交格式要求应由使用者确认。

模型必须使用本项目保存的完整 checkpoint v1，内含 feature_config v4 和 model_state_dict；仅权重字典无法确定训练词表与编码参数。加载使用 `weights_only=True`，核对配置签名并严格加载模型权重。训练的逐峰、元数据、Fourier 和模型输入顺序保持一致，模型以 eval/inference_mode 执行。

`filter_peaks` **现在默认 True**：先执行原始强度的 0.1% 阈值、前体+2 Da 上限、最强 config.max_peaks 截断并重新归一化，再编码；峰数元数据在这些清洗步骤之后计算。相对阈值使用过滤前的最高强度，清洗后按保留峰的最大强度重新归一化，随后由组批执行一次平方根变换和训练配置指定的 Fourier 编码。`False` 适用于已经按相同规则处理好的输入，跳过额外过滤但仍执行 checkpoint 的组批/编码。为了覆盖测试分子，非空但少于 5 峰的谱仍参与推理，并登记 `fewer_than_five_peaks`；这是与训练样本删除规则的明确区别。空谱、非法数组或不能编码的谱明确报错，避免默默少算某些谱的平均值。

按 molecule_id 汇总全部谱图的原始 2048 位 logits，先求算术平均，不做 sigmoid、不除以训练温度。质量独立使用原始 float64 precursor_mz 和 adduct 换算，包含电子质量修正；支持 `[M+H]+`、`[M+NH4]+`、`[M-H2O+H]+`、`[M-2H2O+H]+`、`[M+Na]+`、`[M+K]+`、`[M-H]-`、`[M-H2O-H]-`、`[M+CH2O2-H]-`、`[M+Cl]-`。

默认取同分子各谱中性质量的中位数，按 `abs(candidate_mass-query_mass)/query_mass * 1e6 <= mass_tolerance_ppm` 检索。质量命中的全部候选变体都用 float64 的 `fingerprint · mean_logits` 打分；同 InChIKey14 仅保留得分最高的匹配变体，并输出它已有的 canonicalize_smiles。同键变体并列按 SMILES、质量、原候选行位置选择；不同键同分按键字典序排列。质量不匹配的变体不会提供输出 SMILES。指纹按命中部分分块解包，不展开整个候选库的浮点矩阵。

返回严格两列 `molecule_id, smiles`，按测试文件中分子首次出现顺序排列。每行用 `;` 拼接最多 25 个不同结构键对应的 SMILES，分数由高到低。该结果是用于 MRR@25 评估的排序答案，不是已计算的 MRR 分数。函数不自动保存文件。

```python
import pandas as pd

print(dfresult.attrs['inference_summary'])
df_diagnostics = pd.DataFrame(dfresult.attrs['molecule_diagnostics'])
df_prediction_issues = pd.DataFrame(dfresult.attrs['issues'])

# 用户决定保存时再运行：列顺序与 sample_submission.csv 一致。
dfresult.to_csv(project / 'submission.csv', index=False)
```

### 可选：手动权重融合参考谱图

同时传入 `df_reference=df_extra_cleaned` 和 `fusion_config` 开启融合；只传一个会报错。不传这两个参数仍是纯 Transformer 排序。当前按用户选择使用手动权重，没有校准训练函数，不自动从 `best.pt` 读取或推断融合系数。

```python
fusion_config = {
    'transformer_weight': 1.0,
    'similarity_weight': 10.0,  # 仅是可运行示例，未验证为最佳；必须显式提供
    'score_method': 'entropy', # 可改为 'cosine'
    'fragment_tolerance_da': 0.02,
    'precursor_exclusion_da': 1.6,
    'min_matched_peaks': 3,
}

dfresult = predict_submission(
    df_candidate=df_candidate,
    test_path=project / 'Data' / 'test.parquet',
    checkpoint_path=checkpoint,
    df_reference=df_extra_cleaned,
    fusion_config=fusion_config,
    filter_peaks=True,
    mass_tolerance_ppm=10.0,
    batch_size=32,
    on_insufficient='error',
)

df_scores = pd.DataFrame(dfresult.attrs['ranking_diagnostics'])
df_prediction_issues = pd.DataFrame(dfresult.attrs['issues'])
display(df_scores.head(25))
display(df_prediction_issues)
print(dfresult.attrs['reference_summary'])
```

候选变体 (v) 的分数为 `F(v) = transformer_weight * T(v) + similarity_weight * E(v)`。`T` 仍是候选指纹点乘同分子平均原始 logits。`E` 是对**每张**查询谱分别取该变体的最佳合格参考谱相似度，再除以该分子的全部查询谱张数。因此 E 在 0–1 之间；参考缺失、条件不匹配、质量不匹配、相似度预处理失败或匹配门槛未达标的查询贡献 0，依然保留在分母中。比如三张查询中只有一张得到 0.9 分，E=0.3，不是 0.9。相似度是额外支持，不给缺少参考谱的候选扣分；其他获得证据的候选仍可能超过它。

`transformer_weight` 必须大于 0，`similarity_weight` 必须非负且显式提供。两者是不同分数尺度的乘数，不是“占比”，不要求和为 1；不能把它们当训练时的排序温度或 lambda。`similarity_weight=0` 跳过整个谱库打分，给出纯 Transformer 排序，适合对照。当前权重未经校准，结果 metadata 明确记录 `fusion_weights_calibrated=False`，不宣称融合已经提高比赛 MRR。

两路预处理互相独立：模型读取按训练规则清洗后的峰；相似度使用原始查询谱的独立处理结果，移除 `m/z >= precursor_mz - precursor_exclusion_da`，合并完全相同 m/z、弱峰过滤、限峰及 L1 归一化，再进行加权谱熵/平方根 cosine 的最优一对一匹配。相似度核与 `spectrum_similarity.py` 有数值对照测试，但提交模块不导入该文件，复制单个 `spectrum_submission.py` 到 Kaggle 即可使用。相似度的前体区域移除不会改变 Transformer 的输入或 logits。

除示例参数外，fusion_config 还接受 `relative_intensity_floor=0.001`、`max_peaks=127`、`min_similarity=0.0`、`min_query_coverage=0.0`、`min_reference_coverage=0.0`。后三项范围0–1，均为匹配资格门槛；匹配峰数和强度覆盖率按照当前 score_method 的配对方案计算。`precursor_exclusion_da=None` 关闭相似度前体区域过滤，`max_peaks=None` 关闭相似度限峰。这里固定要求相同 adduct 和极性，不支持直接混合不同 adduct。碰撞能不参与参考选择或加权。

参考谱按 **InChIKey14、256字节指纹、准确质量全部相同**关联到候选变体，不借用同键其他指纹/质量变体的证据。双方应使用相同规范化/指纹流程；参考谱标签应直接来自清洗结果，不重新计算。即使采用 union 候选窗口，某张查询也只能为落在它自己的10 ppm窗口内的变体提供证据。全部候选变体先融合，再按 key 选最高融合分，最后截前25名；输出 winning variant 已有的 SMILES。

同变体、同条件下，经过相似度预处理后完全相同的信号只比较一次。不同结构的相同信号保留不确定性，不跨结构去重。所有独立有效参考谱都会参与最佳匹配选择，没有先截参考前N行；独立参考谱数量多的候选仍可能有最大值偏差，因此输出 `n_reference_spectra` 供评估，尚未声称做了统计校正。若用带标签的库谱当查询做评估，须从 df_reference 中自行排除查询自身及复制谱图；函数不会凭索引推测身份。

新增诊断在 attrs 中，不改变提交CSV的两列结构：

- `ranking_diagnostics`：前25个不同结构的 `transformer_score`、`spectral_score`、`fusion_score`、`has_evidence`、`n_supported_queries`、`n_comparable_queries`、`n_reference_spectra`，以及 `best_matches` 中的目标/参考原始行位置、匹配峰数、相似度和强度占比。`candidate_position` 对应输入候选表的 iloc 位置。
- `reference_summary`：参考库行数、无效标签/谱图数量、峰预处理调用次数及最多4096条的缓存上限。缓存淘汰后重新处理会增加调用次数，不将其冒充独立谱图数。
- `issues`：新增 `invalid_reference_label`、`invalid_reference_spectrum`、`query_similarity_unavailable`。参考标签全表检查，峰只对质量命中且关联到候选的行检查。坏参考跳过并登记；查询若只在相似度分支失败，则继续保留 Transformer logits。模型输入本身无效依然报错停止。

参考库质量列只索引一次，指纹保持256字节形式，仅对质量命中的参考谱读取峰数组。不会每张查询重新扫描完整峰库，也不会自动写出任何预测或诊断文件。

## 已有训练表时的准备与训练

以下路径对应当前清洗 Notebook 使用的保存目录；如数据保存到了其他位置，修改 `training_dir`。这里的 `df_test` 是本地验证集，不是比赛的未知标签测试集。

```python
from pathlib import Path
import pandas as pd
import torch
import tools

training_dir = Path('../Data/cleaned/20261120/training')
df_train = pd.read_parquet(training_dir / 'train.parquet')
df_test = pd.read_parquet(training_dir / 'test.parquet')

prepared = tools.prepare_spectrum_training(
    df_train=df_train,
    df_test=df_test,
    audit_batch_size=256,
    show_progress=True,
)
print('ready:', prepared['ready'])
print(prepared['summary'])
print(prepared['ranking_summary'])
print(prepared['df_issues'].to_string(index=False))
```

准备函数执行以下工作：

1. 检查新格式的必需列和指纹格式声明；只从训练表拟合 adduct 词表与特征配置。也可通过 `config=` 传入已经保存的相同配置。
2. 分批检查内存中的逐谱输入、结构键、SMILES、质量和打包标签，返回统一的 `df_issues`。`audit_batch_size` 是审计批量，不是从磁盘读取的批量，也不是训练 batch size。
3. 建立有效谱图位置索引和 `(结构键, 指纹)` 标签变体。相同键可以有不同指纹，训练使用实际抽中谱图自己的标签。重复 DataFrame 索引可以保留；内部 `file_position` 表示原 DataFrame 中从 0 开始的行位置。
4. 检查训练/验证结构交叉，包括有效结构键所在但因其他问题被跳过的行。统计训练结构均衡的位频率，用于输出偏置初始化。
5. 直接复用 `canonicalize_exact_mass`，建立训练和验证的候选变体池。不会再次用 RDKit 计算结构质量；辅助 observed 指标继续由实测前体与 adduct 推算中性质量。
6. 记录源内容摘要和配置签名；返回供训练/验证共享的 `prepared`。不启动训练，也不保存文件。

普通坏谱图或错误长度/类型的指纹记录后跳过；非法结构元数据、同一 SMILES 质量矛盾、跨集合结构泄漏、没有可用谱图或没有至少两个候选的验证查询会阻止训练。通过 `prepared['ready']` 和问题表的 `action` 查看结果。

`prepared['preparation_version']` 为 **5**；`prepared['config']['feature_version']` 为 **4**。新版条件特征已移除 base peak 数值和缺失标记，但默认保留峰数 `log1p`。原表可以继续带有 `base_peak_intensity`，它不参与模型输入、准备审计或来源内容摘要。原始峰强度仍正常用于选峰和平方根变换。

`fit_feature_config(df_train, include_peak_count=True)` 控制是否保留峰数；旧 `include_quality_features` 参数已移除。设训练 adduct 词表长度为 K，默认 metadata 维度为 K+11，32 个 Fourier 周期后的条件维度为 K+75；关闭峰数则分别为 K+10 和 K+74。最终条件 token 仍为 384 维。旧 v3 config 会明确报错，需要重新生成 config、prepared 并创建模型；已有 packed 指纹无需重新生成。旧模型权重不能直接按新维度加载。

准备结果保留必要列的私有 DataFrame，但嵌套峰数组为共享引用；使用期间不要原地修改峰数组或 prepared 内部表。训练/验证入口检查内容摘要，发现变化时需重新准备；完整内容检查本身会产生一定扫描开销。

准备成功后再明确调用训练：

```python
if not prepared['ready']:
    raise ValueError('请先处理 prepared["df_issues"] 中 block_training 的问题。')

config = prepared['config']
torch.manual_seed(42)
model = tools.SpectrumTransformer(config)

# 执行此调用才开始训练；50 是示例上限，可按计划调整。
result = tools.fit_spectrum_transformer(
    model=model,
    prepared=prepared,
    epochs=50,
    batch_size=32,
    seed=42,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    early_stop=True,
    patience=10,
    min_delta=0.0,
    save_dir=Path('../Checkpoints/spectrum_transformer'),
    save_last=True,
)
print(result['best_epoch'])
print(result['best_metrics'])
print(result['df_history'])
print(result['epochs_completed'], result['stop_reason'])
print(result['run_dir'])
```

每轮从每个训练结构均匀抽一张谱，再对所有抽中行做全局随机打乱；不会按来源库顺序或小缓冲区顺序训练。训练函数内完成组批、Fourier 编码和模型前向，无需预存 encoded。BCE 不使用 pos_weight；训练专用候选池提供难负例；排序温度可学习，lambda 使用既定 3000 步等待与 2000 步升温。验证遍历所有有效验证谱图，按结构汇总 logits，候选同键变体取质量匹配后的最高分，并列使用平均名次。以候选键数至少 2 的 MRR@25 选择并恢复最佳权重。

早停默认监控主 MRR@25，`patience=10` 表示连续 10 轮没有显著提升后停止。`min_delta=0` 时任何严格提升都重置计数，持平不重置。设置非零 min_delta 后，以“超过上次显著提升时的分数 + min_delta”为重置条件，期间小进步可以累积；最佳模型仍按实际最高分保存，避免遗漏小幅但真实的提升。`epochs` 是最大轮数，`early_stop=False` 关闭早停。余弦学习率按最大轮数规划，早停不会压缩学习率曲线；排序损失 warmup 期间也正常计入早停判断。

每次调用仍创建新的优化器、epoch 计数和调度器，没有 `resume_from` 参数。最后状态保存了相关状态，但再次调用 fit 不会自动恢复它们。单独验证可调用：

```python
validation = tools.validate_spectrum_model(
    model, prepared, batch_size=32, show_progress=True,
)
print(validation['metrics'])
```

### 自动保存与重新加载

`save_dir=None` 不产生任何文件；传入目录后，函数会在其中创建带 UTC 时间和随机后缀的独立实验子目录，不覆盖以前的实验。在完整验证每个 epoch 后更新记录；正常结束或早停后，内存中的 model 恢复为最佳权重并处于 eval 模式。

| 文件 | 内容 |
| --- | --- |
| `best.pt` | 验证主 MRR@25 最高一轮的模型参数、模型构造参数、feature config、指标、epoch 和全局更新步数。 |
| `last.pt` | 最后完整验证的一轮的模型、优化器、调度器、Torch/CUDA 随机状态，以及早停状态；它是在恢复最佳模型之前保存的。`save_last=False` 不写此文件。 |
| `feature_config.json`、`training_config.json` | 特征配置和训练参数。 |
| `history.csv` | 每轮训练与验证指标，以及早停计数。 |
| `issues.csv` | 准备和训练/验证中汇总的问题。 |
| `run_summary.json` | 运行状态、完成轮数、最佳轮次、停止原因和保存路径。 |

每个文件先写到同目录临时文件，完成后原子替换。保存失败会报错，不会把未完成文件冒充成功 checkpoint；一组文件的更新不是整个目录级事务，因此写入中途失败时，各文件可能停留在不同轮次。若一轮训练或验证中途异常或中断，不将半轮模型写入 `last.pt`，之前已保存的完整 checkpoint 保留。更早完成的参数更新不会自动回滚。函数会尽力把失败状态写入 `run_summary.json`；如果报告也写入失败，保留最初的异常，并附加报告失败原因。

`run_summary.json` 的 `optimizer_steps` 记录已经完成优化和调度的更新数，`completed_epoch_optimizer_steps` 只统计已完整验证的轮次。因此训练完成但验证失败时，两者可能不同；`epochs_completed` 也只统计完整验证的轮次。

保存的 checkpoint 是字典，可以这样加载最佳模型用于推理：

```python
checkpoint = torch.load(
    result['saved_files']['best'],
    map_location='cpu',
    weights_only=True,
)
loaded_config = checkpoint['feature_config']
loaded_model = tools.SpectrumTransformer(
    loaded_config,
    **checkpoint['model_config'],
)
loaded_model.load_state_dict(checkpoint['model_state_dict'])
loaded_model.eval()
```

加载后继续使用 checkpoint 自带的 config 组批和 Fourier 编码。`best.pt` 不携带其他轮次的优化器状态；不能把它的模型与 `last.pt` 的优化器状态混用。

新增结果字段：`epochs_completed` 是实际完成轮数；`stopped_early` 表示确实提前结束；`stop_reason` 为 `early_stopping` 或 `max_epochs`；`run_dir` 是此次实验目录；`saved_files` 是各文件的绝对路径。未开启保存时，`run_dir=None`、`saved_files={}`。如果恰好在最大轮数达到早停阈值，停止原因仍为 `max_epochs`，不算提前结束。

如果只检查输入编码和输出形状，而不训练：

```python
batch = next(tools.iter_dataframe_batches(
    prepared['train_source'], config,
    df_index=prepared['train_index'], batch_size=32,
))
encoder = tools.SpectrumFourierEncoder(config).to(model.device)
model.eval()
with torch.no_grad():
    encoded = encoder(batch)
    logits = model(encoded)
print(encoded['peak_features'].shape)  # [B, L, 129]，默认配置
print(encoded['condition_features'].shape)
print(logits.shape)                   # [B, 2048]
print(encoded['targets'].shape)       # [B, 2048]
```

## 旧接口与本地归档

旧版 `cleaning.py` 和 `spectrum_training_data.py` 的原样存档仍保留在 `Scripts/tools/past_versions/`，该目录由 `.gitignore` 排除。当前活跃的 `Scripts/tools/cleaning.py` 来自原八库模块 `all_libs_cleaning.py` 的改名，不是恢复旧版代码。`prepare_spectrum_training` 及其专用辅助函数已独立到 `Scripts/tools/spectrum_preparation.py`；包级调用 `tools.prepare_spectrum_training(...)` 保持不变。原 `all_libs_cleaning` 模块名不再提供，直接导入该模块的代码需改为 `tools.cleaning`，直接导入准备函数则改为 `tools.spectrum_preparation`。活跃代码不导入归档；归档不是兼容包，不保证原相对导入可直接运行。Git 的既有历史不变，归档副本继续只作本地存档。本次操作不提交或暂存 Git 变更。

旧的两库清洗、分组/标签回填、分箱输入，以及 `iter_spectra`、`iter_spectra_batches`、`validate_spectra`、`prepare_all_libs_training` 等公共入口已移除。训练准备只接受两个 DataFrame；不再接受 `train_path`、`val_path`、`read_batch_size`。训练与验证也不再接受 `read_batch_size`、`shuffle_buffer_size`。`fit_feature_config` 同样只接受训练 DataFrame。

按用户要求，**没有修改或执行 Notebook**：

- `Scripts/cleaning.ipynb` 已使用八库新清洗流程，保留用户现有内容。
- 当前训练 Notebook 的调用可参照上面的 `prepare_spectrum_training(df_train, df_test)` + 新版模型构造 + `fit_spectrum_transformer` 示例，由使用者手动更新。
- 归档 Notebook 中旧规范化、指纹回填、分箱及流式读取调用不再适用，应参照本文新流程迁移后再运行。

Notebook 中已导入的旧模块可能仍驻留在内核内存中。保存需要保留的结果后，重启内核再导入新版 tools；仅 reload 包入口不能保证清除全部旧子模块。

## 测试

在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s Scripts/tools/tests -v
```

当前活跃测试覆盖八库清洗、规范化、打包指纹、结构划分、完整 Parquet 读入与解包往返、DataFrame 审计与采样、候选排序、模型和训练集成。只使用合成小数据；CPU/CUDA 模型测试中的少量优化步骤不使用正式数据。旧 Parquet 流式缓存专属测试保存在被忽略的 `past_versions/tests`，不参与当前发现。

当前 `.gitignore` 将 `tests/` 和 `past_versions/` 设为本地忽略目录；这些测试可在本地运行。本次没有修改忽略规则，也不会自动暂存测试或其他文件。
