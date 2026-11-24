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
| `Scripts/tools/plotting.py`、`spectral_matcher.py` | 独立的绘图和基础匹配工具。 |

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
