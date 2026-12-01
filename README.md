# Enveda CASMI 2026：从质谱预测分子结构

本项目用于参加 [Enveda CASMI 2026 分子结构鉴定比赛](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)。当前流程是：清洗结构和谱图，生成四组分子指纹，用支持多谱融合的 Transformer 预测指纹，再在候选结构库中按质量检索、按指纹与模型输出的匹配分数排序。

**五个 Notebook 是流程入口，`Scripts/new_tools` 是当前使用的实现。** `new_tools` 是对原 `Scripts/tools` 的补充和重构；旧 `tools` 保留供参考及旧实验使用，其单头模型、字段和 checkpoint 不应与当前四头流程混用。

## 1. 从哪里开始

| 顺序 | Notebook | 负责的工作 |
| --- | --- | --- |
| 1 | [clean.ipynb](Scripts/clean.ipynb) | 分别清洗官方谱库和 COCONUT 的 SMILES，生成统一结构键、分子式和精确质量。 |
| 2 | [preparing_training_set.ipynb](Scripts/preparing_training_set.ipynb) | 清洗训练谱图，划分训练、内部验证和最终验证集，建立训练词表，计算四组指纹。 |
| 3A | [transformer.ipynb](Scripts/transformer.ipynb) | 新建训练或从 checkpoint 续训，自动保存最佳模型和最后状态。 |
| 3B | [candidate.ipynb](Scripts/candidate.ipynb) | 使用已经建立的训练词表，为官方结构和 COCONUT 计算候选指纹，整理合并候选库。 |
| 4 | [submission.ipynb](Scripts/submission.ipynb) | 加载模型、预测并排序候选，在有真实标签的最终验证集上计算 MRR@25。 |

3A 和 3B 都依赖第 2 步生成的词表，彼此不要求先后完成。第 4 步同时需要模型和候选库。

```mermaid
flowchart TD
    A[官方原始谱库] --> B[clean.ipynb：SMILES 清洗]
    C[COCONUT CSV Lite] --> D[clean.ipynb：候选 SMILES 清洗]
    B --> E[preparing_training_set.ipynb：谱图清洗与结构划分]
    E --> F[仅用训练集建立指纹词表]
    F --> G[训练、内部验证、最终验证四头标签]
    G --> H[transformer.ipynb：训练与选模]
    B --> I[candidate.ipynb：候选结构与四头指纹]
    D --> I
    F --> I
    H --> J[submission.ipynb：质量检索与候选排序]
    I --> J
    J --> K[本地 MRR@25 或官方测试集预测 CSV]
```

当前 `submission.ipynb` 保存的是多个本地验证实验，查询来自 `finalval.parquet`。生成官方提交时，需要改用比赛的未知标签测试文件，并显式保存两列 CSV；本地验证结果不能直接充当官方测试集答案。

## 2. 目录与运行环境

```text
Enveda_CASMI_2026/
├── README.md
├── Scripts/
│   ├── clean.ipynb
│   ├── preparing_training_set.ipynb
│   ├── candidate.ipynb
│   ├── transformer.ipynb
│   ├── submission.ipynb
│   ├── new_tools/                  # 当前流程的工具
│   │   ├── smiles_cleaning.py
│   │   ├── train_cleaning.py
│   │   ├── fingerprints.py
│   │   ├── official_ik14.py
│   │   ├── submission.py
│   │   ├── test_submission.py
│   │   └── transformer/transformer_v1.py
│   └── tools/                      # 原有实现，保留作参考
├── Data/v2/                        # 原始数据、中间表、词表、候选库
└── Checkpoints/v2/transformer_v1/   # 每次训练独立的 run_* 目录
```

Notebook 中的相对路径以 **`Scripts` 为当前工作目录**，例如 `../Data/v2/...`。运行前选择安装了依赖的 Python 内核，并检查 `Path.cwd()`。从项目根目录启动 Python 脚本时，可用 `from Scripts import new_tools`；Notebook 中使用 `import new_tools`。

主要依赖：

- 数据表与 Parquet：`pandas`、`numpy`、`pyarrow`。
- 结构清洗、指纹生成和本地评分：`rdkit`。
- 模型训练和推理：`torch`、`tqdm`；GPU 运行需使用支持该设备的 CUDA 版 PyTorch。
- Notebook：Jupyter 或 VS Code 的 Notebook 环境及对应内核。

当前没有统一的依赖锁文件。**生成和复用指纹词表时，RDKit 版本必须与词表中记录的版本一致**；结构清洗和评分也应保持同一环境。新模块并非全部强制某个固定 RDKit 版本。

`new_tools/__init__.py` 会导入化学处理模块，因此 `import new_tools` 需要 RDKit。独立的 `submission.py` 和 `transformer/transformer_v1.py` 本身不依赖 RDKit；在只部署推理的环境中，可复制独立提交模块并直接导入其中的函数。

`Data/`、`Checkpoints/`、`docs/`、`tests/` 和 `past_versions/` 在当前 `.gitignore` 中被忽略；本地数据、训练结果和本地测试不会因克隆仓库而自动获得。Notebook 写出 Parquet 前，需要自行创建目标目录。

## 3. 结构清洗：clean.ipynb

入口为 `new_tools.clean_smiles(df, smiles_column=...)`，返回 `df_result, df_issues`。同一个原始 SMILES 只处理一次，结果复用到它对应的所有行；官方表仍保持一行一张谱图。

主要步骤为：RDKit 解析与合法性检查 → 选择最大有机片段 → 元素、同位素和自由基检查 → Normalizer 统一表示 → 中和 → 规范互变异构体 → 去立体 → 计算结构标签 → 与 `official_ik14` 做一致性检查。

新增五列：

| 列 | 含义 |
| --- | --- |
| `cleaned_smiles` | 清洗后的结构表示。 |
| `cleaned_inchikey14` | 清洗后结构的 14 位结构键。 |
| `cleaned_molecular_formula` | 根据清洗后结构计算的分子式。 |
| `cleaned_exact_mass` | 根据清洗后结构计算的精确质量，单位 Da。 |
| `cleaning_flags` | 保留但需要注意的问题标记；无标记时为 `[]`。 |

Notebook 对两类输入采用不同策略：

| 输入 | SMILES 列 | 元素异常 | 同位素 | 自由基 | 中和后净电荷非零 |
| --- | --- | --- | --- | --- | --- |
| 官方谱库 | `normalized_smiles` | 删除 | 删除 | 删除 | 删除 |
| COCONUT | `canonical_smiles` | 标记保留 | 去标记保留 | 标记保留 | 标记保留 |

元素检查要求主片段至少含一个碳，且只含 C、H、N、O、P、S、F、Cl、Br、I。中和后局部仍有正负电荷、但总净电荷为零的结构可以保留。互变异构体枚举不完整时会标记并继续后续步骤；如果最后的 S12 结构键一致性检查失败，仍会删除。

`df_issues` 每行对应一个有问题的**原始唯一 SMILES**，`events` 保存 S1–S12 的事件，`row_positions` / `row_indices` 指向原输入行。事件区分 `drop`、`mark` 和去同位素标记的 `modify`，不是每张谱单独重复写一条问题记录。

输入与产物：

| 输入 | 输出 |
| --- | --- |
| `Data/v2/raw/train.parquet` | `Data/v2/cleaned/smiles_cleaned.parquet` |
| `Data/v2/raw/coconut_csv_lite-11-2026.csv` | `Data/v2/cleaned/coconut_smiles_cleaned.parquet` |
| 上述两次清洗的问题表 | `Data/v2/cleaned/issues/` 中对应的 `*_issues.parquet` |

## 4. 谱图清洗与数据划分：preparing_training_set.ipynb

### 4.1 清洗训练谱图

`new_tools.clean_training_spectra(df, ...)` 接收 `smiles_cleaned.parquet`，使用已有 `cleaned_exact_mass` 校验前体，不重新规范化结构。返回逐谱结果和逐谱问题表。

| 步骤 | 规则概要 |
| --- | --- |
| R1 | 保留可判定为 ESI 的谱图；排除非 ESI 和无法确认的记录。 |
| R2 | 保留 CID/HCD 等可确认的碰撞碎裂；无法排除其他碎裂方式时删除。依据原始文字、来源库惯例和仪器能力判断，并记录证据。 |
| R3 | 使用官方 `collision_energy_ev`；离子阱共振碎裂或能量含义不确定时置为缺失，谱图可保留。 |
| R4 | 删除所有有效碎片 m/z 都落在两位小数网格上的低分辨率谱，以及三重四极杆谱。 |
| R5 | 解析并统一 adduct；删除多电荷、多聚体、裸分子离子、无法解析或电荷与极性冲突的谱。其他可解析单电荷单体写为 `non_test_adduct`，仅参与统计。 |
| R6 | 已有精确质量加原始 adduct 计算理论前体 m/z，检查 ppm 误差；超阈值时可按指定小数位的舍入区间补救。 |
| R7 | 保留精确质量位于闭区间 100–1500 Da 的结构。 |
| R8 | 去掉高于前体 +2 Da 的峰和非正强度峰；相同 m/z 取最大强度；去掉低于基峰 0.1% 的峰；最多保留 255 个最强峰，按保留基峰重新归一化。 |
| R9 | 删除有效峰数不足或所有保留峰强度相同的谱。 |
| R10 | timsTOF 的有效原始基峰计数低于 1000 时删除；缺失则保留并标记。其他仪器的基峰计数设为缺失。 |

当前不执行单独的 MS 级别过滤，步骤已经顺延为 R1–R10。局部坏峰尽量只删除该峰；数组长度不一致等整体不可信的问题会删除整张谱。缺失元数据在清洗结果中统一为 `None`。

十种统一写法也是提交推理支持的 adduct：`[M+H]+`、`[M+NH4]+`、`[M-H2O+H]+`、`[M-2H2O+H]+`、`[M+Na]+`、`[M+K]+`、`[M-H]-`、`[M-H2O-H]-`、`[M+CH2O2-H]-`、`[M+Cl]-`。

**注意 Notebook 的显式参数与函数默认值不同：**

| 参数 | 当前 Notebook | 函数默认值 |
| --- | --- | --- |
| `precursor_ppm_threshold` | 15 ppm | 10 ppm |
| `precursor_rounding_decimals` | 2 | 2 |
| `min_peaks` | 4，允许恰好 4 个有效峰 | 5 |
| `max_peaks` | 255 | 255 |

原有 `precursor_error_ppm` 保留，新算的带正负号误差写入 `calculated_precursor_error_ppm`。舍入补救只用于实测值落在指定小数网格上的情况，不修改实测前体 m/z，也不把误差改成零。输出还包含 `training_flags`、`ionization_evidence` 和 `fragmentation_evidence`。

结果保存为 `Data/v2/cleaned/training_cleaned.parquet`，问题表保存为 `Data/v2/cleaned/issues/training_cleaned_issues.parquet`。详细统计在 `df_result.attrs['train_cleaning_summary']`。逐步统计包含后来可能被删除的谱，不能把所有步骤的标记数直接相加当成最终标记谱数。

### 4.2 先划分，再建立词表

`new_tools.split_fingerprint_data(df)` 先将 `ingest_lib == 'enveda-np-examples'` 的谱图放入最终验证集，再把其余数据按 `cleaned_inchikey14` 随机划分为约 95% 训练集、5% 内部验证集，默认随机种子 42。同一结构键的所有变体和谱图在剩余数据中属于同一侧，三个输出各自打乱行顺序，保留原索引。

返回顺序为 **`df_train, df_test, df_final_validation`**。`df_test` 是有标签的内部验证集，不是比赛的未知测试集。

最终验证集采用来源划分：其他库中与 `enveda-np-examples` 同键的谱图仍可进入训练或内部验证。这是当前有意保留的设置，用于模拟库结构可能重叠的检索场景；因此最终验证成绩不表示完全未见结构上的泛化成绩。

Notebook 先把三个尚无指纹的输出保存到 `Data/v2/cleaned/` 下的 `train_nofinger.parquet`、`test_nofinger.parquet` 和 `finalval_nofinger.parquet`，再进入指纹计算。

## 5. 四组指纹与共享词表

`new_tools.build_fingerprints(df, ...)` 返回 `df_result, df_issues`，按唯一 `cleaned_smiles` 计算后回填原行。任一头无法生成时，移除对应 SMILES 的所有行并记录原因，不以全零标签冒充成功。

| 输出列 | 定义 | DataFrame 中的存储 |
| --- | --- | --- |
| `fingerprint_morgan2048` | Morgan radius=2，2048 位，忽略手性，不做 count simulation。 | 按 `bitorder='big'` 打包的 256 字节 `bytes`。 |
| `fingerprint_morgan_r0_2` | 半径 0、1、2 的稀疏 Morgan 环境；次数门槛 ≥1、≥2、≥4。 | 排序后的激活位索引，`uint32` 数组。 |
| `fingerprint_morgan_r3` | 仅半径 3 的 Morgan 环境；次数门槛 ≥1、≥2。 | 排序后的激活位索引，`uint32` 数组。 |
| `fingerprint_atom_pair` | 默认原子类型和 1–30 键距离的原子对，忽略手性；次数门槛 ≥1、≥2、≥4、≥8。 | 排序后的激活位索引，`uint32` 数组。 |

后三头按词表展开，不再折叠进固定的 2048 位；维数以词表为准，仍接受 RDKit 稀疏 Morgan ID 的残余哈希碰撞。数组里保存的是词表位索引，不是原始环境 ID。训练组批时才转成当前 batch 的稠密 0/1 标签。

建立词表的规则：每一个“环境 + 次数门槛”至少被 **20 个不同 `cleaned_inchikey14`** 支持才收录。一个键有多个 SMILES 变体时，取各变体计数最大值判断门槛，不按谱图数量重复累计。

```python
# 以下代码及后文示例均以 Scripts 为工作目录。
import new_tools

# df_*_nofinger 是前一步划分后、尚未生成指纹的三个表。
df_train, train_issues = new_tools.build_fingerprints(df_train_nofinger)
vocabulary = df_train.attrs['fingerprint_vocabulary']

df_test, test_issues = new_tools.build_fingerprints(
    df_test_nofinger, vocabulary=vocabulary,
)
df_finalval, final_issues = new_tools.build_fingerprints(
    df_finalval_nofinger, vocabulary=vocabulary,
)

new_tools.save_fingerprint_vocabulary(
    vocabulary, '../Data/v2/cleaned/training/fingerprint_vocabulary.json',
)
```

只在训练表上拟合词表；内部验证、最终验证和候选结构都传入同一份词表。词表以外的环境不会增加新位。`exclude_inchikey14` 只控制拟合频率统计，不负责删除输出行或划分数据。

最终训练文件为 `Data/v2/cleaned/training/{train,test,finalval}.parquet`，同目录保存 `fingerprint_vocabulary.json`。词表保存函数默认不覆盖已有文件；确认需要替换后才传 `overwrite=True`。词表的位顺序、校验标识和 RDKit 版本都需要随数据和模型保留。

## 6. 模型与训练：transformer.ipynb

入口为 `new_tools.transformer.transformer_v1.fit_transformer_v1`。当前模型流程：

```text
逐峰 m/z、前体与碎片差值 → Fourier 编码
峰强度 → sqrt 与 log 特征
两者拼接 → 峰 MLP → 1024 维峰 token

前体 m/z、adduct、极性、碰撞能统计、峰数
→ 条件编码与条件 MLP → 1024 维条件 token

[条件 token, 峰 token ...]
→ 16 层 Transformer（包含峰间质量差的注意力偏置）
→ 四个头分别汇聚单谱信息
  ├─ 单谱表示 → 该头输出 MLP → 单谱指纹 logits
  └─ 多谱融合 Transformer → 同一个输出 MLP → 融合指纹 logits
```

默认最多 255 个峰、16 个注意力头、前馈层 4096 维、每头融合模块 2 层。模型使用 `collision_energy_ev` 的均值、最小值、最大值、数量和缺失标记；不把来源库、仪器、base peak、真实结构键或真实分子式当输入。Fourier 编码在模型前向中完成，无需提前保存 token 或 encoded。每个头的单谱和融合分支共用该头的输出 MLP，四个头之间各自独立。

训练每轮全局打乱结构键，每个键访问一次；每键均匀抽一个 SMILES 变体，再选择 1/2/4/8 张真实谱组成一组，按测量条件轮转抽谱，数量不足时不重复补谱。

- `batch_size` 是训练的谱图组数，`eval_batch_size` 是验证的谱图组数。
- `gradient_accumulation_steps` 决定累计多少批后更新一次；例如 `4 × 8` 是最多 32 组参与一次更新。
- 当前默认损失为 `0.5 × 单谱四头 BCE + 0.5 × 融合四头 BCE`；每头按位平均，默认四头等权。没有 `pos_weight`，也没有候选排序损失。
- 内部验证每轮遍历全部谱图，固定分成最多 8 张一组，再按 SMILES、结构键逐级等权汇总。最佳模型依据单谱与融合 BCE 的平均值选择，越低越好；soft Tanimoto 是辅助监控指标。
- 最终验证只在训练结束恢复最佳模型后运行一次；它不参与每轮选模和早停。

### 新训练示例

```python
from pathlib import Path
import pandas as pd
from new_tools.transformer.transformer_v1 import fit_transformer_v1

data_dir = Path('../Data/v2/cleaned/training')
df_train = pd.read_parquet(data_dir / 'train.parquet')
df_test = pd.read_parquet(data_dir / 'test.parquet')

result = fit_transformer_v1(
    df_train=df_train,
    df_test=df_test,
    df_final_validation=None,
    vocabulary=data_dir / 'fingerprint_vocabulary.json',
    save_dir='../Checkpoints/v2/transformer_v1',
    epochs=150,
    batch_size=4,
    eval_batch_size=4,
    gradient_accumulation_steps=8,
    patience=10,
    min_delta=0.0,
    checkpoint_every=20,
    skip_audit=False,
    device='cuda',
)
```

`df_final_validation` 传 DataFrame 才启用最终验证；传 `None`、`False` 或省略则不需要读取最终验证文件。`skip_audit=True` 跳过三个已提供集合的完整逐谱审计，仍保留分组、标签、词表、续训数据一致性和组批必需检查；它不会关闭最终评分。完整审计默认开启。

默认早停 `patience=10`、`min_delta=0`。`epochs` 是总计划轮数，达到早停条件会提前结束。训练使用 AdamW、warmup 和余弦学习率；默认启用 AMP，在支持的 CUDA 设备上优先使用 BF16，质量 Fourier 相位仍以 float64 计算。

### 自动保存与续训

每次调用在 `save_dir` 下新建 `run_*` 子目录：

| 文件 | 用途 |
| --- | --- |
| `best.pt` | 最佳内部验证轮次的模型，供推理使用。 |
| `last.pt` | 最近完整轮次的状态，含优化器、调度器、随机状态和早停信息，供续训使用。 |
| `epoch_XXXX.pt` | 周期性完整存档；`checkpoint_every=20` 每 20 轮保存，`False` 关闭。 |
| `config.json`、`vocabulary.json` | 本次实际配置、模型与词表信息。 |
| `history.csv`、`issues.csv` | 逐轮指标及准备阶段问题。 |
| `final_validation.json` | 仅启用最终验证时生成的最终指标。 |

`best.pt` 和 `last.pt` 始终保存，关闭周期存档不影响它们。未完成的半轮不保存为 `last.pt`。

```python
# 单独选择续训流程，不要接在一次新训练后无意中再次执行。
# 这里使用 result 中的路径；也可直接填写已有 run 目录的 last.pt。
resumed = fit_transformer_v1(
    df_train=df_train,
    df_test=df_test,
    save_dir='../Checkpoints/v2/transformer_v1',
    resume_from=result['paths']['last'],
    epochs=200,  # 示例：新总轮数；若原计划已跑满，需要提高此值才能继续
    batch_size=8,
    eval_batch_size=8,
    gradient_accumulation_steps=4,
    df_final_validation=False,
    skip_audit=True,
    device='cuda',
)
```

续训时显式提供的训练参数覆盖旧配置，未提供的继承 checkpoint；`epochs` 仍是总轮数，不是追加轮数。`df_final_validation` 和 `skip_audit` 使用本次调用的值。数据内容及顺序、词表和模型架构须与 checkpoint 匹配；改变总轮数、每轮更新次数或 warmup 时会调整学习率计划。使用 `last.pt` 或周期存档续训，继承自上一实验的 `best.pt` 可能仅支持推理。

可查看 `result['training_config']`、`result['resume_changes']`、`result['df_history']` 和 `result['paths']`。单独加载模型使用 `load_transformer_v1(checkpoint_path, device=...)`，返回 `(model, metadata)`，模型已经处于评估模式。

`transformer.ipynb` 同时保留了新训练和续训单元格，应二选一执行；其中硬编码的旧实验路径需要换成自己的路径。修改模块或上传云端新版本后，应重启内核重新导入。

## 7. 候选库：candidate.ipynb

当前候选来自：

- 官方 `smiles_cleaned.parquet`，不是经过全部谱图过滤后的 `training_cleaned.parquet`。谱图不适合训练，不等于其结构不能作为候选。
- `coconut_smiles_cleaned.parquet`。

两者都使用训练阶段的 `fingerprint_vocabulary.json` 调用 `build_fingerprints`。Notebook 把质量列改名为 `exact_mass`，保留清洗后结构键、SMILES、四组指纹以及 `origin`、`ingest_lib`、`id`、原始结构等追溯字段。当前这条 Notebook 流程尚未加入 PubChem。

当前 Notebook 先拼接官方与 COCONUT，再按 **`cleaned_smiles + fingerprint_morgan2048 + exact_mass`** 去重，保留首条，保存为：

```text
Data/v2/cleaned/candidates/official_coconut_candidates.parquet
```

这是 Notebook 当前的去重规则，没有把全部重复来源合并成来源列表，也没有提前把同一 InChIKey14 的所有变体压成一条。按结构键取最高分发生在后续候选排序阶段。`origin/id` 等信息只描述保留下来的代表记录。

候选表里的 `molecular_formula` 目前沿用原始字段；清洗后重新计算的公式是 `cleaned_molecular_formula`。当前排序使用清洗后的精确质量和指纹，不使用这个原始公式字段。

## 8. 预测、排序与本地评分：submission.ipynb

### 8.1 候选排序

`new_tools.predict_submission(df_candidate, test_path, checkpoint_path, ...)` 接收候选 DataFrame、查询谱图 Parquet 路径和四头模型 checkpoint 路径。查询表必须包含 `molecule_id`、峰数组、前体 m/z、adduct、极性和碰撞能。

主要处理顺序：

1. 按训练一致的峰规则去掉前体 +2 Da 以上及低于基峰 0.1% 的峰，处理重复峰，最多保留 255 峰并重新归一化。查询少于 5 峰时会标记保留；不直接套用训练集的整谱删除规则，避免无声丢失待预测分子。
2. 从 checkpoint 加载模型和测量条件映射，计算四头 logits。支持 `single`、`fused`、`both`：单谱模式对所有谱等权平均；融合模式按最多 8 张一组得到组 logits，再按组等权平均；`both` 将两路结果各取一半。
3. 根据前体 m/z 和十种支持的 adduct 推算中性分子质量，包含电子质量修正。默认 `mass_aggregation='union'`，取同一分子各张谱质量窗口的并集。
4. 默认在 10 ppm 内检索候选，无匹配候选数量上限。当前 Notebook 显式使用 **15 ppm**。
5. 每头按 `候选指纹 · logits` 打分，再按 `head_weights` 加权相加；默认四头原始分数等权，不先 sigmoid 或按指纹维度归一。
6. 同一 `cleaned_inchikey14` 的质量命中变体取最高分，每键只占一个名次，输出前 25 个不同键。SMILES 取获胜变体的已有 `cleaned_smiles`，不重新化学标准化；并列用固定规则排序。

四头权重顺序是 Morgan2048、Morgan r0–2、Morgan r3、AtomPair。当前 Notebook 包含 `(1,1,1,1)`、`(0,1,1,1)` 等实验，不代表某组权重已被确认为最优。

`on_insufficient='allow'` 允许不足 25 个候选；`'expand'` 才使用 `expansion_step_ppm` 扩大质量窗口，直至达到至少 25 个不同结构键。`score_chunk_size` 只是计算分块大小，不是候选截断上限。

已有指纹无需重新计算，但必须使用与模型相同的词表。提供的 `candidate_vocabulary` 或候选 attrs 会被校验；完全没有元信息时，当前实现按调用者已确认词表一致处理，并在问题记录中登记这一假设。建议显式传入训练时保存的词表文件，便于核对。

返回表只有两列：`molecule_id` 和 `smiles`。后者按排名用 `;` 连接 SMILES。诊断保存在返回表的 attrs 中，包括 `issues`、`molecule_diagnostics`、`ranking_diagnostics` 和 `inference_summary`。函数不自动写 CSV；如需提交，使用：

```python
df_result.to_csv('../Data/v2/submission/submission.csv', index=False)
```

执行此保存前，应确认 `df_result` 的查询来自官方未知测试集，ID 对应官方样例提交文件；当前 Notebook 默认生成的验证集预测只用于本地评分。

### 8.2 最终验证集的 MRR@25

Notebook 为最终验证集添加 `molecule_id = cleaned_inchikey14`，保存到 `Data/v2/submission/finalval.parquet` 后调用同一个预测函数。评分函数直接接收两个 DataFrame：

```python
from new_tools.test_submission import score_submission

evaluation = score_submission(
    df_predictions=df_result,
    df_finalval=df_finalval,
    truth_id_col='molecule_id',
    truth_key_col='cleaned_inchikey14',
)
print(evaluation['mrr25'])
print(evaluation['top1_accuracy'])
print(evaluation['hit_rate25'])
```

上例的 `df_finalval` 是已添加 `molecule_id` 的表。不指定 `truth_id_col` 时，默认用 `truth_key_col` 同时作为分子 ID 和真实结构键；不会自动猜测 ID 列。

每个预测 SMILES 都由 [official_ik14.py](Scripts/new_tools/official_ik14.py) 转成结构键，再与真实键比较。第一个正确答案在第 r 位，贡献 `1/r`；前 25 位没有命中则贡献 0。所有验证分子等权平均，包括只有一个候选的分子。无效或重复候选保留原排名位置，不因删除它们而抬高后续答案名次。

`evaluation['df_scores']` 保存逐分子名次和倒数名次，`evaluation['df_issues']` 保存候选问题。缺失预测、额外 ID、重复预测 ID 或一个 ID 对应多个真实键时，会抛出 `SubmissionScoringError`，可查看异常的 `df_issues`。这里的 MRR@25 是候选检索与排序的本地评估指标，不是当前模型每轮选 checkpoint 的 BCE 指标。

## 9. 模块职责与结果检查

| 模块 | 主要入口 |
| --- | --- |
| [smiles_cleaning.py](Scripts/new_tools/smiles_cleaning.py) | `clean_smiles`：S1–S12 结构清洗及逐 SMILES 问题表。 |
| [train_cleaning.py](Scripts/new_tools/train_cleaning.py) | `clean_training_spectra`：R1–R10 逐谱清洗及统计。 |
| [fingerprints.py](Scripts/new_tools/fingerprints.py) | `split_fingerprint_data`、`build_fingerprints`、词表保存与加载。 |
| [transformer_v1.py](Scripts/new_tools/transformer/transformer_v1.py) | 数据准备、组批、四头模型、训练、验证及 checkpoint 加载。 |
| [submission.py](Scripts/new_tools/submission.py) | 独立四头模型推理、质量检索和候选排序；无 RDKit、无旧 `tools` 依赖。 |
| [test_submission.py](Scripts/new_tools/test_submission.py) | `score_submission`：按预测 SMILES 的官方结构键计算本地 MRR@25。 |
| [official_ik14.py](Scripts/new_tools/official_ik14.py) | 清洗一致性检查和评分共用的结构键转换。 |

清洗、划分、指纹和评分函数不自动保存数据；Notebook 显式调用 `to_parquet`、词表保存函数或 `to_csv`。训练函数会在指定的保存目录自动写 checkpoint 和日志。

清洗问题表中的 `events` 是列表，筛选某步某种动作应检查列表里的事件，而不是只看最终 `action`：早期被标记的结构或谱图可能在后续步骤被删除。SMILES 清洗问题表按原始唯一 SMILES 汇总，指纹问题表按输入的唯一 `cleaned_smiles` 汇总，训练谱图清洗问题表按输入谱图行汇总，不能直接用这些问题表的行数比较删除谱图数量。

当前 Notebook 还保留了一些实验性检查单元格：候选生成只取 `build_fingerprints` 返回值的第一个表，尚未保存其问题表；训练指纹的问题表也只展示，未保存。需要追溯时应保留并自行保存这些 `df_issues`。`submission.ipynb` 中用布尔条件查看候选的调试单元格应使用 `.loc[条件]`，现有 `.iloc[布尔 Series]` 写法不适合该用途；它不是预测或评分的必需步骤。

有本地测试文件时，可从项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s Scripts/new_tools/tests -p 'test_*.py'
```

测试覆盖结构与谱图清洗、舍入补救、结构划分、四头指纹、模型输入输出、续训参数、审计开关、候选排序和评分。模型测试使用小规模合成样本；运行测试不等于已经在正式数据上验证模型效果。
