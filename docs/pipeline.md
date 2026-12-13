# RECAP 操作指南

RECAP 根据术前六序列 MRI 和临床资料评估肝细胞癌切除术后的无复发生存（RFS）。从手术日算起，首次复发或全因死亡以先发生者为准。术后 H&E 仅在训练时提供患者级参照，术前推理不需要切片或随访信息。

本仓库提供研究代码、输入模板和软件测试，不包含患者资料、训练权重或临床验证结果。正式训练需使用获授权的模型、经审核的影像和随访记录。

## 1. 先验证软件环境

从仓库根目录运行以下 PowerShell 命令。使用已有环境时可跳过前两行。每次运行请指定一个新输出目录。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m recap_rfs demo --out outputs/demo
.\.venv\Scripts\python.exe -m pytest -q
~~~

下文的 `recap-rfs` 代表激活环境后安装的命令，也可以直接写成 `.\.venv\Scripts\python.exe -m recap_rfs`。演示训练采用小型三维卷积网络。真实配置使用外部 MARS 接口，不会自动切换到演示网络。

## 2. 建立患者清单

先按患者划分开发集和独立评估集。患者编号须去标识化、跨中心唯一，建议使用中心前缀，并将带前导零的编号按文本保存。多次扫描、多张切片或多个病灶均不能造成同一患者跨组。原始资料留在受控目录，仓库中的 [CSV](../data/) 只示范格式。可将私有配置和清单放入 Git 忽略的 local 目录。

| 字段 | 约定 |
|---|---|
| patient_id | 患者级唯一编号，大小写不同仍按重复处理 |
| center | 中心标识，用于分中心报告 |
| split | train 用于拟合。val、test、external 分开用于评估 |
| RFS_time | 从手术到首个复合终点事件或右删失的月数，须大于 0 |
| RFS_event | 首次复发或全因死亡记 1，右删失记 0 |
| first_event_type | 选填整列。recurrence 表示先复发，death 表示复发前死亡，censored 表示右删失。提供时每例均须填写并与 RFS_event 一致 |
| female | 女性编码为 1，男性为 0，与临床模型中的对照方向一致 |
| albi_score | 术前连续 ALBI 评分，允许负值。请勿填入 ALBI 分级 |
| diameter_cm | 术前最大肿瘤直径，单位 cm |
| tumour_count | 术前肿瘤数，正整数。模型采用至少 2 个与 1 个的二分类变量 |
| afp_ng_ml | 术前 AFP 原值，单位 ng/mL，取自然对数。零值或低于检出限的记录须按预先约定处理 |
| T1WI、T2WI、DWI、AP、PVP、DP | 同一患者同一目标病灶的六个独立张量文件，模型按表中顺序读取 |
| he_slide_embeddings | 训练患者一张或多张 H&E 的全切片向量，路径以半角分号分隔。预测时省略整列 |

先在受控环境内核定首次事件。当患者先复发后死亡时，以首次复发时间计，避免重复计入死亡。对同日且顺序不清的记录，按研究方案先行判定。未发生复发或死亡者按方案在末次确认无事件的时间右删失。只有复合结局时，请省略 first_event_type 列。程序不会从死亡状态推断复发，也不会从影像预测事件类型。

清单示例见 [recap_manifest.example.csv](../data/recap_manifest.example.csv)。相对输入路径以 CSV 或 YAML 的所在目录为准。合并清单使用绝对路径，换机后需重新合并。程序检查重复编号、重复张量路径、重复切片、配对关系及随访格式。不同文件名下的同一影像和不同编号下的同一患者仍需单独核查。

## 3. 准备影像与病理

### A. 术前 MRI

已有六序列标准化裁剪时可直接使用。支持 NPY、NPZ 的 volume 字段及受信任的 PyTorch 张量。单个序列形状为 [D,H,W] 或 [1,D,H,W]。同一批次所有序列需使用一致的形状、体素方向和空间参照。

从原始 NIfTI 开始时，先取得经过核查的 PVP 期目标病灶二值掩膜。已有分割结果可跳过第一步。使用本地 nnU-Net v2 时，将 DATASET_ID 换成实际模型编号，并核对折数和配置。脚本需要环境中可运行的 nnUNetv2_predict 和对应的 nnUNet_results。

~~~bash
python scripts/run_tumor_segmentation.py --cases-csv local/segmentation_cases.csv --model-dir local/segmentor --dataset-id DATASET_ID --configuration 3d_fullres --fold 0 --output-dir outputs/segmentation --output-csv outputs/masks.csv
~~~

把审核后的二值掩膜路径按患者写入 [mri_cases.csv 的 mask_path 列](../data/mri_cases.example.csv)。多标签输出应先选定肿瘤标签，多灶病例需按研究方案选定目标病灶。空掩膜或多类别掩膜会报错。

~~~bash
python scripts/preprocess_mri.py --cases-csv local/mri_cases.csv --output-dir outputs/crops --output-csv local/images.csv
~~~

预处理先重采样，随后把其余五个序列刚性配准到 PVP，按同一掩膜中心裁剪。默认体素间距按 XYZ 方向为 1.5、1.5、3.0 mm，网络输入轴序为 ZYX，默认裁剪尺寸为 96 × 160 × 160。掩膜区域第 1 和第 99 百分位数用于强度截断，随后对截断后的整幅体数据做标准化。须对照实际 MARS 权重的方向、尺寸和强度要求核定参数，并人工复核配准质量。这里的裁剪尺寸与 nnU-Net 的分割训练块是两个独立参数。

### B. H&E 表征

复制 [recap.yaml](../configs/recap.yaml) 到 local/recap.yaml，填写授权的 Prov-GigaPath 和 MARS 源码及权重路径。H&E 输入清单只纳入训练患者，格式见 [slides.example.csv](../data/slides.example.csv)。有合规的全切片特征时可跳过提取。

~~~bash
python scripts/extract_gigapath_slide_embeddings.py --config local/recap.yaml --slides-csv local/slides.csv --output-dir outputs/he
recap-rfs manifest --mri local/images.csv --cohort local/cohort.csv --slides outputs/he/slide_embedding_manifest.csv --out local/patients.csv
~~~

提取脚本沿用 PAIR 的本地 gigapath.pipeline 接口，调用图块编码器和全切片编码器，读取 last_layer_embed。每张切片必须对应一个长度为 slide_dim 的向量。向量表至少含 patient_id、stain 和 embedding_path。训练时按患者以门控注意力汇聚多张切片，通过生存损失学习患者级表征，随后冻结病理网络。外部切片编码器和图块编码器的权重不在该步骤更新。

## 4. 训练与消融

MARS 工厂按 `包.模块:函数名` 解析，无参调用后须返回单序列 PyTorch 模块。每路输入形状为 [B,1,D,H,W]。支持 [B,F]、[B,N,F]、[B,C,D,H,W] 输出，也支持特征列表或含 features、embedding、last_hidden_state 的字典。各尺度池化并拼接后的单路宽度应等于 feature_dim。权重严格匹配。代码以同一份参数初始化六个可独立更新的编码器。

~~~bash
recap-rfs train --manifest local/patients.csv --config local/recap.yaml --alignment paired --device cuda --out outputs/paired
recap-rfs train --manifest local/patients.csv --config local/recap.yaml --alignment none --device cuda --out outputs/no_he
recap-rfs train --manifest local/patients.csv --config local/recap.yaml --alignment shuffled --device cuda --out outputs/mismatched
~~~

三次训练均使用同一训练集和 MRI 初始化。paired 使用同一患者的病理表征。none 跳过病理模型。shuffled 对训练集病理向量作固定随机错配，每位患者均匹配到其他患者。只需要 MRI 评分时可另加 `--mri-only`，该参数只控制是否拟合联合 Cox 模型。

六路特征拼接并投影为患者 MRI 表征，分出 RFS 预测头和训练期对齐头。总目标为 Breslow 处理并列事件的 Cox 负部分对数似然加权叠加余弦距离的幂次项。默认对齐权重为 0.10，指数为 3，均为开发初始值。每个训练轮次先获得完整训练集的风险分数和损失梯度，再按相同顺序逐批回传。MRI 网络的 dropout 和批统计更新在两遍中都关闭。训练时不要加入两遍不一致的随机增强。

临床对照模型 Clinical-only（C1）纳入性别、肿瘤最大径、多发性、ln(AFP) 和连续 ALBI 评分。RECAP-Clinical（C2）在同一组变量上加入 RECAP-MRI 评分。两个 Cox 模型分别在训练集完成标准化和拟合，均按 Breslow 方法处理并列事件。代码使用训练集内的 MRI 预测值，可能造成乐观偏倚。任何超参数选择和阈值调整都应与独立测试集隔离。

## 5. 术前预测与无复发生存评估

~~~bash
recap-rfs predict --manifest local/preoperative.csv --checkpoint outputs/paired/recap.pt --device cuda --out outputs/predictions.csv
recap-rfs evaluate --predictions outputs/predictions.csv --followup local/followup.csv --months 12 24 36 48 60 --min-controls 10 --out outputs/evaluation
~~~

预测清单见 [preoperative.example.csv](../data/preoperative.example.csv)，评估表见 [followup.example.csv](../data/followup.example.csv)。只提供 MRI 时，预测也应加 `--mri-only`。已有全队列清单时，预测和评估可分别通过 `--split test` 或 `--split external` 选取相同子集。换机后可用 `--mars-repo` 指定可信源码位置。请将 training.local.json 与 recap.pt 一并私密保存，以启用已见训练编号检查。散列编号仍属敏感资料。

- RECAP-MRI、RECAP-Clinical 和 Clinical-only 输出对数相对风险。高分表示估计的复合事件风险较高。没有基线生存函数时，不能直接换算成指定年份的复发概率。
- 默认按各模型训练评分中位数确定截点，严格高于截点记为 high，其余记为 low。预测时沿用训练截点。该规则是代码默认值，使用前应与研究方案核对。
- 每个中心均单独计算指标。短随访中心可加 `--windows local/windows.csv`，格式见 [windows.example.csv](../data/windows.example.csv)。例如，若仅报告第 1、2 年 AUC 且风险曲线截至 36 个月，将该中心的 last_auc_month 写为 24，last_curve_month 写为 36。评估清单中的中心代码须与窗口表一致。未指定窗口的中心使用原随访。

| 结果文件 | 读法 |
|---|---|
| performance.csv | 分模型、分中心列出样本数、复合事件数、Harrell C 和时间依赖 AUC。默认评估第 12、24、36、48、60 个月。删失分布在各中心内用反向 Kaplan–Meier 估计。超出窗口、无病例、有效对照少于 10 人或删失生存概率低于 0.05 时，AUC 记为 NA |
| stratified_c_index.csv | 汇总各中心内部的一致病例对和可比较病例对，计算分层 C 指数，避免跨中心配对 |
| km.csv | 按模型和风险组报告各时间点的风险集、复发或死亡事件数、删失数及 KM 无复发生存率 |
| cumulative_incidence.csv | 仅在有首事件类型时输出。用 Aalen–Johansen 法估计首次复发的累积发生率，同时列出复发前死亡的累积发生率。两个累积发生率与同期 RFS 之和为 1 |

复发前死亡在 RFS 分析中计为事件，在单独评估首次复发时计为竞争事件。曲线窗口之外的随访在窗口末端作行政删失。窗口不会改变全程 C 指数。以上结果均为点估计。

## 6. 正式运行前的复核

核对授权范围、中心划分、首事件判定、目标病灶选择、随访窗口、体素方向及外部模型版本。先在少量获授权样本上检查全流程接口与显存。CPU 测试仅验证代码行为。患者信息、影像、切片、私有清单、日志和权重均应留在本地受控环境。
