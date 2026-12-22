# Final Version (`V4`: `r121_f50_ens3_varcon`) — 最终代码与全阶段测试结果归档

本目录仅保留最终版本 **`V4` (`r121_f50_ens3_varcon`)** 所需的纯净源代码（17 个 `.py` 文件，零冗余旧版代码、零语法错误、零内部未解析依赖），并完整保留了 **`V1 / V2 / V3 / V4` 全部四个版本的测试结果**（80 张 Test20 图像、官方提交回执、A 折与训练集全量指标台账、四版本横向视觉对比图及自动化验证测试报告）。

---

## 1. `V1 -> V2 -> V3 -> V4` 全阶段测试结果总表

| 版本 | 对应最优里程碑 | 核心升级 | 训练集总体 (Train)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ | A 折 (`Dist8`, 8 图)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ | 线上 `Test20` (20 图)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`V1`** | `V4.0` (`d1a7beb8...`) | Deep SfM + 5 模型集成 + E6 曝光 + 3 近邻 IBR | `31.8619 / 0.97903 / 0.01490` *(全 50 图实测)* | `25.8202 / 0.85942 / 0.09847` | `26.8850 / 0.88519 / 0.05594` |
| **`V2`** | `dec14_cal` | 1.8x 径向镜头标定 + SE(3) 外参精修 + 逐相机曝光 + 门控 Difix | `36.4258 / 0.98206 / 0.00818` *(全 50 图实测)* | `28.1569 / 0.90221 / 0.06745` | `27.9701 / 0.89563 / 0.04524` |
| **`V3`** | `R121` *(含 `R35`+`R42`)* | 共识亚像素 IBR + 双学生蒸馏 + 台阶/材质局部几何对齐 | `37.6352 / 0.98521 / 0.00606` *(42 图标定辐射场实测)* | `28.8573` *(R35 起步 `28.4513 / 0.90670 / 0.06297`)* | `28.2088 / 0.89878 / 0.04033` |
| **`V4`** | **`r121_f50_ens3_varcon`** (`d4c0d534...`) | **V3 底座 + 全量 50 图 `VGGT-1B & DA3-GIANT-1.1` 三模型 (`ens3`) + 方差守恒融合 (`VarCon`)** | **`35.4284 / 0.97423 / 0.00895`** *(42 图防过拟合甜点主干实测)* | **`28.4673 / 0.90713 / 0.06382`** *(A 折冻结 R35 底座净增 `+0.0160 dB`)* | **`28.2463 / 0.89955 / 0.04082`** |

> 完整明细与答辩口径详见 [METRICS_LEDGER.md](./METRICS_LEDGER.md) 与 [metrics_ledger.json](./metrics_ledger.json)。

---

## 2. 目录结构

```text
Final_r121_f50_ens3_varcon/
├── README.md                                       # 本说明文档
├── METRICS_LEDGER.md                               # V1-V4 全量指标台账（Train + Fold A + Test20）
├── metrics_ledger.json                             # 结构化指标数据（可直接作图）
├── verify_package.py                               # 自动化代码静态检查、VarCon 单元测试与图像校验脚本
├── images_test20/                                  # V4 最终提交的 20 张 Test20 图像（000001.png - 000020.png）
├── code/
│   └── V4_vggt_da3_ens3_varcon/                    # 仅保留 V4 必需的 17 个纯净 .py 源码
│       ├── extract_full50_dual_priors_4090.py      # 全量 50 图 VGGT-1B + DA3-GIANT-1.1 双几何先验提取
│       ├── train_full50_ens3_4090.py               # 全量 50 图 ens3 三模型训练入口
│       ├── train342_vggt_deep_sharp.py             # 成员 1 (0.40): 锐利表面 2DGS
│       ├── train342_vggt_dual.py                   # 成员 2 (0.30): 双先验表面 2DGS
│       ├── vol308_vggt_dual.py                     # 成员 3 (0.30): 双先验体渲染 3DGS
│       ├── fuse_r121_f50_ens3_varcon.py            # V4 误差门控与局部方差守恒（VarCon）最终融合脚本
│       └── (core304/geo304/color304/305/exposure306/field306/local306/sensor298/warp312/train342/vol308.py)
└── test_results/                                   # V1 / V2 / V3 / V4 全部测试输出与验证证据
    ├── V1_test20/                                  # V1 (V4.0) 20 张 Test20 渲染图
    ├── V2_test20/                                  # V2 (dec14_cal) 20 张 Test20 渲染图
    ├── V3_test20/                                  # V3 (R121) 20 张 Test20 渲染图
    ├── V4_test20/                                  # V4 (r121_f50_ens3_varcon) 20 张 Test20 渲染图
    ├── compare_V1_V2_V3_V4_test20.jpg              # V1-V4 四版本代表视角横向对比图（可直接贴 PPT）
    ├── receipts/                                   # V1/V2/V3/V4 官方提交回执、manifest 与 A 折评分 JSON
    ├── VERIFICATION_REPORT.md                      # 自动化测试实跑通过报告
    └── verification_report.json                    # 自动化测试结构化结果
```

---

## 3. 一键复跑验证测试

在本地任意具备 `numpy` / `scipy` / `Pillow` 的 Python 环境下直接执行：

```bash
python3 verify_package.py
```

脚本会自动执行：V4 全部 17 个 `.py` 的语法编译检查、内部模块零缺失依赖闭环检查、`fuse_varcon` 算法数值恒等性与高频方差守恒单元测试、V1-V4 共 80 张 Test20 图像的分辨率/通道/完整性/SHA256 校验，以及全部官方回执 JSON 合法性校验。
