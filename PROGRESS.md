# PawMatch 进度（2026-12-19 phase 3）

## 已完成
- 特征工程：浏览器逻辑回归 AUC 0.654→0.718，HistGB 0.698→0.747（5折CV，编码折内拟合防泄漏）；未见救助者 GroupKFold ≈0.68（诚实口径，增益大头来自救助者历史）
- web/model.json 18KB，JS/Python 特征 parity 最大差 1.1e-16，tests 全过（spearman 0.880）
- Web 打磨：390px 响应式、无障碍（焦点环/aria/对比度>9:1）、赞助流程完整（自定义金额/收据/撤销/历史/localStorage）、成本面板实测页面 55.2KB/gzip 17.7KB
- 提交材料：submission/writeup.md（phase 3 后 1,436 词 wc -w，上限 1,500）、video-script.md 3分钟分镜、README 润色（指标已刷新）
- 本地 git 仓库已初始化并提交（未建远程、未发布）
- **Phase 3 分析**（`ml/phase3_analysis.py` → `ml/phase3_metrics.json`，全部 OOF、复用 train.py pipeline，AUC 与 metrics.json 完全复现 0.7184/0.747；结论已写入 README 与 writeup）：
  - 校准：逻辑回归 ECE 0.012、Brier 0.214（基准率 0.250）、最大分箱差 2.5pp；HistGB ECE 0.007、Brier 0.204。Platt/isotonic 用 OOF 上第二层 5 折诚实评估均无收益（Platt Brier 不变、ECE 变差；isotonic ECE 降至 0.004 但 Brier/logloss/AUC 变差）→ **不加校准器，浏览器模型不变**
  - 切片：狗 0.718 / 猫 0.712，免费 0.715 / 收费 0.736；最弱为无照片 0.635（n=341，均值预测准确但组内排序差）、3–5 月龄 0.677（n=3,670）、≤2 月龄 0.683；各切片校准偏差均 <0.5pp
  - 曝光覆盖模拟（离线、非因果）：10% 预算下覆盖真实等 31 天+ 宠物比例——随机 10.0%、原始顺序 9.5%、风险加权抽样 11.4%、确定性 top-K 16.8%（precision 83.5%）；5%/20% 预算 top-K 为 8.9%/31.3%。比例抽样稀释预算，支持站点确定性排序

## 待逍遥哥确认/本人
- 建公开 GitHub 仓库 + 部署免费静态托管（需他确认后执行）
- Kaggle 官方 starter 数据下载复跑（需账号）、Notebook 发布、视频实拍、最终提交
- 390px 真机视觉确认

## 截止
2027-03-01 07:59 北京时间，内部目标 2/26
