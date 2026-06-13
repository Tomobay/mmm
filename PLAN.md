# 実装計画（優先順）

階層ベイズ MMM フレームワーク。PyMC / pymc-marketing を軸とする。

## 0. プロジェクト骨子 ✅

- [x] ディレクトリ構成: `src/mmm`, `tests/`, `notebooks/`, `data/`, `.github/workflows/`
- [x] `pyproject.toml`（依存・ruff・mypy・pytest・coverage）
- [x] CI（ruff / mypy / bandit / pytest, Python 3.11–3.12）
- [x] Dockerfile
- [x] README.md / CLAUDE.md

## 1. 変換モジュール（純 numpy・ユニットテスト） ✅

- [x] `adstock.py`: 幾何減衰 / Weibull / FIR
- [x] `saturation.py`: Hill / Logistic / Log / Power
- [x] `tests/test_adstock.py` / `tests/test_saturation.py`（38 tests green）

## 2. EDA & 前処理

- [ ] `preprocess.to_weekly` — 週次集計（W-MON）・地域別 reindex
- [ ] `preprocess.impute` — メディア 0 補完 / コントロール時間補間
- [ ] `preprocess.build_model_frame` — tidy 整形・`region_idx`・NaN 検証
- [ ] `eda.correlation_matrix` / `eda.vif` — 多重共線性スクリーニング
- [ ] `eda.ccf_lags` — チャネル別 CCF でラグ目安
- [ ] `tests/test_preprocess.py`（合成データ）
- [ ] `notebooks/01_eda.ipynb`

## 3. 階層ベイズ実装

- [ ] `model.build_model` — PyMC モデル（地域部分プーリング, non-centered）
  - [ ] チャネル別 Adstock（ラグ最大4週）+ Saturation
  - [ ] 階層的 L2 収縮事前分布（`coef_shrinkage`）
- [ ] `model.fit` — NUTS サンプリング → `InferenceData`
- [ ] スモークテスト（小さな合成データでサンプリング完走）

## 4. 正則化と識別性

- [ ] 階層的収縮の事前分布スケール調整ガイドライン
- [ ] 強共線性時の変数削減 / グルーピング / 主成分の手順を `eda` に補助関数追加

## 5. 検証・選択

- [ ] `model.loo_compare` — LOO-CV / WAIC（arviz.compare）
- [ ] `model.posterior_predictive_check` — PPC 指標
- [ ] ラグ長・変換形の選択を notebook 化（`notebooks/02_model.ipynb`）

## 6. 予算最適化

- [ ] `optimize.response_curve` — 事後分布のレスポンス曲線（HDI 付き）
- [ ] `optimize.marginal_roi` — 限界 ROI
- [ ] `optimize.optimize_budget` — 制約付き最適配分（scipy SLSQP）
- [ ] `notebooks/03_budget.ipynb`

## 7. 運用

- [ ] Docker イメージで学習〜最適化を再現実行できるエントリポイント
- [ ] スケジューラ（cron / Actions schedule）で定期再学習
- [ ] 成果物（InferenceData / レポート）の保存方針

---

### 現状

骨子（0）と変換層（1）が完成・テスト green。次は **2. EDA & 前処理** から着手。
