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

## 2. EDA & 前処理 ✅

- [x] `preprocess.to_weekly` — 週次集計（W-MON）・地域別 reindex
- [x] `preprocess.impute` — メディア 0 補完 / コントロール時間補間
- [x] `preprocess.build_model_frame` — tidy 整形・`region_idx`・NaN 検証
- [x] `eda.correlation_matrix` / `eda.vif` — 多重共線性スクリーニング
- [x] `eda.ccf_lags` — チャネル別 CCF でラグ目安
- [x] `tests/test_preprocess.py` / `tests/test_eda.py`（合成データ, 18 tests green）
- [x] `notebooks/01_eda.ipynb`

## 3. 階層ベイズ実装 ✅

- [x] `model.build_model` — PyMC モデル（地域部分プーリング, non-centered）
  - [x] チャネル別 Adstock（ラグ最大4週, geometric/weibull）+ Saturation（logistic/hill）
  - [x] 階層的 L2 収縮事前分布（`coef_shrinkage`）— log-normal 非心化で β>0
- [x] `model.fit` — NUTS サンプリング → `InferenceData`
- [x] スモークテスト（小さな合成データでサンプリング完走, `tests/test_model.py`, `pymc` マーカー）

## 4. 正則化と識別性 ✅

- [x] `eda.recommend_shrinkage` — VIF から `coef_shrinkage` 事前分布スケールを推奨
- [x] 強共線性時の補助関数を `eda` に追加:
  - [x] `drop_collinear` — VIF を逐次再計算し閾値超過の最悪列を貪欲除去
  - [x] `group_collinear` — `|相関|` 連結成分でチャネルをグルーピング
  - [x] `principal_components` — 標準化 + SVD（純 numpy）で主成分化
- [x] `tests/test_eda.py`（13 tests 追加 green）

## 5. 検証・選択 ✅

- [x] `model.loo_compare` — LOO-CV / WAIC（`arviz.compare`, rank 付き）
- [x] `model.posterior_predictive_check` — rmse / mean_residual / coverage / r2 指標
- [x] `tests/test_model_selection.py`（合成 InferenceData, 9 tests green, PyMC 非依存）
- [x] ラグ長・変換形の選択を notebook 化（`notebooks/02_model.ipynb`）

## 6. 予算最適化 ✅

- [x] `optimize.response_curve` — 事後分布のレスポンス曲線（HDI 付き）
- [x] `optimize.marginal_roi` — 限界 ROI（中心差分・事後分布）
- [x] `optimize.optimize_budget` — 制約付き最適配分（scipy SLSQP）
  - 定常状態仮定: 正規化 adstock は持続出稿の定常レベルを保つため配分は飽和レスポンスに帰着
  - `model.build_model` が `media_scale`（出稿→飽和入力の倍率）を constant_data に永続化
- [x] `tests/test_optimize.py`（合成 InferenceData, 19 tests green, PyMC 非依存）
- [x] `notebooks/03_budget.ipynb`

## 7. 運用

- [ ] Docker イメージで学習〜最適化を再現実行できるエントリポイント
- [ ] スケジューラ（cron / Actions schedule）で定期再学習
- [ ] 成果物（InferenceData / レポート）の保存方針

---

### 現状

骨子（0）〜予算最適化（6）が完成・テスト green（101 tests: 非 PyMC 96 + PyMC スモーク 5 件は `pymc` マーカー、カバレッジ 80%）。次は **7. 運用**（エントリポイント / 定期再学習 / 成果物保存）。

依存は `numpy<2` / `matplotlib<3.10` をアンカーに整合スナップショット（pymc 5.15.1 / pytensor 2.22.1 / arviz 0.23.4 / pymc-marketing 0.10.0）で固定。
