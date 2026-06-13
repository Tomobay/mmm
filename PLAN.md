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

## 7. E2E 検証（合成データ） ✅

- [x] `scripts/e2e_synthetic.py` — 階層合成データ生成 → `preprocess → eda → fit →
      posterior-predictive → optimize` を一気通貫で実行しレポート出力
  - 仕様: 週次104週 / 47地域 / 6チャネル / 幾何アドストック（ラグ4）/ Hill飽和 / 地域部分プーリング
  - `--quick`・`--regions`・`--tune`・`--draws`・`--target-accept` で規模/サンプラを調整可
- [x] `tests/test_e2e_synthetic.py` — 同パイプラインの統合スモーク（`pymc` マーカー, 6 tests green）
- 検証結果:
  - データ段: 平衡・NaN なしフレーム、CCF が channel→sales 強相関（0.5–0.64）でラグ繰越を検出、VIF 1.4–3.1
  - 回復（事後平均）: チャネル重要度の順位回復 Spearman 0.66–0.83 / PPC r2≈0.72 / 予算は完全配分し限界 ROI 均等化
  - **収束の限界（要対応の知見）**: 非心化済みでも `beta_sigma` 階層 funnel が深刻。
    6地域 tune=2000/ta=0.95 でも発散 58%・R-hat≈2.3、47地域では ta=0.9 で 100%・ta=0.99 でも 62%。
    点推定は有効だが信頼区間は信頼できない → §8 で再パラメータ化が必要
  - **スケール前提**: モデルの係数事前分布は O(1) スケールの outcome を仮定。
    仕様の baseline≈1000 はそのままだと振幅を係数で吸収できずアンダーフィット→サンプリング崩壊するため、
    生成器側で outcome を O(1)–O(10) にリスケール（構造は保持）

## 8. モデル頑健性（funnel 対策・未着手）

- [ ] `beta_sigma` ハイパー事前分布の縮小、または部分中心化（partially-centered）βで funnel 緩和
- [ ] 地域あたりデータが弱い場合のプーリング強化（弱識別な per-region β の退化対策）
- [ ] 47地域規模で R-hat<1.1・発散≈0 を達成する設定の確立

## 9. 運用

- [ ] Docker イメージで学習〜最適化を再現実行できるエントリポイント
- [ ] スケジューラ（cron / Actions schedule）で定期再学習
- [ ] 成果物（InferenceData / レポート）の保存方針

---

### 現状

骨子（0）〜予算最適化（6）＋ E2E 検証（7）が完成・テスト green（107 tests: 非 PyMC 96 +
PyMC マーカー 11 件＝モデルスモーク 5 + E2E 6、カバレッジ 80%）。E2E でパイプライン全段の疎通と
小〜中規模での真値回復を確認した一方、**47地域規模の階層 funnel 発散**を発見（§8 で対応）。
次は **8. モデル頑健性**（funnel 対策）→ **9. 運用**。

依存は `numpy<2` / `matplotlib<3.10` をアンカーに整合スナップショット（pymc 5.15.1 / pytensor 2.22.1 / arviz 0.23.4 / pymc-marketing 0.10.0）で固定。
