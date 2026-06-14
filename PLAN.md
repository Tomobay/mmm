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
- [x] **スケーリング規約**: メディアは飽和関数の前提（非負・原点で0）を守るため
      **min-max [0,1] 正規化**（z スコア標準化は負値を生むため不可）。コントロールは標準化。
      実装は `model._prepare_panels`（メディア max スケール / コントロール標準化）。
      これにより飽和の半飽和点 `kappa`/`mu` の事前を観測域 [0,1] に合わせられる。
- [x] `eda.correlation_matrix` / `eda.vif` — 多重共線性スクリーニング
- [x] `eda.ccf_lags` — チャネル別 CCF でラグ目安
- [x] `tests/test_preprocess.py` / `tests/test_eda.py`（合成データ, 18 tests green）
- [x] `notebooks/01_eda.ipynb`

## 3. 階層ベイズ実装 ✅

- [x] `model.build_model` — PyMC モデル（地域部分プーリング, non-centered）
  - [x] チャネル別 Adstock（ラグ最大4週, geometric/weibull）+ Saturation
  - [x] **飽和の既定は `logistic`（形状1パラメータ）**。Hill は識別性が低いためオプション扱い
        （使う場合は `kappa` を観測域中央値付近・`slope` を1近傍に寄せた情報的事前が必須／§8）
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

- [x] `model.prior_predictive_check` — **fit 前の必須チェック**: 事前予測が観測域を覆うか
      （coverage / `covers_data`）。事前が狭すぎ／スケール不整合を早期検出（§8 のスケール落とし穴対策）。
      `pipeline.run_pipeline` が既定で実行しレポートに記録。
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

## 8. モデル頑健性（funnel 対策） ✅

- [x] `beta_sigma` ハイパー事前分布スケールを設定可能化（`beta_sigma_scale`, 既定 0.25）
- [x] プーリング強度を設定可能化（`pooling="partial"|"complete"`）— complete は per-region β を消し funnel 根絶
- [x] **funnel の根本原因を特定**（`scripts/funnel_diagnostic.py`・per-param 診断）:
      真因は `beta_sigma` 階層ではなく **Hill 飽和の `beta×slope×kappa` 過剰自由度の尾根**。
      complete プーリング（β階層を完全除去）でも発散63%が残存し、intercept 階層は funnel でない
      （`intercept_sigma` 発散時/正常時で平均一致）。`hill_kappa~HalfNormal(1)` が kappa>1 を許し
      観測域外 half-saturation と β がトレードオフ。
- [x] **解決策: `saturation_kind="logistic"`（形状1パラメータ）で尾根を除去**。
      6地域で partial/complete とも発散 0%（Hill は同条件 63%）。
- [x] **47地域規模で達成（§8.3）**: partial pooling + logistic, tune=1000, target_accept=0.95 で
      **発散=0 / max R-hat=1.010 / Spearman=0.943 / PPC r2=0.949 / coverage=95.2%**
      （Hill は ta=0.9 で100%・ta=0.99 でも62%発散だった）。信頼区間が初めて較正された。
- [x] `tests/test_model.py::TestFunnelMitigation`（pooling/beta_sigma_scale 知見 + logistic 発散率回帰, 8 tests）

## 9. 運用 ✅

- [x] `src/mmm/pipeline.py` — 学習→PPC→予算最適化を一括実行（`run_pipeline`）、
      成果物保存（`save_artifacts`: InferenceData=NetCDF + report.json + report.md）。
      report 組立・保存は PyMC 非依存でユニットテスト可能。
      **fail-closed**: 未収束 posterior（`is_converged`: R-hat<1.1 かつ発散率<1%）では予算最適化を保留。
- [x] `scripts/run_demo.py` — 合成データで一気通貫実行する薄いエントリ（Docker CMD / CI 用）
- [x] Docker CMD を再現実行（`run_demo.py --quick`）に更新
- [x] `.github/workflows/retrain.yml` — 毎週月曜 cron + 手動実行で再学習し artifacts をアップロード
- [x] `tests/test_pipeline.py`（report/保存/収束ゲート, 16 + pymc 2 tests）

---

### 現状 — 全項目完了 ✅

骨子（0）〜運用（9）まで全て完成・テスト green（135 tests: 非 PyMC 113 + PyMC マーカー 22、
カバレッジ 80%）。

**§8 funnel の決着**: 診断により真因は `beta_sigma` 階層ではなく **Hill 飽和の
`beta×slope×kappa` 過剰自由度の尾根**と特定。`saturation_kind="logistic"` を既定化して尾根を除去し、
**47地域・partial pooling で発散=0 / R-hat=1.010 / Spearman=0.943 / PPC r2=0.949 / coverage=95.2%**
を達成（Hill は ta=0.99 でも62%発散だった）。信頼区間が初めて較正された。

**§9 運用**: `pipeline.run_pipeline`（prior predictive → fit → PPC → 予算最適化、未収束時は
fail-closed）+ `save_artifacts`（NetCDF + JSON + MD）+ Docker CMD + 週次 retrain workflow。

レビュー由来の堅牢性修正も反映: SLSQP 失敗の握りつぶし解消、未収束 posterior での最適化を保留。

依存は `numpy<2` / `matplotlib<3.10` をアンカーに整合スナップショット（pymc 5.15.1 / pytensor 2.22.1 / arviz 0.23.4 / pymc-marketing 0.10.0）で固定。

### 今後の拡張候補（任意・本 PLAN 範囲外）

- Hill を残す場合のチャネル別情報的事前（`kappa~Normal(median,0.1)`, `slope~LogNormal(0,0.25)`）と弱階層化
- 飽和パラメータのチャネル間共有 / 弱階層化オプション
- 全国予算最適化の2段配分（現状は地域指定が前提）
- adstock/saturation と `pymc_marketing` テンソル演算の parity test
