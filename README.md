# mmm

階層ベイズによる **Marketing Mix Modeling (MMM)** フレームワーク。

地域レベルの部分プーリング・チャネル別ラグ（Adstock）・飽和（Saturation）を
組み込んだベイズ回帰で、各メディアの貢献度と ROI を推定し、予算配分を最適化する。

実装は **PyMC / pymc-marketing** を軸とする。

---

## クイックスタート

`MMM.fit()` / `MMM.run()` が受け取るのは、生データではなく
`preprocess.build_model_frame()` 済みの tidy なモデリングフレーム。
最短の流れは `週次化 -> 欠損補完 -> 学習/診断/最適化`。

```python
from mmm import MMM, WeeklyConfig
from mmm.preprocess import to_weekly, impute, build_model_frame

wcfg = WeeklyConfig(
    sum_cols=("tv", "digital", "sales"),
    mean_cols=("price",),
)

weekly = to_weekly(raw_df, wcfg)
clean = impute(weekly, wcfg)
frame = build_model_frame(
    clean,
    outcome="sales",
    media=["tv", "digital"],
    controls=["price"],
    config=wcfg,
)

mmm = MMM(outcome="sales", media=["tv", "digital"], controls=["price"])
mmm.fit(frame, draws=1000, tune=1000)           # NUTS サンプリング

ppc = mmm.posterior_predictive_check()          # rmse / r2 / coverage
pred = mmm.predict()                            # 学習フレームへの点予測
curve = mmm.response_curve("tv", [0, 10, 20])   # レスポンス曲線（HDI付き）
plan = mmm.optimize_budget(total=100_000)       # 制約付き最適配分
```

`MMM.run(frame, budget_total=...)` は `学習 → PPC → 予算最適化` を一括実行し
`PipelineResult` を返す（`mmm.pipeline.save_artifacts` で永続化）。
低水準の関数 API（`mmm.model` / `mmm.optimize` / `mmm.predict` / `mmm.pipeline`）も
引き続き直接利用できる。

> `import mmm` 時点では PyMC を読み込まない（サンプリングを行うメソッド内で遅延 import）。
> 既存の事後分布からの `predict` / `optimize_budget` は PyMC 不要で動く。

### scikit-learn 互換 API

`MMM` は `sklearn.base.BaseEstimator` / `RegressorMixin` を継承し、
`get_params` / `set_params` / `score` / `sklearn.base.clone` に対応する。
変換層（Adstock / Saturation）は `TransformerMixin` 準拠のトランスフォーマとして
公開され、`sklearn.pipeline.Pipeline` にそのまま載る。

```python
from sklearn.pipeline import Pipeline
from mmm import GeometricAdstock, LogisticSaturation

# spend: (n_weeks, n_channels) のメディア圧。チャネル列ごとに変換。
pressure = Pipeline([
    ("adstock", GeometricAdstock(alpha=[0.4, 0.6], l_max=4)),  # スカラ or チャネル別配列
    ("saturation", LogisticSaturation(lam=1.0)),
]).fit_transform(spend)
```

トランスフォーマ: `GeometricAdstock` / `WeibullAdstock` / `FIRAdstock` /
`HillSaturation` / `LogisticSaturation` / `LogSaturation` / `PowerSaturation`。

### 事前知識の注入：チャネル別の想定売上貢献割合

各メディア（インパクタブルなセールスチャネル）について「売上の何割を生んでいるはず」
という事前の見立てがある場合、それを `media_contribution_prior` に渡すと、
チャネル係数のハイパー事前分布（対数正規 `beta_mu`）の**位置**へ変換され、
事後分布をその見立てへ引き寄せる。

```python
# tv は売上の ~30%、digital は ~10% を生むという事前情報を注入
mmm = MMM(
    outcome="sales",
    media=["tv", "digital"],
    controls=["price"],
    media_contribution_prior={"tv": 0.30, "digital": 0.10},
    coef_shrinkage=0.5,   # 小さいほど見立てへ強く拘束（事前の確信度）
)

# 注入された見立てが各チャネルの beta_mu 位置にどう変換されたか監査（PyMC 不要）
mmm.contribution_prior(frame)   # -> {"tv": <log位置>, "digital": <log位置>}

mmm.fit(frame, draws=1000, tune=1000)
```

- 割合は各 `(0, 1)`、かつ合計 `< 1`（残りは切片・コントロールが説明）。
  指定のないチャネルは従来どおり無情報（`beta_mu` 平均 0）。
- 変換は「参照（事前平均）Adstock + Saturation での平均応答」を用い、
  対数正規 `beta` の事前**中央値**がその想定貢献を再現するよう
  `beta_mu = log(割合 × ȳ / 参照応答)` と設定する（純 numpy・テスト済み）。
- 確信度の調整は `coef_shrinkage`（`beta_mu` の事前 SD）で行う。

---

## 特徴

- **高水準ファサード `MMM`**: 学習・診断・予測・予算最適化を1オブジェクトに集約。
  scikit-learn 互換（`get_params`/`set_params`/`score`/`clone`）
- **前処理 API**: `WeeklyConfig` / `to_weekly` / `impute` / `build_model_frame` で
  生の地域別時系列をモデリング入力へ整形
- **変換層**（純 numpy・ユニットテスト済み・`sklearn.pipeline.Pipeline` 対応）
  - Adstock: 幾何減衰 / Weibull（遅延ピーク） / FIR（任意ラグ重み）
  - Saturation: Hill / Logistic / Log / Power
- **階層ベイズモデル**: 地域別の部分プーリング、チャネル別ラグ最大4週、
  階層的 L2（リッジ相当）収縮事前分布で多重共線性を制御
- **事前知識の注入**: `media_contribution_prior` でチャネル別の想定売上貢献割合を
  係数の事前分布（`beta_mu`）へ変換注入（`coef_shrinkage` で確信度を調整）
- **モデル選択**: LOO-CV / WAIC / 事後予測チェック（PPC）でラグ長・変換形を比較
- **予算最適化**: 事後分布を用いたシミュレーションで ROI / 限界 ROI を評価し最適配分

---

## ディレクトリ構成

```
mmm/
├── src/mmm/
│   ├── __init__.py    # `from mmm import MMM` の公開 API
│   ├── api.py         # 高水準ファサード `MMM`（fit/predict/optimize_budget …）
│   ├── eda.py         # 相関行列 / VIF / CCF（ラグ目安）
│   ├── preprocess.py  # 週次集計・欠損補完・モデリングフレーム構築
│   ├── adstock.py     # Adstock 変換（純 numpy・テスト済み）
│   ├── saturation.py  # Saturation 変換（純 numpy・テスト済み）
│   ├── transformers.py # 上記変換の sklearn 互換ラッパ（Pipeline 対応）
│   ├── model.py       # 階層ベイズモデル（PyMC）
│   ├── predict.py     # 事後平均での決定論的フォワード予測（純 numpy）
│   ├── optimize.py    # 予算最適化（ROI / 限界 ROI）
│   └── pipeline.py    # 学習→最適化→成果物保存の運用エントリ
├── scripts/
│   ├── run_demo.py        # 合成データで pipeline を一気通貫実行（Docker/CI 用）
│   ├── e2e_synthetic.py   # E2E 検証レポート
│   └── funnel_diagnostic.py # 収束病理（funnel）の所在診断
├── tests/             # ユニットテスト
├── notebooks/         # EDA / モデル診断 / 最適化の可視化
├── data/              # raw / processed（実データは git 管理しない）
├── .github/workflows/ # CI + 定期再学習（retrain）
├── Dockerfile
└── pyproject.toml
```

---

## セットアップ

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

最小構成なら `pip install -e .`、ノートブック不要なら `pip install -e ".[dev]"` で十分。

## テスト・静的解析

```bash
pytest              # ユニットテスト + カバレッジ
ruff check src tests
mypy
bandit -r src -ll
```

## Docker

```bash
docker build -t mmm .
docker run --rm -v "$PWD/artifacts:/app/artifacts" mmm   # 合成データで学習→最適化→成果物出力
```

---

## 運用（学習〜最適化の再現実行）

`mmm.pipeline.run_pipeline` が `学習 → 事後予測チェック → 予算最適化` を一括実行し、
`save_artifacts` で成果物を保存する。

```bash
python scripts/run_demo.py --outdir artifacts          # 既定 20 地域
python scripts/run_demo.py --quick --outdir artifacts   # 高速スモーク
```

`scripts/run_demo.py` は合成データを自動生成するので、外部データなしで
Docker/CI/ローカルの動作確認に使える。実運用ではこのスクリプトの
データ生成部を自前ローダに差し替えればよい。

**成果物**（`--outdir` 配下）:

| ファイル | 内容 |
|---|---|
| `inference.nc` | 事後分布（InferenceData / NetCDF）— 真実の源 |
| `report.json` | 収束・PPC・予算配分の機械可読サマリ |
| `report.md` | 同内容の人間可読サマリ |

**定期再学習**: [`.github/workflows/retrain.yml`](.github/workflows/retrain.yml) が
毎週月曜 03:00 UTC と手動実行（`workflow_dispatch`）で pipeline を回し、
artifacts をアップロードする。

> **収束に関する注意**（PLAN §8）: 多地域階層では Hill 飽和の
> `beta × slope × kappa` が1曲線を過剰パラメータ化し NUTS が発散する。
> `saturation_kind="logistic"`（形状1パラメータ）にすると尾根が解消し、
> 部分プーリングのまま 47 地域で発散ゼロ・R-hat<1.1 を達成できる。

---

## パイプライン

```
eda → preprocess → (adstock + saturation) → model → optimize
```

1. **EDA**: 週次集計後、相関 / VIF で多重共線性を確認、CCF でチャネル別ラグの目安を得る
2. **前処理**: 週次グリッドへ整形、メディアは 0 補完・コントロールは補間
3. **変換**: Adstock（ラグ）→ Saturation（逓減）をパラメータ化して適用
4. **推定**: 地域階層モデルを NUTS でサンプリング
5. **検証**: LOO-CV / WAIC / PPC でラグ長・変換形を選択
6. **最適化**: 事後分布から ROI・限界 ROI を計算し予算を再配分

詳細な実装手順と進捗は [PLAN.md](PLAN.md) を参照。

---

## ライセンス

[LICENSE](LICENSE) を参照。
