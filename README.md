# mmm

階層ベイズによる **Marketing Mix Modeling (MMM)** フレームワーク。

地域レベルの部分プーリング・チャネル別ラグ（Adstock）・飽和（Saturation）を
組み込んだベイズ回帰で、各メディアの貢献度と ROI を推定し、予算配分を最適化する。

実装は **PyMC / pymc-marketing** を軸とする。

---

## クイックスタート

高水準ファサード `MMM` が設定・学習・診断・予測・予算最適化を1つのオブジェクトに束ねる。
学習済み事後分布は `mmm.idata_` でそのまま参照できる。

```python
from mmm import MMM

mmm = MMM(outcome="sales", media=["tv", "digital"], controls=["price"])
mmm.fit(frame, draws=1000, tune=1000)          # NUTS サンプリング

mmm.posterior_predictive_check()               # rmse / r2 / coverage
mmm.predict(new_frame)                          # 事後平均パラメータでの点予測
mmm.response_curve("tv", grid)                  # レスポンス曲線（HDI 付き）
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

---

## 特徴

- **高水準ファサード `MMM`**: 学習・診断・予測・予算最適化を1オブジェクトに集約。
  scikit-learn 互換（`get_params`/`set_params`/`score`/`clone`）
- **変換層**（純 numpy・ユニットテスト済み・`sklearn.pipeline.Pipeline` 対応）
  - Adstock: 幾何減衰 / Weibull（遅延ピーク） / FIR（任意ラグ重み）
  - Saturation: Hill / Logistic / Log / Power
- **階層ベイズモデル**: 地域別の部分プーリング、チャネル別ラグ最大4週、
  階層的 L2（リッジ相当）収縮事前分布で多重共線性を制御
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

**成果物**（`--outdir` 配下）:

| ファイル | 内容 |
|---|---|
| `inference.nc` | 事後分布（InferenceData / NetCDF）— 真実の源 |
| `report.json` | 収束・PPC・予算配分の機械可読サマリ |
| `report.md` | 同内容の人間可読サマリ |

**定期再学習**: `.github/workflows/retrain.yml` が毎週月曜（cron）と手動実行
（`workflow_dispatch`）で pipeline を回し、artifacts をアップロードする。
実データ運用時は `scripts/run_demo.py` のデータ生成部を自前のローダに差し替える。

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
