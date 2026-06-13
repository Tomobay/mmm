# mmm

階層ベイズによる **Marketing Mix Modeling (MMM)** フレームワーク。

地域レベルの部分プーリング・チャネル別ラグ（Adstock）・飽和（Saturation）を
組み込んだベイズ回帰で、各メディアの貢献度と ROI を推定し、予算配分を最適化する。

実装は **PyMC / pymc-marketing** を軸とする。

---

## 特徴

- **変換層**（純 numpy・ユニットテスト済み）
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
│   ├── eda.py         # 相関行列 / VIF / CCF（ラグ目安）
│   ├── preprocess.py  # 週次集計・欠損補完・モデリングフレーム構築
│   ├── adstock.py     # Adstock 変換（実装済み・テスト済み）
│   ├── saturation.py  # Saturation 変換（実装済み・テスト済み）
│   ├── model.py       # 階層ベイズモデル（PyMC）
│   └── optimize.py    # 予算最適化（ROI / 限界 ROI）
├── tests/             # ユニットテスト
├── notebooks/         # EDA / モデル診断 / 最適化の可視化
├── data/              # raw / processed（実データは git 管理しない）
├── .github/workflows/ # CI（ruff / mypy / bandit / pytest）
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
docker run --rm mmm
```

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
