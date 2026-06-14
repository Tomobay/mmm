# CLAUDE.md — mmm プロジェクト規約

> このファイルはグローバル `~/.claude/CLAUDE.md` を補足する。衝突時はユーザー指示 > 本ファイル > グローバル規約。

階層ベイズ MMM フレームワーク。**PyMC / pymc-marketing** を実装の軸とする。

---

## アーキテクチャ原則

- パイプライン: `eda → preprocess → (adstock + saturation) → model → optimize`
- **変換層（`adstock.py` / `saturation.py`）は純 numpy** に保つ。PyMC へ依存させない。
  - 理由: 純関数として完全にユニットテスト可能にし、軽量に保つため
  - PyMC モデル内では `pymc_marketing` の同等テンソル演算を使う
- **重い依存（PyMC / arviz）は `model.py` / `optimize.py` の関数内で遅延 import** する
  - 理由: 変換層のテストに PyMC スタック全体を要求しないため
- ロジックは `src/mmm` に置き、notebook は薄いラッパに留める

## コーディング規約

- 不変性を守る（既存オブジェクトを破壊変更せず、新しいフレーム/配列を返す）
- 1 ファイル 200–400 行目安、関数は小さく（<50 行）
- 入力は境界で検証し、不正値は `ValueError` で早期に失敗させる
- 型ヒントを付け、`mypy` を通す

## テスト（TDD 必須）

- 新機能・修正は **Red → Green → Refactor**
- 変換層（adstock/saturation）は数値的性質をテストする:
  - インパルス応答 = 重み列、正規化で総量保存、単調性、境界（Hill/Logistic は [0,1)）、不正引数で raise
- ベイズモデルは小さな合成データで「サンプリングが回る」スモークテストを置く
  （事後の数値そのものは固定しない）
- 実行: `pytest`（カバレッジ 80% 目標。ただし PyMC を要する重いテストは別マーカー）

## 検証コマンド

```bash
pytest
ruff check src tests
mypy
bandit -r src -ll
```

## データ規約

- 実データ（`data/raw`, `data/processed`）は **git 追跡しない**
- 週次は `W-MON` アンカー。メディアは欠損 0 補完、コントロールは時間補間
- 秘密情報・実顧客データはコミット/保存しない

## モデリング上の注意

- 階層は **non-centered パラメータ化** で実装（発散を抑える）
- 多重共線性が強い場合: 変数削減 / グルーピング / 主成分を検討し、
  まずは階層的 L2 収縮（事前分布スケール）で対処
- ラグ長・変換形の決定は **LOO-CV / WAIC / PPC** に基づく（恣意的に固定しない）

## Git / PR

- `main` 直コミット禁止。`feature/<name>` / `fix/<name>` で作業
- 1 コミット = 1 つの意味ある変更。Conventional Commits 形式
- PR 前に CI（ruff / mypy / bandit / pytest）green を確認
- コミットは自主的に実行してよい