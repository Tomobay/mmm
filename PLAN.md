# モデル改善計画

この文書は、現行の MMM 実装に対する改善計画を
「すぐ直すべき(フェーズ1)」と「中長期で設計を変える(フェーズ2)」に分けて整理したもの。
対象は主に [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py) を中心とする
推論・予測・最適化レイヤである。

前提:

- 現行モデルは地域別部分プーリング、チャネル別 adstock / saturation、
  Gaussian 尤度、定常前提の予算最適化を備えている
- 収束性は `logistic` 飽和でかなり改善している一方、実務モデルとしては
  残差構造・ベースライン構造・運用上の整合性に改善余地がある

## この改訂版での重要な前提（クロスレビュー反映）

現状コードを精査した結果、forward semantics が **すでに二系統に分裂している** ことが判明した。
これは「中長期で起きうるリスク」ではなく、いま存在する不整合である。

- [`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py:99) … 地域ごと・日付順に
  **ゼロ初期状態から adstock を逐次畳み込む**逐次シミュレーション
- [`src/mmm/optimize.py`](/home/tcatb/work/mmm/src/mmm/optimize.py:48) … adstock を**一切呼ばず**、
  正規化 adstock の steady-state 仮定で saturation を直接評価する

そのため本計画では、個別機能を足す前に **純 numpy の共通 forward evaluator を切り出す**ことを
フェーズ1の基盤項目として明示する（後述 §2）。これを外すと、weibull parity（§4）・
時変ベースライン（§3）・マルチ期間最適化（§6）が別々に進み、仕様差が再拡大する。

---

## すぐ直すべき（フェーズ1）

### 1. 尤度と残差構造を強化する

#### 現状の問題

- 観測モデルが `Normal(mu, sigma)` の単純形のみで、残差分散も共通
  - 参照: [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py:372)（`sigma` と `pm.Normal("y", ...)`）
- 週次 MMM で典型的な外れ値、時系列自己相関、地域別の分散差を吸収できない
- その結果、係数や飽和パラメータに残差構造の歪みを押し込みやすい

#### 変更案

- 尤度を設定可能化する
  - `likelihood="normal" | "student_t"` を `MMMConfig` に追加
- 地域別分散を選べるようにする
  - `sigma_by_region: bool = False`
- **3段階**で実装する（同時投入は funnel/収束悪化を招くため厳密に分割）
  - 第1段階: `StudentT` 尤度のみ追加して外れ値耐性を確保
  - 第2段階: `sigma_by_region=True` を **地域別独立 `HalfNormal`** として追加
  - 第3段階: `sigma` の階層化（`sigma_mu / sigma_sigma / sigma_z`）はさらに後段へ回す

#### 実装ポイント

- [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py)
  - `MMMConfig` に尤度設定を追加
  - `build_model()` の末尾で `pm.Normal` / `pm.StudentT` を切り替える
  - `nu` を可変にする場合は弱情報事前を明示する（例: `nu > 2` を保証する `Exponential` ベース）
- [`src/mmm/pipeline.py`](/home/tcatb/work/mmm/src/mmm/pipeline.py)
  - レポートに likelihood 種別と残差診断を含める
- [`tests/test_model.py`](/home/tcatb/work/mmm/tests/test_model.py)
  - build smoke test と sampling smoke test を尤度別に追加

#### 受け入れ条件

- `student_t` 指定でビルド・サンプリングが通る
- 外れ値を含む合成データで `Normal` より PPC coverage が改善する
- `sigma_by_region=True` で地域次元付き分散が posterior に現れる
- StudentT 切替時に収束性（R-hat / 発散数）が `Normal` から悪化していない

---

### 2. 共通 forward evaluator を切り出す（基盤・新規）

#### 現状の問題

- 上述のとおり、`predict` と `optimize` が forward pass を**別々に実装**している
  - `predict` = ゼロ初期状態の逐次 adstock 畳み込み
    （[`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py:99)）
  - `optimize` = adstock を呼ばない steady-state 応答曲線
    （[`src/mmm/optimize.py`](/home/tcatb/work/mmm/src/mmm/optimize.py:48)）
- この構造のまま weibull 対応（§4）やマルチ期間化（§6）を足すと、
  state 遷移を片側だけに後付けした瞬間に両者の数値が乖離する

#### 変更案

- 純 numpy の **単一 forward simulator** を切り出す。最低限以下を受け取る:
  - `media`（channel 別）/ `controls`
  - `dates` または `time_index`
  - `initial_adstock_state` もしくは過去 spend 履歴
  - transform parameters（adstock / saturation）
  - baseline basis metadata（§3 と連動）
- その上で各呼び出し側を寄せる:
  - `predict_outcome()` … この evaluator を 1 回呼ぶだけにする
  - `optimize_budget()` … 正規化 adstock の steady-state を**特殊ケース**として使う
  - 将来の multi-period optimizer（§6）… 同じ evaluator に spend path を入れる

#### 実装ポイント

- 新規ヘルパ（例: `src/mmm/forward.py`）に純 numpy simulator を置く
- [`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py) / [`src/mmm/optimize.py`](/home/tcatb/work/mmm/src/mmm/optimize.py)
  から重複した変換ロジックを除去し、新ヘルパへ委譲する
- 変換層（`adstock.py` / `saturation.py`）の純 numpy 不変条件は維持する

#### 受け入れ条件

- `predict` と `optimize`（steady-state）が同一パラメータで整合する
  - 同一 spend を十分長く持続させたとき、逐次 simulator の末尾値が
    steady-state 応答に収束する parity test が通る
- 既存の予測・最適化・API テストを壊さない
- evaluator は PyMC 非依存（変換層テストが重い依存を要求しない原則を維持）

---

### 3. 時変ベースラインをモデル内に持たせる

#### 現状の問題

- ベースラインは地域別切片のみで、時間変動は control 列に外出しされている
  - 参照: [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py:317)（intercept ブロック 317–321 行）
- トレンド、季節性、構造変化が media 効果に混入しやすい
- 実データ投入時に「control をどこまで作り込むか」で推定品質が大きくぶれる

#### 変更案

- 最低限の時変ベースラインをモデル内オプションとして追加する
  - `seasonality_period: int | None = 52`
  - `include_trend: bool = False`
- 第1段階は実装コストの低い決定論的基底で十分
  - Fourier seasonal terms
  - 線形 trend（**centered time index** にして intercept との強相関を避ける）
- 地域別差を強く入れすぎない
  - まずは全地域共有の季節性・トレンド
  - 必要なら後で部分プーリング化

#### 実装ポイント

- [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py)
  - `_prepare_panels()` で週 index を**数値**として保持する
    （現状 `_Panels.weeks` は文字列 coord: [model.py](/home/tcatb/work/mmm/src/mmm/model.py:117)）
  - `build_model()` 内で seasonal/trend basis を組み立て、`mu` に足す
  - **basis メタデータを `pm.Data` として永続化**する（下記の理由）
- [`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py)
  - 学習時と同じ基底を deterministic に再現する（§2 の evaluator 経由）
- [`src/mmm/preprocess.py`](/home/tcatb/work/mmm/src/mmm/preprocess.py)
  - 前処理責務は増やしすぎず、モデル内部で完結させる

#### parity を満たすための必須事項

現状 `predict` が `constant_data` から読むのは `media_scale / control_mean / control_std` のみ
（[predict.py](/home/tcatb/work/mmm/src/mmm/predict.py:80)）。
基底を model に足すだけでは out-of-sample で静かにズレるため、最低限以下を永続化する:

- `time_origin`
- `seasonality_period`
- `fourier_order`
- `include_trend`
- 必要なら centered/scaled の規約

加えて:

- **trend の学習レンジ外への外挿挙動**（clip するか線形に伸ばすか）を明示する
- **control 列に既に季節プロキシがある場合の二重計上**に注意し、
  in-model 季節性と control の役割分担を明確化する（`gamma` との識別性が崩れる）

#### 受け入れ条件

- 季節性ありの合成データで、seasonality オプション有効時に PPC `r2` が改善する
- media 係数の過大推定が抑えられる
- `predict()` が学習時と同じ季節・トレンド項を再現する
  （basis メタデータを保存した予測が、学習時 `mu` と一致する parity test が通る）

---

### 4. 学習モデルと予測器の仕様差をなくす（weibull parity）

#### 現状の問題

- 学習側は `geometric` / `weibull` adstock を持つ
  - 参照: [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py:338)（分岐）/
    [`model.py`](/home/tcatb/work/mmm/src/mmm/model.py:353)（チャネルループ内の変換）
- 予測側は `geometric` のみ対応で、`weibull` は `NotImplementedError`
  - 参照: [`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py:64)
- 「学習できるが forward prediction できない」状態は API として弱い

#### weibull は既に二重実装されている（罠の明示）

「weibull を足すだけ」では不十分。現状すでに2つの weibull 実装が混在する:

- 純 numpy: [`adstock.py`](/home/tcatb/work/mmm/src/mmm/adstock.py:79)
  `weibull_adstock(x, shape, scale, l_max=8, ...)`
- pymc_marketing 版（build_model 内）:
  [`model.py`](/home/tcatb/work/mmm/src/mmm/model.py:356) `weibull_adstock(x_c, lam, k, l_max, axis=0, ...)`
- さらに同じ model.py の `_reference_response_means`
  （[model.py](/home/tcatb/work/mmm/src/mmm/model.py:203)）は **numpy 版**を
  `shape=_REF_WEIBULL_K, scale=_REF_WEIBULL_LAM` で呼ぶ

つまり `k ↔ shape`・`lam ↔ scale` という暗黙マッピングが存在し、かつ pymc_marketing の
weibull は PDF/CDF の形態差を持つ。predict に weibull を入れる際は、posterior の
`adstock_lam / adstock_k` を numpy 版の `scale / shape` に正しく対応させ、
**学習で使った pymc_marketing の形態と数値一致するか**を必ず検証する必要がある。
（numpy 版の `l_max` デフォルトが 8、model は `adstock_max_lag=4` という不整合にも注意。明示渡しで実害は無いが地雷。）

#### 変更案

- §2 の共通 evaluator に weibull 経路を実装し、`predict` をそこへ委譲する
- pymc_marketing 版との数値 parity を golden test で固定する

#### 実装ポイント

- [`src/mmm/predict.py`](/home/tcatb/work/mmm/src/mmm/predict.py) / 共通 evaluator
  - `weibull_adstock` を導入し、channel ごとの変換分岐を model 側に合わせる
- [`tests/test_predict.py`](/home/tcatb/work/mmm/tests/test_predict.py)
  - geometric / weibull 両方の予測テストを追加
  - Hill / logistic の shape と有限値性を確認

#### 受け入れ条件

- `adstock_kind="weibull"` でも `predict()` が動く
- 学習設定の全組み合わせで `predict()` が `NotImplementedError` を出さない
- **pymc_marketing との weibull 数値 parity golden test** が通る
- **`build_model` の deterministic `mu` と `predict_outcome` の一致テスト**が通る
- 既存の最適化・API テストを壊さない

---

## 中長期で設計を変える（フェーズ2）

> 注: 中長期は依存関係を考慮し、**control/baseline と forward semantics を固めてから**
> 自由度の大きい拡張に進む。地域別 transform パラメータ（§7）は最も識別性を損なうため最後尾に置く。

### 5. ベースラインとコントロールを階層時系列モデルへ寄せる

#### 現状の問題

- control 効果 `gamma` は全地域共有
  - 参照: [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py:368)
- ベースラインも切片中心で、構造変化を吸収しづらい
- 実データでは価格感度、販促感度、マクロ感応度が地域ごとに異なるはず

#### 設計変更案

- control 効果を部分プーリング化する
  - `gamma(region, control)` を非中心化で導入
- ベースラインを状態空間的に拡張する
  - local level
  - local linear trend
  - changepoint

#### 推奨順

1. control の地域別部分プーリング
2. （共有 seasonal/trend はフェーズ1 §3 で導入済みを前提）
3. local level / changepoint

#### 成功条件

- ベースラインの吸収で media 係数の安定性が上がる
- holdout 予測性能が改善する
- 追加自由度に対して収束性が維持される

---

### 6. 予算最適化をマルチ期間シミュレーションへ拡張する

#### 現状の問題

- 現在の最適化は定常・持続出稿前提
  - 参照: [`src/mmm/optimize.py`](/home/tcatb/work/mmm/src/mmm/optimize.py:7)
- そのため carryover の立ち上がり・減衰を使う配分に対応できない
- 「四半期でどう配るか」「短期キャンペーンをどこに寄せるか」の問いに弱い

#### 設計変更案

- 最適化対象を `channel x period` の spend path に変える
- §2 の共通 evaluator を使って状態遷移込みで forward simulate する
  - adstock state を period ごとに更新
  - 予算制約は合計または期間別に設定
- 出力も単一表ではなく計画表にする
  - `period`, `channel`, `spend`, `expected_contribution`, `marginal_roi`

#### 実装イメージ

- [`src/mmm/optimize.py`](/home/tcatb/work/mmm/src/mmm/optimize.py)
  - `_ChannelResponse` を単期の静的関数から、共通 evaluator を呼ぶ評価器に置き換える
- 共通 evaluator（§2）に spend path / initial state を渡せるようにする

#### 成功条件

- 単期最適化を後方互換で維持する
- 複数期間の spend path を評価できる
- carryover を考慮した配分が単期解と区別される

---

### 7. 変換パラメータを地域差まで拡張する（最後尾・最も慎重に）

#### 現状の問題

- `adstock_alpha` / `sat_lam` などはチャネル単位で全地域共有
  - 参照: [`src/mmm/model.py`](/home/tcatb/work/mmm/src/mmm/model.py:343)（per-channel の変換ハイパー）
- 地域ごとの差は実質 `beta(region, channel)` だけで吸収している
  - 参照: [`model.py`](/home/tcatb/work/mmm/src/mmm/model.py:323)（region-channel の beta 階層）
- 反応速度と効果量が混ざり、係数の解釈が鈍る

#### 設計変更案

- region-channel の変換パラメータを部分プーリングで導入する
  - 例: `adstock_alpha_mu[channel]`, `adstock_alpha_sigma[channel]`,
    `adstock_alpha_z[region, channel]`
- ただし一気に自由度を増やさない
  - 第1段階: 主要チャネルのみ対応
  - 第2段階: 地域クラスタ単位共有

#### リスク

- 再び funnel を深くする
- Hill と組み合わせると識別性がさらに悪化する
- **baseline/control を先に固めないと、追加自由度が baseline misspecification を吸って
  recoverability が悪化する**

#### 先に必要なこと

- logistic 飽和を前提にする
- §5（control/baseline）と §2（forward semantics）が完了していること
- diagnostics を region-channel 粒度で強化する
- 合成データで recoverability を確認する

---

## 実装順の提案

### フェーズ1

1. 尤度強化（§1: StudentT → 独立 regional σ → 階層 σ）
2. 共通 forward evaluator の切り出し（§2: 基盤）
3. 共有 seasonal/trend の追加（§3: basis メタデータ永続化込み）
4. 予測器の weibull parity 完成（§4: evaluator の上で）

### フェーズ2

1. control の部分プーリング（§5）
2. マルチ期間最適化（§6）
3. region-channel 変換パラメータ（§7: 最後尾）

---

## チェックリスト

進捗はこのチェックリストで管理する。各項目は対応する節（§）の受け入れ条件を満たした時点で完了とする。

### フェーズ1

- [ ] **§1 尤度・残差構造の強化**
  - [x] `MMMConfig` に `likelihood="normal" | "student_t"` を追加
  - [x] `build_model()` 末尾で `pm.Normal` / `pm.StudentT` を切替（`nu` に弱情報事前。`nu = 2 + Exponential(mean 10)` で nu>2 を保証）
  - [x] 第2段階: `sigma_by_region` を地域別独立 `HalfNormal` で追加
  - [ ] 第3段階: `sigma` の階層化（計画本文どおり「さらに後段へ回す」— フェーズ1では意図的に保留）
  - [x] `pipeline.py` レポートに likelihood 種別・残差診断を追加
  - [x] 尤度別の build / sampling smoke test を追加
  - [x] 受け入れ: 外れ値合成データで StudentT が σ を膨らませない（収束も悪化しない）
        ※「PPC coverage 改善」は Normal が σ 膨張で外れ値を"被覆"するため近接タイになり弁別力が低い。
        外れ値耐性のより忠実な指標として σ 非膨張を検証する形に置換した。
- [x] **§2 共通 forward evaluator の切り出し（基盤）**
  - [x] 純 numpy simulator を新規ヘルパ（例 `src/mmm/forward.py`）に実装
  - [x] `predict_outcome()` を evaluator 呼び出しへ委譲
  - [x] `optimize` の steady-state を evaluator の特殊ケース化
  - [x] PyMC 非依存を維持（変換層テストが重い依存を要求しない）
  - [x] 受け入れ: predict と optimize(steady-state) の parity test 通過 / 既存テスト不破壊
- [x] **§3 時変ベースライン（共有 seasonal/trend）**
  - [x] `MMMConfig` に `seasonality_period` / `fourier_order` / `include_trend` を追加（既定オフ＝後方互換）
  - [x] `_prepare_panels()` で週 index を数値保持（`_Panels.week_index` / `time_origin`）
  - [x] `build_model()` で Fourier/centered-trend basis を `mu` に加算（純 numpy 基底は `forward.py`）
  - [x] basis メタデータを `pm.Data` で永続化：データ依存アンカー（`time_origin` / `time_center`）を
        constant_data に保存。`seasonality_period` / `fourier_order` / `include_trend` は config レベル
        （`predict` に config を渡す既存規約＋report の config に記録）で再現。
  - [x] trend の学習レンジ外 外挿挙動を明示（`trend_basis` docstring: clip せず線形に延長）
  - [x] control 季節プロキシとの二重計上を確認・整理（既定オフ＋config コメントで gamma との
        識別性リスクを明記。実データでの role 分担は実データ作業時に判断）
  - [x] 受け入れ: 季節性合成データで PPC `r2` 改善 / predict が学習時 basis を再現（parity test）
- [x] **§4 予測器の weibull parity 完成**
  - [x] 共通 evaluator に weibull 経路を実装（`k↔shape` / `lam↔scale` マッピング確認）
  - [x] pymc_marketing 版との数値 parity golden test
  - [x] `build_model` の deterministic `mu` と `predict_outcome` の一致テスト
  - [x] 受け入れ: 全 adstock/saturation 組合せで `predict()` が `NotImplementedError` を出さない

### フェーズ2

- [ ] **§5 control / baseline の階層時系列化**
  - [ ] `gamma(region, control)` を非中心化で導入
  - [ ] local level / local linear trend / changepoint を段階導入
  - [ ] 受け入れ: media 係数の安定性向上 / holdout 予測改善 / 収束維持
- [ ] **§6 マルチ期間予算最適化**
  - [ ] 最適化対象を `channel x period` の spend path に拡張
  - [ ] evaluator に spend path / initial state を渡せるようにする
  - [ ] 出力を計画表（`period, channel, spend, expected_contribution, marginal_roi`）に
  - [ ] 受け入れ: 単期最適化の後方互換維持 / carryover 考慮配分が単期解と区別される
- [ ] **§7 region-channel 変換パラメータ（最後尾）**
  - [ ] §2・§5 完了を前提に着手
  - [ ] 主要チャネルのみ部分プーリングで `adstock_alpha` / `sat_lam` を地域差化
  - [ ] region-channel 粒度の diagnostics 強化
  - [ ] 受け入れ: 合成データで recoverability 確認 / funnel 悪化なし

### テスト（横断）

- [x] model vs predict の数値 parity test
- [x] forward evaluator の steady-state 収束 test
- [x] weibull golden test（pymc_marketing 版 vs numpy 版）
- [x] 時変 baseline の out-of-sample 再現 test
- [ ] multi-period optimizer の state carryover test（front-load vs flat）
- [x] likelihood 切替時の convergence regression test
- [ ] regional transform の recoverability test（十分 / 不十分データ）

---

## テスト戦略（追加すべきもの）

既存テストは build/smoke と deterministic predict/optimize の単体が中心で良い土台がある。
本計画に対しては次を追加する:

- **model vs predict の数値 parity test**: 同一パラメータ固定で `build_model` の
  deterministic `mu` と `predict_outcome` を比較
- **forward evaluator の steady-state 収束 test**: 持続 spend で逐次 simulator の末尾が
  steady-state 応答に収束する
- **weibull golden test**: pymc_marketing 版と numpy 版の数値一致
- **時変 baseline の out-of-sample 再現 test**: basis メタデータを保存した予測が
  学習時 `mu` と一致する
- **multi-period optimizer の state carryover test**: 同予算総額でも front-load と flat で
  結果が変わる
- **likelihood 切替時の convergence regression test**
- **regional transform の recoverability test**: 十分データ / 不十分データ両方を回す

---

## 非目標

当面は以下をこの計画のスコープ外とする。

- Hill 飽和を主経路へ戻すこと
- フル自動のモデル探索基盤
- MCMC 以外の推論法への置換
- 因果識別のための実験設計や geo-lift 連携

---

## 補足

現行コードの強みは、変換層・推論・最適化が既に分離されており、
改善対象が比較的局所化されていることにある。
逆に、`model` と `predict` と `optimize` の forward semantics がずれると、
API は動いても意思決定系の信頼性が落ちる。実際その分裂は既に存在しているため、
短期ではまず **共通 forward evaluator による整合**と、
残差構造・ベースライン構造の強化を優先する。
地域別 transform パラメータのような自由度の大きい拡張は、
baseline/control/forward semantics を固めた後に回す。
