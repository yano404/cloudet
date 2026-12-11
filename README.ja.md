<p align="center">
  <img src="docs/assets/cloudet-wordmark.svg" alt="cloudet" width="420">
</p>

# cloudet

[English](README.md) | 日本語

三次元点群から、物の位置と相対的な幾何関係を測るツールです。

## 設計方針

- **既定では、1 クリックで連結した 1 つの物理面を抽出し、1 group、1 平面式として扱います。**
  クリックした点をシードとして面内に領域を成長させます。抽出範囲は連結性で決まり、半径では打ち切りません。
  シードの法線には誤差があることを前提とし、蓄積 → 再フィット → 再蓄積を収束するまで反復します
  （約 20° 傾いたシードからでも面全体を復元できることを確認済みです）。
  近接する平行面の分離には、例外的に **Extract multiple planes (p0, p1, …)** を使用します。
- **平面上の circle に対応しています。** マーカー穴などを対象とし、Residuals の u–v マップで選択して **Fit circle on selection** を実行します。必要に応じて Fix Φ も使用できます。
  circle の中心は、支持する Groups の plane 上に固定されます。詳細は [Measure のガイド](docs/guide/measure.md)を参照してください。
- 計算コア（`cloudet/`）が依存するのは NumPy のみです。GUI から完全に分離されており、単体テストで検証しています。
- RANSAC は点の選別にのみ使用し、最終的な plane は必ず直交最小二乗法で求めます（`robust_fit_plane`: フィット → strict 再選別 → 収束するまで反復）。circle は直径ベース（`diameter_mm`）の API を使用します。
- 統計量は inlier（打ち切り後）と全点の両方について報告し、打ち切りに頑健な `mad_sigma` も併記します。
- 乱数シードを固定し、再現性を確保しています。
- 単位は mm です。plane は Hesse 標準形 `n·x + d = 0`（`|n|=1`）で表し、符号規約を定めています。

## 使い方

全テストの実行方法は [開発ガイド](docs/getting-started.md#running-the-full-test-suite) を参照してください。

```bash
pip install -e ".[dev]"       # アプリ一式（Qt UI 含む）
pip install -e ".[dev,open3d]"  # 任意: Open3D 表示間引きと RANSAC バックエンド
pip install -e ".[dev,gpu]"   # 任意: Fit / 残差 QC / 表示 voxel を CuPy で GPU 化

# アプリ起動（pick / Fit / 残差 QC / 保存はすべて GUI）
cloudet /path/to/project
cloudet ~/surveys/proj1 --cloud /path/to/scan.ply

# 構築型リダクション（保存済み fit + レシピ → 解析パラメータ）
cloudet measure build ~/surveys/proj1 --recipe recipe.json

# テキスト点群（1 行に x,y,z）を倍精度の PLY に変換
cloudet convert scan_1.txt scan_2.txt -o ply/
```

`[gpu]` extra を指定すると、カーネルのコンパイルに必要な CUDA ヘッダを含む `cupy-cuda12x[ctk]` がインストールされます。CUDA ヘッダなしで CuPy だけがインストールされている場合、`auto` モードでは NumPy に自動的にフォールバックします。

### GPU（任意、NVIDIA + CUDA 12.x）

3D **表示**は VTK/OpenGL 経由で GPU を使います。任意で **CuPy** を入れると、大規模点群の Fit・残差 u–v マップ・表示用 voxel のダウンサンプリングを高速化できます。

```bat
pip install -e ".[dev,gpu]"
pip install "cupy-cuda12x[ctk]"   # GPU プローブ失敗時（CUDA ヘッダ不足。WSL で起きやすい）
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name'])"
cloudet C:\path\to\project
```

Settings → **Compute backend** では、`auto`（利用可能なら CuPy）、`numpy`、`cupy` を選択できます。
**Display downsampling method** が `auto` の場合は、CuPy がインストールされていれば CuPy、なければ NumPy を使います（ここでは Open3D と同等以上に速く、読み込み時間もかかりません）。Open3D を使うには `open3d` を明示してください。

CuPy は必須ではありません。Mac などの CPU のみの環境でも、NumPy を使用して動作します。約 5 万点未満の点群は、`auto` モードでも CPU で処理します。`CLOUDET_COMPUTE_BACKEND=numpy` を設定すれば、常に CPU を使用できます。

プロジェクトの構成は次のとおりです。

```text
<project>/
  manifest.json
  settings.json
  scans.json       # 複数スキャンのプロジェクト: 点群の一覧（docs/guide/registration.md を参照）
  registration/    # markers.json（マーカーの観測）、transforms.json（予定）
  groups/
    group_000.ply / .json / _indices.npy
    group_000_p0_indices.npy   # p0 の fit に使った inlier（任意）
    group_000_cyl0_indices.npy # 円筒 inlier（任意）
    group_000_cir0_indices.npy # 円 inlier（任意）
    ...
  vtk.log          # GUI 利用時
```

Qt UI では、PROJECT で出力フォルダを指定し、SOURCE で点群を Load します。
`P` で pick、点が重なる箇所では `>` で奥側、`<` で手前側の点を選択できます。
`M` で append の切り替え、`F` でアクティブな group の Fit、`V` でアクティブな group のみ表示、`Ctrl+S` で groups を保存します。
ツリーでは rename と表示の切り替えができ、plane と circle ごとの品質を確認できます。
Fit 後、右ドックの Residuals には、plane の **u–v** マップと符号付き残差のヒストグラムが表示されます。
Cmd/Ctrl+ドラッグで矩形選択でき、ハンドルで範囲を調整できます。ズームとパンにも対応しています。
plane マップでは、**Fit circle on selection** を実行すると `cir0`, `cir1`, … が追加されます。必要に応じて Fix Φ も使用できます。
Refit selection を実行すると、選択した点だけを使った追加の plane が、同じ group に p1, p2, … として追加されます。元の plane は残ります。
Reduction → **Import from Groups** では、plane と circle の中心（→ point）を取り込めます。
Clear refit では追加の plane フィットだけを削除できます。plane と circle を選ぶと、対応する表示に切り替わります。
Groups タブにも、depth を移動するナビゲーションボタンがあります。
詳細は [GUI ガイド](docs/guide/gui.md)と[Measure のガイド](docs/guide/measure.md)を参照してください。
VTK 自身が出力するエラーと警告は、端末ではなく `<project_dir>/vtk.log` に記録されます
（`CLOUDET_VTK_LOG=0` を設定すると PyVista の既定の動作に戻り、それ以外の値はログの出力先として使用されます）。

## Measure

Register で物の面に出所を割り当て、使う解を選びます。Measure では面の当てはめ、
出所の比較、作図を行い、寸法とその不確かさを書き出せます。
操作は [Measure のガイド](docs/guide/measure.md)、面の ID を使ったレシピは
[サンプル](examples/recipes/) を参照してください。

## ロードマップ

1. [完了] コア
2. [完了] GUI picker（Fit / 残差 QC / 保存）
3. [完了] 構築型リダクション（recipe → geometry.json、CLI + GUI）
4. [完了] 平面上の circle の Fit（Groups + Reduction への取り込み、Fix Φ / `diameter_mm`）
5. [未完了] recipe 編集機能の強化、検出器の剛体 pose を扱う helper
