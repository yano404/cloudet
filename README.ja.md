<p align="center">
  <img src="docs/assets/cloudet-wordmark.svg" alt="cloudet" width="420">
</p>

# cloudet

[English](README.md) | 日本語

Cloudet は、3 次元点群から面の位置と面どうしの関係を測るアプリです。測定の出所を記録し、値と不確かさを出します。

## インストールと起動

Python 3.10 以上を使います。チェックアウトしたフォルダーで、重なりを計算する Open3D と一緒にインストールします。

```bash
python -m pip install -e '.[open3d]'
cloudet version
cloudet
```

**New Project** で空のフォルダーを選びます。**Mark** の **Add scans** で PLY 点群を指定します。点群は元の場所に置いたまま参照します。[はじめに](docs/getting-started.md) に、追加のインストール設定とテストの手順があります。

## 測るまでの流れ

1. **Mark** — scan を開き、面を拾って当てはめます。シールがあれば測ります。残差を確認し、**Save All** を押します。
2. **Register** — scan とコーンの観測を装置の位置に結び付けます。ICP を使うなら **Compute overlaps** を実行し、**Pre-check**、**Adjust** の順に進みます。適合度や **Review** で接続を確かめ、解を保存して Measure で使うものを選びます。**Objects** で、Mark の平面や写真測量の点を物の面に割り当てます。
3. **Measure** — **Faces** で追加先の面を選び、3D 表示で対象にポインタを合わせて **P** を押します。写真測量点から探す場合は **Find faces from photogrammetry** を使います。**Inspect** で当てはめ結果と不確かさを確認し、**Build** で作図して距離や角度を測ります。出力する行にチェックを入れ、**Export geometry…** で書き出します。

詳しい手順は [画面の使い方](docs/guide/gui.md) と [Measure のガイド](docs/guide/measure.md) にあります。

## コマンドライン

```bash
cloudet convert scan_1.txt scan_2.txt -o clouds/
cloudet register project --adjust-only
cloudet measure faces project
cloudet measure build project
cloudet measure export project dimensions.json
```

位置合わせの例では計算済みの重なりを使います。計測では、プロジェクトで割り当てた面を使います。面の ID を指定する [レシピの例](examples/recipes/) と [CLI リファレンス](docs/guide/cli.md) も参照できます。
