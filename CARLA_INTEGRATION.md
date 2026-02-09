# CARLA Integration for WorldGen

このドキュメントは、CARLAシミュレーターとWorldGenを統合する方法について説明します。

## 概要

CARLA統合スクリプトは以下の機能を提供します：

1. **CARLA NPCビークルの制御**: Traffic Managerを使用して1台のNPC車両を自動運転
2. **全周カメラシステム**: 車両に60度間隔で6台のカメラを配置
3. **Gaussian Splatting生成**: キャプチャした画像からGaussian Splattingを生成
4. **同期レンダリング**: CARLAとgsplatのカメラ姿勢を同期してレンダリング

## セットアップ

### 1. 環境変数の設定

`.env.example`をコピーして`.env`ファイルを作成し、CARLAのパスを設定します：

```bash
cp .env.example .env
```

`.env`ファイルを編集：

```bash
# CARLAの実行ファイルパス
CARLA_EXECUTABLE=/path/to/carla/CarlaUnreal.sh

# CARLA Python APIパス (egg または wheel)
CARLA_PYTHON_API_PATH=/path/to/carla/PythonAPI/carla/dist/carla-0.9.15-py3.11-linux-x86_64.egg
```

### 2. 依存関係のインストール

```bash
# WorldGenのインストール (まだの場合)
uv pip install -e .

# 環境変数の読み込み (オプション)
source .env
```

### 3. CARLAのインストール

CARLA 0.9.15以降をダウンロードしてインストールします：

```bash
# 例: CARLA 0.9.15のダウンロード
wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
tar -xzf CARLA_0.9.15.tar.gz -C ~/Downloads/carla/
```

## 使用方法

### 一行で実行 (最も簡単)

```bash
# デフォルト（市街地、10秒）
./run_carla.sh

# カスタムプロンプト
./run_carla.sh "A busy downtown intersection with skyscrapers"

# プロンプトとシミュレーション時間を指定
./run_carla.sh "An urban highway with modern buildings" 15
```

### フルコマンドで実行

```bash
python carla_integration_simple.py \
  --start_carla \
  --prompt "A beautiful urban street with buildings" \
  --simulation_time 10 \
  --output_dir carla_output
```

### 出力ファイル

スクリプトは以下を出力します：
- `panorama.png`: 6台のカメラから生成したパノラマ画像
- `splat.ply`: Gaussian Splatting
- `output.mp4`: CARLAと同期してレンダリングした動画（2×3グリッド、20 FPS）

**重要**: 動画はCARLAのシミュレーションと同期しており、車両が移動するにつれてGaussian Splattingの見え方も変化します。

## コマンドライン引数

### CARLA設定

- `--start_carla`: CARLAシミュレーターを自動起動（既に起動している場合は不要）
- `--simulation_time SECONDS`: シミュレーション時間（デフォルト: 10秒）

### カメラ設定

- `--camera_width WIDTH`: カメラの幅（デフォルト: 640）
- `--camera_height HEIGHT`: カメラの高さ（デフォルト: 480）

### WorldGen設定

- `--prompt TEXT` or `-p TEXT`: Gaussian Splatting生成のプロンプト
- `--resolution RES`: GS生成の解像度（デフォルト: 1600）
- `--use_sharp`: ml-sharp実験的機能を使用
- `--low_vram`: 低VRAMモードを有効化（自動検出）

### レンダリング設定

- `--render_width WIDTH`: レンダリング幅（デフォルト: 640）
- `--render_height HEIGHT`: レンダリング高さ（デフォルト: 480）

### 出力設定

- `--output_dir DIR` or `-o DIR`: 出力ディレクトリ（デフォルト: carla_output）

## 出力ファイル

スクリプトは以下のファイルを生成します：

```
carla_output/
├── panorama.png    # 6台のカメラから生成したパノラマ画像
├── splat.ply       # Gaussian Splatting
└── output.mp4      # レンダリング結果の動画（6視点を2×3グリッドで表示）
```

動画は20 FPSで生成され、`--simulation_time`で指定した秒数分のフレームが含まれます。

## カメラ配置

スクリプトは車両の周囲に6台のカメラを配置します：

```
        Camera 0 (0°)
            ↑
Camera 5 ↖  |  ↗ Camera 1
  (300°)    |     (60°)
           🚗
Camera 4 ↙  |  ↘ Camera 2
  (240°)    |     (120°)
            ↓
       Camera 3 (180°)
```

各カメラの画角は72度です。

## トラブルシューティング

### CARLAが起動しない

```bash
# 手動でCARLAを起動
cd /path/to/carla
./CarlaUnreal.sh -RenderOffScreen

# 別のターミナルでスクリプト実行（--start_carlaオプションなし）
python carla_integration_viser.py --prompt "Your prompt"
```

### CARLA Python APIが見つからない

```bash
# 環境変数を設定
export CARLA_PYTHON_API_PATH=/path/to/carla/PythonAPI/carla/dist/carla-*.egg

# または、Pythonパスに直接追加
export PYTHONPATH=$PYTHONPATH:/path/to/carla/PythonAPI/carla/dist/carla-*.egg
```

### GPUメモリ不足

```bash
# 低VRAMモードを有効化
python carla_integration_viser.py --low_vram --prompt "Your prompt"

# カメラ解像度を下げる
python carla_integration_viser.py --camera_width 320 --camera_height 240 --prompt "Your prompt"
```

### ポート競合

CARLAはデフォルトでポート2000（サーバー）と8000（Traffic Manager）を使用します。
これらのポートが既に使用されている場合：

```bash
# 使用中のポートを確認
sudo lsof -i :2000
sudo lsof -i :8000

# プロセスを終了
sudo kill -9 <PID>
```

## システム要件

- **OS**: Linux (Ubuntu 18.04+推奨)
- **GPU**: NVIDIA GPU with 12GB+ VRAM (24GB推奨)
- **CUDA**: 11.7以降
- **Python**: 3.11
- **CARLA**: 0.9.13以降

## 例

### 例1: 都市の街並みを生成

```bash
python carla_integration_simple.py \
  --start_carla \
  --prompt "A modern city street with skyscrapers and palm trees" \
  --simulation_time 15 \
  --camera_width 800 \
  --camera_height 600
```

### 例2: 高層ビル街を生成

```bash
python carla_integration_simple.py \
  --start_carla \
  --prompt "A metropolitan area with tall skyscrapers and wide streets" \
  --simulation_time 20 \
  --use_sharp \
  --output_dir downtown_scene
```

### 例3: 低VRAMモードで実行

```bash
python carla_integration_simple.py \
  --start_carla \
  --prompt "A busy urban intersection with traffic lights" \
  --low_vram \
  --camera_width 320 \
  --camera_height 240 \
  --render_width 320 \
  --render_height 240
```

## ライセンス

このスクリプトはWorldGenプロジェクトの一部であり、同じライセンス（Apache 2.0）が適用されます。

## 参考リンク

- [CARLA Documentation](https://carla.readthedocs.io/)
- [WorldGen GitHub](https://github.com/ZiYang-xie/WorldGen)
- [Viser Documentation](https://viser.studio/)
