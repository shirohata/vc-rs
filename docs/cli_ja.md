# vc-rs CLI リファレンス（`vc-rs.exe`）

> 日本語 | [English](cli.md)

`vc-rs.exe` は GUI + CLI パッケージに同梱される CLI です。通常の声の変換は
[`vc-gui.exe`](../README.ja.md) で完結しますが、CLI は **GUI にない以下の用途**に
使えます。

- **WAV ファイルの一括変換**（`wav`） — GUI はリアルタイム変換専用。
- **診断・モデル調査**（`doctor` / `devices` / `inspect`）。
- **Windows ML 実行プロバイダ（EP）の確認とインストール**（`windowsml-eps`）。
- **エンジンキャッシュの管理**（`engine-cache`）。
- **自動化・スクリプト化**、および GUI が公開していない細かい DSP/オーディオ
  パラメータ（WASAPI 排他、`psola`、`--rms-mix-rate` ほか）の調整。

GUI と CLI は同じ推論パイプラインを共有するため、CLI で詰めた変換設定はそのまま
同じ音質で再現できます。

## 準備

1. GUI + CLI パッケージの zip を展開します（**DLL は `vc-gui.exe` /
   `vc-rs.exe` と同じフォルダに置いたまま**にしてください）。
2. そのフォルダで PowerShell を開きます。
3. 埋め込み・F0 モデルを取得します（下記）。RVC 音声変換モデル（`.onnx`）は
   別途自分で用意してください（`.pth` は非対応）。

```powershell
pwsh .\download-models.ps1
```

`.\assets\content_vec_500.onnx` と `.\assets\rmvpe.onnx` がダウンロードされます。

> 必要なもの（Windows App SDK ランタイム / NVIDIA ドライバ）とパッケージの
> 選び方は [`README.ja.md`](../README.ja.md) を参照してください。

## コマンド一覧

```powershell
.\vc-rs.exe --help
```

| コマンド | 用途 |
| --- | --- |
| `doctor` | 実行に必要なランタイム依存とデバイスの見え方を診断 |
| `devices` | オーディオ入出力デバイスを一覧表示 |
| `inspect` | ONNX モデルの入力・出力・メタデータを表示（バックエンド非依存） |
| `run` | マイク→スピーカーのリアルタイム変換 |
| `wav` | WAV ファイル→WAV ファイル変換（同一パイプラインで決定的にテスト可能） |
| `windowsml-eps` | Windows ML catalog EP の一覧・インストール（windowsml 版のみ） |
| `engine-cache` | GPU エンジンキャッシュの確認・消去 |
| `embedders` | 固定Embedderパッケージの一覧・取り込み・取得・検証 |

### Embedderパッケージ

`embedders list` は[rvc-embedders-onnx v0.1.0](https://github.com/shirohata/rvc-embedders-onnx/releases/tag/v0.1.0)
と[日本語HuBERT v0.1.1](https://github.com/shirohata/rvc-embedders-onnx/releases/tag/v0.1.1)
の固定パッケージを表示します。`fetch`で選んだパッケージを取得するか、対応するローカルZIPを取り込めます。
日本語HuBERTには`--version 0.1.1`を指定します。ほかの表示対象5パッケージとCLIの既定版は`0.1.0`です。

一覧では **ContentVec** を1項目（`rvc-hubert-base`）にまとめています。保存済みの選択は元のパスを保持します。
`fetch`、`import`、`verify`では引き続き旧IDの`rvc-fairseq-base`と`applio-contentvec`（いずれも`0.1.0`）を使えます。

```powershell
.\vc-rs.exe embedders list
.\vc-rs.exe embedders fetch applio-spin --version 0.1.0
.\vc-rs.exe embedders import applio-spin --version 0.1.0 --zip .\vc-embedders-0.1.0-applio-spin.zip
.\vc-rs.exe embedders verify applio-spin --version 0.1.0
.\vc-rs.exe embedders fetch applio-japanese-hubert-base --version 0.1.1
.\vc-rs.exe embedders import applio-japanese-hubert-base --version 0.1.1 --zip .\vc-embedders-0.1.1-applio-japanese-hubert-base.zip
.\vc-rs.exe embedders verify applio-japanese-hubert-base --version 0.1.1
```

表示された`model.onnx`のパスを`run`／`wav`の`--embedder`やGUI／VST3で指定します。
保存先は通常`%LOCALAPPDATA%\vc-rs\models`、未設定なら`%APPDATA%`配下です。
`--cache-dir`で保存先のルートを変更できます。ID・version・ONNXハッシュごとに分離し、
ONNXと日英のREADME・LICENSE、日本語HuBERTでは`MODEL_CARD.md`も揃えて保存します。ZIPと全ファイルのサイズ・SHA-256を
内蔵カタログと照合し、検証済みキャッシュは再利用します。取得失敗やキャンセルで
既存ファイルを破壊せず、中断した転送は再試行時に最初から取得します。
Ctrl+Cでキャンセルを要求できます。
`embedders fetch`は固定されたRelease URLから取得します。
起動時の自動取得・最新版の検索・既存選択の自動差し替えは行いません。

音声モデルの学習時と同じ重み・特徴層・射影・波形前処理を選んでください。
ContentVec、言語別HuBERT、SPIN、SPIN v2は別の特徴量で、次元の一致だけでは互換になりません。
共通の **ContentVec**（`rvc-hubert-base`）はRVC v1向けの`unit9`（第9層＋学習済み射影、256次元）と、
RVC v2・Applio v2向けの`unit12`（第12層、768次元）を出力します。
旧Applio v1は第12層を射影した出力を持つカスタムONNXを使います。他のApplio用パッケージは`unit12`のみです。
入力は16 kHzモノラルfloat32、約`[-1,1]`にスケーリングし、
平均・分散の標準化を加えません。生成器／Vocoderの対応は別に確認が必要です。
日本語HuBERTは、そのembedderで学習したApplio音声モデル向けです。入力音声が日本語という理由だけでは選ばないでください。
出力は`unit12`のみ（第12層・768次元・最終射影なし）、ライセンスはApache-2.0です。

### 診断

```powershell
.\vc-rs.exe doctor
```

### デバイス確認

```powershell
.\vc-rs.exe devices
```

### モデル構造の確認

```powershell
.\vc-rs.exe inspect --model <あなたのRVCモデル>.onnx
```

`inspect` は実行バックエンドに依存せず、ONNX モデルの入力・出力・メタデータを
表示します。

### リアルタイム変換

```powershell
.\vc-rs.exe run --model <あなたのRVCモデル>.onnx `
    --embedder .\assets\content_vec_500.onnx `
    --f0-model .\assets\rmvpe.onnx `
    --input "Microphone" --output "Speakers" `
    --chunk-ms 500 --extra-convert-ms 100 `
    --provider windowsml --speaker-id 0
```

`--input` と `--output` には `devices` で表示されるデバイス名の一部を指定します。
tensorrt 版では `--provider tensorrt` を指定してください。

### WAV ファイル変換

GUI にはない機能です。バッチ処理や、設定変更の決定的な検証に使えます。

```powershell
.\vc-rs.exe wav --model <あなたのRVCモデル>.onnx `
    --embedder .\assets\content_vec_500.onnx `
    --f0-model .\assets\rmvpe.onnx `
    --input input.wav --output out.wav `
    --provider windowsml --speaker-id 0
```

## リアルタイム設定の調整

音切れ・遅延・CPU/GPU 負荷のバランスは `--chunk-ms` と `--extra-convert-ms`
で調整します。

- `--chunk-ms`: 1 回の処理でまとめる音声の長さ。音切れや負荷の張り付きが出る
  場合は大きくします（`500` → `750` → `1000`）。大きいほど安定しますが、入力から
  出力までの体感遅延も増えます。GPU 実行ではより小さい値を使えることがあります。
- `--extra-convert-ms`: 変換に渡す前後文脈の長さ。大きくすると安定することが
  ありますが負荷も増えます。まず `100` ms 付近から試してください。

設定を詰めるときは、**先に音切れしない値を見つけ、その後に `--chunk-ms` を
小さくして遅延を下げる**のが安全です。

## 主な変換パラメータ

- `--speaker-id 0`: マルチスピーカーモデルで使う話者 ID（デフォルト: 0）。
- `--pitch-shift 0.0`: F0 を半音単位で上下（デフォルト: 0.0）。`12.0` で 1
  オクターブ上、`-12.0` で 1 オクターブ下。
- `--input-gain 1.0` / `--output-gain 1.0`: 入力・出力にかけるゲイン
  （デフォルト: 1.0）。小さすぎる場合に上げます。上げすぎるとクリップします。
- `--denoiser off|noise-gate|rnnoise|gtcrn`: 排他的な入力ノイズ抑制方式。
  RNNoiseは組み込みモデルを使います。GTCRN は `gtcrn_stream.onnx` を含む
  ディレクトリを `--gtcrn-model <dir>` で指定します（`download-models.ps1
  -Gtcrn` で取得）。旧`--noise-gate`は互換aliasです。
- `--silence-threshold 0.0001`: 無音とみなすしきい値。
- `--rms-mix-rate <0.0-1.0>`: 0.0 に近いほど入力音量の起伏を反映、1.0 に近いほど
  モデル出力の音量を保持（デフォルト: 0.0）。

`--smoother sola|psola|phase-vocoder` で接続方式を選べます。`run` / `wav` は
`phase-vocoder` が既定です。GUIとVST3では詳細設定として設定ファイルから指定します。
v0.5.4の選択UIで保存した値も含め、`smoother` が設定済みならその値に従い、
未指定の場合だけ `phase-vocoder` を使います。GUIは終了後に
`%APPDATA%/vc-rs/gui.toml` の `smoother` を編集し、再度起動してください。
VST3の設定ファイルは新規インスタンスの初期値に使われ、保存済みプロジェクト・
プリセットの値が優先されます。詳しくは
[プラグインの設定方法](../crates/vc-vst3/README.md#optional-headless-config-seed)を参照してください。

その他に `--sola-search-ms`、`--crossfade-ms`、
`--rvc-output-tail-discard-ms`、`--gpu-priority normal|high`、
`--gpu-device-id <ID>`（CUDA / ネイティブ TensorRT のみ）、WASAPI 排他関連
（`--wasapi-exclusive*`、`--wasapi-buffer-ms`）など、GUI が固定している項目も
CLI から指定できます。各オプションの一覧と既定値は `--help` で確認してください。

## オーディオバックエンド

`--audio-backend` は入出力両方の OS オーディオホストを選びます（トークンは cpal の
ホスト名に対応）。既定はプラットフォーム標準（Windows=WASAPI、macOS=CoreAudio、
Linux=ALSA）です。

- `wasapi`: Windows WASAPI。既定は共有モード。`--wasapi-exclusive*` で排他モード
  （`--wasapi-buffer-ms` で調整）になり、専用の低レイテンシ経路を通ります。
- `asio`: ASIO（低レイテンシのオーディオIF）。`--features asio` 付きビルドのみ。
  ビルド手順は [`scripts/README.md`](../scripts/README.md) を参照。
- `coreaudio` / `alsa` / `jack`: macOS / Linux 用（将来のクロスプラットフォーム
  ビルド向け。`jack` は `--features jack` が必要）。実行中のプラットフォーム/ビルドで
  使えないホストを選ぶとヒント付きでエラーになります。

入力と出力で**別のホスト**を使えます。`--input-backend` / `--output-backend` が
その方向の `--audio-backend` を上書きします:

```powershell
# 入力は WASAPI、出力は ASIO のオーディオIFへ。
.\vc-rs.exe run ... --input-backend wasapi --output-backend asio --output "<ASIO ドライバ>"
```

ASIO はドライバをグローバルに1つだけロードするため、入出力**両方**を ASIO にする
場合は同じドライバを指定してください。ASIO のバッファサイズはドライバ自身の
コントロールパネルで設定し、`--wasapi-buffer-ms` は効きません。

`wav --denoiser rnnoise` と `wav --denoiser gtcrn` は各デノイザの固定
ストリーミング遅延を自動補償し、入力WAVと同じサンプル数を維持します。
RNNoise と GTCRN はスタンドアロンCLI/GUI専用で、VST3には含まれません。
GTCRN は Windows ML 版では ORT CPU、TensorRT 版では native TensorRT で実行します。

## Windows ML の実行プロバイダ（windowsml 版）

windowsml 版で `--provider windowsml` を指定すると、Windows ML の catalog EP を
優先し、使える EP がなければ DirectML、最後に CPU へ寄せます。特定の EP を
強制したい場合は `windowsml-nvtrtx` / `windowsml-qnn` / `windowsml-openvino` /
`windowsml-migraphx` / `windowsml-vitisai` を指定します（別EPへ自動再試行せず、EPが
未導入・未準備ならエラー）。非対応演算のORT CPU fallbackとは別の仕組みです。
Autoの再試行はモデル読み込み時のもので、初回推論以降の失敗をすべて回復するわけではありません。

OpenVINOは `windowsml-openvino-cpu` / `windowsml-openvino-gpu` /
`windowsml-openvino-npu` でデバイス種類を指定できます。指定した種類がない場合はエラーになります。
MIGraphXは実機未検証です。OpenVINOは一部Intel環境で検証済みで、GPU選択時も
RMVPEはOpenVINO CPUで実行します。NPUは未検証です。
対応範囲と選び方は[バックエンドガイド](backends_ja.md)を参照してください。

catalog EP の状態確認とインストールは CLI から行えます。

```powershell
.\vc-rs.exe windowsml-eps list
.\vc-rs.exe windowsml-eps install            # 最適な EP を自動選択
.\vc-rs.exe windowsml-eps install --provider nvtrtx --yes
```

## TensorRT の実行（tensorrt 版）

tensorrt 版は GPU 実行を **同梱の TensorRT ランタイム** で行うため、NVIDIA
ドライバ以外の追加インストールは不要です。

> ⚠️ TensorRT は **初回実行時やモデル・入力形状が変わったとき**にエンジンを
> 生成するため、起動に非常に長い時間がかかることがあります。2 回目以降は
> エンジンキャッシュが再利用され、起動が短くなります。

利用条件・初回構築は[バックエンドガイド](backends_ja.md)を参照してください。
TensorRT の詳しい性能特性は
[`tensorrt_performance_ja.md`](tensorrt_performance_ja.md) を参照してください。

## エンジンキャッシュの管理

TensorRT（tensorrt 版）と Windows ML の TensorRT-RTX（`windowsml-nvtrtx`）が
生成したエンジンは `%LOCALAPPDATA%\vc-rs\tensorrt-cache` を共通のルートとして保存されます
（`VC_RS_TENSORRT_CACHE_DIR` で場所を変更可）。エンジン自体を相互利用するわけではありません。
ネイティブTensorRTは `native-trt-<major.minor.patch.build>` サブディレクトリを使い、
SDK更新時は非互換なキャッシュを再利用せず再構築します。旧SDKのキャッシュは残ります。
TensorRT-RTXは別のキャッシュ構成を維持します。場所・サイズの確認と消去はCLIから行えます。

```powershell
.\vc-rs.exe engine-cache info          # 場所・合計サイズ・モデル別の内訳を表示
.\vc-rs.exe engine-cache clear         # 確認のうえ全削除
.\vc-rs.exe engine-cache clear --yes   # 確認なしで全削除
```

キャッシュは再生成可能な派生データなので、削除しても次回のモデル読み込み時に
作り直されるだけです（その回だけ起動が長くなります）。
