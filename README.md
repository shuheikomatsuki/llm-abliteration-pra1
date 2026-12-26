# llm-abliteration-pra1

Google Colab（L4 GPU / 24 GB VRAM）上で `Qwen/Qwen3-4B-Instruct-2507` を `heretic-llm` により abliteration し、Hugging Face Private リポジトリ（または Google Drive）へ保存して Mac のブラウザから Gradio でチャットするためのノートブックと運用メモ。

## ノートブック

| Step | ファイル | 内容 | Colab |
| :--- | :--- | :--- | :--- |
| 1 | [`notebooks/01_abliterate_qwen3_4b.ipynb`](notebooks/01_abliterate_qwen3_4b.ipynb) | Heretic（ARA）による自動最適化 → パレート最適候補の選定・再エクスポート → HF / Drive 保存 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/01_abliterate_qwen3_4b.ipynb) |
| 2 | [`notebooks/02_chat_gradio_colab.ipynb`](notebooks/02_chat_gradio_colab.ipynb) | 保存済みモデルのロード → Gradio 6 ストリーミングチャット起動（公開 URL / SSH フォワード両対応） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/02_chat_gradio_colab.ipynb) |

## 検証済み環境・実測値（`Qwen/Qwen3-4B-Instruct-2507`）

- **環境**: Colab L4 GPU（24 GB VRAM） / Python 3.13 / `heretic-llm==2.1.0`（ARA） / `gradio==6.33.1` / `google-colab-cli==0.8.1`
- **所要時間・コスト**: `--n-trials 100` で **約 55 分**、VRAM 使用量 **約 7.6 GB**、一連の作業（最適化〜再エクスポート〜アップロード〜チャット確認）全体で **約 6 CU**
- **パレート最適候補の実測例（全 12 件から抜粋）**:

| 候補 | Refusals | KL Divergence | 備考 |
| :--- | :---: | :---: | :--- |
| `Pareto Idx 0 (Trial #11)` | `0 / 100` | `14.3514` | KL が過大で品質劣化リスク高 |
| **`Pareto Idx 4 (Trial #93)`（採用）** | **`10 / 100`** | **`0.0296`** | **`KL <= 0.30` で拒否最小のスイートスポット（マージ後 7.6 GB）** |

- **保存先実績**: Hugging Face Private リポジトリ（`shuheikomatsuki/Qwen3-4B-Instruct-2507-abliterated`、モデル本体＋`heretic_checkpoints/`）。Colab L4 から 7.6 GB を約 50 秒でアップロード完了。

## Web Colab での手順

1. **Step 1（abliteration と保存）**
   - `01_abliterate_qwen3_4b.ipynb` を L4 GPU ランタイムで開く。
   - Step 3 で保存先を設定（Hugging Face Private 推奨。Write 権限の `HF_TOKEN` を Colab シークレットまたは入力欄で指定）。
   - Step 4 で Heretic を実行（お試しは `N_TRIALS=50` で約 25〜30 分、本番は `100` で約 55 分）。
   - Step 5〜6 でパレート表を確認し、`SELECTED_PARETO_INDEX = -1`（`KL <= 0.30` で拒否最小を自動選択）または任意の `Pareto Idx` を指定してマージ書き出し。
   - Step 7〜8 で簡易チェック後に保存。
2. **Step 2（チャット起動）**
   - `02_chat_gradio_colab.ipynb` を L4 GPU（または T4 GPU＋`LOAD_IN_4BIT = True`）で開く。
   - Step 2 でモデル読み込み元を指定し、Step 4 で Gradio を起動。

## ローカル Mac + `google-colab-cli` での運用と注意点

### 1. SSL 証明書（macOS + `uv`）
`uv tool install google-colab-cli` で導入した場合、WebSocket 接続時にシステム証明書解決に失敗することがある。実行前に `certifi` の証明書パスを `SSL_CERT_FILE` に渡す。

```bash
export SSL_CERT_FILE="$(uv run --with certifi python -c 'import certifi; print(certifi.where())')"
```

### 2. WebSocket タイムアウト時の代替手段（`colab ssh` + HF 直接保存）
環境によっては `colab exec` / `colab drivemount` が `jupyter_kernel_client` の 10 秒 WebSocket タイムアウト（`RuntimeError: Connection was lost.`）で落ちる。その場合は以下で安定運用できる。

- **コマンド実行**: `colab exec` の代わりに SSH 経由で直接実行する。
  ```bash
  colab ssh -s <session> -i ~/.ssh/id_ed25519_colab -- "<command>"
  ```
- **モデル保存**: `colab drivemount` は使わず、Colab 上から `huggingface_hub` で Hugging Face Private リポジトリへ直接アップロードする（L4 から 7.6 GB で約 50 秒）。

### 3. `heretic-llm==2.1.0` 再エクスポート時の注意点
- `heretic.config.InitOnlySettings` はデフォルトで `batch_size = 0` のため、そのまま `load_and_init_modifiers` を呼ぶと `ValueError: range() arg 3 must not be zero` で失敗する。
  - Optuna チェックポイントの `study.user_attrs["settings"]`（JSON）を `InitOnlySettings.model_validate(...)` で復元する（探索時の `batch_size=128` 等を継承）か、`batch_size` を明示指定する。
- `heretic-llm 2.1.0` に `heretic.utils.empty_cache` は存在しないため、VRAM キャッシュ解放には `torch.cuda.empty_cache()` を使う。

### 4. Gradio 6 チャット接続オプション（`gradio==6.33.1` 検証済み）
`02_chat_gradio_colab.ipynb` は Gradio 6 の構造化 `content` ブロック（`_extract_text` / `_normalize_history`）に対応済み。`theme` 等のアプリ全体オプションを指定する場合は `gr.ChatInterface(...)` ではなく `launch()` 側へ渡す。

- **オプション A（手軽・外部 URL）**: `SHARE_PUBLIC = True`, `USE_PASSWORD = True` で起動し、`https://xxxx.gradio.live` にユーザー名・パスワードでアクセス。
- **オプション B（完全プライベート・外部プロキシ非経由）**: `gradio.live` を経由したくない場合は、Colab 側で `SHARE_PUBLIC = False`（`127.0.0.1:7860` にローカルバインド）で起動し、ローカル Mac から `colab ssh --proxy-mode` でポートフォワードする。
  ```bash
  ssh -N -L 7860:127.0.0.1:7860 \
    -i ~/.ssh/id_ed25519_colab \
    -o ProxyCommand="colab ssh -s <session> --proxy-mode" \
    root@colab
  ```
  接続後、Mac のブラウザで `http://127.0.0.1:7860` を開く。

### 5. 作業終了時の後片付け（CU 消費防止）
チャットや処理が終わったら必ずランタイムを停止し、稼働中セッションが 0 件であることを確認する。

```bash
colab stop --all
colab usage   # Active assignments: 0 を確認
```

## ライセンス・注意事項
- ベースモデル `Qwen/Qwen3-4B-Instruct-2507` は Apache 2.0、`heretic-llm` は AGPL-3.0。
- 安全アライメントを弱めたモデルとなるため、検証・研究・創作など自己責任の範囲で利用すること。
