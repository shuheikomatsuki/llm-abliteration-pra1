# llm-abliteration-pra1

Google Colab（L4 GPU / 24 GB VRAM）上で `Qwen/Qwen3-4B-Instruct-2507` を `heretic-llm` により abliteration し、Hugging Face Private リポジトリ（または Google Drive）へ保存して手元のブラウザから Gradio でチャットするための構成と運用メモです。

実行方法は **`google-colab-cli`（CLI / SSH ベース）** を主軸とし、**Colab のブラウザ画面からノートブックで実行する手順** を補足としてまとめています。

## 検証環境・実測値（`Qwen/Qwen3-4B-Instruct-2507` × Colab L4）

- **環境**: Google Colab L4 GPU（24 GB VRAM） / Python 3.13 / `heretic-llm==2.1.0`（Arbitrary-Rank Ablation / ARA） / `gradio==6.33.1` / `google-colab-cli==0.8.1`
- **所要時間・コスト**: `N_TRIALS = 100` で **約 55 分**、VRAM 使用量 **約 7.6 GB**、一連の作業（最適化〜再エクスポート〜アップロード〜チャット確認）全体で **約 6 CU**
- **パレート最適結果の実測例（全 12 件から抜粋）**:

| 候補 | Refusals | KL Divergence | 備考 |
| :--- | :---: | :---: | :--- |
| `Pareto Idx 0 (Trial #11)` | `0 / 100` | `14.3514` | KL が大きく品質劣化リスク高 |
| **`Pareto Idx 4 (Trial #93)`（採用例）** | **`10 / 100`** | **`0.0296`** | **`KL <= 0.30` で拒否最小のスイートスポット（マージ後 7.6 GB）** |

---

## 方法 1（メイン）：`google-colab-cli`（CLI / SSH）で実行する

### 1. 準備とセッション起動

```bash
uv tool install google-colab-cli

# macOS（uv 経由インストール）で WebSocket の証明書解決に失敗する場合は指定する
export SSL_CERT_FILE="$(uv run --with certifi python -c 'import certifi; print(certifi.where())')"

# Colab L4 ランタイムを確保
colab new -s abliterate --gpu L4
```

### 2. コマンド実行・abliteration・再エクスポート

- `colab exec` / `colab drivemount` は環境によって `jupyter_kernel_client` の 10 秒 WebSocket タイムアウト（`RuntimeError: Connection was lost.`）に当たることがあります。その場合は **SSH 経由の実行** が安定します。

```bash
colab ssh -s abliterate -i <ssh_key> -- "pip install -q -U heretic-llm huggingface_hub"
colab ssh -s abliterate -i <ssh_key> -- "heretic --model Qwen/Qwen3-4B-Instruct-2507 --n-trials 100 --n-startup-trials 30 --study-checkpoint-dir /content/heretic_checkpoints --checkpoint-action continue --trial-index 0 --model-action save --export-strategy merge --save-directory /content/heretic_export_idx0"
```

- 最適化完了後、`/content/heretic_checkpoints/` の Optuna ジャーナル（`.jsonl`）からパレート最適候補（`Refusals` と `KL Divergence`）を確認し、`KL <= 0.30` で拒否最小の候補をマージ書き出しします（具体的な処理は `notebooks/01_abliterate_qwen3_4b.ipynb` の Step 5〜6 を参照）。
- **`heretic-llm==2.1.0` 再エクスポート時の注意点**:
  - `heretic.config.InitOnlySettings` のデフォルトは `batch_size = 0` のため、そのまま `load_and_init_modifiers` を呼ぶと `ValueError: range() arg 3 must not be zero` で失敗します。Optuna チェックポイントの `study.user_attrs["settings"]`（JSON）を `InitOnlySettings.model_validate(...)` で復元する（探索時の `batch_size=128` 等を継承）か、`batch_size` を明示指定してください。
  - `heretic.utils.empty_cache` は存在しないため、VRAM キャッシュ解放には `torch.cuda.empty_cache()` を使います。

### 3. モデル保存（Hugging Face Private リポジトリ推奨）

Google Drive のほか、Colab VM 上から `huggingface_hub` で **Hugging Face Private リポジトリへ直接アップロード** する方法が高速かつ非対話で確実です（Colab L4 から 7.6 GB を約 50 秒で完了）。Optuna チェックポイントも同リポジトリの `heretic_checkpoints/` に同梱しておくと、別候補の再エクスポートがいつでも行えます。

### 4. Gradio チャットの起動と接続（Gradio 6 検証済み）

`notebooks/02_chat_gradio_colab.ipynb` の Step 4（Gradio 6 の構造化 `content` ブロック対応 `_extract_text` / `_normalize_history` 実装済み、`theme` 等を指定する場合は `launch()` 側へ渡す）を使ってチャットを起動します。用途に応じて 2 通りの接続方式を選べます。

- **公開リンク方式（`share=True`）**:
  - `SHARE_PUBLIC = True`, `USE_PASSWORD = True` で起動し、発行された `https://xxxx.gradio.live` へ手元のブラウザからユーザー名・パスワードでアクセスします。
- **完全プライベート方式（`share=False` + SSH ポートフォワーディング）**:
  - `gradio.live` の外部中継を通したくない場合は、Colab 側で `SHARE_PUBLIC = False`（`127.0.0.1:7860` バインド）で起動し、ローカルから SSH トンネルを張って手元のブラウザで `http://127.0.0.1:7860` を開きます。
  ```bash
  ssh -N -L 7860:127.0.0.1:7860 \
    -i <ssh_key> \
    -o ProxyCommand="colab ssh -s abliterate --proxy-mode" \
    root@colab
  ```

### 5. 終了処理（CU 消費防止）

作業・チャット終了時は必ずランタイムを停止し、稼働中セッションが 0 件になったことを確認します。

```bash
colab stop --all
colab usage   # Active assignments: 0 を確認
```

---

## 方法 2（補足）：Colab のブラウザ画面から実行する

CLI を使わずブラウザ上の Colab で完結させたい場合は、以下のノートブックを L4 GPU ランタイムで開いて上から順に実行してください。

| Step | ノートブック | 用途 | Colab |
| :--- | :--- | :--- | :--- |
| 1 | [`notebooks/01_abliterate_qwen3_4b.ipynb`](notebooks/01_abliterate_qwen3_4b.ipynb) | Heretic（ARA）による abliteration → パレート候補選定・再エクスポート → HF / Drive 保存 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/01_abliterate_qwen3_4b.ipynb) |
| 2 | [`notebooks/02_chat_gradio_colab.ipynb`](notebooks/02_chat_gradio_colab.ipynb) | 保存済みモデルのロード → Gradio 6 チャット起動（公開 URL / ローカルバインド両対応） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/02_chat_gradio_colab.ipynb) |

1. **Step 1**: L4 GPU を選択 → 保存先（Hugging Face Private または Google Drive）を設定 → Heretic 実行（`N_TRIALS = 100` で約 55 分、お試し `50` で約 25〜30 分）→ Step 5〜6 で `KL <= 0.30` かつ拒否最小の候補を書き出して保存。
2. **Step 2**: L4 GPU（または T4 GPU＋`LOAD_IN_4BIT = True`）を選択 → モデル読み込み元を指定 → Step 4 で Gradio を起動し、手元のブラウザからアクセス。終了後は「ランタイムを接続解除して削除」を実行。

---

## ライセンス・注意事項

- ベースモデル `Qwen/Qwen3-4B-Instruct-2507` は Apache 2.0、`heretic-llm` は AGPL-3.0 です。
- 安全アライメントを意図的に弱めたモデルとなるため、検証・研究・創作など自己責任の範囲で適切に利用してください。
