# LLM Abliteration Practice — Qwen3-4B-Instruct-2507 × Heretic × Colab Gradio

Google Colaboratory（L4 GPU / VRAM 24 GB）を使って **`Qwen/Qwen3-4B-Instruct-2507`** を **Heretic** で自動 abliteration（無検閲化）し、**MacBook Pro のブラウザから Gradio 経由でリアルタイムチャット**できるまでの完全ワークフローです。

---

## ノートブック一覧（Colab でそのまま開けます）

| ステップ | ノートブック | 用途 | Colab で開く |
| :--- | :--- | :--- | :--- |
| **Step 1** | [`notebooks/01_abliterate_qwen3_4b.ipynb`](notebooks/01_abliterate_qwen3_4b.ipynb) | Heretic で自動 abliteration → パレート最適候補の確認＆選択 → Google Drive / Hugging Face に保存 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/01_abliterate_qwen3_4b.ipynb) |
| **Step 2** | [`notebooks/02_chat_gradio_colab.ipynb`](notebooks/02_chat_gradio_colab.ipynb) | 保存したモデルを読み込み、パスワード保護付き Gradio チャット画面を公開（MacBook Pro からアクセス） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuheikomatsuki/llm-abliteration-pra1/blob/main/notebooks/02_chat_gradio_colab.ipynb) |

---

## 実行手順（ゴールまでの最短ルート）

### 1. 無検閲モデルの作成と保存（初回のみ）
1. 上の **Step 1（Open In Colab）** を開きます。
2. メニューの **「ランタイム」→「ランタイムのタイプを変更」** から **L4 GPU** を選択します。
3. **Step 3** で保存先を設定します。
   - **Google Drive を使う場合**：`USE_GOOGLE_DRIVE = True`（空き容量 8〜10 GB 目安）
   - **Hugging Face を使う場合**：`USE_HUGGINGFACE = True` にして `HF_REPO_ID`（例：`your-name/Qwen3-4B-Instruct-2507-heretic`）を入力し、Write 権限の `HF_TOKEN` を Colab シークレットまたは入力欄で設定（`HF_PRIVATE = True` で非公開保存可）。
4. **Step 4** で Heretic を実行します（`N_TRIALS = 50` で約 15〜25 分、`100` で約 35〜45 分）。
   - Google Drive を有効にしていればチェックポイントも Drive に自動保存されるため、万が一途中で切断されても `CHECKPOINT_ACTION = "continue"` で途中再開できます。
5. **Step 5〜6** でパレート最適候補（`Refusals` と `KL Divergence` の一覧）を確認します。
   - デフォルト（`SELECTED_PARETO_INDEX = -1`）で **`KL <= 0.30` かつ拒否数が最小のバランス候補** を自動選択します。
6. **Step 7〜8** で日本語の動作確認と最終保存が完了します。

### 2. MacBook Pro から Gradio 経由でチャット（2回目以降もこれだけ）
1. 上の **Step 2（Open In Colab）** を開き、ランタイムを **L4 GPU**（または T4 GPU＋`LOAD_IN_4BIT = True`）に設定します。
2. **Step 2** で読み込み元（`google_drive` または `huggingface`）を選び、Step 1〜4 を順番に実行します。
3. Step 4 の出力に表示される以下を控えて、**MacBook Pro の Safari / Chrome** で開きます：
   - 公開 URL：`https://xxxxxxxx.gradio.live`
   - ログイン情報：`Username` / `Password`（未指定時は安全なランダムパスワードが自動生成されます）
4. チャット画面が開いたら、画面下の **Additional Inputs** から System Prompt・Temperature・Max New Tokens を自由に調整して会話できます。

---

## 注意事項
- **Colab の GPU 消費**：チャットを使い終わったら Step 4 のセルを停止し、**「ランタイム」→「ランタイムを接続解除して削除」** を行ってください。
- **ライセンス**：ベースモデル `Qwen/Qwen3-4B-Instruct-2507` は Apache 2.0、ツール `heretic-llm` は AGPL-3.0 です。
- **取り扱い**：安全アライメントを意図的に弱めたモデルになるため、検証・創作・研究など自己責任の範囲で適切にご利用ください。
