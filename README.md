# 会議文字起こしWebアプリ

Zoom会議の音声をブラウザ内で文字起こしし、話者分離（Aさん/Bさん/Cさん…）・フィラー除去・議事録作成まで行う静的Webアプリです。サーバー不要、Muse非依存。音声データはPCのブラウザ内だけで処理され、外部に送信されません（LLM整形・議事録を使う場合のみ、テキストが設定したAPIへ送られます）。

## 利用シーン

- デスクPC（アプリのインストール不可でも可）でChromeを2タブ開く
  - タブ1: Zoomブラウザ版（別アカウント、資料共有用）
  - タブ2: このアプリ
- iPadがメイン（マイクで話す）。Zoomタブの音声には相手全員＋自分の声が入る

## 開き方

**公開URL: https://ystyle-tools.github.io/**

デスクPCのChromeでこのURLを開くだけで使えます（インストール不要）。Zoomブラウザ版のタブとは別タブで開いてください。

`getDisplayMedia`（タブ音声取得）は secure context が必要なため、https配信が必須です。このリポジトリ（ystyle-tools.github.io）がそのままGitHub Pagesで配信されています。

ローカルで動かす場合:
1. **localhost**: Pythonが入っていれば、フォルダ内で `python -m http.server 8000` → `http://localhost:8000` を開く。
2. **file:// で直接開く**: 仕様上はsecure contextですが、ESモジュールやWorkerの制約で動かない可能性が高いです。

初回起動時にモデルをダウンロードします（Haas ASR 約167MB＋話者分離 約33MB）。ブラウザにキャッシュされるので2回目以降は速くなります。

## 使い方

1. タブ1でZoomブラウザ版に入り、資料共有の準備をする
2. タブ2でこのアプリを開き、モデル準備完了（「ASR: 準備完了 / 話者分離: 準備完了」）を待つ
3. 「● 録音開始」を押す → 共有ピッカーで「Chromeタブ」→ Zoomのタブを選び、**「タブのオーディオも共有」をON**にして共有
4. 会議中、約10秒ごとに文字起こしが追加されます。話者ラベルは1分ごとの話者分離で更新されます（最初は「？さん」表示の場合あり）
5. 「■ 停止」で最終処理（残りの文字起こし＋最終話者分離）
6. 必要に応じて「正式な言葉に整形」「議事録を作成」（LLM APIキー設定時）、「Markdownで保存」

注意:
- このタブは**別ウィンドウで表示したまま**にし、ピン留めしてください（非表示タブはタイマー制限・メモリセーバーで止まることがあります）
- Zoomで画面共有するときは「画面全体」ではなく特定ウィンドウ／タブを選んでください（文字起こしタブまで相手に見えるため）
- 会議音声の記録になるため、参加者への録音・文字起こしの断りは通常の録画と同じ扱いで行ってください
- **PC本体の音量を0にしないでください**（2026-12-16実機確認、Mac Chrome）: 音量0だとタブ音声取得も止まり、字幕が出なくなります。音量0以外（最小1目盛りでも）なら表示されます。デスクPCから音を出したくない場合は、音量を最小1目盛り残すか、出力先を音の出ない機器（モニター等）に切り替えてください。Zoom／再生側の音量スライダーは下げず、Chromeタブ自体のミュートもしないでください
- 録音ファイル（mp3/wav等）からの文字起こしも可能です（「録音ファイルから文字起こし」）。（公開版にはサンプル音声は同梱していません）

## LLM設定（任意）

「正式な言葉への整形」と「議事録作成」はOpenAI互換APIを使います。画面下部の「LLM設定」にベースURL・モデル名・APIキーを入力してください（キーはそのブラウザのlocalStorageにだけ保存されます）。

- OpenAI: `https://api.openai.com/v1` / `gpt-4o-mini` 等
- Gemini（OpenAI互換、既定・推奨）: `https://generativelanguage.googleapis.com/v1beta/openai` / `gemini-3.8-flash`（2026-12-16確認。旧 `gemini-2.0-flash` は提供終了で404になる。整形は発言ごとにAPIを呼ぶため、無料枠の回数を重視する場合は `gemini-3.5-flash-lite` も可）

未設定でも、文字起こし・フィラー除去（ルールベース）・話者分離・エクスポートは動作します。

## 構成

| 部品 | 実装 |
|---|---|
| 音声取得 | `getDisplayMedia`（Zoomタブ＋タブオーディオ）→ AudioWorkletで16kHzモノラル化 |
| 文字起こし | Haas-ja-v1.5三値版（verbatimモード固定）を @aituber-onair/transcription 0.0.5 由来の Local Haas Worker を改造して実行（ONNX Runtime Web、WebGPU優先/WASM）。発話区間（VAD）ごとに投入 |
| 話者分離 | diarization-js（pyannote speaker-diarization-community-1 のONNX移植、segmentation＋WeSpeaker埋め込み＋VBxクラスタリング）。蓄積音声全体に1分ごと＋終了時に再実行し、ラベルを更新 |
| フィラー除去 | ルールベース（ええと/えー/あのー等）。LLM整形時はそちらでも除去 |
| 整形・議事録 | ユーザーのOpenAI互換APIキーでLLM呼び出し（任意） |

## 既知の限界

- **話者ラベルの確定は遅れます**: 字幕は約10秒ごと、話者ラベルは1分ごとの再分離で更新。会議終了時の最終結果が最も正確です
- **同時発話・短い相づち**は話者を誤ることがあります。声が似た人同士も混ざる場合があります
- **処理速度**: WebGPUが使えないPCではWASM実行になり、話者分離が実時間より遅くなる場合があります（その場合ラベル更新が遅れます。文字起こし自体は継続します）
- **長時間会議**: 音声をメモリに蓄積するため、数時間級ではメモリ使用量が増えます（16kHzモノラルで1時間約115MB）
- Haas-ja-v1.5三値版は2026-12-18公開の新しいモデル（文字誤り率4.97%）、@aituber-onair/transcription はalpha、diarization-js もalphaです。実会議での精度は未検証のため、まずサンプル音声と短い会議で試してください
- Zoomタブ音声に含まれるのは会議参加者全員の声です（自分の声はiPad経由で会議に入ったものが含まれます）

## ライセンス

| 部品 | ライセンス |
|---|---|
| Haas-ja-v1.5-Ternary（モデル） | Apache-2.0（StudioYebisu、元モデル third-intelligence/Haas-ja-v1.5） |
| @aituber-onair/transcription（Local Haas Worker同梱） | MIT（`licenses/` に同梱） |
| diarization-js | Apache-2.0（`licenses/` に同梱） |
| pyannote segmentation-3.0（モデル） | MIT |
| WeSpeaker ResNet34 埋め込み（モデル） | CC-BY-4.0（帰属: WeSpeaker / pyannote） |
| ONNX Runtime Web | MIT |

モデルファイルは初回起動時にHugging Faceから取得します（Haas: StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit、話者分離: briox/diarization-js-community-1）。
