# AVDub — Automated Video Localization & Dubbing Pipeline

Hệ thống lồng tiếng tự động theo kiến trúc **3-Phase Decoupled Pipeline**: ba kernel Kaggle độc lập, mỗi kernel chỉ nạp đúng nhóm model cần thiết lên **2× NVIDIA T4 (15GB/card)**, rồi bàn giao qua **GitHub Releases + GitHub Actions + repository_dispatch**. Toàn bộ tiến độ được báo qua Telegram Bot.

> GitHub Repository là trung tâm điều phối duy nhất: `state/jobs.json` và các script JSON nằm trên branch `pipeline-state`; media artifacts nằm trong Release theo tag `job-<job_id>`.

---

## 1. Kiến trúc tổng thể

```mermaid
flowchart LR
  A[workflow_dispatch / repository_dispatch] --> R{route job}
  R -->|phase 1| K1[perception\n2x T4]
  R -->|phase 2| K2[translation\n2x T4]
  R -->|phase 3| K3[synthesis\n2x T4]
  K1 -->|perception_raw.json + no_vocals + ref WAVs| S[(pipeline-state + Release)]
  K1 -.repository_dispatch: perception_done.-> R
  S --> K2
  K2 -->|dub_script.json| S
  K2 -.repository_dispatch: translation_done.-> R
  S --> K3
  K3 -->|final_dubbed_ID.mp4| S
  K3 -.synthesis_done.-> T[Telegram: link tải]
```

| Phase | `cuda:0` | `cuda:1` | Output chính |
|---|---|---|---|
| **perception** | Whisper-large-v3 (faster-whisper, FP16) → transcript + word timestamps; Demucs `htdemucs` → `vocals.wav` / `no_vocals.wav`; wav2vec2 → cluster giọng + `ref_speaker_X.wav` | PaddleOCR (hardsub) + Qwen-VL 4B (giới tính / tuổi / cảm xúc / hành động) | `perception_raw.json`, stems & ref WAVs |
| **translation** | Qwen-VL 4B — sửa ASR đối chiếu OCR, gán `speaker_id` toàn tập, dịch tiếng Việt isochron, gắn emotion tag | Qwen-VL 4B — cùng nhiệm vụ, nửa còn lại (index lẻ) | `dub_script.json` |
| **synthesis** | VieNeu-TTS v3 Turbo — `add_voice()` cache embedding → `infer_batch()` (index chẵn) | VieNeu-TTS v3 Turbo (index lẻ) | `final_dubbed_<job_id>.mp4` |

FFmpeg chạy trên CPU (đa luồng): `atempo` bị **kẹp trong [0.85, 1.25]**, `apad`/`atrim` ép đúng timecode, `sidechaincompress` auto-ducking nhẹ BGM, `loudnorm` rồi mux copy video stream.

---

## 2. Cấu trúc thư mục

```
.
├── core/
│   ├── config.py              # toàn bộ cấu hình đọc từ env; credential theo phase
│   ├── github_sync.py         # Contents API (retry 409/422) + Releases API (progress) + dispatch
│   ├── telegram_notifier.py   # start/complete/error/final-link, traceback rút gọn
│   ├── utils.py               # logging, retry, empty_cache(), fan-out multi-GPU (spawn)
│   └── requirements.txt
├── perception/
│   ├── run_perception.py
│   ├── kernel-metadata.json   # template, ${KAGGLE_USER} được thay lúc build
│   ├── perception_kernel.ipynb
│   └── requirements.txt
├── translation/            # run_translation.py + kernel-metadata.json + notebook + requirements
├── synthesis/              # run_synthesis.py + kernel-metadata.json + notebook + requirements
├── .github/
│   ├── scripts/build_kernel.py        # đóng gói kernel, inject runtime.env
│   └── workflows/pipeline_orchestrator.yml
├── state/
│   ├── jobs.json              # seed; bản live nằm trên branch pipeline-state
│   └── scripts/.gitkeep
├── .env.example
└── .gitignore
```

---

## 3. Thiết lập một lần

1. Tạo GitHub repo, tạo branch **`pipeline-state`**, commit nội dung `state/jobs.json` vào branch đó (`git checkout -b pipeline-state && git add state/jobs.json && git commit && git push`).
2. Vào **Settings → Secrets and variables → Actions** và thêm:

| Secret | Dùng cho |
|---|---|
| `GH_PAT_TOKEN` | Contents API + Releases API + `repository_dispatch` (cần quyền `repo`, `workflow`) |
| `PERCEPTION_KAGGLE_USER` / `PERCEPTION_KAGGLE_KEY` | Perception phase |
| `TRANSLATION_KAGGLE_USER` / `TRANSLATION_KAGGLE_KEY` | Translation phase |
| `SYNTHESIS_KAGGLE_USER` / `SYNTHESIS_KAGGLE_KEY` | Synthesis phase |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Mọi thông báo |
| `HF_TOKEN` *(tuỳ chọn)* | Tải model HuggingFace bị gated (được inject vào kernel) |

   Mỗi kernel **chỉ đọc đúng cặp credential của phase mình** (`Settings.require_phase_credentials()`), dù cả 6 biến đều có mặt.

3. Tạo 3 Kaggle notebook **private** với slug `dubflow-perception`, `dubflow-translation`, `dubflow-synthesis` (hoặc để `kaggle kernels push` tạo lần đầu), bật **GPU T4 ×2** và **Internet**. Nếu account chưa có kernel, chạy `kaggle kernels push -p <kernel_dir>` thủ công một lần để đăng ký slug.
4. Cài đặt gói VieNeu-TTS v3 Turbo theo wheel của nhà cung cấp trong cell pip của Synthesis phase (`requirements.txt` có chỗ dành riêng). Wrapper thử lần lượt `vienu`, `vienu_tts`, `vienu_tts_v3` và các chữ ký `add_voice` phổ biến.

> **Lưu ý model:** `Qwen4-VL` / `Qwen3-VL` trong bản thiết kế không có checkpoint công khai. Mặc định dùng `Qwen/Qwen2-VL-4B-Instruct`; đổi qua env `VLM_MODEL` khi có checkpoint mới. Các model khác đều override được: `WHISPER_MODEL`, `DEMUCS_MODEL`, `WAV2VEC_MODEL`, `TTS_MODEL`.

---

## 4. Chạy pipeline

**Tạo job mới**

1. Tạo Release `job-<job_id>` và upload video gốc với tên `source.mp4` (hoặc tên khai báo trong `source_video_asset`).
2. Thêm entry mới vào `state/jobs.json` trên branch `pipeline-state` (`status: QUEUED`).
3. Vào **Actions → AVDub Pipeline Orchestrator → Run workflow**, điền `job_id`, `start_phase = 1`.

Các bước sau tự động: Perception phase xong → dispatch `perception_done` → workflow nạp credential Translation phase → push kernel → … → Synthesis phase upload MP4, gửi link qua Telegram.

**Chạy local (không cần Kaggle)**

```bash
pip install -r core/requirements.txt -r perception/requirements.txt
cp .env.example .env      # điền đủ giá trị
python perception/run_perception.py --job-id demo_001
```

Script dùng `python-dotenv` để nạp `.env`; khi chạy trên Kaggle, `.github/scripts/build_kernel.py` ghi các giá trị này vào `runtime.env` trong kernel (private kernel + account kiểm soát; nếu dùng Kaggle Secrets UI thì giữ nguyên tên biến, không cần `runtime.env`).

---

## 5. Cơ chế chống xung đột & quản lý VRAM

- **Contents API:** mỗi lần ghi `jobs.json` đều đọc lại `sha` mới nhất, PUT kèm `sha`; nếu GitHub trả `409/422` thì đọc lại và thử lại tối đa `GITHUB_MAX_RETRIES` (mặc định 5) với backoff. Các script phase cũng ghi riêng từng file nên không ghi đè nhau.
- **Releases API:** upload streaming có tqdm, tự xoá asset cũ cùng tên rồi upload lại; download stream về `.part` rồi `replace()` để tránh file hỏng. Mọi yêu cầu retry theo `Retry-After` / 5xx.
- **VRAM:** sau mỗi model nặng gọi `torch.cuda.empty_cache()` + `ipc_collect()`; Demucs chạy subprocess riêng; mỗi phase chỉ nạp model của mình. Perception phase dùng hai worker **khác hàm** trên hai card (`{0: worker_audio, 1: worker_visual}`), Translation phase/3 fan-out round-robin (chẵn → `cuda:0`, lẻ → `cuda:1`) qua tiến trình `spawn` với `CUDA_VISIBLE_DEVICES` riêng.
- **Lỗi:** mọi exception ở boundary được ghi `FAILED` vào `jobs.json`, gửi `pipeline_failed`, báo Telegram kèm 8 dòng traceback cuối, rồi re-raise để Kaggle kernel hiển thị trạng thái thất bại.

---

## 6. Giới hạn cần biết

- GitHub Releases giới hạn **~2GB mỗi asset**; video dài cần chia đoạn hoặc dùng external storage (đổi `github_sync.upload_asset`).
- Kaggle có hạn ngạch GPU/ngày; monitor step trong workflow chỉ để log — nguồn sự kiện thật là `repository_dispatch` do chính kernel gửi.
- `atempo` bị kẹp [0.85, 1.25]; nếu chênh lệch timecode quá lớn, clip bị `atrim` ở cuối. Nên chỉnh `CHARS_PER_SECOND` cho đúng tốc độ thoại tiếng Việt (~11 ký tự/giây).
- `runtime.env` chứa secret bên trong kernel directory. Đây là private kernel thuộc account riêng; nếu tổ chức yêu cầu nghiêm ngặt hơn, chuyển sang Kaggle Secrets UI và bỏ bước ghi file này.
