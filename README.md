# Verdikt: Review Summarizer

Verdikt turns a pile of customer reviews into one short summary: an overall verdict, then what people liked and what they complained about.

> **Example output**
> A few diners are won over by fast turnaround and accurate orders, but most are put off by dismissive handling of complaints and hygiene lapses. On the plus side: frequent praise for fast turnaround on orders that arrive right. On the downside: reports of dismissive handling of mistakes; hygiene lapses in the kitchen; reports of staff unfamiliar with the menu; and repeated mentions of questionable freshness.

The summarizer is [PRIMERA](https://huggingface.co/allenai/PRIMERA-multinews), a Longformer encoder-decoder model built for summarizing many documents at once. It was fine-tuned in two stages on Amazon product reviews (AmaSum) and synthetic restaurant and product reviews, and the trained model is public on the Hugging Face Hub as [userboiboi/verdikt-primera](https://huggingface.co/userboiboi/verdikt-primera). A FastAPI backend serves the model, and a React frontend lets you paste reviews and read the result.

```
React + Tailwind frontend  ──POST /api/v1/summarize──▶  FastAPI backend  ──▶  fine-tuned PRIMERA
      (frontend/)                                          (backend/)       (Hugging Face Hub)
```

## Project layout

| Path | What it holds |
|---|---|
| `frontend/` | React 19 + TypeScript + Tailwind CSS v4 app (Vite), using TanStack Query for the API call. |
| `backend/` | FastAPI app: settings, the `/summarize` route, the model wrapper and pytest tests. |
| `deploy/hf-space/` | The Gradio app, settings and dependencies for hosting the model on a Hugging Face ZeroGPU Space. |
| `src/` | Data building and training: AmaSum preprocessing, the synthetic data generator, dataset packing and the training loop. |
| `test/` | Scripts that score a trained model on a test split and print sample outputs. |
| `KAGGLE.md` | Step-by-step guide for training on a Kaggle GPU notebook. |
| `datasets/`, `models/`, `checkpoints/` | Data, model weights and training checkpoints. These aren't in the repository because of their size. The trained model is on the Hugging Face Hub, and the data can be rebuilt as described below. |

## Running the app

You need Python 3.13 and Node.js. You don't need to train anything: by default the backend downloads the trained model, [userboiboi/verdikt-primera](https://huggingface.co/userboiboi/verdikt-primera), from the Hugging Face Hub on its first start (about 1.8 GB) and caches it.

### Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Optionally, create `backend/.env` to change the defaults:

```
SUMMARIZER_PATH=userboiboi/verdikt-primera  # default; or a local model folder, relative to the project root or absolute
FRONTEND_URL=http://localhost:5173          # default; the origin allowed by CORS
```

Start the development server from the `backend` folder:

```bash
fastapi dev app/main.py
```

The model loads once at startup. Interactive API docs are at http://localhost:8000/docs.

### Frontend

```bash
cd frontend
npm install
```

Create `frontend/.env`:

```
VITE_API_URL=http://localhost:8000/api/v1
```

Then run `npm run dev` and open http://localhost:5173. Vite reads `.env` only at startup, so restart it after editing the file.

## API

`POST /api/v1/summarize`

```json
{
  "business_name": "Maple & Crumb",
  "texts": [
    "Great coffee and the staff are lovely.",
    "Waited 20 minutes and my order was still wrong."
  ]
}
```

Response:

```json
{
  "business_name": "Maple & Crumb",
  "review_count": 2,
  "summary": "..."
}
```

`texts` needs 1 to 45 reviews, each at most 5,000 characters; other requests get a 422 error. The model doesn't use `business_name`; it's only echoed back. Reviews are joined with PRIMERA's `<doc-sep>` token and truncated to 4,096 tokens in total, which is about 30–60 typical reviews. On a CPU a summary takes roughly 20–60 seconds.

`GET /health` returns `{"status": "ok"}`.

## Deployment

The frontend and the model are hosted separately: the frontend on Vercel, and the model on a free Hugging Face Space with **ZeroGPU** hardware.

**Model: Hugging Face ZeroGPU Space.** Free accounts can host up to 2 ZeroGPU Spaces (the account needs a verified email and to be over 30 days old). ZeroGPU only runs Gradio apps, and attaches a GPU only while a function marked `@spaces.GPU` runs. So in production the frontend doesn't call the FastAPI backend: `deploy/hf-space/server.py` exposes the summarizer as one Gradio endpoint, `/summarize`, reusing the backend's settings, request limits and `Summarizer` from `backend/app`. The frontend calls it with Gradio's JS client. That folder also holds the Space's settings (`README.md`) and dependencies (`requirements.txt`, with CUDA PyTorch).

1. Create a Space with the **Gradio** SDK and **ZeroGPU** hardware.
2. Upload the Space files, then the backend's `app` package next to them:
   ```bash
   hf upload <user>/<space-name> deploy/hf-space . --repo-type space
   hf upload <user>/<space-name> backend/app app --repo-type space --exclude "**/__pycache__/*"
   ```
   Repeat the second command whenever the backend code changes.

The Space downloads the model when it starts. Each summary uses a few seconds of GPU time, and Hugging Face gives every visitor a daily GPU allowance (2 minutes without logging in, 5 with a free account). A Space sleeps after a period without visits, and the first request afterwards waits while it starts and loads the model.

**Frontend: Vercel.** Import the GitHub repository into Vercel and set:

- **Root Directory:** `frontend`. Vercel detects Vite and uses `npm run build`.
- **Environment variable:** `VITE_SPACE_ID` = `<user>/<space-name>`. When it's set, the frontend calls the Space; without it, it calls the FastAPI backend at `VITE_API_URL`, as in local development. Vite builds these values into the page, so redeploy after changing them.

`frontend/vercel.json` sends every path to `index.html`, so client-side routes still load when the page is refreshed.

**Other hosts.** The FastAPI backend also runs on any host with about 3 GB of memory: `backend/Dockerfile` builds an image with CPU-only PyTorch and the model included, serving on port 7860. Point the frontend's `VITE_API_URL` at it and set the backend's `FRONTEND_URL` to the frontend's address for CORS.

## Data

| Dataset | Built by | Contents |
|---|---|---|
| `amasum` | download | [AmaSum](https://github.com/abrazinskas/SelSum): Amazon products, each with its customer reviews and an expert-written verdict, pros and cons. |
| `amasum_modified` | `src/build_amasum_modified.py` | Each product's verdict, pros and cons joined into one target with fixed transitions ("On the plus side: …; On the downside: …"). No new content is added. |
| `neg_data_modified` | `src/generate_synthetic_modified.py` | 3,200 mixed and 2,450 negative synthetic examples, 75% restaurants and 25% products. |
| `positive_data` | `src/generate_synthetic_modified.py --dataset positive` | 1,700 mostly positive synthetic examples with 0 or 1 cons. |

**Why synthetic data.** AmaSum's verdicts are positive catalogue copy written by editors: none of its 25,203 summaries has an empty cons list, and few are negative. A model trained only on AmaSum calls almost everything good. The generator fills that gap with mixed, negative and positive examples, mostly from restaurants.

**How the generator stays grounded.** Each example starts from a plan of which topics are strengths and which are flaws. The reviews are written from that plan, and the summary mentions only topics that appear in the reviews. Words such as "many", "frequent" or "repeated" are used only when at least 3 reviews mention the topic, and a con mentioned once gets a hedged lead ("a lone complaint about …"). Phrase banks for reviews and summaries are large and are checked for repetition: no 6-word phrase appears in more than about 1.5% of summaries.

**Packing for training.** `src/prepare_dataset.py` converts the raw JSON folders into a Hugging Face dataset (`<name>_hf`) with `documents` (the reviews) and `verdict` (the target) columns. The environment variable `RUN_TYPE` chooses the mix:

| `RUN_TYPE` | Mix |
|---|---|
| `amasum` (default) | The folder named by `RAW_DATA_NAME` on its own. |
| `neg` | The `RAW_DATA_NAME` folder plus a seeded sample of 2,250 / 100 / 100 AmaSum examples. |
| `final` | `positive_data` + `neg_data_modified` + the same AmaSum sample: 9,000 / 400 / 400 rows. |

```powershell
$env:RUN_TYPE = "final"; $env:RAW_DATA_NAME = "positive_data"; python src/prepare_dataset.py
```

## Training

`src/train.py` uses Hugging Face Accelerate and was run on Kaggle with two T4 GPUs; see [KAGGLE.md](KAGGLE.md). Only the last 6 decoder layers are trained. That keeps memory within a T4's limits and protects what the pretrained model already knows.

| Stage | Starts from | Data | Learning rate |
|---|---|---|---|
| 1 | `allenai/PRIMERA-multinews` | `amasum_modified_hf` (all AmaSum) | 4e-5 |
| 2 | stage 1's `epoch_1` | the `final` mix: positive, mixed, negative and AmaSum | 2e-5 |

Both stages run 2 epochs with a linear schedule and 5% warmup, and save a model after each epoch to `FINAL_DIR/epoch_0` and `FINAL_DIR/epoch_1`. Stage 2 keeps AmaSum in its data (replay) so the model doesn't forget it while learning the new summary styles. During stage 2, validation scores each kind (positive, AmaSum, mixed, negative) separately, so a drop on one kind is visible.

Settings come from environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `DATA_DIR` | Packed dataset to train on | `datasets/amasum_hf` |
| `NEG_FINE_TUNE` | `true` for stage 2: load `MODEL_DIR` and use the lower learning rate | `false` |
| `MODEL_DIR` | Model to start stage 2 from | `models/trained1` |
| `FINAL_DIR` | Where to save each epoch | `models/trained2` |

For example, stage 2 on Windows:

```powershell
$env:DATA_DIR = "datasets/positive_data_hf"; $env:NEG_FINE_TUNE = "true"
$env:MODEL_DIR = "models/stage1/epoch_1"; $env:FINAL_DIR = "models/stage2"
python src/train.py      # with several GPUs: accelerate launch src/train.py
```

To score a model on a test split, set `DATA_DIR` and `MODEL_DIR` and run `python test/test.py`. It prints ROUGE and the test loss.

## Results

Test-set scores. Each row was scored on the test split of its own training data, so the rows use different test sets:

| Model | Test data | ROUGE-1 | ROUGE-2 | ROUGE-L | Loss |
|---|---|---|---|---|---|
| PRIMERA on AmaSum verdicts only | AmaSum | 23.47 | 5.17 | 17.94 | 2.82 |
| Stage 1 | AmaSum, joined targets | 32.55 | 9.48 | 18.94 | 2.52 |
| Stage 2 (served model) | positive, AmaSum, mixed and negative, 100 each | 38.05 | 15.57 | 26.13 | 1.34 |

An earlier stage 2 run without the positive data scored 41.7 ROUGE-1 on mixed, 36.2 on negative and 34.0 on AmaSum validation examples. AmaSum held steady at stage 1's level, so replay did its job.

### Known limitations

These come from testing on real Google and Amazon reviews rather than synthetic test data:

- **The overall verdict is unreliable.** The model doesn't weigh how many reviews are positive or negative. An evenly split set was described as "most are put off", and a mostly positive one as having "one minor gripe".
- **The most common complaint is sometimes missed**, for example slow service, and one-off points can be called "frequent".
- **ROUGE overstates quality.** The synthetic test data comes from the same generator as the training data, so it rewards the generator's phrasing.
- **`no_repeat_ngram_size=3`** in `backend/app/services/summarizer.py` sometimes breaks the second "On the downside" heading ("OnThe downside"). Setting it to 4 fixes this.

Planned fixes: tag each input with its overall sentiment from a review-level classifier so the verdict leans the right way, and build a small test set of real reviews to measure changes.

## Tests

```bash
cd backend
pytest              # fast tests; the model is mocked
pytest -m slow      # also loads the real model and generates a summary
```

## Acknowledgements

- [PRIMERA](https://arxiv.org/abs/2110.08499) by Xiao et al., 2022, via Hugging Face Transformers.
- [AmaSum](https://arxiv.org/abs/2105.11908) by Bražinskas et al., 2021.

This project is licensed under the Apache License 2.0. The model is fine-tuned from PRIMERA (Apache-2.0) and trained in part on AmaSum (MIT).
