# Architecture

## Request path

1. The browser checks the file name, type and size, then sends the image and model name to `POST /api/predict`.
2. The API checks the form fields, then decodes the image. The file's content decides whether it is a JPEG or PNG.
3. The model store checks the weights file. If it is missing, a Git LFS pointer or unreadable, the request ends with a 503 error.
4. The image is prepared for the chosen model.
5. The network returns one number between 0 and 1, the pneumonia score. At the threshold (0.5) or above, the label is `PNEUMONIA`.
6. Grad-CAM creates a heatmap for the predicted class. If it fails, the prediction is still returned with the reason.
7. The browser lays the heatmap over the uploaded image.

## Modules

| File | Job |
| :--- | :--- |
| `backend/pneumonet/api.py` | Routes, error format, threshold |
| `backend/pneumonet/preprocessing.py` | Decoding and per-model input scaling |
| `backend/pneumonet/model_store.py` | Finds, checks, loads and caches weights |
| `backend/pneumonet/gradcam.py` | Heatmaps |
| `backend/pneumonet/metrics.py` | Metrics from confusion matrices |
| `frontend/src/api.ts` | Typed API client |
| `frontend/src/results.ts` | Dashboard, calculated from `results/evaluation.json` |

## Errors

Every error looks like `{"error": {"code": "...", "message": "..."}}`.

| Status | Code | Meaning |
| ---: | :--- | :--- |
| 400 | `missing_image`, `invalid_model` | A form field is missing or wrong |
| 413 | `file_too_large` | The upload is over the limit |
| 415 | `unsupported_image` | A real image, but not JPEG or PNG |
| 422 | `unreadable_image` | Not an image, or damaged |
| 503 | `model_missing`, `model_lfs_pointer`, `model_load_error` | The model cannot be used |
| 500 | `internal_error` | Unexpected failure. Details stay in the server log |

## Decisions and trade-offs

- **No fallback predictions.** A demo mode is convenient, but a made-up medical label is worse than an error.
- **One results file.** The dashboard, the tests and the command-line report all calculate scores from the same counts, so they cannot drift apart.
- **Loading on first use.** The API starts quickly without TensorFlow, but the first prediction is slower.
- **Synchronous requests.** This is simple and enough for one local user. A shared deployment would need a production server and a queue.

## Settings

Set these as environment variables. The defaults are in [`.env.example`](../.env.example). The API reads the environment directly and does not load a `.env` file.
