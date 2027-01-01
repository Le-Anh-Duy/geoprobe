# GeoProbe

Interactive attention intervention for explainable image geolocation.

Reference implementation for the MMM 2027 demonstration paper *GeoProbe:
Interactive Attention Intervention for Explainable Image Geolocation*.

GeoProbe adds a region-conditioned, key-indexed bias to the pre-softmax
attention logits of GeoCLIP's CLIP ViT-L/14 vision tower, independently per
layer, and reports how far the predicted GPS coordinate moves. No training, no
gradients, no architectural change: the baseline and the intervened prediction
are two forward passes of identical weights.

Setting every bias to zero is an exact no-op, so the displayed baseline is the
unmodified model rather than an approximation.

## Repository layout

| Path | Contents |
|---|---|
| `backend/` | FastAPI service: loads GeoCLIP once, patches the 24 vision layers, serves predictions and WeDetect-Uni proposals |
| `frontend/` | React (Vite) UI: upload, region selection, per-layer `a`/`b` controls, map comparison |
| `experiments/` | Dataset-scale evaluation on Img2GPS3k that produces the paper's numbers |
| `results/` | Committed run summaries and per-image CSVs |
| `demo-images/` | Pre-screened photographs for the live demonstration |
| `paper/` | LaTeX source of the demonstration paper |
| `docs/HOW_IT_WORKS.md` | Detailed walkthrough of the intervention and the request path |
| `third_party/geo-clip` | Submodule: GeoCLIP fork made compatible with Transformers v4/v5 |

## Quick start

```bash
git clone --recursive https://github.com/Le-Anh-Duy/geoprobe.git
cd geoprobe
```

Already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

Requirements: Python 3.11 to 3.14, Node.js 22.12 or newer, and about 5 GB of free
disk space. Runs on Windows, Linux and Apple silicon Macs (macOS 14 or newer);
PyTorch no longer ships wheels for Intel Macs.

### One command (recommended, and what to use for a live demonstration)

On Windows write `py` instead of `python3`.

```bash
python3 demo.py setup    # once, with internet: installs, builds, downloads the models
python3 demo.py check    # loads the model offline and compares it with demo-images/README.md
python3 demo.py          # starts everything and opens http://127.0.0.1:8000
```

After `setup`, `start-demo.bat` (Windows) or `start-demo.sh` (Linux/macOS) does
the same as the last line. Everything is served from one address, and Hugging
Face is not contacted at start-up, so the network at the venue does not matter.
`setup --skip-proposals` leaves out the optional WeDetect-Uni step below.

**Save to history** keeps a run with its image, regions and settings in
`history/` on the computer that runs the backend (`GEOPROBE_HISTORY_DIR` names
another folder). The page opens with the newest saved run, and everyone who can
open the page sees the same history. Deleted runs move to `history/deleted/`.

### By hand, for development

```bash
cd backend
python3 -m venv .venv
```

Activate it with the line for your shell:

| Shell | Command |
|---|---|
| Linux, macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| Git Bash | `source .venv/Scripts/activate` |

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

The versions in `requirements.txt` are pinned on purpose: with torch 2.16 the
backend stops at import because `torch.jit.script` was removed.

The first run downloads CLIP ViT-L/14 (~1.6 GB) into `~/.cache/huggingface`.
Once it is there, set `HF_HUB_OFFLINE=1` to start without contacting Hugging
Face; otherwise start-up can wait for minutes on a poor connection.
The GeoCLIP location encoder, its MLP head and the 100k-point GPS gallery ship
inside the submodule. A GPU is not required: one CPU request returns both
predictions in about eight seconds.

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The backend must be reachable at
`http://127.0.0.1:8000`.

### Prompt-free region proposals (optional)

`demo.py setup` already does this. By hand, with the environment active:

```bash
python backend/scripts/setup_wedetect_uni.py
```

Downloads the official WeDetect-Base-Uni checkpoint and exports its visual-only
proposal graph to ONNX at `~/.cache/wedetect/wedetect_anything_base.onnx`.
Point `WEDETECT_UNI_ONNX` at another export to override. The UI's
**Generate proposals** button then calls `POST /proposals`; the defaults are an
objectness threshold of `0.4` and an NMS IoU of `0.7`.

WeDetect is GPL-3.0. Its source and checkpoint are fetched at setup time and
deliberately kept outside this repository.

## Reproducing the paper

See [`experiments/README.md`](experiments/README.md).

## Demonstration

`demo-images/` holds photographs screened with
`backend/scripts/screen_demo_images.py`, which reports how far each WeDetect
proposal moves the top-1 prediction. Roughly a quarter of images with proposals
do not move the prediction at all, which is fine in aggregate and poor on
stage, so candidates are chosen in advance.

Basemap tiles and reverse-geocoded place names come from public map services
and are cartographic context only; they are not part of model inference, and
inference itself runs offline.

## Citation

```bibtex
@inproceedings{le2027geoprobe,
  title     = {GeoProbe: Interactive Attention Intervention for Explainable
               Image Geolocation},
  author    = {Le, Anh-Duy and Tran, Gia-Huy and Luu, Duc-Tuan and
               Tran, Anh-Duy and Dang-Nguyen, Duc-Tien},
  booktitle = {Proceedings of the 33rd International Conference on Multimedia
               Modeling (MMM)},
  year      = {2027}
}
```

## Licences

This repository is MIT (see `LICENSE`). GeoCLIP is MIT. WeDetect is GPL-3.0 and
is not distributed here.
