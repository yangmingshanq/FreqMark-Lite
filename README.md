# FreqMark-Lite

FreqMark-Lite is a lightweight blind image watermarking method for content provenance.
It embeds a 64-bit message into 8x8 Haar DWT blocks with a local-variance-adaptive QIM
step, and a small CNN calibrator decodes it without the original image. Optional search
over crop scale and rotation angle handles geometric transforms.

## Layout

- `src/freqmark_v2.py` - FreqMarkLiteV2 model
- `src/train_v2.py` - training entry
- `src/attacks.py` - differentiable and evaluation attacks
- `src/data.py`, `src/metrics.py` - dataset and metrics
- `scripts/` - evaluation and benchmarking scripts
- `configs/` - training configs
- `results/v2/` - checkpoints (`last.pt`), metrics and evaluation logs

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ and PyTorch 2.x are recommended. Install the torch build matching your CUDA version.
`scripts/eval_trustmark.py` additionally needs `pip install trustmark`.

Images are read as plain folders and centre-cropped/resized to 256x256 on load:

```
data/cache256/
  train/
  val/
  test_div2k/
```

## Evaluation

```bash
python scripts/eval_probe.py \
  --ckpt results/v2/norefiner_s42/last.pt \
  --dir data/cache256/test_div2k \
  --out results/eval_s42.json --samples 100
```

Rotation search and tiled high-resolution evaluation:

```bash
python scripts/eval_angle_sync.py \
  --ckpt results/v2/norefiner_s42/last.pt \
  --out results/angle_s42.json --n 100 --angles 1 --range 15 --bs 2

python scripts/eval_highres_global.py \
  --ckpt results/v2/norefiner_s42/last.pt \
  --out results/highres_s42.json --n 15 --sizes 512,1024,full
```

## Training

Default model (98.5K params, no refiner):

```bash
python -u -m src.train_v2 --config configs/base_v2.yaml \
  --output results/v2/norefiner_s42 --epochs 10 --seed 42 --no-refiner \
  --eval-samples 100 --eval-dir data/cache256/test_div2k
```

Omit `--no-refiner` for the 209K variant, or pass `--msg-bits 32/128/256` for other payload sizes.

Pre-trained checkpoints for seeds 42-46 are in `results/v2/norefiner_s*` (default) and
`results/v2/main_s*` (with refiner).

## Citation

If you use this code, please cite the paper.
