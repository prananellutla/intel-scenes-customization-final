# Intel Scenes: Practical Customization in PyTorch

Six-class outdoor scene classification: buildings, forest, glacier, mountain, sea, street.

## Dataset
Download Intel Image Classification from Kaggle and extract:
```
data/seg_train/<class>/*.jpg
data/seg_test/<class>/*.jpg
```
`seg_pred` is unlabeled and is not used. Keep data out of Git.

## Environment
Python 3.10+ recommended.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
For CUDA, install the matching PyTorch build from https://pytorch.org/get-started/locally/.
