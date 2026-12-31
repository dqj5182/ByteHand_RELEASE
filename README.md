<div align="center">
<h1>ByteHand: How Many Bytes Do We Need<br>for 2D Hand Pose Estimation?</h1>
<p><b><a href="https://dqj5182.github.io/">Daniel Sungho Jung</a>, <a href="https://cv.snu.ac.kr/index.php/~kmlee/">Kyoung Mu Lee</a></b></p>
<img src="assets/logo_cvlab.png" width="280" alt="Computer Vision Laboratory">
<p><b>Seoul National University</b></p>

<a>![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-brightgreen.svg)</a>
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
<a href='https://bytehand-release.github.io/'><img src='https://img.shields.io/badge/Project_Page-ByteHand-green' alt='Project Page'></a>
<a href="https://arxiv.org/pdf/2612.47693"><img src='https://img.shields.io/badge/Paper-ByteHand-blue' alt='Paper PDF'></a>
<a href="https://arxiv.org/abs/2612.47693"><img src='https://img.shields.io/badge/arXiv-ByteHand-red' alt='Paper PDF'></a>



<h2>arXiv 2026</h2>

<img src="assets/teaser.png" width="450" alt="A FreiHAND input crop and its SpanVote pose prediction, shown side by side.">


</div>

_**ByteHand** estimates **2D hand pose** of 21 joints from a single 64 × 64 RGB hand image. We provide **1KB** and **16KB** models, both of which include the inference code and learned parameters._

<div align="center">
<table>
  <tr>
    <th align="center">Model</th>
    <th align="center">Size</th>
    <th align="center">FreiHAND PCK@0.1</th>
  </tr>
  <tr>
    <td align="center">ByteHand (1KB)</td>
    <td align="center">1,017 Byte</td>
    <td align="center">33.07%</td>
  </tr>
  <tr>
    <td align="center">ByteHand (16KB)</td>
    <td align="center">16,374 Byte</td>
    <td align="center">55.44%</td>
  </tr>
</table>
</div>

## Installation

We recommend you to use an [Anaconda](https://www.anaconda.com/) virtual environment. Install a Python 3.11 environment along with NumPy and Pillow.

```bash
# Initialize conda environment
conda create -n bytehand python=3.11 -y
conda activate bytehand

# Install all packages
python -m pip install numpy==1.26.4 Pillow==10.2.0
```

## Demo

The bundled `assets/hand.jpg` is the FreiHAND input image shown in the teaser. To use your own image, supply a square RGB crop containing one hand. The demo saves a joint overlay and prints normalized coordinates as JSON.

```bash
# ByteHand 1KB model
python main.py --image assets/hand.jpg --model 1KB --output bytehand_1kb_pred.png

# ByteHand 16KB model
python main.py --image assets/hand.jpg --model 16KB --output bytehand_16kb_pred.png
```

## Inference

Download the evaluation split and run inference on all annotated hand cropped images. The first run prepares the 64 × 64 RGB crops automatically. Each full run reports PCK@0.1 and checks the number of correct joints against the paper.

**FreiHand v2 dataset**
```bash
# Download FreiHand v2 dataset
bash scripts/download_eval_data.sh freihand

# FreiHAND v2 evaluation
python main.py --dataset freihand --model 1KB
python main.py --dataset freihand --model 16KB
```

**COCO-WholeBody dataset**
```bash
# Download COCO-WholeBody v1.0 dataset
bash scripts/download_eval_data.sh wholebody

# COCO-WholeBody v1.0 evaluation
python main.py --dataset wholebody --model 1KB
python main.py --dataset wholebody --model 16KB
```

| Evaluation split | ByteHand (1KB) | ByteHand (16KB) |
| :--- | :---: | :---: |
| [FreiHAND v2](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) | 33.07% | 55.44% |
| [COCO-WholeBody v1.0](https://github.com/jin-s13/COCO-WholeBody#download) | 21.22% | 29.65% |

PCK@0.1 counts annotated joints within 10% of the crop width. The 16KB model aggregates predictions from 135 transformations per crop, so a full CPU run can take a while. Add `--limit 4` for a quick smoke test.

## Acknowledgement

We thank:

- [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563?WB=r3LuehDGKGTaGH1AKhY&s=20) for his innovative idea of 154-byte MNIST classifier.
- [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) and [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) for 2D hand pose estiamtion baseline.

## Reference
```  
@article{jung2026byte,    
    title = {ByteHand: How Many Bytes Do We Need for 2D Hand Pose Estimation?},
    author = {Jung, Daniel Sungho and Lee, Kyoung Mu},
    journal = {arXiv preprint arXiv:2612.47693},  
    year = {2026}  
}  
```