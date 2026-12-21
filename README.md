<div align="center">

# TV-AudioRemover: Joint Text‑Visual Guided Sound Removal with Multi‑Task Hard‑Mixture Curriculum

**TV-AudioRemover has been accepted to ICLR 2027.**

<p align="center">
  <a href="https://arxiv.org/abs/2609.25864" style="text-decoration:none"><img src="https://img.shields.io/badge/arXiv-2609.25864-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"/></a>
  &nbsp;
  <a href="https://yjx-research.github.io/TV-AudioRemover/" style="text-decoration:none"><img src="https://img.shields.io/badge/Demo%20Page-Explore-4285f4.svg?logo=googlechrome&logoColor=white" alt="Demo Page"/></a>
  &nbsp;
  <a href="https://github.com/PixCtrol/TV-AudioRemover" style="text-decoration:none"><img src="https://img.shields.io/badge/GitHub-Code-blue.svg?logo=github&logoColor=white" alt="GitHub Repository"/></a>
  &nbsp;
  <a href="https://huggingface.co/YJX-Xiaomi/TV-AudioRemover-Lite" style="text-decoration:none"><img src="https://img.shields.io/badge/HuggingFace-TV--AudioRemover--Lite-ffd21e.svg?logo=huggingface&logoColor=black" alt="Hugging Face Model"/></a>
</p>

</div>

<p align="center">
If you find this project useful, please consider giving a star ⭐️~
</p>

## 📣 **Updates**

- [x] [2026-09] **[Technical report](https://arxiv.org/abs/2609.25864)** — Released on arXiv with the full method, data construction pipeline, evaluation benchmark, and experimental results.
- [x] [2026-09] **[Demo Page](https://yjx-research.github.io/TV-AudioRemover/)** — Available with intuitive side-by-side target sound removal comparisons between TV-AudioRemover and all evaluated baseline models.
- [x] [2026-12] **Inference code** — Released for TV-AudioRemover-Lite (159M), the lightweight open-source variant. See [Installation](#-installation) and [Quick Start](#-quick-start) below.
- [x] [2026-12] **Model weights (Lite)** — [TV-AudioRemover-Lite](https://huggingface.co/PixCtrol/TV-AudioRemover-Lite) released on Hugging Face (159M parameters, <10% performance gap vs. full model on most metrics).
- [x] [2026-12] TV-AudioRemover has been accepted to ICLR 2027.
- [ ] **AV-Remove-Bench** — Coming soon, including the benchmark samples and evaluation protocol.


<div align="center">

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

### 👥 **Authors**

<div>
    <!-- Row 1: 6 authors -->
    <div style="margin-bottom: 2px;">
        Xinyue Guo<sup>*</sup>,&nbsp;
        Jianxuan Yang<sup>*†</sup>,&nbsp;
        Daiguo Zhou<sup>*</sup>
    </div>
    <!-- Row 2: 7 authors -->
    <div>
        Jiagao Hu,&nbsp;
        Yuxuan Chen,&nbsp;
        Fei Wang,&nbsp;
        Jian Luan
    </div>
</div>
<!-- Affiliations -->
<div>
    MiLM Plus, Xiaomi Inc.
    <br>
    *Equal contribution &nbsp;&nbsp; †Corresponding author
</div>
</div>

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📺 **Intro Video**

https://github.com/user-attachments/assets/7c2e6b10-3e8b-484b-8f98-85eadc8fdf5f

For comparison with other methods, visit [Demo Page](https://yjx-research.github.io/TV-AudioRemover/).

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🎧 **Overview**

**TV-AudioRemover** is a target sound removal system for selectively eliminating unwanted sounds while preserving the rest of an audio mixture. Its primary use case is soundtrack cleanup after visual object removal: given a visually edited video, the original mixed audio, and a natural-language instruction, it suppresses the sound associated with the removed visual object. Built on a multimodal diffusion Transformer (MM-DiT) with flow matching, TV-AudioRemover generates cleaned audio at 44.1 kHz.

Beyond visually edited videos, the same selective sound-removal capability opens up broader application scenarios, including removing off-screen voice-overs or narration, text-guided editing of audio-only content, and soundtrack-only removal of an in-frame sound from an otherwise unedited video. These use cases enable flexible cleanup of speech, music, and sound effects without muting or regenerating the entire soundtrack.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🎨 **Teaser Figure**

<div align="center">
    <img src="assets/teaser.png" width="60%">
    <p style="margin-top: 8px; text-align: center; font-style: italic;">
        Overview of the Visual-Text Guided Sound Removal framework TV-AudioRemover.
    </p>
</div>

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🚀 **Key Features**

- **Visual-Text Guided Sound Removal** — Remove the sound of a visually deleted object using both the edited video and a text instruction for precise multimodal control.
- **Flexible Application Scenarios** — Extend selective sound removal to off-screen voice-over or narration cleanup, text-guided audio-only editing, and in-frame sound removal from videos whose visuals remain unchanged.
- **Multi-Task Capability** — Supports extraction (keep target), deletion (remove target), and joint preserve-remove modes via generalized instruction modeling.
- **Million-Scale Data Construction Pipeline** — A scalable, quality-controlled pipeline for constructing high-quality single-object audio-visual aligned samples and synthesizing task-specific mixture-target pairs across speech, music, and sound effects.
- **AV-Remove-Bench** — An audio-visual target removal benchmark with comprehensive scene diversity and broad acoustic coverage, equipped with two removal-specific objective metrics introduced in this work—Target Source Suppression Ratio (TSSR) and Preserved Source Fidelity (PSF)—along with an MLLM-based evaluation protocol.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📦 **Data Construction Pipeline**

<div align="center">
    <img src="assets/pipeline.png" width="90%">
    <p style="margin-top: 8px; text-align: center; font-style: italic;">
        Data processing pipeline for constructing single-object audio-visual aligned samples.
    </p>
</div>

To acquire high-quality training data, we devise a pipeline to construct a million-scale dataset of single-object audio-visual aligned samples, from which we synthesize mixture-target pairs customized for model training.

**Stage 1 — MLLM Tagging**: Qwen3-Omni annotates each candidate with structured information (scene type, source multiplicity, sound category, main sounding-object label) and checks audio-visual correspondence. Mismatched samples are rejected.

**Stage 2 — Source Classification**: Aligned samples are divided into single-source and multi-source cases. Multi-source samples are processed by SAM Audio to separate the source corresponding to the main visual object.

**Stage 3 — Quality Filtering**: A proxy hard filter (CLAP × PC score) and a perceptual filter (SAJ score) ensure both semantic alignment and audio quality. Category balancing over speech, music, and sound effects yields the final clean manifest.

**Stage 4 — Mixture Synthesis**: For each clean sample A, semantically different interference clips B and optionally C are mixed with A to form two-source (A+B) and three-source (A+B+C) mixtures, generating three edit modes: *extract* (mixture = A+B(+C), output = A), *delete* (mixture = A+B+C, output = A+C, i.e., remove B and preserve the rest), and *both* (mixture = A+B, output = A).

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📊 **AV-Remove-Bench**

We present **AV-Remove-Bench**, An audio-visual target removal benchmark with comprehensive scene diversity and broad acoustic coverage. It contains 77 audio-visual clips (~6 seconds each) covering speech, music, and sound effects.

**Data Sources:**
- **Public datasets** — MUSIC-AVQA (music), AVSpeech (speech), Condensed Movies / AVSBench / VGGSound-test (sound effects)
- **Generated samples** — Seedance 2.0 with manually designed prompts spanning all three audio categories
- **Real recordings** — Daily real-world scenes focusing on sound-effect-centric object removal

**Scenario Types:**
- Multi-sounding-object scenes (two or more clearly distinguishable sounding objects)
- Foreground-target-plus-stable-background scenes (foreground target sound mixed with stable background ambience)

**Evaluation Protocol:**
- *Objective metrics*: Target Source Suppression Ratio (TSSR), Preserved Source Fidelity (PSF), IS, SAJ Overall, IB-AV, DeSync
- *MLLM-based judging*: Gemini 2.5 Pro scores four aspects (visual target removal, video fidelity, audio target removal, preserved audio fidelity) on a 1–5 scale

### Dataset Examples

<div align="center">
    <img src="assets/av-remove-bench_visual.png" width="65%" alt="Six AV-Remove-Bench examples showing video frames and audio spectrograms from recorded scenes, generated samples, and public datasets across sound effects, music, and speech">
    <p style="margin-top: 8px; text-align: center; font-style: italic;">
        Representative examples from AV-Remove-Bench. Each example pairs a video frame with an audio spectrogram and a description of the co-occurring sounds.
    </p>
</div>

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🧠 **Method Highlights**

<div align="center">
    <img src="assets/tv-audioremover.png" width="90%">
    <p style="margin-top: 8px; text-align: center; font-style: italic;">
        Architecture of the TV-AudioRemover multimodal diffusion Transformer.
    </p>
</div>

- **Task Tokens & Generalized Instructions**: Learnable task embeddings (extract / delete / both) combined with diverse natural-language templates improve instruction following and reduce prompt overfitting.
- **Modality-Specific Global Guidance**: Dedicated global conditions for visual, textual, and audio branches — the audio branch is modulated by the visual condition (positive cue about retained scene) rather than text.
- **Multi-Task Learning**: Joint training on extraction, deletion, and preserve-remove tasks enhances target-source localization and prevents over-removal.
- **Hard-Mixture Curriculum**: Fine-tuning with acoustically confusing mixtures (e.g., male vs. female voices, timbre-similar instruments) sharpens fine-grained discrimination.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📈 **Performance**

TV-AudioRemover achieves state-of-the-art performance on both subjective and objective metrics for text-only-guided and text-visual-guided audio removal tasks.

### Metric Guide

- **Rubric-based evaluation metrics of MMAE:** **IFR** measures instruction compliance for audio editing, **CR** evaluates preservation consistency of unmodified audio content, while **EMR** quantifies the exact-match success rate where all rubric criteria are fully satisfied.
- **Audio quality and separation:** **IS** measures overall audio quality and diversity, while **SAJ Overall** measures perceptual source-separation quality.
- **Target removal and source preservation:** **TSSR** measures how effectively the target sound is suppressed, while **PSF** measures how faithfully non-target sounds are preserved.
- **Instruction following and audio fidelity:** **Instr. Comp.<sub>a</sub>** measures whether the requested target sound is removed, while **Fidelity<sub>a</sub>** evaluates the naturalness and preservation of the remaining audio.
- **Audio-visual consistency:** **IB-AV** measures semantic correspondence between the edited audio and video, while **DeSync** estimates their temporal offset. Higher is better for all metrics except **DeSync**, where lower is better.

### Objective Evaluation

**Table 1: Objective results on the MMAE removal subset.**
<table>
  <thead>
    <tr>
      <th align="center">Method</th>
      <th align="center">Instruction Following ↑</th>
      <th align="center">Consistency ↑</th>
      <th align="center">Exact Match ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">ZETA</td><td align="center">58.99</td><td align="center">42.70</td><td align="center">0.00</td></tr>
    <tr><td align="center">MMEdit</td><td align="center">51.70</td><td align="center"><strong>82.47</strong></td><td align="center">10.42</td></tr>
    <tr><td align="center">Audio-Omni</td><td align="center">48.51</td><td align="center">56.49</td><td align="center">2.08</td></tr>
    <tr><td align="center">UNISON</td><td align="center"><u>72.19</u></td><td align="center">73.77</td><td align="center"><u>20.83</u></td></tr>
    <tr><td align="center"><strong>TV-AudioRemover</strong></td><td align="center"><strong>76.77</strong></td><td align="center"><u>82.25</u></td><td align="center"><strong>22.92</strong></td></tr>
  </tbody>
</table>


**Table 2: Objective quantitative comparison on AV-Remove-Bench.**
<table>
  <thead>
    <tr>
      <th rowspan="2" align="center">Group</th>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">Audio Quality &amp; Separation</th>
      <th colspan="2" align="center">Target Removal &amp; Preservation</th>
      <th colspan="2" align="center">Instruction Following &amp; Audio Fidelity</th>
      <th colspan="2" align="center">Audio-Visual Consistency</th>
    </tr>
    <tr>
      <th align="center">IS ↑</th>
      <th align="center">SAJ ↑</th>
      <th align="center">TSSR ↑</th>
      <th align="center">PSF ↑</th>
      <th align="center">Instr. Comp.<sub>a</sub> ↑</th>
      <th align="center">Fidelity<sub>a</sub> ↑</th>
      <th align="center">IB-AV ↑</th>
      <th align="center">DeSync ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">T-AV</td><td>AVI-Edit</td><td align="center">3.16</td><td align="center">2.24</td><td align="center">2.60</td><td align="center">9.58</td><td align="center">3.56</td><td align="center">2.57</td><td align="center">19.22</td><td align="center">0.77</td></tr>
    <tr><td align="center">T-AV</td><td>InstructAV2AV</td><td align="center">3.45</td><td align="center">2.60</td><td align="center">-2.88</td><td align="center">9.86</td><td align="center">2.65</td><td align="center">3.04</td><td align="center">14.81</td><td align="center">0.76</td></tr>
    <tr><td align="center">T-A</td><td>ZETA</td><td align="center">3.27</td><td align="center">2.95</td><td align="center">5.71</td><td align="center">10.54</td><td align="center">3.69</td><td align="center">3.22</td><td align="center">18.71</td><td align="center">0.75</td></tr>
    <tr><td align="center">T-A</td><td>Audio-Omni</td><td align="center">2.15</td><td align="center">2.20</td><td align="center">4.96</td><td align="center">9.01</td><td align="center">4.39</td><td align="center">1.68</td><td align="center">8.23</td><td align="center">1.13</td></tr>
    <tr><td align="center">T-A</td><td>UNISON</td><td align="center"><strong>3.63</strong></td><td align="center">2.77</td><td align="center">-2.39</td><td align="center">9.99</td><td align="center">4.27</td><td align="center">3.44</td><td align="center">18.00</td><td align="center">0.78</td></tr>
    <tr><td align="center">VT-A</td><td>SAM Audio</td><td align="center">3.23</td><td align="center">2.42</td><td align="center">3.54</td><td align="center">10.07</td><td align="center">3.70</td><td align="center">3.90</td><td align="center">17.89</td><td align="center">0.93</td></tr>
    <tr><td align="center">VT-A</td><td>MMAudioSep</td><td align="center">3.48</td><td align="center">2.67</td><td align="center">2.98</td><td align="center">10.15</td><td align="center">3.41</td><td align="center">3.94</td><td align="center">23.49</td><td align="center">0.97</td></tr>
    <tr><td align="center">VT-A</td><td><strong>TV-AudioRemover (Ours)</strong></td><td align="center">3.55</td><td align="center"><strong>3.46</strong></td><td align="center">6.35</td><td align="center"><strong>10.79</strong></td><td align="center"><strong>4.79</strong></td><td align="center"><strong>3.96</strong></td><td align="center"><strong>27.32</strong></td><td align="center"><strong>0.60</strong></td></tr>
    <tr><td align="center">VT-A</td><td><strong>TV-AudioRemover-Lite (Ours)</strong></td><td align="center">3.50</td><td align="center">3.20</td><td align="center"><strong>6.92</strong></td><td align="center">10.42</td><td align="center">4.75</td><td align="center">3.72</td><td align="center">25.28</td><td align="center">0.68</td></tr>
  </tbody>
</table>

> Group: **T-AV** = audio-visual joint removal; **T-A** = audio-only editing (no visual condition); **VT-A** = visual-text conditioned audio-only editing.

### Human Subjective Evaluation

| Method | TRC ↑ | BP ↑ | TN ↑ | OQ ↑ | AC ↑ | ASR ↑ |
|:-------|:-----:|:----:|:----:|:----:|:----:|:-----:|
| AVI-Edit | 0.51 | 0.32 | 0.35 | 0.35 | 39.37 | 21.43% |
| InstructAV2AV | 0.38 | 0.43 | 0.28 | 0.31 | 37.20 | 18.86% |
| ZETA | 0.42 | 0.63 | 0.55 | 0.55 | 53.36 | 36.69% |
| Audio-Omni | 0.48 | 0.24 | 0.20 | 0.19 | 30.75 | 11.69% |
| UNISON | 0.65 | 0.60 | 0.60 | 0.62 | 62.00 | 49.35% |
| SAM Audio | 0.86 | 0.83 | 0.89 | 0.88 | 85.72 | 81.58% |
| MMAudioSep | 0.75 | 0.88 | 0.92 | 0.81 | 83.00 | 80.74% |
| **TV-AudioRemover (Ours)** | **0.98** | **0.89** | **0.94** | **0.95** | **93.80** | **97.40%** |

> **Human evaluation metrics:** TRC measures target removal completeness; BP measures preservation of non-target background audio; TN measures temporal smoothness and naturalness; OQ measures overall listening quality. AC is their weighted composite score, and ASR is the percentage of samples that succeed across all four dimensions.

### Comparison with Commercial Audio-Visual Editing Models

We further compare TV-AudioRemover with commercial audio-visual editing systems on AV-Remove-Bench. TV-AudioRemover achieves the strongest target sound suppression, preserved-source fidelity, and audio instruction compliance, while remaining competitive in audio-visual consistency.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">Audio Quality &amp; Separation</th>
      <th colspan="2" align="center">Target Removal &amp; Preservation</th>
      <th colspan="2" align="center">Instruction Following &amp; Audio Fidelity</th>
      <th colspan="2" align="center">Audio-Visual Consistency</th>
    </tr>
    <tr>
      <th align="center">IS ↑</th>
      <th align="center">SAJ ↑</th>
      <th align="center">TSSR ↑</th>
      <th align="center">PSF ↑</th>
      <th align="center">Instr. Comp.<sub>a</sub> ↑</th>
      <th align="center">Fidelity<sub>a</sub> ↑</th>
      <th align="center">IB-AV ↑</th>
      <th align="center">DeSync ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Seedance 2.0</td><td align="center">3.36</td><td align="center">2.50</td><td align="center">-5.63</td><td align="center">9.70</td><td align="center">3.17</td><td align="center">3.83</td><td align="center">23.71</td><td align="center">0.58</td></tr>
    <tr><td>Seedance 2.5</td><td align="center">2.85</td><td align="center">2.93</td><td align="center">3.63</td><td align="center">10.59</td><td align="center">4.36</td><td align="center">4.11</td><td align="center"><strong>30.66</strong></td><td align="center"><strong>0.49</strong></td></tr>
    <tr><td>Seed Audio 1.5</td><td align="center"><strong>4.11</strong></td><td align="center">2.97</td><td align="center">2.80</td><td align="center">10.30</td><td align="center">3.72</td><td align="center">4.16</td><td align="center">25.14</td><td align="center">0.76</td></tr>
    <tr><td>MiniMax H3</td><td align="center">3.30</td><td align="center">2.25</td><td align="center">0.76</td><td align="center">9.97</td><td align="center">3.41</td><td align="center"><strong>4.30</strong></td><td align="center">23.52</td><td align="center">0.64</td></tr>
    <tr><td><strong>TV-AudioRemover (Ours)</strong></td><td align="center">3.55</td><td align="center"><strong>3.46</strong></td><td align="center"><strong>6.35</strong></td><td align="center"><strong>10.79</strong></td><td align="center"><strong>4.79</strong></td><td align="center">3.96</td><td align="center">27.32</td><td align="center">0.60</td></tr>
  </tbody>
</table>

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🤖 **TV-AudioRemover-Lite (Open-Source Version)**

We release **TV-AudioRemover-Lite**, a lightweight open-source variant that reduces parameter count from **1.04B → 159M** (~85% reduction). In AV-Remove-Bench evaluations, the performance gap vs. the full model is **under 10%** on the vast majority of metrics. Compared with other open-source models, TV-AudioRemover-Lite still ranks among the top performers.

### Model Comparison

**Table: AV-Remove-Bench comparison between TV-AudioRemover and TV-AudioRemover-Lite.**

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th colspan="2" align="center">Audio Quality &amp; Separation</th>
      <th colspan="2" align="center">Target Removal &amp; Preservation</th>
      <th colspan="2" align="center">Instruction Following &amp; Audio Fidelity</th>
      <th colspan="2" align="center">Audio-Visual Consistency</th>
      <th rowspan="2" align="center">Parameters</th>
      <th rowspan="2" align="center">Average Inference Time (s)</th>
    </tr>
    <tr>
      <th align="center">IS ↑</th>
      <th align="center">SAJ ↑</th>
      <th align="center">TSSR ↑</th>
      <th align="center">PSF ↑</th>
      <th align="center">Instr. Comp.<sub>a</sub> ↑</th>
      <th align="center">Fidelity<sub>a</sub> ↑</th>
      <th align="center">IB-AV ↑</th>
      <th align="center">DeSync ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>TV-AudioRemover (Full)</strong></td><td align="center"><strong>3.55</strong></td><td align="center"><strong>3.46</strong></td><td align="center">6.35</td><td align="center"><strong>10.79</strong></td><td align="center"><strong>4.79</strong></td><td align="center"><strong>3.96</strong></td><td align="center"><strong>27.32</strong></td><td align="center"><strong>0.60</strong></td><td align="center">1.04 B</td><td align="center">2.07</td></tr>
    <tr><td><strong>TV-AudioRemover-Lite</strong></td><td align="center">3.50</td><td align="center">3.20</td><td align="center"><strong>6.92</strong></td><td align="center">10.42</td><td align="center">4.75</td><td align="center">3.72</td><td align="center">25.28</td><td align="center">0.68</td><td align="center"><strong>159 M</strong></td><td align="center"><strong>1.24</strong></td></tr>
  </tbody>
</table>

**Parameter Efficiency Across Models**

<div align="center">
    <img src="assets/key-metrics-with-lite.png" width="100%" alt="Model parameter count versus TSSR, PSF, IB-AV, and SAJ on AV-Remove-Bench, including TV-AudioRemover and TV-AudioRemover-Lite">
    <p style="margin-top: 8px; text-align: center; font-style: italic;">
        Key metrics versus model parameter count on AV-Remove-Bench. The horizontal axis uses a logarithmic scale; higher is better for all four metrics. Orange stars denote TV-AudioRemover (Full), and dark-red stars denote TV-AudioRemover-Lite.
    </p>
</div>

With only **159M parameters**, TV-AudioRemover-Lite reduces model size by approximately **85%** relative to the 1.04B full model while achieving **TSSR 6.92**, **PSF 10.42**, **IB-AV 25.28**, and **SAJ 3.20**. Compared with the full model, it retains competitive performance on most metrics while ranking among the leading methods compared with other evaluated models. Its average inference time is **1.24 s**, compared with **2.07 s** for the full model in the evaluation reported above.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🧱 **Installation**

### 🔑 **Prerequisites**

- Python 3.10+
- PyTorch 2.5.1+
- NVIDIA GPU with a CUDA-compatible driver (recommended)
- FFmpeg (required for video composition)

### ⚙️ **Environment Setup**

```bash
# Clone the repository
git clone https://github.com/PixCtrol/TV-AudioRemover.git
cd TV-AudioRemover

# Create conda environment
conda create -n tv-audioremover python=3.10.16
conda activate tv-audioremover

# Install PyTorch with CUDA 12.1 support
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# Install dependencies and FFmpeg
pip install -r requirements.txt
conda install -c conda-forge ffmpeg
```

### 📦 **Model Weights**

Download the model weights from Hugging Face and put them under `model_weights/`:

```bash
# Download pretrained weights
pip install huggingface-hub==0.26.2
huggingface-cli download YJX-Xiaomi/TV-AudioRemover-Lite --resume-download --local-dir model_weights --local-dir-use-symlinks False
```

The expected layout is:

```
model_weights/
├── model_index.json
├── weights/
│   └── tv-audioremover-lite.pth     # TV-AudioRemover-Lite (159M)
└── ext_weights/
    ├── v1-44.pth                    # 44.1 kHz VAE + vocoder
    └── synchformer_state_dict.pth   # audio-visual sync encoder
```

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🛠 **Quick Start**

### 🎨 **Inference**

```text
python demo.py --audio PATH --prompt TEXT [OPTIONS]

Options:
  --variant               TEXT       Model variant. (default: tv-audioremover-lite)
  --video                 PATH       Optional conditioning video, e.g., after visual object removal. (default: None)
  --audio                 PATH       Path to the original mixed audio. (required)
  --prompt                TEXT       Instruction for sound removal or extraction. (required)
  --duration              FLOAT      Processing duration in seconds. (default: input audio duration)
  --cfg_strength          FLOAT      Classifier-free guidance strength. (default: 4.5)
  --num_steps             INT        Number of Euler ODE sampling steps. (default: 25)
  --output                PATH       Output directory. (default: ./output)
  --seed                  INT        Random seed. (default: 42)
  --weights               PATH       Override the main model checkpoint path. (default: None)
  --skip_video_composite             Skip composing the output video. (default: False)
  --full_precision                   Use float32 instead of bfloat16. (default: False)
```

### 📌 **Supported Tasks**

**Target sound removal is the model's primary task.** Target sound extraction is an additional capability enabled by its multi-task training: rather than removing the specified sound and preserving the rest, extraction retains the specified sound while suppressing other sources in the mixture. Both tasks support text-only guidance or joint visual-text guidance through the same inference interface.

| Task | video | audio | prompt |
| --- | --- | --- | --- |
| Visual-Text Guided Removal | conditioning video | original mixture (required) | removal instruction (required) |
| Text-Only Removal | None | original mixture (required) | removal instruction (required) |
| Visual-Text Guided Extraction | conditioning video | original mixture (required) | extraction instruction (required) |
| Text-Only Extraction | None | original mixture (required) | extraction instruction (required) |

### 📋 **Usage Examples**

The following examples use the video and mixed audio in [`examples/input/`](examples/input/).

- Visual-Text Guided Sound Removal (primary use case)

```bash
python demo.py \
    --video "examples/input/demo1.mp4" \
    --audio "examples/input/demo1.wav" \
    --prompt "[DELETE] remove knife chopping sound and keep all other sounds" \
    --output "./output/visual_removal"
```

- Text-Only Sound Removal (no conditioning video)

```bash
python demo.py \
    --audio "examples/input/demo2.wav" \
    --prompt "[DELETE] remove dog barking sound and keep all other sounds" \
    --output "./output/text_removal"
```

- Visual-Text Guided Sound Extraction

```bash
python demo.py \
    --video "examples/input/demo3.mp4" \
    --audio "examples/input/demo3.wav" \
    --prompt "[EXTRACT] extract male speaking sound" \
    --output "./output/visual_extraction"
```

- Text-Only Sound Extraction (no conditioning video)

```bash
python demo.py \
    --audio "examples/input/demo4.wav" \
    --prompt "[EXTRACT] extract the sound of saxophone" \
    --output "./output/text_extraction"
```

Each command writes the processed audio and, when video composition is enabled, a video to its output directory:

| File | Content |
| --- | --- |
| `<stem>.flac` | the processed audio for the requested removal or extraction task |
| `<stem>.mp4` | the video re-composited with the processed audio |

With video input, `<stem>` is the input video's filename stem (e.g., `demo1`).
In text-only mode, `<stem>` is the input audio's filename stem (e.g., `demo1`).

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📝 **Citation**

If you find this repository useful, please consider citing our paper:

```bibtex
@misc{guo2026tvaudioremoverjointtextvisualguided,
  title={TV-AudioRemover: Joint Text-Visual Guided Sound Removal with Multi-Task Hard-Mixture Curriculum},
  author={Xinyue Guo and Jianxuan Yang and Daiguo Zhou and Jiagao Hu and Yuxuan Chen and Fei Wang and Jian Luan},
  year={2026},
  eprint={2609.25864},
  archivePrefix={arXiv},
  primaryClass={cs.MM},
  url={https://arxiv.org/abs/2609.25864},
}
```

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 🙏 **Acknowledgments**

This project and the production of the intro video use the following datasets:<br>
VGGSound (<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" style="color:#007bff; text-decoration:none;">CC BY 4.0</a>), AudioSet (<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" style="color:#007bff; text-decoration:none;">CC BY 4.0</a>), AVSpeech (<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" style="color:#007bff; text-decoration:none;">CC BY 4.0</a>), Condensed Movies (<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" style="color:#007bff; text-decoration:none;">CC BY 4.0</a>), WavCaps (research-only), ACAVCaps (<a href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" style="color:#dc3545; text-decoration:none;">CC BY-NC 4.0</a>), MUSIC-AVQA (<a href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" style="color:#dc3545; text-decoration:none;">CC BY-NC 4.0</a>), and AVSBench (<a href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" style="color:#dc3545; text-decoration:none;">CC BY-NC 4.0</a>).<br>
All resources are used for <strong>academic and non-commercial demonstration purposes only</strong>.

This project is inspired by the following works:<br>
[stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools), [MMAudio](https://github.com/hkchengrex/MMAudio), [MMAudioSep](https://github.com/sony/mmaudiosep), [Make-An-Audio 2](https://github.com/bytedance/Make-An-Audio-2), [Synchformer](https://github.com/v-iashin/Synchformer), and [BigVGAN](https://github.com/NVIDIA/BigVGAN).<br>
Thanks for their contributions.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

## 📞 **Contact**

If you have any questions or suggestions, please feel free to contact us at yangjianxuan@xiaomi.com.

<hr style="border: none; border-top: 3px solid #333; margin: 16px 0;">

<div align="center">

2026 TV-AudioRemover Project. All Rights Reserved.

</div>
