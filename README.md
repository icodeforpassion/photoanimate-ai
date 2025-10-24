# 🎥 PhotoAnimate-AI

AI tool that animates still photos using motion transfer powered by the First Order Motion Model (FOMM).

## Setup (macOS / M1)

```bash
git clone https://github.com/icodeforpassion/photoanimate-ai.git
cd photoanimate-ai
conda env create -f environment.yml
conda activate photoanimate
```

## Command Line Mode

Place your still photo at `data/source.jpg` and your driving video at `data/driving.mp4`, then run:

```bash
python animate_picture.py
```

The generated animation will be saved as `output.mp4`.

## Browser Mode (Dash)

```bash
python app.py
```

Open your browser to http://127.0.0.1:8050/ and upload a photo and driving video to generate the animation.

## Project Structure

```
photoanimate-ai/
├── animate_picture.py
├── app.py
├── config/
│   └── vox-256.yaml
├── data/
├── checkpoints/
├── environment.yml
├── README.md
└── .gitignore
```

The application will automatically download the pretrained FOMM checkpoint on the first run and reuse it on subsequent executions.
