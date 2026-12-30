<p align="center">
  <img src="docs/images/banner.webp" alt="SignBridge: fingerspell at a webcam, read it as words on screen. Ten hand skeletons spell the name." width="100%">
</p>

SignBridge watches one hand through a webcam, recognises American Sign Language letters, and builds them into words and sentences that the browser can speak aloud. It can also send typed text the other way, to a small OLED screen on a Raspberry Pi Pico.

Every hand above is a real recording from this repo's training data, drawn from its 21 tracked points.

## What it does

- **Reads 31 signs:** the 26 letters, plus NAMASTE, YES, NO, HELP and THANKS.
- **Waits until it is sure.** A letter counts only when 6 of the last 8 frames agree and the model is at least 50% confident. Two seconds with no hand in view ends the word.
- **Finishes words for you.** A prefix tree over a 9,894-line word list suggests up to three completions.
- **Speaks.** The browser reads out the current word or the whole sentence.
- **Shows it in hardware.** An optional Pico with a 128x64 OLED mirrors the letters and scrolls typed text.

![The SignBridge dashboard, waiting for a hand](docs/images/dashboard.webp)

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe Hands<br/>21 points in 3D]
    B --> C[Normalise<br/>wrist at origin, unit scale]
    C --> D[Random forest<br/>300 trees]
    D --> E[Majority vote<br/>6 of 8 frames]
    E --> F[Word and sentence builder]
    F -->|Socket.IO| G[Browser dashboard]
    F -->|Serial| H[Pico and OLED]
```

Normalising against the wrist means the model sees the shape of the hand and not where it is or how close it is to the camera. Training adds three slightly noisy copies of every sample, so small tremors matter less.

## Set it up

You need Python 3.11, a webcam and a few minutes to train the model, because the trained file isn't stored in the repo.

```bash
git clone https://github.com/francisreubenr-rvu/SignBridge.git
cd SignBridge
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python3 trainmodel.py     # writes model.pkl and prints its accuracy
python3 app.py            # then open http://localhost:8000
```

The desktop version in `signbridge.py` also needs `pip install pyttsx3` for its voice.

**With a Pico:** flash `pico_oled/pico_oled.ino`, wire the display to GP4 (SDA) and GP5 (SCL), and plug the board in by USB. The app finds the port itself and carries on without it if nothing is connected.

## The training data

`data/landmarks.csv` holds 41,897 samples. Each row is a label followed by 63 numbers: x, y and z for 21 points. No pictures of people are stored.

![The typical recorded hand for each letter from A to Z](docs/images/alphabet.webp)

Add your own samples with `python3 collectdata.py`, or turn a folder of labelled photos into rows with `python3 image_to_landmarks.py --input <folder> --append`. Train again afterwards.

## Files

```text
app.py                   web app: camera loop, recognition, live updates
signbridge.py            desktop version with its own window and voice
trainmodel.py            trains the random forest
collectdata.py           records new samples from the webcam
image_to_landmarks.py    makes samples from labelled photos
diagnose.py              compares a live hand with the training data
static/                  dashboard page, styles and script
pico_oled/               firmware for the Pico display
data/                    training samples and the hand-tracking model
data/archive/            earlier sample sets, not used by the scripts
docs/                    a code walkthrough and the pictures on this page
```

[docs/Codebase_Encyclopedia.pdf](docs/Codebase_Encyclopedia.pdf) walks through the scripts file by file.

## Limits

- It reads one hand at a time and works on still handshapes. J and Z are signed with a movement, so it only recognises their pose.
- It covers fingerspelling and five words, not full ASL with its grammar and facial expression.
- The sentence suggestion is a short list of fixed phrases, not a language model.
