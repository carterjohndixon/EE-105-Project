# EE 105 Project: Rock-Paper-Scissors with a Camera

Show rock, paper or scissors to a camera (the EE 105 board's camera or a laptop webcam). A neural network
recognizes the gesture, the computer picks a random move, and the game says who won.

<p>
  <img src="docs/rock-pic-game.png" alt="Game window recognizing rock" width="260">
  <img src="docs/paper-pic-game.png" alt="Game window recognizing paper" width="260">
  <img src="docs/game-res-win.png" alt="A finished round: computer wins" width="260">
</p>

The yellow box is what the model looks at; its live guess for each gesture is in the corner.

## How it works

1. The camera sends a 160×120 grayscale picture.
2. The center square (96×96, the yellow box in the game window) is cropped out.
3. It is resized to 224×224, the gray channel is copied 3 times (MobileNetV2 expects color input), and it is
   normalized with ImageNet's mean and standard deviation.
4. **MobileNetV2**, pretrained on ImageNet and fine-tuned on hand gestures, gives a probability for 4 classes:
   **none** (no hand), **paper**, **rock** and **scissors**.
5. Each round uses 3 pictures. A picture counts only if the model is at least 45% sure it shows a gesture, and
   at least 2 of the 3 must agree; otherwise the player is asked to try again.

The models, data loading and training are in [`model.py`](model.py); the training notebooks are in
[`Models/`](Models/).

## Model

We compared MobileNetV2 (transfer learning) with a small CNN trained from scratch on the same data:

| Model | Our camera test (551 pictures) | Kaggle test |
|---|---|---|
| **MobileNetV2** (used in the game) | **95.6%** | 96.2% |
| Small CNN | 67.5% | 86.6% |

The camera test pictures are our own board-camera and webcam pictures, kept out of training. Full results,
training curves and the conclusion: **[Models/RESULTS.md](Models/RESULTS.md)**.

**Training** ([`Models/MobileNet-model.ipynb`](Models/MobileNet-model.ipynb), on a Google Colab T4 GPU):

- **Data:** 2,520 Kaggle training pictures plus about 3,200 of our own pictures from the board camera and a
  webcam (several rooms, outdoors, day and night), all grayscale. Ours are used 3 times per epoch because there
  are fewer of them; they also provide the "none" class, which Kaggle does not have.
- **Transfer learning:** MobileNetV2's pretrained layers start frozen, so only a new classifier learns
  (164,484 of 2.4 million parameters: Dropout 0.3 → Linear 1280→128 → ReLU → Dropout 0.3 → Linear 128→4).
  After 4 epochs the last 2 blocks are unfrozen and fine-tuned at a 10× lower learning rate.
- **Augmentation:** random crops, rotations up to 30°, mirroring, and brightness and contrast changes; our
  pictures also get stronger brightness and contrast changes and some blur, allowing the model to learn the hand
  shape rather than lighting.
- **Settings:** 12 epochs, AdamW optimizer (learning rate 3e-4, weight decay 1e-4), cross-entropy with label smoothing
  0.1; the epoch with the best validation accuracy is kept.

## Trained model weights

The weights are not stored in git. Download them from the
**[weights-v2 release](https://github.com/carterjohndixon/EE-105-Project/releases/tag/weights-v2)** into a
`weights/` folder in the project:
[mobilenet.pt](https://github.com/carterjohndixon/EE-105-Project/releases/download/weights-v2/mobilenet.pt)
(needed to play) and
[cnn.pt](https://github.com/carterjohndixon/EE-105-Project/releases/download/weights-v2/cnn.pt) (optional).
To install with GitHub CLI:

```
gh release download weights-v2 --repo carterjohndixon/EE-105-Project --dir weights
```

The older [weights-v1 release](https://github.com/carterjohndixon/EE-105-Project/releases/tag/weights-v1) is
the first model, trained on Kaggle pictures only.

## Dataset

```
data/kaggle/{train,validation,test}/{rock,paper,scissors}/   Kaggle pictures (data-v1 release)
data/ours/{rock,paper,scissors,none}/                       our pictures: training (newest 15%: validation)
data/test/{rock,paper,scissors,none}/                       our pictures: testing only
```

The Kaggle pictures, from
[this dataset](https://www.kaggle.com/datasets/sanikamal/rock-paper-scissors-dataset), are in `data-zip.zip`
in the [data-v1 release](https://github.com/carterjohndixon/EE-105-Project/releases/tag/data-v1); unzip it at
the repository root.

**Our own pictures are private.** The pictures we took with `capture.py` (`data/ours`, `data/test`) are not
included in this repo or its releases; they were only uploaded to Google Colab for training. The `data/ours`
and `data/test` folders in `data-zip.zip` are empty placeholders.
