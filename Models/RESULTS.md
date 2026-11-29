# Model comparison: small CNN vs MobileNetV2

Kaggle test: Kaggle `test/` folder, converted to grayscale like the camera.
Our camera test: our own pictures in `data/test` (never used for training).

| Model | Kaggle test | Wrong | Our camera test | Best val | Parameters | Trained at start | Epochs | s/epoch | ms/picture |
|---|---|---|---|---|---|---|---|---|---|
| Small CNN | **86.6%** | 50/372 | **67.5%** (551 pictures) | 57.0% | 93,636 | 93,636 | 30 | 31 (cuda) | 3.4 |
| MobileNetV2 | **96.2%** | 14/372 | **95.6%** (551 pictures) | 96.5% | 2,388,356 | 164,484 | 12 | 81 (cuda) | 7.5 |

## Per class (test set)

| Model | Class | Precision | Recall |
|---|---|---|---|
| Small CNN | paper | 0.975 | 0.927 |
| Small CNN | rock | 0.725 | 1.000 |
| Small CNN | scissors | 1.000 | 0.669 |
| MobileNetV2 | paper | 0.923 | 0.968 |
| MobileNetV2 | rock | 0.992 | 1.000 |
| MobileNetV2 | scissors | 0.974 | 0.919 |

## Training curves, both models

![Comparison](figures/comparison_curves.png?v=ea3b580f)

## Small CNN

![Small CNN training curves](figures/cnn_training_curves.png?v=8faa2a3d)

![Small CNN confusion matrix](figures/cnn_confusion.png?v=559f834b)

![Small CNN mistakes](figures/cnn_mistakes.png?v=aba8ea3d)

![Small CNN on our camera pictures](figures/cnn_own_confusion.png?v=3a4cbda2)

## MobileNetV2

![MobileNetV2 training curves](figures/mobilenet_training_curves.png?v=dcfe2764)

![MobileNetV2 confusion matrix](figures/mobilenet_confusion.png?v=7f798e75)

![MobileNetV2 mistakes](figures/mobilenet_mistakes.png?v=ea1a67e0)

![MobileNetV2 on our camera pictures](figures/mobilenet_own_confusion.png?v=1b9315d8)

## Conclusion

We will use **MobileNetV2 (transfer learning)** for the game.

- **Works on both cameras:** trained on Kaggle plus about 3,200 of our own pictures from the OV7675 board camera
  and a laptop webcam (several rooms, outdoors, day and night, many hand angles, and a "none" class for an empty
  scene or a hand holding an object), MobileNetV2 scores **95.6% on 551 camera pictures it never trained on**,
  **96.5% validation** and **96.2% on Kaggle**. Its train and validation accuracy stay close, so it is not
  overfitting.
- **Transfer learning is what makes it work:** trained on exactly the same data, the small CNN (94k parameters
  learned from scratch) reaches only **67.5%** on the camera test and **57.0%** validation. It cannot even learn
  its training pictures (71% after 30 epochs): it underfits, because it would have to learn what a hand looks
  like in all these scenes from about 3,200 pictures. MobileNetV2 reuses shape features learned from 1.2 million
  ImageNet photos and only learns how to combine them.
- **The gap grows with the variety of the data:** with pictures from one room the two models were close on our
  camera (small CNN 92.7%, MobileNetV2 95.3%). Each new place widened the gap (60% vs 82% validation after adding
  outdoor and lounge pictures, 57% vs 96.5% now).
- **Where they go wrong:** MobileNetV2's 24 camera mistakes are spread out; the largest group is 8 rocks called
  paper (fists with the palm side toward the camera). The small CNN mostly confuses paper and scissors (89
  mistakes between them) and calls 36 paper or rock pictures "none".
- **Balanced data matters:** when we first added webcam pictures only for rock, MobileNetV2 learned that "looks
  like a webcam picture" means rock and called most webcam paper, scissors and empty scenes rock (80.9% camera
  test). Recording every class in the same places and lighting removed that shortcut.
- **Our own pictures were necessary:** trained on Kaggle alone, the model guessed "paper" for almost
  everything the camera showed, including an empty scene. Kaggle's pictures are rendered hands on white
  backgrounds and have no "none" class.
- **Lighting and sessions matter:** with pictures from only one session per room, the model learned each
  session's lighting and called 41 of 60 empty-room pictures from a different time of day "rock". Pictures from
  more places and times, plus random changes of brightness, contrast and blur, made it robust.
- **Fast enough:** a prediction takes about 7 ms on a T4 GPU and about 28 ms on a laptop CPU, small next to
  the board camera (a new picture every 400 ms) and fine for a webcam with predictions limited to 10 per second.

**Limitations:** all pictures come from one person's hand, and many test pictures were recorded in the same
sessions as training pictures, so accuracy in a new room or with other people is likely lower; a test set
recorded in new places and with other people's hands would give a more honest number. The model has never seen
a face, so a face inside the box (likely with a laptop webcam) can be mistaken for a gesture.
