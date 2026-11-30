## Conclusion

The game uses **MobileNetV2 (transfer learning)**: 95.6% on the camera test against the small CNN's 67.5%,
trained on the same data (Kaggle plus about 3,200 of our own board-camera and webcam pictures).

- **Transfer learning makes the difference.** The small CNN underfits: it reaches only 71% even on its own
  training pictures after 30 epochs. MobileNetV2 reuses shape features learned from 1.2 million ImageNet photos,
  and its training and validation accuracy stay close, so it is not overfitting.
- **The gap grew with the variety of the data.** With pictures from one room the two models were close on our
  camera (92.7% vs 95.3%); with pictures from several rooms, outdoors, day and night, it is 67.5% vs 95.6%.
- **Our own pictures were necessary.** Trained on Kaggle alone, the model called almost everything the camera
  showed "paper", including an empty scene: Kaggle's hands are on white backgrounds and it has no "none" class.
- **The data had to be balanced and varied.** Adding webcam pictures for rock only taught the model that "webcam
  picture" means rock (80.9% camera test) until every class was recorded in the same places. Pictures from one
  session per room taught it that session's lighting, until more sessions and random brightness, contrast and
  blur were added.
- **Remaining mistakes:** 24 of 551 camera test pictures, spread over the classes; the largest group is 8 fists
  with the palm toward the camera called paper.
- **Fast enough:** about 7 ms per prediction on a GPU and about 28 ms on a laptop CPU, well within the game's limit of 10 predictions per second.

**Limitations:** all pictures show one person's hand, and many test pictures come from the same sessions as
training pictures, so accuracy in a new room or with other people is likely lower. The model has never seen a
face, so a face inside the yellow box can be mistaken for a gesture.