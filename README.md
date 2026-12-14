# Neural Doodle Brain

A real neural network, visualised as glowing neurons inside a 3D thermal brain. Draw a doodle and watch the signal travel from the visual cortex to the decision, or hit **Watch it learn** to see it train from scratch with live backpropagation.

- **Network:** multilayer perceptron, 784 → 96 → 48 → 10 (938 neurons, ~80k weights), ReLU + softmax
- **Data:** 120,000 doodles from Google's Quick, Draw! dataset, 10 classes: cat, pizza, skull, house, tree, fish, star, smiley face, ice cream, lightning
- **Accuracy:** 88% on held-out doodles
- **Stack:** numpy for training, Three.js + bloom for the brain, inference and in-browser training in plain JS

## Run locally

```bash
python3 -m http.server 8765 -d web
```

## Retrain

```bash
python3 train.py   # downloads doodles into data/, writes web/model.json
```
