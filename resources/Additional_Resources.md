# Additional Resources

Use this guide when you have a question about your CIFAR-10 project. All of these resources are optional. If you're just getting started, follow the [setup guide](../getting-started.md) and run the [Introduction to PyTorch notebook](Intro_to_Pytorch.ipynb).

## Getting comfortable with PyTorch

- **[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)** explains how to attach a dataset, choose an accelerator, and save your work. Before sharing a notebook, try **Save & Run All** to check that the cells run in order from a fresh session.
- **[Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)** walks through the PyTorch workflow using Fashion-MNIST. If a training loop feels unfamiliar, start with the sections on automatic differentiation and optimization.

## Understanding how a network learns

- **3Blue1Brown** uses a handwritten digit classifier to explain [what a neural network does](https://www.3blue1brown.com/lessons/neural-networks), [how gradient descent updates its weights](https://www.3blue1brown.com/lessons/gradient-descent), and [how backpropagation computes the gradients](https://www.3blue1brown.com/lessons/backpropagation).
- **[Dive into Deep Learning — Convolutions for Images](https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)** works through a small image and kernel by hand. Try predicting one output value before running the code, then see how the same operation detects edges.

For a refresher on the chain rule or matrix multiplication, see [Mathematical Foundations](Mathematics.md). Use [Mathematical Notation](Notation.md) to look up symbols and tensor dimensions in the workshop materials.

## Building a CIFAR-10 classifier

| Question | Where to look |
|---|---|
| What is in the dataset? | The [original CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) shows examples from each class and describes the 50,000 training images and 10,000 test images. |
| How do I load the images? | The [Torchvision CIFAR10 reference](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html) explains how to choose a data directory, select the training or test split, and apply transforms. |
| How do I put the pieces together? | Follow PyTorch’s [Training a Classifier](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) tutorial to trace a batch from the data loader through a CNN and inspect predictions by class. |
| Why did my feature map change size? | Check the output shape formulas in [Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html). Compare your prediction with the tensor shape after the layer. |
| What should I pass to the loss function? | For standard CIFAR-10 classification, [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) takes raw class scores (logits) of shape `(batch_size, 10)` and integer class indices of shape `(batch_size,)`. Skip the softmax before this loss. |

## Designing an independent experiment

A question like *Does random horizontal flipping improve validation accuracy?* gives you a specific comparison to make. Train a baseline, then train a second model with horizontal flipping added to the training pipeline. Keep the split, architecture, optimizer, and training budget the same.

- **[Torchvision transforms](https://docs.pytorch.org/vision/stable/transforms.html)** lists image transformations and their parameters. Apply random augmentation to the training images and use the same deterministic preprocessing for both models during evaluation.
- **[Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)** explains data leakage. Set aside validation examples from the training set to guide model selection. Reserve the test set for the final evaluation.
- **[PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)** explain how random seeds, data loading, and hardware can affect results. Record your settings and, if time permits, repeat both runs with several matching seeds to see how much the difference varies.

## Interpreting and sharing results

- **[Stanford CS231n — Training Neural Networks](https://cs231n.github.io/neural-networks-3/)** shows how to read loss and accuracy curves. Compare training and validation performance to identify when the model starts to overfit.
- **[Scikit-learn’s confusion matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)** helps you identify which classes the model confuses. Rows represent true labels and columns represent predicted labels. Pick a large off-diagonal entry and inspect a few of those images.
- **[Feature Visualization](https://distill.pub/2017/feature-visualization/)** explores what activates individual units in a network. This is an optional extension for participants interested in what a CNN learns to recognize.

When you write up your experiment, include the baseline, what you changed, the results, and one limitation of the comparison. See the [reports directory](../reports/) for project guidance.
