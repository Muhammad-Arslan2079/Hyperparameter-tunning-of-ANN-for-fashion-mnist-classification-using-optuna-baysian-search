# Hyperparameter-tunning-of-ANN-for-fashion-mnist-classification-using-optuna-baysian-search

In this phase of the project, automated hyperparameter tuning is performed using **Optuna** with Bayesian optimization to improve the performance of the ANN model on the Fashion MNIST dataset.

Instead of manually selecting parameters, Optuna explores the search space efficiently by testing different combinations of hyperparameters across multiple trials.

### 📌 Tuned Hyperparameters

The following 8 hyperparameters were optimized:

* Number of hidden layers
* Number of neurons per layer
* Number of training epochs
* Learning rate (log-scaled)
* Dropout rate
* Batch size
* Optimizer (Adam, SGD, RMSprop)
* Weight decay (L2 regularization, log-scaled)

A total of **10 trials** were conducted to search for the best configuration.

---

### 🏆 Best Results

The best-performing model achieved:

* **Test Accuracy: ~88%**

With the following hyperparameters:

```python
num_hidden_layers = 3
neurons_per_layer = 112
epochs = 40
learning_rate = 0.000157669443656567
dropout_rate = 0.4
batch_size = 128
optimizer = "Adam"
weight_decay = 0.0005292903355842916
```

---

### 📊 Analysis

Compared to manual tuning (≈83% test accuracy), automated tuning improved model performance to **88%**, even with a limited number of trials.

Since only **10 trials** were performed, the search space is not fully explored. This suggests that further improvements are likely achievable with more trials.

---

### 🚀 Future Improvements

Performance can potentially exceed **90% accuracy** by:

* Increasing the number of Optuna trials for deeper exploration
* Applying **data augmentation techniques** (e.g., rotations, flips, scaling)
* Experimenting with more advanced architectures such as CNNs

