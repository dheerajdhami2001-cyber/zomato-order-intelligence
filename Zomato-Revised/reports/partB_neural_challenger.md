# Did the neural network improve cancellation detection?

**Keep XGBoost for now.** On the same 2,392 test orders, the network caught 79 cancellations and XGBoost caught 99. The network would cost an extra ₹790.13 per 1,000 orders. XGBoost also ranked cancellations more accurately and its SHAP results make individual flags easier to explain.

## Results on the test set

| model   |   threshold |    PR_AUC |    recall |   precision |   TP |   FP |   INR_1000 |
|:--------|------------:|----------:|----------:|------------:|-----:|-----:|-----------:|
| XGBoost |        0.57 | 0.3425841 | 0.6305732 |   0.2147505 |   99 |  362 |   5179.766 |
| MLP     |        0.6  | 0.2850725 | 0.5031847 |   0.1941032 |   79 |  328 |   5969.9   |

Both models use the same prices, ₹120 per missed cancellation and ₹15 per false alert. XGBoost used out-of-fold predictions to set its cutoff. The network used a separate validation split. Neither used test labels to choose a threshold.

## Network design

The network takes 35 inputs. Its two hidden layers have 64 and 32 units. Batch normalisation comes before each ReLU, and the final layer produces one logit. The linear layers use He initialisation. Adam updates the weights in shuffled batches of 256. Weighted binary cross-entropy gives extra weight to cancellations.

Counting weights, biases and the two scale and shift parameters per normalised unit gives (35+1) × 64 + (64+1) × 32 + 33 + 2 × (64+32) = **4,609**. PyTorch counted 4,609 trainable parameters.

## When training stopped

The validation split holds back 20% of training orders and preserves the cancellation rate. Both models use the same fitted preprocessor. That means validation inputs contributed to the earlier scaling statistics, although the neural network never trained on their labels. The test orders remained separate.

Validation AP peaked at 0.2922 in epoch 8. Training loss kept falling, but reducing the learning rate did not improve validation AP. After eight epochs without improvement, training stopped at epoch 16, before the limit of 60.

|   Epoch |   Training loss |   Validation AP |   Learning rate |
|--------:|----------------:|----------------:|----------------:|
|       1 |       1.194101  |       0.253409  |         0.003   |
|       2 |       1.051254  |       0.265131  |         0.003   |
|       3 |       1.000071  |       0.2858214 |         0.003   |
|       4 |       0.9597104 |       0.2831116 |         0.003   |
|       5 |       0.9278398 |       0.2880061 |         0.003   |
|       6 |       0.9013212 |       0.2813307 |         0.003   |
|       7 |       0.8642491 |       0.2620648 |         0.003   |
|       8 |       0.8352151 |       0.2922007 |         0.003   |
|       9 |       0.8077452 |       0.2520969 |         0.003   |
|      10 |       0.7763551 |       0.2549414 |         0.003   |
|      11 |       0.7417318 |       0.2609218 |         0.003   |
|      12 |       0.6989725 |       0.2619693 |         0.0015  |
|      13 |       0.669352  |       0.26165   |         0.0015  |
|      14 |       0.655689  |       0.2596205 |         0.0015  |
|      15 |       0.6226374 |       0.2532945 |         0.00075 |
|      16 |       0.6094644 |       0.2578167 |         0.00075 |

After loading `models/cancel_mlp.pt` into a new network, the largest change in validation logits was 0. The tolerance was 0.000001.
