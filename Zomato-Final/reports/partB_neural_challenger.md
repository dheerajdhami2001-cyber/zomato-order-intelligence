# Neural cancellation challenger

Input width 35. The formula (35+1)×64 + (64+1)×32 + 33 + 2×(64+32) gives 4609. Torch counts 4609 trainable parameters. Both hidden layers use batch normalisation before ReLU. He initialisation, a single logit, class-weighted BCE, Adam and shuffled batches of 256 are used.

The stratified validation split is 20% of training. The shared Stage 2 transformer already saw unlabelled validation inputs, so this comparison shares their scaling statistics. The test set remained separate.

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

Best epoch 8. Stopped at epoch 16 with patience 8 and a cap of 60. Reloaded maximum logit difference 0.

## Held-out comparison

The network uses minimum validation cost. The earlier model uses out-of-fold cost. Both use the same INR 120/15 loss rule.

| model   |   threshold |   PR_AUC |   recall |   precision |   INR_1000 |
|:--------|------------:|---------:|---------:|------------:|-----------:|
| XGBoost |        0.57 |  0.34258 |  0.63057 |     0.21475 |     5179.8 |
| MLP     |        0.6  |  0.28507 |  0.50318 |     0.1941  |     5969.9 |

Test AP 0.3426 for XGBoost and 0.2851 for the network. The network changes cost by INR +790.13 per 1,000. Keep the Stage 2 model as the release candidate because its threshold uses all training folds and its tree explanations can be inspected. Validate any proposed switch on another period before changing the confirmation policy.
