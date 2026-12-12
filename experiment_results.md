
# PlastiQ - Experiment Results

## Experiment 2

### 1. Model Configuration
- Architecture: MobileNetV2
- Pretrained Weights: ImageNet
- Input Size: 224 x 224 x 3
- Number of Classes: 8
- Batch Size: 16
- Maximum Epochs: 30
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Sparse Categorical Crossentropy
- Dropout: 0.3
- EarlyStopping: patience=5
- ModelCheckpoint: monitor=val_loss, save_best_only=True

### 2. Dataset
- Training: 475 images
- Validation: 98 images
- Testing: 112 images
- Total: 685 images

### 3. Training Results
- Training stopped at epoch: 16
- Best epoch: 11
- Best Validation Accuracy: 58.16%
- Best Validation Loss: 1.2137

### 4. Testing Results
- Test Accuracy: 60.71%
- Test Loss: 1.1754
- Macro Precision: 55.96%
- Macro Recall: 57.10%
- Macro F1-Score: 55.81%

### 5. Per-Class F1-Score
| Class | F1-Score |
|---|---:|
| RIC 1 - PET | 82.93% |
| RIC 2 - HDPE | 62.07% |
| RIC 3 - PVC | 54.55% |
| RIC 4 - LDPE | 48.28% |
| RIC 5 - PP | 58.62% |
| RIC 6 - PS | 18.18% |
| RIC 7 - Other | 52.63% |
| No Plastic | 69.23% |

### 6. Analysis
The model achieved 60.71% accuracy on the test dataset.

RIC 1 (PET) achieved the highest F1-score at 82.93%, while RIC 6 (PS) achieved the lowest F1-score at 18.18%.

The model still has difficulty distinguishing several plastic categories, particularly RIC 6, RIC 4, and RIC 7.

Further experiments are needed to improve classification performance.
