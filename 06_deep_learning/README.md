# Module 06: Deep Learning

- **PDF Reference:** pp. 4–8
- **Status:** Scaffolded
- **Structure:** `notes/` (Markdown theory & derivations), `notebooks/` (worked examples & leak-free pipelines)

## Syllabus Checklist

### 1. Core building blocks

- [ ] a. Artificial Neural Networks (ANN)
- [ ] b. Activation Functions (ReLU, GELU, Swish, Sigmoid, Tanh, softmax)
- [ ] c. Loss Functions
- [ ] d. Forward propagation, Backpropagation
- [ ] e. Gradient Descent (Optimizers: SGD, Adam, AdaGrad, RMSProp, AdamW)
- [ ] f. Batch Normalization
- [ ] g. Layer Normalization
- [ ] h. Dropout
- [ ] i. Weight Initialization (Xavier, He)
- [ ] j. Residual Connections (Skip Connections)

### 2. Convolutional networks (CNNs)

- [ ] a. CNNs
- [ ] b. Convolution Variants (Standard, 1x1, Depthwise Separable, Dilated/Atrous, Grouped)
- [ ] c. Padding & Stride
- [ ] d. Pooling Layers (Max, Average, Global Average)
- [ ] e. Loss Functions (Vision: CE, BCE, Dice, IoU, Focal)
- [ ] f. Classic Architectures (LeNet-5, AlexNet, ZFNet, VGG, GoogLeNet)
- [ ] g. Advanced Architectures (ResNet, ResNeXt, WideResNet, Inception v2-v4/Inception-ResNet, DenseNet)
- [ ] h. Efficient CNNs (MobileNet v1-v3, EfficientNet v1-v2, ShuffleNet, SqueezeNet)
- [ ] i. Modern Improvements (SENet, CBAM, ConvNeXt, RegNet, NASNet)
- [ ] j. Object Detection (R-CNN, Fast/Faster R-CNN, YOLO v1-v8, SSD, RetinaNet, FPN)
- [ ] k. Image Segmentation (FCN, U-Net, DeepLab v1-v3+, Mask R-CNN, PSPNet)
- [ ] l. Modern Vision (ViT, Swin, ConvNeXt, CLIP / MAE)
- [ ] m. Evaluation Metrics (Accuracy, Precision/Recall/F1, IoU, mAP, Dice Score)

### 3. Recurrent networks

- [ ] a. Vanilla RNN
- [ ] b. Backpropagation Through Time (BPTT)
- [ ] c. LSTM
- [ ] d. GRU
- [ ] e. Bidirectional RNN
- [ ] f. Deep RNN
- [ ] g. Echo State Networks (ESN)
- [ ] h. Neural Turing Machines (NTM)
- [ ] i. Differentiable Neural Computers (DNC)

### 4. Attention & transformers

- [ ] a. Attention Mechanisms (Scaled Dot-Product, Multi-Head, Self/Cross, Sparse, FlashAttention v1-v3, Linear/Performer/cosFormer, PagedAttention)
- [ ] b. Positional Encoding (Sinusoidal, RoPE, ALiBi)
- [ ] c. Building Blocks (LayerNorm, RMSNorm, FFN, Activations, Residuals, KV Cache, MoE Routing)
- [ ] d. Encoder-Only (BERT, RoBERTa, ALBERT, ELECTRA, DeBERTa v1-v3, ModernBERT)
- [ ] e. Decoder-Only (GPT/2/3/4, LLaMA 1-3, Mistral 7B, Mixtral, Falcon, Phi 2-4, Gemma 1-2, PaLM 1-2, Qwen 1-2, DeepSeek 1-3, Command R/R+)
- [ ] f. Encoder-Decoder (Original Transformer, T5/T5v1.1/Flan-T5, BART, mT5/mBART)

### 5. Autoencoders

- [ ] a. Foundations (Vanilla, DAE, SAE, CAE)
- [ ] b. VAEs (VAE, CVAE, beta-VAE, VQ-VAE/v2, VQGAN)
- [ ] c. Transformer-Based (MAE, BEiT, BERT link)
- [ ] d. Applications (Dim Reduction, Anomaly Detection, Compression, Disentanglement, Latent Space)

### 6. Generative deep learning

- [ ] a. GANs (Vanilla, DCGAN, cGAN, WGAN/WGAN-GP, LSGAN, ProGAN, StyleGAN v1-v3, CycleGAN, Pix2Pix, BigGAN, GigaGAN, 3D-GAN, Video GAN)
- [ ] b. Diffusion (DDPM, DDIM, Score-Based/NCSN, LDM/Stable Diffusion, CFG, DALL-E 2/3, Imagen/Muse, DiT, Flow Matching/Rectified Flow, Consistency Models, EDM)
- [ ] c. Other (VAE ELBO, VQ-VAE/v2, Normalizing Flows: RealNVP/Glow/MAF/NSF, PixelCNN/PixelSNAIL, WaveNet)

### 7. Graph neural networks

- [ ] a. GCN
- [ ] b. GAT / GATv2
- [ ] c. GraphSAGE
- [ ] d. MPNN
- [ ] e. GIN
- [ ] f. Temporal Graph Networks
- [ ] g. Graph Transformers (GT, Graphormer, GPS)

### 8. State Space Models (SSMs)

- [ ] a. S4
- [ ] b. S4D, S5
- [ ] c. Mamba
- [ ] d. Jamba
- [ ] e. RWKV
- [ ] f. RetNet

### 9. Regularization & training strategies

- [ ] a. L1/L2
- [ ] b. Early Stopping
- [ ] c. Data Augmentation
- [ ] d. Curriculum Learning
- [ ] e. Label Smoothing
- [ ] f. Mixup / CutMix
- [ ] g. Knowledge Distillation
- [ ] h. Gradient Clipping
- [ ] i. Learning Rate Scheduling
- [ ] j. Warm Restarts (SGDR)
