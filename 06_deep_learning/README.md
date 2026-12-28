# Module 06 · Deep Learning

**68 topics in 9 units** · Syllabus pp. 4–8 · [Revision guide and notation](REVISION.md)

[Independent problem · Memory beyond the training length](../exercises/README.md#06-memory-beyond-the-training-length) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/06.md)

Start with a small network and follow a single prediction from inputs to loss and back to the weights. The [Stanford CS229 Autumn 2018 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html) and [course archive](https://github.com/maxim5/cs229-2018-autumn) provide background for the foundations. The lectures and problems here are original, including extensions to newer model families.

## First pass

1. Draw the two layers in [neural networks](notes/01_neural_networks.md). Mark each shape. Try the XOR exercise in the [lecture](lectures/01_neural_networks.md).
2. Choose [activations](notes/02_activations.md) and a [loss](notes/03_loss_functions.md). Explain which output coordinates depend on one another.
3. Derive [backpropagation](lectures/04_backpropagation.md), check the bias gradient and predict the curve in the [gradient-check notebook](notebooks/04_backpropagation.ipynb).
4. Compare [optimizers](notes/05_optimizers.md), then work through normalization, dropout, initialization and shortcuts. Pair these with the training strategies in Unit 9.
5. Pick an input structure. Compare the local receptive field of a [CNN](notes/11_cnn.md), the state of an [RNN](notes/24_rnn.md), the context of [attention](notes/33_attention.md) and the neighborhood of a [GCN](notes/46_gcn.md).

## How to use a topic

- **Note** gives the intuition, symbol meanings, diagrams, core equations, a worked matrix product and a self-test. The green row and amber column in the matrix diagram produce the dark output cell.
- **Lecture** develops the argument and adds a second worked problem. Cover the solution while you derive it. The further-reading link gives a starting point for the topic.
- **Notebook** is a standalone problem set for a Colab CPU runtime. Work through the written question and hand calculation before the numerical experiment. Each notebook ends with a further problem and a collapsible solution. The experiments for broad families isolate a mechanism shared by several models.

All implementations are confined to notebooks. Open one in Colab using **File → Upload notebook**. The examples use NumPy and Matplotlib, with SciPy, PyTorch or scikit-learn in selected labs. No data download or local helper file is required. The notebooks are saved without execution counts or outputs.

## Further study

- [Deep Learning by Goodfellow, Bengio and Courville](https://www.deeplearningbook.org/) — Read Chapter 6 on feedforward networks alongside the backpropagation derivation, then turn to Chapter 8 for optimization.
- [GAN Lab](https://poloclub.github.io/ganlab/) — Step through training and watch how the generated samples move as the discriminator changes.

## Syllabus checklist

### 1. Core building blocks

- [x] a. Artificial Neural Networks (ANN) · [Note](notes/01_neural_networks.md) · [Lecture](lectures/01_neural_networks.md) · [Notebook](notebooks/01_neural_networks.ipynb)
- [x] b. Activation Functions (ReLU, GELU, Swish, Sigmoid, Tanh, softmax) · [Note](notes/02_activations.md) · [Lecture](lectures/02_activations.md) · [Notebook](notebooks/02_activations.ipynb)
- [x] c. Loss Functions · [Note](notes/03_loss_functions.md) · [Lecture](lectures/03_loss_functions.md) · [Notebook](notebooks/03_loss_functions.ipynb)
- [x] d. Forward propagation, Backpropagation · [Note](notes/04_backpropagation.md) · [Lecture](lectures/04_backpropagation.md) · [Notebook](notebooks/04_backpropagation.ipynb)
- [x] e. Gradient Descent (Optimizers: SGD, Adam, AdaGrad, RMSProp, AdamW) · [Note](notes/05_optimizers.md) · [Lecture](lectures/05_optimizers.md) · [Notebook](notebooks/05_optimizers.ipynb)
- [x] f. Batch Normalization · [Note](notes/06_batch_norm.md) · [Lecture](lectures/06_batch_norm.md) · [Notebook](notebooks/06_batch_norm.ipynb)
- [x] g. Layer Normalization · [Note](notes/07_layer_norm.md) · [Lecture](lectures/07_layer_norm.md) · [Notebook](notebooks/07_layer_norm.ipynb)
- [x] h. Dropout · [Note](notes/08_dropout.md) · [Lecture](lectures/08_dropout.md) · [Notebook](notebooks/08_dropout.ipynb)
- [x] i. Weight Initialization (Xavier, He) · [Note](notes/09_initialization.md) · [Lecture](lectures/09_initialization.md) · [Notebook](notebooks/09_initialization.ipynb)
- [x] j. Residual Connections (Skip Connections) · [Note](notes/10_residual_connections.md) · [Lecture](lectures/10_residual_connections.md) · [Notebook](notebooks/10_residual_connections.ipynb)

### 2. Convolutional networks (CNNs)

- [x] a. CNNs · [Note](notes/11_cnn.md) · [Lecture](lectures/11_cnn.md) · [Notebook](notebooks/11_cnn.ipynb)
- [x] b. Convolution Variants (Standard, 1x1, Depthwise Separable, Dilated/Atrous, Grouped) · [Note](notes/12_convolution_variants.md) · [Lecture](lectures/12_convolution_variants.md) · [Notebook](notebooks/12_convolution_variants.ipynb)
- [x] c. Padding & Stride · [Note](notes/13_padding_stride.md) · [Lecture](lectures/13_padding_stride.md) · [Notebook](notebooks/13_padding_stride.ipynb)
- [x] d. Pooling Layers (Max, Average, Global Average) · [Note](notes/14_pooling.md) · [Lecture](lectures/14_pooling.md) · [Notebook](notebooks/14_pooling.ipynb)
- [x] e. Loss Functions (Vision: CE, BCE, Dice, IoU, Focal) · [Note](notes/15_vision_losses.md) · [Lecture](lectures/15_vision_losses.md) · [Notebook](notebooks/15_vision_losses.ipynb)
- [x] f. Classic Architectures (LeNet-5, AlexNet, ZFNet, VGG, GoogLeNet) · [Note](notes/16_classic_cnns.md) · [Lecture](lectures/16_classic_cnns.md) · [Notebook](notebooks/16_classic_cnns.ipynb)
- [x] g. Advanced Architectures (ResNet, ResNeXt, WideResNet, Inception v2-v4/Inception-ResNet, DenseNet) · [Note](notes/17_advanced_cnns.md) · [Lecture](lectures/17_advanced_cnns.md) · [Notebook](notebooks/17_advanced_cnns.ipynb)
- [x] h. Efficient CNNs (MobileNet v1-v3, EfficientNet v1-v2, ShuffleNet, SqueezeNet) · [Note](notes/18_efficient_cnns.md) · [Lecture](lectures/18_efficient_cnns.md) · [Notebook](notebooks/18_efficient_cnns.ipynb)
- [x] i. Modern Improvements (SENet, CBAM, ConvNeXt, RegNet, NASNet) · [Note](notes/19_modern_cnns.md) · [Lecture](lectures/19_modern_cnns.md) · [Notebook](notebooks/19_modern_cnns.ipynb)
- [x] j. Object Detection (R-CNN, Fast/Faster R-CNN, YOLO v1-v8, SSD, RetinaNet, FPN) · [Note](notes/20_detection.md) · [Lecture](lectures/20_detection.md) · [Notebook](notebooks/20_detection.ipynb)
- [x] k. Image Segmentation (FCN, U-Net, DeepLab v1-v3+, Mask R-CNN, PSPNet) · [Note](notes/21_segmentation.md) · [Lecture](lectures/21_segmentation.md) · [Notebook](notebooks/21_segmentation.ipynb)
- [x] l. Modern Vision (ViT, Swin, ConvNeXt, CLIP / MAE) · [Note](notes/22_modern_vision.md) · [Lecture](lectures/22_modern_vision.md) · [Notebook](notebooks/22_modern_vision.ipynb)
- [x] m. Evaluation Metrics (Accuracy, Precision/Recall/F1, IoU, mAP, Dice Score) · [Note](notes/23_vision_metrics.md) · [Lecture](lectures/23_vision_metrics.md) · [Notebook](notebooks/23_vision_metrics.ipynb)

### 3. Recurrent networks

- [x] a. Vanilla RNN · [Note](notes/24_rnn.md) · [Lecture](lectures/24_rnn.md) · [Notebook](notebooks/24_rnn.ipynb)
- [x] b. Backpropagation Through Time (BPTT) · [Note](notes/25_bptt.md) · [Lecture](lectures/25_bptt.md) · [Notebook](notebooks/25_bptt.ipynb)
- [x] c. LSTM · [Note](notes/26_lstm.md) · [Lecture](lectures/26_lstm.md) · [Notebook](notebooks/26_lstm.ipynb)
- [x] d. GRU · [Note](notes/27_gru.md) · [Lecture](lectures/27_gru.md) · [Notebook](notebooks/27_gru.ipynb)
- [x] e. Bidirectional RNN · [Note](notes/28_bidirectional_rnn.md) · [Lecture](lectures/28_bidirectional_rnn.md) · [Notebook](notebooks/28_bidirectional_rnn.ipynb)
- [x] f. Deep RNN · [Note](notes/29_deep_rnn.md) · [Lecture](lectures/29_deep_rnn.md) · [Notebook](notebooks/29_deep_rnn.ipynb)
- [x] g. Echo State Networks (ESN) · [Note](notes/30_echo_state_network.md) · [Lecture](lectures/30_echo_state_network.md) · [Notebook](notebooks/30_echo_state_network.ipynb)
- [x] h. Neural Turing Machines (NTM) · [Note](notes/31_neural_turing_machine.md) · [Lecture](lectures/31_neural_turing_machine.md) · [Notebook](notebooks/31_neural_turing_machine.ipynb)
- [x] i. Differentiable Neural Computers (DNC) · [Note](notes/32_differentiable_neural_computer.md) · [Lecture](lectures/32_differentiable_neural_computer.md) · [Notebook](notebooks/32_differentiable_neural_computer.ipynb)

### 4. Attention & transformers

- [x] a. Attention Mechanisms (Scaled Dot-Product, Multi-Head, Self/Cross, Sparse, FlashAttention v1-v3, Linear/Performer/cosFormer, PagedAttention) · [Note](notes/33_attention.md) · [Lecture](lectures/33_attention.md) · [Notebook](notebooks/33_attention.ipynb)
- [x] b. Positional Encoding (Sinusoidal, RoPE, ALiBi) · [Note](notes/34_position.md) · [Lecture](lectures/34_position.md) · [Notebook](notebooks/34_position.ipynb)
- [x] c. Building Blocks (LayerNorm, RMSNorm, FFN, Activations, Residuals, KV Cache, MoE Routing) · [Note](notes/35_transformer_blocks.md) · [Lecture](lectures/35_transformer_blocks.md) · [Notebook](notebooks/35_transformer_blocks.ipynb)
- [x] d. Encoder-Only (BERT, RoBERTa, ALBERT, ELECTRA, DeBERTa v1-v3, ModernBERT) · [Note](notes/36_encoders.md) · [Lecture](lectures/36_encoders.md) · [Notebook](notebooks/36_encoders.ipynb)
- [x] e. Decoder-Only (GPT/2/3/4, LLaMA 1-3, Mistral 7B, Mixtral, Falcon, Phi 2-4, Gemma 1-2, PaLM 1-2, Qwen 1-2, DeepSeek 1-3, Command R/R+) · [Note](notes/37_decoders.md) · [Lecture](lectures/37_decoders.md) · [Notebook](notebooks/37_decoders.ipynb)
- [x] f. Encoder-Decoder (Original Transformer, T5/T5v1.1/Flan-T5, BART, mT5/mBART) · [Note](notes/38_encoder_decoder.md) · [Lecture](lectures/38_encoder_decoder.md) · [Notebook](notebooks/38_encoder_decoder.ipynb)

### 5. Autoencoders

- [x] a. Foundations (Vanilla, DAE, SAE, CAE) · [Note](notes/39_autoencoders.md) · [Lecture](lectures/39_autoencoders.md) · [Notebook](notebooks/39_autoencoders.ipynb)
- [x] b. VAEs (VAE, CVAE, beta-VAE, VQ-VAE/v2, VQGAN) · [Note](notes/40_variational_autoencoders.md) · [Lecture](lectures/40_variational_autoencoders.md) · [Notebook](notebooks/40_variational_autoencoders.ipynb)
- [x] c. Transformer-Based (MAE, BEiT, BERT link) · [Note](notes/41_masked_autoencoders.md) · [Lecture](lectures/41_masked_autoencoders.md) · [Notebook](notebooks/41_masked_autoencoders.ipynb)
- [x] d. Applications (Dim Reduction, Anomaly Detection, Compression, Disentanglement, Latent Space) · [Note](notes/42_latent_applications.md) · [Lecture](lectures/42_latent_applications.md) · [Notebook](notebooks/42_latent_applications.ipynb)

### 6. Generative deep learning

- [x] a. GANs (Vanilla, DCGAN, cGAN, WGAN/WGAN-GP, LSGAN, ProGAN, StyleGAN v1-v3, CycleGAN, Pix2Pix, BigGAN, GigaGAN, 3D-GAN, Video GAN) · [Note](notes/43_gans.md) · [Lecture](lectures/43_gans.md) · [Notebook](notebooks/43_gans.ipynb)
- [x] b. Diffusion (DDPM, DDIM, Score-Based/NCSN, LDM/Stable Diffusion, CFG, DALL-E 2/3, Imagen/Muse, DiT, Flow Matching/Rectified Flow, Consistency Models, EDM) · [Note](notes/44_diffusion.md) · [Lecture](lectures/44_diffusion.md) · [Notebook](notebooks/44_diffusion.ipynb)
- [x] c. Other (VAE ELBO, VQ-VAE/v2, Normalizing Flows: RealNVP/Glow/MAF/NSF, PixelCNN/PixelSNAIL, WaveNet) · [Note](notes/45_generative_models.md) · [Lecture](lectures/45_generative_models.md) · [Notebook](notebooks/45_generative_models.ipynb)

### 7. Graph neural networks

- [x] a. GCN · [Note](notes/46_gcn.md) · [Lecture](lectures/46_gcn.md) · [Notebook](notebooks/46_gcn.ipynb)
- [x] b. GAT / GATv2 · [Note](notes/47_gat.md) · [Lecture](lectures/47_gat.md) · [Notebook](notebooks/47_gat.ipynb)
- [x] c. GraphSAGE · [Note](notes/48_graphsage.md) · [Lecture](lectures/48_graphsage.md) · [Notebook](notebooks/48_graphsage.ipynb)
- [x] d. MPNN · [Note](notes/49_mpnn.md) · [Lecture](lectures/49_mpnn.md) · [Notebook](notebooks/49_mpnn.ipynb)
- [x] e. GIN · [Note](notes/50_gin.md) · [Lecture](lectures/50_gin.md) · [Notebook](notebooks/50_gin.ipynb)
- [x] f. Temporal Graph Networks · [Note](notes/51_temporal_graphs.md) · [Lecture](lectures/51_temporal_graphs.md) · [Notebook](notebooks/51_temporal_graphs.ipynb)
- [x] g. Graph Transformers (GT, Graphormer, GPS) · [Note](notes/52_graph_transformers.md) · [Lecture](lectures/52_graph_transformers.md) · [Notebook](notebooks/52_graph_transformers.ipynb)

### 8. State Space Models (SSMs)

- [x] a. S4 · [Note](notes/53_s4.md) · [Lecture](lectures/53_s4.md) · [Notebook](notebooks/53_s4.ipynb)
- [x] b. S4D, S5 · [Note](notes/54_s4d_s5.md) · [Lecture](lectures/54_s4d_s5.md) · [Notebook](notebooks/54_s4d_s5.ipynb)
- [x] c. Mamba · [Note](notes/55_mamba.md) · [Lecture](lectures/55_mamba.md) · [Notebook](notebooks/55_mamba.ipynb)
- [x] d. Jamba · [Note](notes/56_jamba.md) · [Lecture](lectures/56_jamba.md) · [Notebook](notebooks/56_jamba.ipynb)
- [x] e. RWKV · [Note](notes/57_rwkv.md) · [Lecture](lectures/57_rwkv.md) · [Notebook](notebooks/57_rwkv.ipynb)
- [x] f. RetNet · [Note](notes/58_retnet.md) · [Lecture](lectures/58_retnet.md) · [Notebook](notebooks/58_retnet.ipynb)

### 9. Regularization & training strategies

- [x] a. L1/L2 · [Note](notes/59_regularization.md) · [Lecture](lectures/59_regularization.md) · [Notebook](notebooks/59_regularization.ipynb)
- [x] b. Early Stopping · [Note](notes/60_early_stopping.md) · [Lecture](lectures/60_early_stopping.md) · [Notebook](notebooks/60_early_stopping.ipynb)
- [x] c. Data Augmentation · [Note](notes/61_augmentation.md) · [Lecture](lectures/61_augmentation.md) · [Notebook](notebooks/61_augmentation.ipynb)
- [x] d. Curriculum Learning · [Note](notes/62_curriculum_learning.md) · [Lecture](lectures/62_curriculum_learning.md) · [Notebook](notebooks/62_curriculum_learning.ipynb)
- [x] e. Label Smoothing · [Note](notes/63_label_smoothing.md) · [Lecture](lectures/63_label_smoothing.md) · [Notebook](notebooks/63_label_smoothing.ipynb)
- [x] f. Mixup / CutMix · [Note](notes/64_mixup_cutmix.md) · [Lecture](lectures/64_mixup_cutmix.md) · [Notebook](notebooks/64_mixup_cutmix.ipynb)
- [x] g. Knowledge Distillation · [Note](notes/65_distillation.md) · [Lecture](lectures/65_distillation.md) · [Notebook](notebooks/65_distillation.ipynb)
- [x] h. Gradient Clipping · [Note](notes/66_gradient_clipping.md) · [Lecture](lectures/66_gradient_clipping.md) · [Notebook](notebooks/66_gradient_clipping.ipynb)
- [x] i. Learning Rate Scheduling · [Note](notes/67_learning_rate_schedules.md) · [Lecture](lectures/67_learning_rate_schedules.md) · [Notebook](notebooks/67_learning_rate_schedules.ipynb)
- [x] j. Warm Restarts (SGDR) · [Note](notes/68_warm_restarts.md) · [Lecture](lectures/68_warm_restarts.md) · [Notebook](notebooks/68_warm_restarts.ipynb)
