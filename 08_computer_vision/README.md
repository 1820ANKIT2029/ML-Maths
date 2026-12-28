# Module 08 · Computer Vision

**38 topics in 3 units** · Syllabus pp. 9–10 · [Revision guide and notation](REVISION.md)

[Independent problem · Split one ray segment](../exercises/README.md#08-split-one-ray-segment) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/08.md)

Start with a single image. Predict its class, locate its objects, then assign labels and identities to individual pixels. Next ask how the picture changes when the camera moves. The lessons use a derivation-first approach inspired by [Stanford CS229](https://cs229.stanford.edu/syllabus-autumn2018.html). For geometry and image formation, see [the reading in the revision guide](REVISION.md#geometry-and-image-formation).

## Choose a study path

1. **First principles.** Review [matrix gradients](../06_deep_learning/lectures/04_backpropagation.md), then try [image classification](lectures/01_image_classification.md) and [CNNs](lectures/18_cnn_models.md). Compute one filter response and explain why a zero-sum filter ignores a brightness offset.
2. **What does each pixel represent?** Compare [semantic](notes/04_semantic_segmentation.md), [instance](notes/05_instance_segmentation.md) and [panoptic](notes/06_panoptic_segmentation.md) labels for the same scene. Calculate overlap before checking the notebook.
3. **Geometry and motion.** Start with [optical flow](lectures/08_optical_flow.md) and [stereo depth](lectures/09_depth_estimation.md). Follow the camera geometry into [SLAM](lectures/11_reconstruction_slam.md), [NeRF](lectures/23_nerf.md) and [Gaussian splatting](lectures/24_gaussian_splatting.md).
4. **Vision and language.** Build [patch tokens](notes/19_vision_transformers.md), score [image–text pairs](lectures/20_contrastive_vision.md) and inspect the [connector in a vision–language model](notes/25_vision_language_models.md).
5. **Training and evaluation.** Transform [landmarks and masks](notebooks/29_geometric_augmentation.ipynb), check [mixed targets](notebooks/32_mixup_cutmix.ipynb) and [align predictions at inference](notebooks/38_test_time_augmentation.ipynb).

## Using each lesson

- **Note** covers the question, intuition, diagram, matrix derivation, symbol meanings, trade-offs and a self-test. The green row and yellow column in the matrix diagram give the dark output cell.
- **Lecture** adds a second worked question that changes an assumption or applies the result to another case. Try solving it before reading the answer.
- **Notebook** combines written exercises, a manual calculation, a numerical check and a focused experiment. Predict the result before reading the reference implementation, then explain the plot in your own words.

Each notebook opens independently in Google Colab through **File → Upload notebook**. The examples use NumPy, Matplotlib and, where needed, SciPy or scikit-learn. All inputs are included or constructed locally. CPU is sufficient. The notebooks are saved without outputs or execution counts.

The architecture lessons compare named variants through their shared mathematical operations. Their labs use small examples to isolate mechanisms such as attention, depth alignment and compositing. They require no pretrained checkpoints or external datasets.

## Further study

- [Stanford CS231n notes on convolutional networks](https://cs231n.github.io/convolutional-networks/) — Use the filter size, stride and padding to predict the dimensions of a feature map.
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/) — Follow one image through convolution, activation and pooling to see which features contribute to its class scores.

## Syllabus checklist

### 1. Core tasks

- [x] a. Image Classification · [Note](notes/01_image_classification.md) · [Lecture](lectures/01_image_classification.md) · [Notebook](notebooks/01_image_classification.ipynb)
- [x] b. Multi-Label Classification · [Note](notes/02_multi_label.md) · [Lecture](lectures/02_multi_label.md) · [Notebook](notebooks/02_multi_label.ipynb)
- [x] c. Object Detection (2D & 3D) · [Note](notes/03_object_detection.md) · [Lecture](lectures/03_object_detection.md) · [Notebook](notebooks/03_object_detection.ipynb)
- [x] d. Semantic Segmentation · [Note](notes/04_semantic_segmentation.md) · [Lecture](lectures/04_semantic_segmentation.md) · [Notebook](notebooks/04_semantic_segmentation.ipynb)
- [x] e. Instance Segmentation · [Note](notes/05_instance_segmentation.md) · [Lecture](lectures/05_instance_segmentation.md) · [Notebook](notebooks/05_instance_segmentation.ipynb)
- [x] f. Panoptic Segmentation · [Note](notes/06_panoptic_segmentation.md) · [Lecture](lectures/06_panoptic_segmentation.md) · [Notebook](notebooks/06_panoptic_segmentation.ipynb)
- [x] g. Keypoint Detection & Pose Estimation · [Note](notes/07_keypoints_pose.md) · [Lecture](lectures/07_keypoints_pose.md) · [Notebook](notebooks/07_keypoints_pose.ipynb)
- [x] h. Optical Flow · [Note](notes/08_optical_flow.md) · [Lecture](lectures/08_optical_flow.md) · [Notebook](notebooks/08_optical_flow.ipynb)
- [x] i. Depth Estimation (monocular & stereo) · [Note](notes/09_depth_estimation.md) · [Lecture](lectures/09_depth_estimation.md) · [Notebook](notebooks/09_depth_estimation.ipynb)
- [x] j. 3D Object Detection & LiDAR · [Note](notes/10_lidar_detection.md) · [Lecture](lectures/10_lidar_detection.md) · [Notebook](notebooks/10_lidar_detection.ipynb)
- [x] k. 3D Reconstruction & SLAM · [Note](notes/11_reconstruction_slam.md) · [Lecture](lectures/11_reconstruction_slam.md) · [Notebook](notebooks/11_reconstruction_slam.ipynb)
- [x] l. Image Generation & Synthesis · [Note](notes/12_image_synthesis.md) · [Lecture](lectures/12_image_synthesis.md) · [Notebook](notebooks/12_image_synthesis.ipynb)
- [x] m. Super-Resolution & Restoration · [Note](notes/13_restoration.md) · [Lecture](lectures/13_restoration.md) · [Notebook](notebooks/13_restoration.ipynb)
- [x] n. Video Understanding · [Note](notes/14_video_understanding.md) · [Lecture](lectures/14_video_understanding.md) · [Notebook](notebooks/14_video_understanding.ipynb)
- [x] o. VQA · [Note](notes/15_visual_question_answering.md) · [Lecture](lectures/15_visual_question_answering.md) · [Notebook](notebooks/15_visual_question_answering.ipynb)
- [x] p. Image-Text Retrieval · [Note](notes/16_image_text_retrieval.md) · [Lecture](lectures/16_image_text_retrieval.md) · [Notebook](notebooks/16_image_text_retrieval.ipynb)
- [x] q. Image Captioning · [Note](notes/17_image_captioning.md) · [Lecture](lectures/17_image_captioning.md) · [Notebook](notebooks/17_image_captioning.ipynb)

### 2. Architectures & techniques

- [x] a. CNN-Based Models · [Note](notes/18_cnn_models.md) · [Lecture](lectures/18_cnn_models.md) · [Notebook](notebooks/18_cnn_models.ipynb)
- [x] b. Vision Transformers (ViT, Swin, DeiT, BEiT, DINOv2) · [Note](notes/19_vision_transformers.md) · [Lecture](lectures/19_vision_transformers.md) · [Notebook](notebooks/19_vision_transformers.ipynb)
- [x] c. Contrastive Vision (CLIP, ALIGN, SigLIP) · [Note](notes/20_contrastive_vision.md) · [Lecture](lectures/20_contrastive_vision.md) · [Notebook](notebooks/20_contrastive_vision.ipynb)
- [x] d. Self-Supervised Vision (MAE, SimMIM, DINO, iBOT) · [Note](notes/21_self_supervised_vision.md) · [Lecture](lectures/21_self_supervised_vision.md) · [Notebook](notebooks/21_self_supervised_vision.ipynb)
- [x] e. Diffusion-Based Generation (SD, DALL-E 3, Imagen, Flux) · [Note](notes/22_diffusion_generation.md) · [Lecture](lectures/22_diffusion_generation.md) · [Notebook](notebooks/22_diffusion_generation.ipynb)
- [x] f. NeRF & Instant-NGP · [Note](notes/23_nerf.md) · [Lecture](lectures/23_nerf.md) · [Notebook](notebooks/23_nerf.ipynb)
- [x] g. 3D Gaussian Splatting · [Note](notes/24_gaussian_splatting.md) · [Lecture](lectures/24_gaussian_splatting.md) · [Notebook](notebooks/24_gaussian_splatting.ipynb)
- [x] h. Multimodal VLMs (LLaVA, InternVL, Flamingo, CogVLM) · [Note](notes/25_vision_language_models.md) · [Lecture](lectures/25_vision_language_models.md) · [Notebook](notebooks/25_vision_language_models.ipynb)
- [x] i. SAM · [Note](notes/26_segment_anything.md) · [Lecture](lectures/26_segment_anything.md) · [Notebook](notebooks/26_segment_anything.ipynb)
- [x] j. Grounding DINO & OWL-ViT · [Note](notes/27_open_vocabulary_detection.md) · [Lecture](lectures/27_open_vocabulary_detection.md) · [Notebook](notebooks/27_open_vocabulary_detection.ipynb)
- [x] k. Depth Anything & UniDepth · [Note](notes/28_depth_foundation_models.md) · [Lecture](lectures/28_depth_foundation_models.md) · [Notebook](notebooks/28_depth_foundation_models.ipynb)

### 3. Data Augmentation for Vision

- [x] a. Geometric · [Note](notes/29_geometric_augmentation.md) · [Lecture](lectures/29_geometric_augmentation.md) · [Notebook](notebooks/29_geometric_augmentation.ipynb)
- [x] b. Colour Jitter / Grayscale / Solarize · [Note](notes/30_colour_augmentation.md) · [Lecture](lectures/30_colour_augmentation.md) · [Notebook](notebooks/30_colour_augmentation.ipynb)
- [x] c. Cutout / Random Erasing · [Note](notes/31_cutout_erasing.md) · [Lecture](lectures/31_cutout_erasing.md) · [Notebook](notebooks/31_cutout_erasing.ipynb)
- [x] d. Mixup / CutMix · [Note](notes/32_mixup_cutmix.md) · [Lecture](lectures/32_mixup_cutmix.md) · [Notebook](notebooks/32_mixup_cutmix.ipynb)
- [x] e. AugMix · [Note](notes/33_augmix.md) · [Lecture](lectures/33_augmix.md) · [Notebook](notebooks/33_augmix.ipynb)
- [x] f. RandAugment · [Note](notes/34_randaugment.md) · [Lecture](lectures/34_randaugment.md) · [Notebook](notebooks/34_randaugment.ipynb)
- [x] g. AutoAugment · [Note](notes/35_autoaugment.md) · [Lecture](lectures/35_autoaugment.md) · [Notebook](notebooks/35_autoaugment.ipynb)
- [x] h. Copy-Paste · [Note](notes/36_copy_paste.md) · [Lecture](lectures/36_copy_paste.md) · [Notebook](notebooks/36_copy_paste.ipynb)
- [x] i. Mosaic (YOLO-style) · [Note](notes/37_mosaic.md) · [Lecture](lectures/37_mosaic.md) · [Notebook](notebooks/37_mosaic.ipynb)
- [x] j. Test-Time Augmentation (TTA) · [Note](notes/38_test_time_augmentation.md) · [Lecture](lectures/38_test_time_augmentation.md) · [Notebook](notebooks/38_test_time_augmentation.ipynb)
