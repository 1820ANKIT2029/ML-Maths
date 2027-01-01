export type Control = [
  label: string,
  initial: number,
  min: number,
  max: number,
  step?: number,
];
export const controls: Record<string, Control[]> = {
  demoGap: [
    ["Solution cost", 1035, 800, 1300],
  ],
  demoDrift: [
    ["Production mean shift", 0, -3, 3, 0.1],
  ],
  demoGeometry: [
    ["Rotation (degrees)", 0, -180, 180, 5],
    ["Scale", 1, 0.5, 1.5, 0.05],
    ["Shear", 0, -0.6, 0.6, 0.05],
    ["Flip horizontally", 0, 0, 1],
  ],
  demoRoute: [
    ["Customers visited (A then B)", 1, 0, 2],
    ["Capacity", 10, 7, 15],
  ],
  demoSat: [
    ["Assignment in binary (0 to 7)", 0, 0, 7],
  ],
  demoPomo: [
    ["First rollout cost", 12, 1, 25],
  ],
  demoDiffuse: [
    ["Noise probability", 0.3, 0, 1, 0.05],
    ["Edge marginal", 0.1, 0, 1, 0.05],
  ],
  demoLink: [
    ["Second vector x", 2, -4, 4, 0.1],
    ["Second vector y", 1, -4, 4, 0.1],
  ],
  demoWalk: [
    ["Return parameter p", 1, 0.25, 4, 0.25],
    ["Exploration parameter q", 2, 0.25, 4, 0.25],
  ],
  demoTranslate: [
    ["Relation x", 2, -3, 4, 0.25],
    ["Relation y", 1, -3, 4, 0.25],
  ],
  demoConfusion: [
    ["True positives", 80, 0, 100],
    ["False positives", 200, 0, 9900],
  ],
  demoScale: [
    ["Largest value", 200, 40, 1000],
  ],
  demoText: [
    ["N-gram size", 1, 1, 4],
    ["Remove stop words", 0, 0, 1],
    ["Keep punctuation", 0, 0, 1],
    ["Preserve case", 0, 0, 1],
  ],
  demoStats: [
    ["Fence multiplier", 1.5, 0.5, 3, 0.1],
  ],
  demoCluster: [
    ["Separation", 6, 0, 10, 0.1],
    ["Spread", 1.5, 0.2, 3, 0.1],
  ],
  demoMatch: [
    ["Name similarity (%)", 90, 0, 100],
    ["Email similarity (%)", 100, 0, 100],
    ["Address similarity (%)", 60, 0, 100],
    ["Threshold (%)", 80, 0, 100],
  ],
  demoEdit: [
    ["Compare case precisely", 0, 0, 1],
  ],
  demoClean: [
    ["Retain punctuation", 0, 0, 1],
    ["Preserve case", 0, 0, 1],
    ["Preserve spaces", 0, 0, 1],
  ],
  demoMissing: [
    ["Missing per feature (%)", 5, 0, 100],
    ["Features", 20, 1, 100],
  ],
  demoImpute: [
    ["Fifth observation", 20, 1, 100],
  ],
  demoDistance: [
    ["Correlation", 0.8, -0.95, 0.95, 0.05],
    ["Point x", 1.5, -3, 3, 0.1],
    ["Point y", -1.5, -3, 3, 0.1],
  ],
  demoOutlier: [
    ["Last observation", 30, 12, 150],
  ],
  demoKernel: [
    ["Standard deviation", 1.5, 0.5, 5, 0.1],
  ],
  demoHampel: [
    ["Threshold", 3, 1, 6, 0.1],
    ["Center value", 15, 4, 30],
  ],
  demoMoving: [
    ["Window width", 7, 1, 31, 2],
  ],
  demoBinary: [
    ["Categories", 1000, 2, 10000],
  ],
  demoTarget: [
    ["Prior strength", 10, 0, 100],
    ["Samples", 2, 1, 100],
    ["Observed rate", 1, 0, 1, 0.05],
  ],
  demoCost: [
    ["False positive cost", 1, 1, 50],
    ["False negative cost", 10, 1, 50],
    ["Positive probability", 0.2, 0, 1, 0.01],
  ],
  demoCoverage: [
    ["Estimators", 50, 1, 200],
    ["Majority size", 10000, 1000, 50000, 100],
    ["Samples per estimator", 100, 1, 1000],
  ],
  demoSmote: [
    ["Interpolation fraction", 0.4, 0, 1, 0.01],
  ],
  demoIntensity: [
    ["Brightness", 1, 0.1, 2, 0.05],
    ["Contrast", 1, 0.1, 2, 0.05],
    ["Gamma", 1, 0.2, 3, 0.1],
  ],
  demoErase: [
    ["Erased fraction", 0.2, 0.01, 0.75, 0.01],
    ["Horizontal position", 0.4, 0, 1, 0.05],
    ["Vertical position", 0.35, 0, 1, 0.05],
  ],
  demoSobel: [
    ["Edge angle (degrees)", 0, -180, 180, 5],
    ["High intensity", 200, 20, 255],
  ],
  demoBlur: [
    ["Standard deviation", 1, 0.2, 4, 0.1],
  ],
  demoMix: [
    ["Share of image A", 0.65, 0, 1, 0.01],
    ["Use CutMix", 0, 0, 1],
  ],
  demoPatch: [
    ["Patch width", 4, 1, 16],
    ["Stride", 4, 1, 16],
  ],
  demoPixel: [
    ["Horizontal offset", 0.4, 0, 1, 0.01],
    ["Vertical offset", 0.6, 0, 1, 0.01],
  ],
  demoGrams: [
    ["N-gram size", 2, 1, 6],
  ],
  demoContrast: [
    ["Temperature", 0.2, 0.01, 2, 0.01],
  ],
  demoBpe: [
    ["Merge step", 0, 0, 8],
  ],
  demoTfidf: [
    ["Document frequency", 100, 1, 1000],
    ["Term count", 5, 1, 30],
  ],
  demoTokens: [
    ["Tokenization method", 0, 0, 2],
  ],
  demoCramer: [
    ["Group A class 1", 30, 1, 100],
    ["Group A class 2", 10, 1, 100],
    ["Group B class 1", 20, 1, 100],
    ["Group B class 2", 40, 1, 100],
  ],
  demoEntropy: [
    ["Dominant proportion", 0.8, 0.25, 0.99, 0.01],
  ],
  demoRank: [
    ["First relevant rank", 2, 1, 8],
  ],
  demoHuber: [
    ["Transition delta", 1, 0.1, 3, 0.1],
  ],
  demoPool: [
    ["Pooling method", 0, 0, 2],
  ],
  demoEma: [
    ["Smoothing factor", 0.25, 0.01, 1, 0.01],
  ],
  bayesABC: [["Tolerance ε", 0.12, 0.01, 0.4, 0.01]],
  bayesEnsemble: [
    ["Spread", 1, 0, 3, 0.1],
    ["Noise", 0.7, 0.3, 2, 0.1],
  ],
  bayesEntropy: [["Disagreement", 0.45, 0, 0.5, 0.01]],
  bayesGP: [
    ["Kernel length scale", 1, 0.2, 3, 0.05],
    ["Observation noise", 0.15, 0.01, 0.8, 0.01],
    ["Training samples", 5, 1, 9],
  ],
  bayesKernel: [["Length scale", 1, 0.2, 3, 0.05], ["Kernel", 0, 0, 5]],
  bayesPaths: [["Observe B", 0, 0, 1]],
  bayesIsing: [
    ["Interaction strength J", 1, -2, 2, 0.1],
    ["External field h", 0, -2, 2, 0.1],
  ],
  bayesHMM: [0, 1, 1, 0, 1].map((v, i) => ["Observation " + (i + 1), v, 0, 1]),
  bayesBP: [
    ["Coupling J", 0.8, -2, 2, 0.1],
    ["External field h", 0.3, -1, 1, 0.1],
    ["Iterations", 4, 0, 30],
    ["New-message weight η", 1, 0.1, 1, 0.1],
  ],
  betaUpdate: [
    ["Prior α", 2, 1, 10],
    ["Prior β", 2, 1, 10],
    ["Observed successes", 7, 0, 50],
    ["Observed failures", 3, 0, 50],
  ],
  dlSoftmax: [
    ["Class A", 2, -5, 5, 0.1],
    ["Class B", 1, -5, 5, 0.1],
    ["Class C", -1, -5, 5, 0.1],
    ["Temperature", 1, 0.1, 3, 0.1],
  ],
  dlAttention: [
    ["Query component 1", 1, -3, 3, 0.1],
    ["Query component 2", 0.5, -3, 3, 0.1],
  ],
  dlGraph: [
    ["Node 1 score", 2, -5, 5, 0.5],
    ["Node 2 score", 3, -5, 5, 0.5],
    ["Node 3 score", 4, -5, 5, 0.5],
  ],
  dlSmooth: [["Smoothing ε", 0.2, 0, 1, 0.01]],
  dlActivation: [["Curve (0 shows all)", 0, 0, 5]],
  dlDropout: [
    ["Dropout probability", 0.3, 0, 0.8, 0.1],
    ["Mask seed", 14, 0, 100],
  ],
  dlOptimizer: [
    ["Learning rate", 0.06, 0.005, 0.16, 0.005],
    ["Iterations", 25, 1, 100],
    ["Optimizer index", 0, 0, 4],
  ],
  dlConv: [
    ["Input size", 32, 8, 64],
    ["Kernel size", 3, 1, 7, 2],
    ["Padding", 1, 0, 5],
    ["Stride", 1, 1, 4],
    ["Dilation", 1, 1, 4],
  ],
  dlMemory: [
    ["Previous memory", 0.8, -2, 2, 0.1],
    ["Forget gate", 0.9, 0, 1, 0.05],
    ["Input gate", 0.3, 0, 1, 0.05],
    ["Candidate memory", -0.5, -1, 1, 0.05],
    ["Output gate", 0.7, 0, 1, 0.05],
  ],
  dlGradient: [["Local gradient multiplier", 0.8, 0.5, 1.2, 0.05]],
  dlDecay: [["Memory retention", 0.9, 0, 1, 0.01]],
  dlCache: [
    ["Batch size", 1, 1, 16],
    ["Layers", 32, 8, 80, 8],
    ["Sequence length", 4096, 1024, 32768, 1024],
    ["KV layout (0 MQA, 1 GQA, 2 MHA)", 1, 0, 2],
    ["Precision (0 INT8, 1 FP16/BF16, 2 FP32)", 1, 0, 2],
  ],
  dlRope: [["Token position", 2, 0, 12]],
  dlGaussian: [
    ["Mean", 1, -2.5, 2.5, 0.1],
    ["Standard deviation", 0.8, 0.3, 2, 0.1],
  ],
  dlNoise: [["Diffusion step", 500, 0, 1000, 10]],
  dlFocal: [["Focusing parameter γ", 2, 0, 5, 0.5]],
  dlScale: [["Compound scaling φ", 2, 0, 6]],
  dlPenalty: [
    ["Gradient norm", 1.8, 0, 3, 0.05],
    ["Penalty weight", 10, 0, 20],
  ],
  dlKernel: [
    ["Output position", 4, 0, 8],
    ["Kernel (0 edge, 1 blur, 2 sharpen)", 0, 0, 2],
  ],
  rlValue: [
    ["Action 1 probability (%)", 40, 0, 100, 5],
    ["Q₁", 10, 0, 20],
    ["Q₂", 4, 0, 20],
  ],
  rlExplore: [
    ["Exploration ε", 0.2, 0, 1, 0.05],
  ],
  rlDiscount: [
    ["Discount γ", 0.9, 0, 1, 0.01],
  ],
  rlTree: [
    ["Stage (0 selection, 1 expansion, 2 simulation, 3 backup)", 0, 0, 3],
  ],
  rlQ: [
    ["Current Q", 4, 0, 15, 0.5],
    ["Reward", 2, -10, 10, 0.5],
    ["Maximum next Q", 8, 0, 15, 0.5],
    ["Learning rate α", 0.2, 0, 1, 0.05],
    ["Discount γ", 0.9, 0, 0.99, 0.01],
  ],
  rlBias: [
    ["Estimation noise σ", 2, 0, 5, 0.1],
  ],
  rlDuel: [
    ["State value", 8, 0, 15],
    ["Raw advantage 1", 2, -5, 5],
    ["Raw advantage 2", -1, -5, 5],
    ["Raw advantage 3", 3, -5, 5],
  ],
  rlReplay: [
    ["Prioritization α", 0.6, 0, 1, 0.05],
    ["Importance correction β", 0.4, 0, 1, 0.05],
  ],
  rlAtom: [
    ["Transformed atom", 4.3, 0, 10, 0.1],
  ],
  rlQuantile: [
    ["Quantile τ", 0.8, 0.05, 0.95, 0.05],
  ],
  rlGradient: [
    ["Observed return", 3, -5, 5, 0.5],
    ["Learning rate", 0.3, 0, 1, 0.05],
  ],
  rlClip: [
    ["Advantage", 1, -2, 2, 0.5],
    ["Clip width ε", 0.2, 0.05, 0.5, 0.05],
    ["Probability ratio", 1.5, 0, 2, 0.05],
  ],
  rlEntropy: [
    ["Temperature α", 1, 0.1, 10, 0.1],
  ],
  rlTarget: [
    ["Soft update τ", 0.1, 0.005, 0.5, 0.005],
  ],
  rlError: [
    ["One-step error ε", 0.05, 0.01, 0.2, 0.01],
    ["Lipschitz constant", 1.2, 0.5, 1.5, 0.05],
    ["Planning horizon", 15, 1, 30],
  ],
  rlPlan: [
    ["Real interactions", 100, 100, 1000, 100],
    ["Planning steps per interaction", 10, 0, 50],
  ],
  rlMpc: [
    ["Time step", 0, 0, 4],
  ],
  rlPuct: [
    ["Exploration coefficient", 1.5, 0, 5, 0.1],
  ],
  rlBound: [
    ["One-step TV error", 0.05, 0.01, 0.2, 0.01],
    ["Discount γ", 0.99, 0.8, 0.99, 0.01],
    ["Rollout horizon", 5, 1, 30],
  ],
  rlRoute: [
    ["Safety weight", 0.7, 0, 1, 0.05],
  ],
  rlGame: [
    ["A plays heads (p)", 0.5, 0, 1, 0.05],
    ["B plays heads (q)", 0.5, 0, 1, 0.05],
  ],
  rlSafety: [
    ["Safety cost budget", 3, 0.2, 8, 0.1],
  ],
  rlConservative: [
    ["Conservatism α", 1, 0, 5, 0.1],
  ],
  rlExpectile: [
    ["Expectile τ", 0.7, 0.05, 0.95, 0.05],
  ],
  rlGoal: [
    ["Goal (0 original, 1 hindsight)", 0, 0, 1],
  ],
  quadraticDescent: [["Learning rate (η)", 0.15, 0.01, 0.95, 0.01]],
  penalties: [
    ["Sample size", 100, 10, 10000, 10],
    ["Parameters", 10, 1, 100],
  ],
  adjusted: [
    ["R²", 0.9, 0, 1, 0.01],
    ["Predictors", 10, 1, 98],
  ],
  learning: [["Fit (1 high variance, 2 high bias, 3 good)", 1, 1, 3]],
  costs: [
    ["False positive cost (₹)", 100, 0, 2000, 100],
    ["False negative cost (₹)", 1000, 0, 10000, 100],
  ],
  fairness: [["Maximum TPR disparity", 0.08, 0, 0.2, 0.01]],
  bagging: [
    ["Ensemble members", 10, 1, 50],
    ["Error correlation", 0.2, 0, 1, 0.01],
  ],
  budget: [["Time limit per candidate (s)", 120, 10, 240, 5]],
  ensembleWeight: [["Weight of model 1", 0.5, 0, 1, 0.01]],
  randomSearch: [
    ["Good configurations (%)", 5, 1, 30],
    ["Trials", 60, 1, 300],
  ],
  halving: [["Reduction factor η", 3, 2, 4]],
  acquisition: [
    ["Acquisition (1 EI, 2 PI, 3 LCB)", 1, 1, 3],
    ["Exploration", 1.5, 0, 5, 0.1],
  ],
  annealing: [
    ["Temperature", 1, 0.05, 5, 0.05],
    ["Loss increase", 1, 0, 5, 0.05],
  ],
  mutation: [["Mutation scale F", 0.8, 0, 1.5, 0.05]],
  darts: [
    ["Convolution logit", 1.5, -3, 3, 0.1],
    ["Pooling logit", 0.5, -3, 3, 0.1],
    ["Skip logit", 0, -3, 3, 0.1],
  ],
  stopping: [
    ["Patience (epochs)", 4, 1, 7],
    ["Minimum improvement", 0.005, 0, 0.03, 0.001],
  ],
  percentile: [
    ["Kept percentile", 50, 10, 90, 10],
    ["Trial loss", 0.35, 0.1, 0.6, 0.01],
  ],
  latency: [["Maximum latency (ms)", 20, 1, 40]],
  centroids: [["Iteration", 0, 0, 8]],
  outlier: [["Outlier position", 30, 5, 50]],
  linkage: [["Linkage (1 single, 2 complete, 3 average, 4 centroid)", 1, 1, 4]],
  cut: [["Cut height", 4, 0, 10, 0.5]],
  shrink: [["Shrinkage α", 0.3, 0, 1, 0.05]],
  density: [
    ["Neighborhood radius ε", 14, 5, 30],
    ["MinPts", 4, 3, 6],
    ["Inspect point", 5, 1, 24],
  ],
  reach: [["Extraction threshold ε", 5, 1, 10, 0.2]],
  silhouette: [
    ["Intra-cluster distance", 2, 0.5, 10, 0.5],
    ["Nearest other cluster distance", 7, 0.5, 10, 0.5],
  ],
  projection: [["Projection angle θ (degrees)", 30, -90, 90]],
  spectrum: [["Retained components", 3, 1, 7]],
  power: [["Power iterations", 1, 0, 5]],
  compress: [
    ["Rows", 1000, 1, 100000],
    ["Columns", 800, 1, 100000],
    ["Retained rank", 50, 1, 500],
  ],
  dimension: [
    ["Observation count", 10000, 2, 1000000],
    ["Original dimensions", 100000, 1, 1000000],
    ["Squared-distance distortion ε", 0.3, 0.05, 0.9, 0.05],
  ],
  bandwidth: [["Gaussian bandwidth σ", 1, 0.1, 5, 0.1]],
  union: [
    ["Membership j given i", 0.7, 0, 1, 0.05],
    ["Membership i given j", 0.4, 0, 1, 0.05],
  ],
  membership: [
    ["Parameter a", 1.6, 0.1, 5, 0.1],
    ["Parameter b", 0.9, 0.2, 3, 0.1],
  ],
  mode: [["Eigenmode index", 1, 0, 13]],
  support: [["Minimum support", 0.6, 0.2, 1, 0.2]],
  intersection: [
    ["First item (1 A, 2 B, 3 C)", 1, 1, 3],
    ["Second item (1 A, 2 B, 3 C)", 2, 1, 3],
  ],
  rules: [
    ["X and Y", 30, 0, 100],
    ["X only", 10, 0, 100],
    ["Y only", 20, 0, 100],
    ["Neither", 40, 0, 100],
  ],
  samples: [
    ["Distinct items", 50, 5, 500, 5],
    ["Maximum error", 0.05, 0.01, 0.2, 0.01],
    ["Confidence", 0.95, 0.8, 0.99, 0.01],
  ],
  decay: [["Half-life (days)", 15, 1, 60]],
  shrinkage: [
    ["Regularization λ", 1, 0, 5, 0.1],
    ["Unregularized coefficient z", 2, -3, 3, 0.1],
    ["Elastic Net mixing α", 0.5, 0, 1, 0.05],
  ],
  neighbors: [
    ["Query position", 163, 25, 275],
    ["K", 5, 1, 15, 2],
    ["Radius", 55, 5, 120],
  ],
  process: [
    ["Length scale ℓ", 0.85, 0.15, 2.5, 0.05],
    ["Observation noise σ", 0.15, 0.02, 0.8, 0.01],
  ],
  loss: [["Epsilon ε", 0.7, 0, 1.5, 0.05]],
  gamma: [["Gamma γ", 0.8, 0.05, 5, 0.05]],
  variance: [
    ["Pairwise correlation ρ", 0.2, 0, 1, 0.01],
    ["Number of learners M", 20, 1, 100],
  ],
  vote: [
    ["Individual classifier accuracy", 0.6, 0.3, 0.9, 0.01],
    ["Number of classifiers", 11, 1, 101, 2],
  ],
  boost: [
    ["Learning rate η", 0.5, 0.1, 1, 0.05],
    ["Iteration", 0, 0, 5],
  ],
  gain: [
    ["Left gradient sum", -6, -10, 10, 0.5],
    ["Right gradient sum", 4, -10, 10, 0.5],
    ["L2 penalty λ", 1, 0, 10, 0.5],
    ["Leaf penalty γ", 0.5, 0, 5, 0.1],
  ],
  normal: [
    ["Predicted mean μ", 0, -2, 2, 0.1],
    ["Predicted standard deviation σ", 1, 0.2, 2.5, 0.1],
  ],
  parameters: [
    ["Input features", 10, 1, 100],
    ["Neurons per hidden layer", 32, 2, 128, 2],
    ["Hidden layers", 2, 1, 8],
    ["Output neurons", 3, 1, 20],
  ],
  gradient: [["Gradient multiplier per layer", 0.8, 0.5, 1.5, 0.01]],
  basis: [["Basis width σ", 0.7, 0.15, 2, 0.05]],
  kdeBandwidth: [
    ["Bandwidth h", 0.45, 0.1, 2.5, 0.05],
    ["Show individual kernels (0 off, 1 on)", 1, 0, 1],
  ],
  kdeKernels: [["Number of kernels shown", 4, 1, 6]],
  kdeCurse: [
    ["Dimensions d", 5, 1, 100],
    ["Sample size exponent log₁₀(n)", 4, 2, 7],
  ],
  parzenWindow: [
    ["Window center", 3, 2, 8, 0.1],
    ["Window width h", 2, 0.2, 4, 0.2],
  ],
  gmmDensity: [
    ["Mixing weight π₁", 0.55, 0.05, 0.95, 0.05],
    ["Component 2 mean μ₂", 6.5, 2, 8, 0.1],
    ["Component 2 std σ₂", 1, 0.7, 2.5, 0.1],
  ],
  emDensity: [["EM iteration", 0, 0, 20]],
  affineFlow: [
    ["Scale a", 1.8, 0.4, 3, 0.1],
    ["Shift b", 1, -3, 3, 0.1],
  ],
  jacobianArea: [
    ["Scale x (sₓ)", 1.5, 0.3, 2.2, 0.1],
    ["Scale y (sᵧ)", 0.8, 0.3, 2.2, 0.1],
    ["Shear", 0.5, -1, 1, 0.1],
  ],
  anomalyCutoff: [["Expected upper-tail proportion (%)", 5, 1, 30]],
  iforestScore: [
    ["Subsample size ψ", 256, 64, 512, 64],
    ["Average isolation path length", 4, 0, 25, 0.5],
  ],
  lofRatio: [
    ["Observation density", 1, 0.5, 10, 0.5],
    ["Average neighbor density", 5, 0.5, 10, 0.5],
  ],
  mahalanobis: [
    ["Feature correlation ρ", 0.8, -0.9, 0.9, 0.05],
    ["Test point x", 2, -3, 3, 0.1],
    ["Test point y", -2, -3, 3, 0.1],
  ],
  ecodTail: [["Observation rank index", 12, 0, 15]],
  baseRate: [
    ["Prevalence (%)", 0.1, 0.05, 5, 0.05],
    ["Recall (%)", 99, 50, 100],
    ["False positive rate (%)", 1, 0, 5, 0.05],
  ],
  hybridScore: [
    ["Latent score", 8, 0, 15, 0.5],
    ["Residual score", 2, 0, 15, 0.5],
    ["Mixing weight α", 0.5, 0, 1, 0.05],
  ],
  vaeKl: [
    ["Posterior mean μ", 1.5, -3, 3, 0.1],
    ["Posterior std σ", 0.6, 0.25, 2.5, 0.05],
  ],
  boltzmannTemp: [["Temperature T", 1, 0.1, 5, 0.1]],
  emGenerative: [["EM iteration", 0, 0, 20]],
  bmActivation: [
    ["Local field h", 1, -5, 5, 0.1],
    ["Temperature T", 1, 0.1, 3, 0.1],
  ],
};

// Integer shape parameters from the Beta-Bernoulli sliders.
export function betaDensity(alpha: number, beta: number) {
  let scale = alpha;
  for (let k = 1; k < beta; k++) scale *= (alpha + k) / k;
  return (x: number) => scale * x ** (alpha - 1) * (1 - x) ** (beta - 1);
}
export function majority(p: number, n: number) {
  let total = 0,
    choose = 1;
  for (let i = 0; i <= n; i++) {
    if (i > n / 2) total += choose * p ** i * (1 - p) ** (n - i);
    choose = (choose * (n - i)) / (i + 1);
  }
  return total;
}
export const targets = [4, 2, 5, 8, 6];
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
export function stump(rate: number, steps: number) {
  let f = targets.map(() => mean(targets));
  for (let m = 0; m < steps; m++) {
    const r = targets.map((y, i) => y - f[i]);
    let best = Infinity,
      next = f;
    for (let split = 1; split < r.length; split++) {
      const left = mean(r.slice(0, split)),
        right = mean(r.slice(split));
      const fit = r.map((_, i) => (i < split ? left : right));
      const error = mean(r.map((v, i) => (v - fit[i]) ** 2));
      if (error < best) {
        best = error;
        next = f.map((v, i) => v + rate * fit[i]);
      }
    }
    f = next;
  }
  return { f, error: mean(targets.map((y, i) => (y - f[i]) ** 2)) };
}
export const observations = [
  [-2, -0.65],
  [-1.45, -1.05],
  [-0.5, -0.4],
  [0.45, 0.6],
  [1.2, 0.9],
  [1.8, 0.35],
];
export function posterior(scale: number, noise: number, data = observations) {
  const kernel = (a: number, b: number) =>
    Math.exp(-((a - b) ** 2) / (2 * scale ** 2));
  const L: number[][] = data.map(() => []);
  // Cholesky factor of K + (noise² + jitter) I.
  for (let i = 0; i < L.length; i++)
    for (let j = 0; j <= i; j++) {
      let s =
        kernel(data[i][0], data[j][0]) +
        (i === j ? noise ** 2 + 1e-8 : 0);
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
    }
  const forward = (rhs: number[]) => {
    const y: number[] = [];
    L.forEach((row, i) => {
      let s = rhs[i];
      for (let j = 0; j < i; j++) s -= row[j] * y[j];
      y.push(s / row[i]);
    });
    return y;
  };
  const y = forward(data.map((p) => p[1]));
  return (x: number) => {
    const k = forward(data.map((p) => kernel(x, p[0])));
    return {
      mean: k.reduce((s, v, i) => s + v * y[i], 0),
      sd: Math.sqrt(Math.max(0, 1 - k.reduce((s, v) => s + v * v, 0))),
    };
  };
}
