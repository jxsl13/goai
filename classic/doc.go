// Package classic implements the classical (pre-deep-learning) machine-learning
// methods: ordinary least squares, softmax/logistic regression, k-means
// clustering, principal component analysis, the tree-based tabular models
// (decision tree, random forest, gradient boosting), support vector machines,
// k-nearest-neighbours, Gaussian Naive Bayes, Gaussian mixture models, and DBSCAN.
//
// # For AI practitioners
//
// These are the workhorse baselines every practitioner still reaches for:
//
//   - [LinearRegression] — ordinary least squares via the normal equations with a
//     Cholesky solve, exposing Coef and Intercept. [LinearRegression.FitCSR]
//     and [LinearRegression.PredictCSR] accept compressed sparse rows.
//   - [SoftmaxRegression] — multinomial logistic regression fitted by damped Newton
//     iterations, returning class probabilities.
//   - [KMeans] — Lloyd's algorithm from explicit initial centers, returning final
//     centers and hard labels.
//   - [PCA (principal component analysis — finding the directions of largest variation)] — principal components via a symmetric-eigen (Jacobi) decomposition,
//     exposing Components, ExplainedVariance (eigenvalues, descending) and Mean.
//   - [DecisionTreeClassifier] / [DecisionTreeRegressor] — CART greedy binary
//     splitting (Gini/entropy/MSE), the interpretable tabular baseline.
//   - [RandomForestClassifier] / [RandomForestRegressor] — bagged trees with
//     per-split feature subsampling, the strong low-tuning tabular default.
//   - [GradientBoostingRegressor] / [GradientBoostingClassifier] — stagewise
//     residual-fitting shallow trees (the core of XGBoost/LightGBM).
//   - [SVC] — a binary support vector classifier (SMO on the soft-margin dual)
//     with linear / RBF / polynomial kernels.
//   - [KNNClassifier] / [KNNRegressor] — k-nearest-neighbours (Cover & Hart 1967),
//     the lazy instance-based baseline.
//   - [GaussianNB] — Gaussian Naive Bayes, the fast probabilistic baseline.
//   - [GaussianMixture] — Gaussian mixture models via EM (soft clustering /
//     density estimation, diagonal or full covariance). Diagonal models accept
//     compressed rows through [GaussianMixture.FitCSR] and
//     [GaussianMixture.EvaluateCSRInto].
//   - [DBSCAN] — density-based clustering with noise (Ester et al. 1996), no K.
//
// [LinearRegression.LeaveOneOut], [GaussianNB.LeaveOneOut],
// [KNNClassifier.LeaveOneOut] and [KNNRegressor.LeaveOneOut] validate
// every row without fitting a separate model per fold. Compressed inputs
// are supported by [KNNClassifier.LeaveOneOutCSR] and
// [KNNRegressor.LeaveOneOutCSR].
//
// Each is validated to reference tolerance against scikit-learn (§V1): OLS (ordinary least squares)
// coefficients to ~1e-8, softmax probabilities to ~1e-5, k-means labels exactly,
// and PCA components up to the inherent sign ambiguity (|cosine| ≈ 1). They are
// useful in their own right and as sanity baselines a neural model must beat.
//
// # For everyone else
//
// Before neural networks, most "machine learning" was a handful of well-understood
// statistical methods, and they are still the right tool for many jobs. This
// package has four of the classics: fitting a straight line to data (linear
// regression), sorting items into categories with probabilities (softmax
// regression), grouping similar points into clusters (k-means), and finding the
// few directions that capture most of the variation in a dataset (PCA). They are
// fast, need no training loop or GPU, and are easy to check — which is why they
// make good baselines.
//
// The runnable Example functions below fit a line, cluster points, and measure how
// much variance a principal component captures.
//
// Further reading: Bishop, "Pattern Recognition and Machine Learning" (Springer 2006), and Hastie, Tibshirani & Friedman, "The Elements of Statistical Learning" (2nd ed.) — the standard references for the classical methods here.
//
// In plain terms: the pre-deep-learning classics — linear models, clustering, dimensionality reduction — small, fast, and often all a problem needs.
package classic
