"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
import numpy as np

def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X = np.asarray(X, dtype = float).copy()
    nan_arr = np.argwhere(np.isnan(X))
    
    for row, col in nan_arr:
        X[row, col] = np.nanmean(X[:, col])
    
    all_nan_list= np.isnan(X).all(axis=0)
    col_indics = np.flatnonzero(all_nan_list)
    X[:, col_indics] = 0.0
    return X

# Step 2 - compute_iqr_bounds
import numpy as np


def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    

    q1 = np.percentile(X, 25, axis = 0)
    q3 = np.percentile(X, 75, axis = 0)

    iqr = q3 -q1

    lower = q1 - k*iqr
    upper = q3 + k * iqr

    return (lower, upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    return np.clip(np.asarray(X,dtype = float), lower, upper)

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    return (numerator / (denominator + eps))

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    X = np.asarray(X, dtype = float).copy()
    
    
    X = np.column_stack((X,col))
    return X

# Step 6 - one_hot_encode
import numpy as np

def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    
    labels = np.asarray(labels)

    classes, indices = np.unique(labels, return_inverse = True)

    encoder = np.zeros((len(labels), len(classes)))
    encoder[np.arange(len(labels)), indices] = 1
    return encoder

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...

    mean = np.mean(X, axis=0)
    std = np.std(X, axis = 0)
    std = np.where(std == 0, 1.0, std)
    return (mean, std)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    return (X - mean) / std

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    X = np.column_stack((np.ones(X.shape[0]).reshape(-1,1), X))
    return X

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_samples)
    return idx

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    n = len(indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train + n_val:]
    return train_idx,val_idx,test_idx

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    return X[indices], y[indices]

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    theta = np.zeros((X.shape[1],1))
    
    theta = np.linalg.lstsq(X, y,rcond = None)[0]
    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    return X @ theta

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    return np.mean(np.abs(y_true - y_pred))

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    return np.sqrt(np.mean((y_pred - y_true)**2))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_pred))**2)
    if ss_tot == 0:
        return 0.0
    return (1-(ss_res/ss_tot))

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    mean_v = np.mean(y_true - y_pred)
    std_v = np.std(y_true - y_pred)

    median_abs_v = np.median(np.abs(y_true - y_pred))

    return{
        'mean': mean_v,
        'std': std_v,
        'median_abs': median_abs_v,
    }

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(X, iqr_k)
    X = clip_columns(X, lower, upper)
    return X

# Step 20 - assemble_feature_matrix
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    ratio = make_ratio_feature(X_num[:,ratio_num_idx], X_num[:,ratio_den_idx])
    X = append_column(X_num, ratio)
    if cat_labels is not None:
        encoded = one_hot_encode(cat_labels)
        # result = np.ones((X.shape[0],cat_labels.shape[1]))
        # result = result * cat_labels
        return append_column(X,encoded)
    return X

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    n_samples = len(y)
    idx = make_shuffled_indices(n_samples, seed)
    train_idx, val_idx, test_idx = partition_indices(idx, train_ratio, val_ratio)
    X_train, y_train = subset_xy(X, y, train_idx)
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)

    return {
        'X_train':X_train,
        'y_train':y_train,
        'X_val':X_val,
        'y_val':y_val,
        'X_test':X_test,
        'y_test':y_test,
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # TODO: Fit standardizer on train, transform all splits, prepend bias...
    mean_x_train , std_x_train = fit_standardizer(splits['X_train'])

    std_splits = splits.copy()
    
    for key in ("X_train", "X_val", "X_test"):
        X_std = apply_standardizer(splits[key], mean_x_train, std_x_train)
        std_splits[key] = add_bias_column(X_std)

    return std_splits, mean_x_train, std_x_train

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r_2 = r_squared(y_true, y_pred)
    res_sum = residual_summary(y_true, y_pred)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2':r_2,
        'residual_summary':res_sum
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    X_clean = prepare_cleaned_features(X, iqr_k)
    X_features = assemble_feature_matrix(X_clean, ratio_num_idx, ratio_den_idx, cat_labels)

    splits = make_train_val_test(X_features, y, train_ratio, val_ratio, seed)
    std_splits, _, _ = standardize_and_add_bias(splits)

    theta = ols_fit(std_splits["X_train"], std_splits['y_train'])

    y_val_pred = ols_predict(std_splits["X_val"], theta)
    y_test_pred = ols_predict(std_splits["X_test"], theta)

    return {
        'theta': theta,
        'y_test': std_splits['y_test'],
        'y_test_pred': y_test_pred,
        'test_metrics': evaluate_predictions(std_splits['y_test'], y_test_pred),
        'val_metrics': evaluate_predictions(std_splits['y_val'], y_val_pred)
    }

