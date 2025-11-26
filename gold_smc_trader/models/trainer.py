import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os
from typing import Dict, Any, Tuple, Optional, Union

class ModelTrainer:
    """
    A class to train and evaluate machine learning models for gold price prediction.
    """
    
    def __init__(self, model_type: str = 'xgb', params: Optional[Dict[str, Any]] = None):
        """
        Initialize the ModelTrainer.
        
        Args:
            model_type (str): Type of model to use ('rf' for Random Forest, 'xgb' for XGBoost, 'gb' for Gradient Boosting)
            params (dict, optional): Hyperparameters for the model
        ""
        self.model_type = model_type.lower()
        self.params = params or {}
        self.model = self._init_model()
        self.feature_importance_ = None
        
    def _init_model(self):
        """Initialize the model based on the specified type."""
        if self.model_type == 'rf':
            return RandomForestClassifier(**self.params, random_state=42, n_jobs=-1)
        elif self.model_type == 'xgb':
            return XGBClassifier(**self.params, random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric='logloss')
        elif self.model_type == 'gb':
            return GradientBoostingClassifier(**self.params, random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        eval_set: bool = True,
        early_stopping_rounds: int = 50,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train the model on the provided data.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            eval_set: Whether to use validation set for early stopping (if available)
            early_stopping_rounds: Number of rounds for early stopping
            verbose: Whether to print training progress
            
        Returns:
            dict: Training metrics
        """
        # Convert to numpy arrays if not already
        X_train_np = X_train.values if hasattr(X_train, 'values') else X_train
        y_train_np = y_train.values if hasattr(y_train, 'values') else y_train
        
        eval_metrics = {}
        
        # Handle different model types
        if self.model_type == 'xgb' and eval_set and X_val is not None and y_val is not None:
            X_val_np = X_val.values if hasattr(X_val, 'values') else X_val
            y_val_np = y_val.values if hasattr(y_val, 'values') else y_val
            
            self.model.fit(
                X_train_np, 
                y_train_np,
                eval_set=[(X_train_np, y_train_np), (X_val_np, y_val_np)],
                early_stopping_rounds=early_stopping_rounds,
                verbose=verbose
            )
            
            # Get evaluation results
            results = self.model.evals_result()
            eval_metrics = {
                'train_logloss': results['validation_0']['logloss'][-1],
                'val_logloss': results['validation_1']['logloss'][-1]
            }
        else:
            self.model.fit(X_train_np, y_train_np)
        
        # Get feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance_ = pd.Series(
                self.model.feature_importances_,
                index=X_train.columns if hasattr(X_train, 'columns') else None
            ).sort_values(ascending=False)
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train_np)
        train_pred_proba = self.model.predict_proba(X_train_np)[:, 1] if hasattr(self.model, 'predict_proba') else None
        
        metrics = self._calculate_metrics(y_train_np, train_pred, train_pred_proba)
        metrics.update(eval_metrics)
        
        # Calculate validation metrics if validation set is provided
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val_np)
            val_pred_proba = self.model.predict_proba(X_val_np)[:, 1] if hasattr(self.model, 'predict_proba') else None
            
            val_metrics = self._calculate_metrics(y_val_np, val_pred, val_pred_proba, prefix='val_')
            metrics.update(val_metrics)
        
        return metrics
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray], return_proba: bool = False) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Input features
            return_proba: Whether to return class probabilities
            
        Returns:
            np.ndarray: Predictions or prediction probabilities
        """
        X_np = X.values if hasattr(X, 'values') else X
        
        if return_proba and hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_np)[:, 1]  # Probability of positive class
        return self.model.predict(X_np)
    
    def evaluate(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        y: Union[pd.Series, np.ndarray]
    ) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            X: Test features
            y: True labels
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred = self.predict(X)
        y_pred_proba = self.predict(X, return_proba=True) if hasattr(self.model, 'predict_proba') else None
        
        return self._calculate_metrics(y, y_pred, y_pred_proba, prefix='test_')
    
    def _calculate_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_pred_proba: Optional[np.ndarray] = None,
        prefix: str = ''
    ) -> Dict[str, float]:
        """Calculate various classification metrics."""
        metrics = {
            f'{prefix}accuracy': accuracy_score(y_true, y_pred),
            f'{prefix}precision': precision_score(y_true, y_pred, zero_division=0),
            f'{prefix}recall': recall_score(y_true, y_pred, zero_division=0),
            f'{prefix}f1': f1_score(y_true, y_pred, zero_division=0)
        }
        
        if y_pred_proba is not None:
            metrics[f'{prefix}roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to a file.
        
        Args:
            filepath (str): Path to save the model
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ModelTrainer':
        """
        Load a trained model from a file.
        
        Args:
            filepath (str): Path to the saved model
            
        Returns:
            ModelTrainer: Loaded model trainer instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
            
        # Create a dummy instance
        trainer = cls(model_type='xgb')
        trainer.model = joblib.load(filepath)
        return trainer
    
    def hyperparameter_tuning(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        param_distributions: Dict[str, Any],
        n_iter: int = 10,
        cv: int = 3,
        scoring: str = 'roc_auc',
        n_jobs: int = -1,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using randomized search.
        
        Args:
            X: Training features
            y: Training target
            param_distributions: Dictionary with parameters names as keys and distributions or lists of parameters to try
            n_iter: Number of parameter settings that are sampled
            cv: Number of cross-validation folds
            scoring: Scoring metric to optimize
            n_jobs: Number of jobs to run in parallel
            random_state: Random seed for reproducibility
            
        Returns:
            dict: Dictionary with best parameters and best score
        """
        # Convert to numpy arrays if needed
        X_np = X.values if hasattr(X, 'values') else X
        y_np = y.values if hasattr(y, 'values') else y
        
        # Use time series split for cross-validation
        tscv = TimeSeriesSplit(n_splits=cv)
        
        # Initialize and run randomized search
        random_search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            cv=tscv,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=1
        )
        
        # Fit the model
        random_search.fit(X_np, y_np)
        
        # Update the model with the best estimator
        self.model = random_search.best_estimator_
        
        # Get feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance_ = pd.Series(
                self.model.feature_importances_,
                index=X.columns if hasattr(X, 'columns') else None
            ).sort_values(ascending=False)
        
        return {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'cv_results': random_search.cv_results_
        }
