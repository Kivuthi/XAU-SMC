"""Model training and evaluation module for the trading bot."""
import os
import numpy as np
import pandas as pd
import joblib
import logging
from datetime import datetime
from typing import Dict, Tuple, Optional, Union, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from ..config import get_config

logger = logging.getLogger(__name__)

class ModelType(Enum):
    """Supported model types."""
    XGBOOST = 'xgboost'
    LSTM = 'lstm'

class ModelTrainer:
    """Handles model training, evaluation, and prediction."""
    
    def __init__(self, model_type: str = 'xgboost'):
        """Initialize the model trainer.
        
        Args:
            model_type: Type of model to use ('xgboost' or 'lstm')
        """
        self.config = get_config()
        self.model_type = ModelType(model_type.lower())
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.target_column = None
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'target_class', 
                    sequence_length: int = 50) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare data for model training.
        
        Args:
            df: DataFrame with features and target
            target_col: Name of the target column
            sequence_length: Length of sequences for LSTM (only used if model_type is 'lstm')
            
        Returns:
            Tuple of (X, y, feature_columns)
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        # Identify feature columns (exclude target and non-numeric columns)
        exclude_cols = [target_col, 'future_close', 'target_return', 'target_class_5']
        self.feature_columns = [col for col in df.columns if col not in exclude_cols 
                              and pd.api.types.is_numeric_dtype(df[col])]
        
        if not self.feature_columns:
            raise ValueError("No valid feature columns found in the DataFrame")
        
        self.target_column = target_col
        
        # Handle missing values
        df = df.dropna(subset=self.feature_columns + [target_col])
        
        if df.empty:
            raise ValueError("No valid data after removing rows with missing values")
        
        X = df[self.feature_columns].values
        y = df[target_col].values
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if self.model_type == ModelType.LSTM:
            # Reshape data for LSTM: [samples, time_steps, features]
            X_sequences = []
            y_sequences = []
            
            for i in range(sequence_length, len(X_scaled)):
                X_sequences.append(X_scaled[i-sequence_length:i, :])
                y_sequences.append(y[i])
            
            X_sequences = np.array(X_sequences)
            y_sequences = np.array(y_sequences)
            
            return X_sequences, y_sequences, self.feature_columns
        
        return X_scaled, y, self.feature_columns
    
    def train_test_split(self, X: np.ndarray, y: np.ndarray, 
                        test_size: float = 0.2, val_size: float = 0.1, 
                        random_state: int = 42) -> Tuple:
        """Split data into training, validation, and test sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data to use for testing
            val_size: Proportion of training data to use for validation
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # First split into train+val and test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        # Then split train into train and validation
        val_size_adj = val_size / (1 - test_size)  # Adjust val_size to be relative to train+val size
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size_adj, random_state=random_state, shuffle=False
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_model(self, input_shape: Tuple) -> tf.keras.Model:
        """Build and compile the LSTM model.
        
        Args:
            input_shape: Shape of the input data (timesteps, features)
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            Input(shape=input_shape),
            LSTM(64, return_sequences=True, dropout=0.2),
            LSTM(32, dropout=0.2),
            Dense(16, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              **kwargs) -> Dict:
        """Train the model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            **kwargs: Additional arguments for model training
            
        Returns:
            Dictionary with training history and metrics
        """
        if self.model_type == ModelType.XGBOOST:
            return self._train_xgboost(X_train, y_train, X_val, y_val, **kwargs)
        elif self.model_type == ModelType.LSTM:
            return self._train_lstm(X_train, y_train, X_val, y_val, **kwargs)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def _train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray, 
                      X_val: Optional[np.ndarray] = None, 
                      y_val: Optional[np.ndarray] = None, **kwargs) -> Dict:
        """Train an XGBoost model."""
        # Get model parameters from config or use defaults
        params = self.config.get('model.hyperparameters.xgboost', {})
        
        # Set up evaluation sets
        eval_set = []
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            eval_metric = ['error', 'logloss']
            early_stopping_rounds = kwargs.get('early_stopping_rounds', 50)
            verbose_eval = kwargs.get('verbose_eval', 10)
        else:
            eval_set = [(X_train, y_train)]
            eval_metric = ['error', 'logloss']
            early_stopping_rounds = None
            verbose_eval = kwargs.get('verbose_eval', False)
        
        # Train the model
        self.model = xgb.XGBClassifier(**params)
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            eval_metric=eval_metric,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose_eval
        )
        
        # Evaluate the model
        train_pred = self.model.predict(X_train)
        train_metrics = self._calculate_metrics(y_train, train_pred, 'train')
        
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_metrics = self._calculate_metrics(y_val, val_pred, 'val')
        
        # Combine metrics
        metrics = {**train_metrics, **val_metrics}
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = dict(zip(self.feature_columns, self.model.feature_importances_))
            metrics['feature_importance'] = feature_importance
        
        return metrics
    
    def _train_lstm(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: Optional[np.ndarray] = None, 
                   y_val: Optional[np.ndarray] = None, **kwargs) -> Dict:
        """Train an LSTM model."""
        # Get model parameters from config or use defaults
        params = self.config.get('model.hyperparameters.lstm', {})
        
        # Build the model
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.build_model(input_shape)
        
        # Set up callbacks
        callbacks = []
        
        # Model checkpoint
        model_dir = 'models'
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'lstm_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5')
        
        callbacks.append(
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                mode='min',
                verbose=1
            )
        )
        
        # Early stopping
        callbacks.append(
            EarlyStopping(
                monitor='val_loss',
                patience=params.get('patience', 20),
                restore_best_weights=True,
                verbose=1
            )
        )
        
        # Reduce learning rate on plateau
        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            )
        )
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            batch_size=params.get('batch_size', 32),
            epochs=params.get('epochs', 100),
            validation_data=(X_val, y_val) if X_val is not None and y_val is not None else None,
            callbacks=callbacks,
            verbose=kwargs.get('verbose', 1)
        )
        
        # Evaluate the model
        train_pred = (self.model.predict(X_train) > 0.5).astype(int)
        train_metrics = self._calculate_metrics(y_train, train_pred, 'train')
        
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_pred = (self.model.predict(X_val) > 0.5).astype(int)
            val_metrics = self._calculate_metrics(y_val, val_pred, 'val')
        
        # Combine metrics
        metrics = {**train_metrics, **val_metrics}
        metrics['history'] = history.history
        
        return metrics
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, prefix: str = '') -> Dict:
        """Calculate evaluation metrics."""
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        prefix = f"{prefix}_" if prefix else ""
        
        metrics = {
            f"{prefix}accuracy": accuracy_score(y_true, y_pred),
            f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
            f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
            f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0)
        }
        
        return metrics
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the model on test data."""
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        if self.model_type == ModelType.XGBOOST:
            y_pred = self.model.predict(X_test)
            y_prob = self.model.predict_proba(X_test)[:, 1]
        else:  # LSTM
            y_prob = self.model.predict(X_test).flatten()
            y_pred = (y_prob > 0.5).astype(int)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, 'test')
        
        # Add additional metrics
        try:
            metrics['test_roc_auc'] = roc_auc_score(y_test, y_prob)
            metrics['test_log_loss'] = log_loss(y_test, y_prob)
        except Exception as e:
            logger.warning(f"Could not calculate ROC AUC or log loss: {e}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        if self.model_type == ModelType.XGBOOST:
            y_prob = self.model.predict_proba(X)[:, 1]
            y_pred = (y_prob > 0.5).astype(int)
        else:  # LSTM
            y_prob = self.model.predict(X).flatten()
            y_pred = (y_prob > 0.5).astype(int)
        
        return y_pred, y_prob
    
    def save_model(self, filepath: str):
        """Save the model to disk."""
        if self.model is None:
            raise ValueError("No model to save")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if self.model_type == ModelType.XGBOOST:
            # Save XGBoost model and metadata
            joblib.dump({
                'model': self.model,
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'model_type': 'xgboost',
                'scaler': self.scaler
            }, filepath)
        else:  # LSTM
            # Save Keras model and metadata separately
            self.model.save(filepath)
            metadata = {
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'model_type': 'lstm'
            }
            joblib.dump({
                'metadata': metadata,
                'scaler': self.scaler
            }, f"{filepath}.meta")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ModelTrainer':
        """Load a saved model from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Try to load as XGBoost first
        try:
            data = joblib.load(filepath)
            if 'model_type' in data and data['model_type'] == 'xgboost':
                trainer = cls(model_type='xgboost')
                trainer.model = data['model']
                trainer.feature_columns = data['feature_columns']
                trainer.target_column = data['target_column']
                trainer.scaler = data.get('scaler')
                return trainer
        except:
            pass
        
        # Try to load as LSTM
        try:
            # Load Keras model
            model = load_model(filepath)
            
            # Load metadata
            metadata = joblib.load(f"{filepath}.meta")
            
            trainer = cls(model_type='lstm')
            trainer.model = model
            trainer.feature_columns = metadata['metadata']['feature_columns']
            trainer.target_column = metadata['metadata']['target_column']
            trainer.scaler = metadata.get('scaler')
            return trainer
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the trained model."""
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        if self.model_type == ModelType.XGBOOST:
            if hasattr(self.model, 'feature_importances_'):
                return dict(zip(self.feature_columns, self.model.feature_importances_))
            else:
                # For XGBoost, we can also use get_score()
                try:
                    return self.model.get_booster().get_score(importance_type='weight')
                except:
                    pass
        
        # For LSTM or if feature importance is not available
        return {col: 0 for col in self.feature_columns}
