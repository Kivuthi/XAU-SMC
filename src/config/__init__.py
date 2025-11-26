"""Configuration module for the trading bot."""
import os
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import logging

class Config:
    """Configuration manager for the trading bot."""
    
    _instance = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        if not self._config:
            self._load_config(config_path)
    
    def _load_config(self, config_path: Optional[str] = None):
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to the configuration file. If None, looks for config.yaml in the config directory.
        """
        if config_path is None:
            # Default to config.yaml in the same directory
            config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
        
        try:
            with open(config_path, 'r') as f:
                self._config = yaml.safe_load(f)
            
            # Set up logging
            self._setup_logging()
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found at {config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing configuration file: {e}")
    
    def _setup_logging(self):
        """Configure logging based on the config."""
        log_config = self._config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO').upper())
        log_file = log_config.get('file')
        
        # Create log directory if it doesn't exist
        if log_file:
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[]
        )
        
        # Add file handler if log file is specified
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(log_level)
            file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(file_formatter)
            logging.getLogger().addHandler(file_handler)
        
        # Add console handler if enabled
        if log_config.get('console', True):
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_formatter = logging.Formatter('%(levelname)s: %(message)s')
            console_handler.setFormatter(console_formatter)
            logging.getLogger().addHandler(console_handler)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by dot notation.
        
        Args:
            key: Dot-notation key (e.g., 'data.source')
            default: Default value if key is not found
            
        Returns:
            The configuration value or default if not found
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def update(self, key: str, value: Any):
        """Update a configuration value.
        
        Args:
            key: Dot-notation key (e.g., 'data.source')
            value: New value to set
        """
        keys = key.split('.')
        config = self._config
        
        # Navigate to the parent of the last key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
        
        # If we updated logging config, re-setup logging
        if key.startswith('logging'):
            self._setup_logging()

# Create a singleton instance
config = Config()

def get_config() -> Config:
    """Get the configuration instance."""
    return config