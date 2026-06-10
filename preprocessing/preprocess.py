import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Data preprocessing pipeline for dataset cleaning and transformation."""
    
    def __init__(self, filepath):
        """Initialize preprocessor with dataset path."""
        self.filepath = filepath
        self.df = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load dataset from file."""
        try:
            self.df = pd.read_csv(self.filepath)
            logger.info(f"Dataset loaded successfully. Shape: {self.df.shape}")
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def handle_missing_values(self, strategy='mean'):
        """Handle missing values in dataset.
        
        Args:
            strategy (str): 'mean', 'median', or 'drop'
        """
        logger.info(f"Handling missing values using {strategy} strategy")
        
        if strategy == 'mean':
            self.df.fillna(self.df.mean(), inplace=True)
        elif strategy == 'median':
            self.df.fillna(self.df.median(), inplace=True)
        elif strategy == 'drop':
            self.df.dropna(inplace=True)
        
        logger.info(f"Missing values handled. Remaining NaNs: {self.df.isnull().sum().sum()}")
    
    def remove_duplicates(self):
        """Remove duplicate rows."""
        initial_shape = self.df.shape[0]
        self.df.drop_duplicates(inplace=True)
        removed = initial_shape - self.df.shape[0]
        logger.info(f"Removed {removed} duplicate rows")
    
    def encode_categorical(self, columns=None):
        """Encode categorical variables.
        
        Args:
            columns (list): List of column names to encode. If None, encode all object columns.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['object']).columns
        
        le = LabelEncoder()
        for col in columns:
            if col in self.df.columns:
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                logger.info(f"Encoded column: {col}")
    
    def scale_features(self, columns=None):
        """Scale numerical features using StandardScaler.
        
        Args:
            columns (list): List of column names to scale. If None, scale all numeric columns.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        self.df[columns] = self.scaler.fit_transform(self.df[columns])
        logger.info(f"Scaled {len(columns)} features")
    
    def remove_outliers(self, columns=None, threshold=3):
        """Remove outliers using z-score method.
        
        Args:
            columns (list): List of column names. If None, process all numeric columns.
            threshold (float): Z-score threshold (default: 3)
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        initial_shape = self.df.shape[0]
        z_scores = np.abs((self.df[columns] - self.df[columns].mean()) / self.df[columns].std())
        self.df = self.df[(z_scores < threshold).all(axis=1)]
        removed = initial_shape - self.df.shape[0]
        logger.info(f"Removed {removed} outlier rows")
    
    def get_statistics(self):
        """Get basic statistics of the dataset."""
        return {
            'shape': self.df.shape,
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'statistics': self.df.describe().to_dict()
        }
    
    def save_processed_data(self, output_filepath):
        """Save processed dataset to file."""
        try:
            self.df.to_csv(output_filepath, index=False)
            logger.info(f"Processed data saved to {output_filepath}")
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            raise


def main():
    """Main preprocessing pipeline."""
    # Initialize preprocessor
    preprocessor = DataPreprocessor('data/raw_dataset.csv')
    
    # Load data
    preprocessor.load_data()
    
    # Preprocessing steps
    preprocessor.handle_missing_values(strategy='mean')
    preprocessor.remove_duplicates()
    preprocessor.encode_categorical()
    preprocessor.remove_outliers()
    preprocessor.scale_features()
    
    # Get statistics
    stats = preprocessor.get_statistics()
    logger.info(f"Final dataset shape: {stats['shape']}")
    
    # Save processed data
    preprocessor.save_processed_data('data/processed_dataset.csv')


if __name__ == '__main__':
    main()
