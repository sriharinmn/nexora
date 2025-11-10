# utils/data_loader.py

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List
import numpy as np

class ProductDataLoader:
    """
    Handles loading and preprocessing of product data.
    """
    
    def __init__(self, data_path: str = "data/products.json"):
        """
        Initialize data loader.
        
        Args:
            data_path: Path to JSON file containing product data
        """
        self.data_path = Path(data_path)
        self.df = None
        self.embeddings = None
        
    def load_products(self) -> pd.DataFrame:
        """
        Load products from JSON file into a pandas DataFrame.
        
        Returns:
            DataFrame containing product information
        """
        with open(self.data_path, 'r', encoding='utf-8') as f:
            products = json.load(f)
        
        self.df = pd.DataFrame(products)
        print(f"✓ Loaded {len(self.df)} products from {self.data_path}")
        return self.df
    
    def prepare_text_for_embedding(self) -> List[str]:
        """
        Prepare product text for embedding by combining relevant fields.
        
        Returns:
            List of text strings ready for embedding
        """
        if self.df is None:
            raise ValueError("Products not loaded. Call load_products() first.")
        
        # Combine name, description, and vibes for rich semantic representation
        texts = []
        for _, row in self.df.iterrows():
            vibes_text = ", ".join(row['vibes'])
            combined_text = f"{row['name']}. {row['description']} Vibes: {vibes_text}"
            texts.append(combined_text)
        
        return texts
    
    def set_embeddings(self, embeddings: np.ndarray):
        """
        Store computed embeddings with the dataframe.
        
        Args:
            embeddings: Numpy array of product embeddings
        """
        if len(embeddings) != len(self.df):
            raise ValueError(f"Embeddings length ({len(embeddings)}) doesn't match products ({len(self.df)})")
        
        self.embeddings = embeddings
        print(f"✓ Stored embeddings with shape {embeddings.shape}")
    
    def get_product_by_id(self, product_id: int) -> Dict:
        """
        Retrieve a single product by ID.
        
        Args:
            product_id: Product ID to retrieve
            
        Returns:
            Dictionary containing product information
        """
        product = self.df[self.df['id'] == product_id]
        if len(product) == 0:
            return None
        return product.iloc[0].to_dict()
    
    def get_all_products(self) -> List[Dict]:
        """
        Get all products as a list of dictionaries.
        
        Returns:
            List of product dictionaries
        """
        return self.df.to_dict('records')