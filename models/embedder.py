# models/embedder.py

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import os

class EmbeddingModel:
    """
    Wrapper for sentence-transformer embedding model.
    Using 'all-MiniLM-L6-v2' - lightweight, fast, and effective for semantic similarity.
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model to use
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print(f"✓ Model loaded successfully!")
        
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for input text(s).
        
        Args:
            texts: Single text string or list of text strings
            
        Returns:
            Numpy array of embeddings (shape: [n_texts, embedding_dim])
        """
        if isinstance(texts, str):
            texts = [texts]
            
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Return the dimension of embeddings produced by this model."""
        return self.model.get_sentence_embedding_dimension()
    
    def __repr__(self) -> str:
        return f"EmbeddingModel(model='{self.model_name}', dim={self.get_embedding_dim()})"