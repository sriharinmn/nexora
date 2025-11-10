# utils/similarity.py

import numpy as np
from typing import List, Tuple, Dict
from sklearn.metrics.pairwise import cosine_similarity

class SimilarityMatcher:
    """
    Computes cosine similarity between query and product embeddings.
    """
    
    def __init__(self, product_embeddings: np.ndarray):
        """
        Initialize with pre-computed product embeddings.
        
        Args:
            product_embeddings: Numpy array of shape [n_products, embedding_dim]
        """
        self.product_embeddings = product_embeddings
        self.n_products = len(product_embeddings)
        
    def find_top_matches(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 3,
        threshold: float = 0.0
    ) -> List[Tuple[int, float]]:
        """
        Find top-K most similar products to the query.
        
        Args:
            query_embedding: Embedding of the query (shape: [1, embedding_dim] or [embedding_dim])
            top_k: Number of top matches to return
            threshold: Minimum similarity score threshold (0.0 to 1.0)
            
        Returns:
            List of tuples (product_index, similarity_score) sorted by score descending
        """
        # Ensure query embedding has correct shape
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Compute cosine similarity with all products
        similarities = cosine_similarity(query_embedding, self.product_embeddings)[0]
        
        # Get indices sorted by similarity (descending)
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Filter by threshold and get top-k
        matches = []
        for idx in sorted_indices:
            score = float(similarities[idx])
            if score >= threshold:
                matches.append((int(idx), score))
                if len(matches) >= top_k:
                    break
        
        return matches
    
    def compute_match_quality(self, similarity_score: float) -> str:
        """
        Categorize match quality based on similarity score.
        
        Args:
            similarity_score: Cosine similarity score (0.0 to 1.0)
            
        Returns:
            Quality label: 'Excellent', 'Good', 'Fair', or 'Weak'
        """
        if similarity_score >= 0.7:
            return "Excellent Match"
        elif similarity_score >= 0.5:
            return "Good Match"
        elif similarity_score >= 0.3:
            return "Fair Match"
        else:
            return "Weak Match"
    
    def get_match_statistics(self, matches: List[Tuple[int, float]]) -> Dict:
        """
        Compute statistics for a set of matches.
        
        Args:
            matches: List of (index, score) tuples
            
        Returns:
            Dictionary with match statistics
        """
        if not matches:
            return {
                "count": 0,
                "avg_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0
            }
        
        scores = [score for _, score in matches]
        return {
            "count": len(matches),
            "avg_score": float(np.mean(scores)),
            "max_score": float(np.max(scores)),
            "min_score": float(np.min(scores))
        }