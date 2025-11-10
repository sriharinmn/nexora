# app.py

import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.embedder import EmbeddingModel
from utils.data_loader import ProductDataLoader
from utils.similarity import SimilarityMatcher

# Page config
st.set_page_config(
    page_title="Vibe Matcher | AI Fashion Recommender",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #6b7280;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .product-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        color: #111 !important;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
    }
    .product-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 12px rgba(0,0,0,0.15);
    }
    .score-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    .excellent { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
    .good { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; }
    .fair { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); color: white; }
    .weak { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); color: #333; }
    .vibe-tag {
        display: inline-block;
        background: rgba(102, 126, 234, 0.1);
        color: #667eea;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        margin: 0.2rem;
        font-size: 0.85rem;
    }
    .stTextInput input {
        border-radius: 10px;
        border: 2px solid #e5e7eb;
        padding: 0.75rem;
        font-size: 1rem;
    }
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'embedder' not in st.session_state:
    st.session_state.embedder = None
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None
if 'matcher' not in st.session_state:
    st.session_state.matcher = None
if 'query_history' not in st.session_state:
    st.session_state.query_history = []

@st.cache_resource
def load_models_and_data():
    """Load embedding model and product data (cached)"""
    # Load data
    data_loader = ProductDataLoader("data/products.json")
    data_loader.load_products()
    
    # Initialize embedder
    embedder = EmbeddingModel(model_name='all-MiniLM-L6-v2')
    
    # Generate product embeddings
    product_texts = data_loader.prepare_text_for_embedding()
    product_embeddings = embedder.embed(product_texts)
    data_loader.set_embeddings(product_embeddings)
    
    # Initialize matcher
    matcher = SimilarityMatcher(product_embeddings)
    
    return embedder, data_loader, matcher

def get_quality_class(score):
    """Get CSS class for score badge"""
    if score >= 0.7:
        return "excellent"
    elif score >= 0.5:
        return "good"
    elif score >= 0.3:
        return "fair"
    else:
        return "weak"

def main():
    # Header
    st.markdown('<div class="main-header">✨ Vibe Matcher</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Fashion Recommendations | Find Your Perfect Style Match</div>', unsafe_allow_html=True)
    
    # Load models
    with st.spinner("🔮 Loading AI models and product catalog..."):
        embedder, data_loader, matcher = load_models_and_data()
    
    st.session_state.embedder = embedder
    st.session_state.data_loader = data_loader
    st.session_state.matcher = matcher
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        top_k = st.slider("Number of recommendations", min_value=1, max_value=5, value=3)
        threshold = st.slider("Minimum match score", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        
        st.markdown("---")
        st.markdown("### 💡 Example Vibes")
        examples = [
            "energetic urban chic",
            "cozy weekend comfort",
            "romantic evening elegance",
            "bold rebellious style",
            "minimal professional look",
            "beachy vacation mode"
        ]
        for example in examples:
            if st.button(example, key=f"ex_{example}"):
                st.session_state.example_query = example
        
        st.markdown("---")
        st.markdown("### 📊 Catalog Stats")
        st.metric("Total Products", len(data_loader.df))
        st.metric("Categories", data_loader.df['category'].nunique())
    
    # Main content
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        # Query input
        query = st.text_input(
            "🔍 Describe your vibe:",
            value=st.session_state.get('example_query', ''),
            placeholder="e.g., 'cozy bohemian for a music festival' or 'sleek urban professional'",
            key="vibe_query"
        )
        
        search_button = st.button("🎯 Find My Matches", use_container_width=True)
    
    if search_button and query:
        # Track timing
        start_time = time.time()
        
        with st.spinner("🔮 Analyzing your vibe..."):
            # Generate query embedding
            query_embedding = embedder.embed(query)
            
            # Find matches
            matches = matcher.find_top_matches(
                query_embedding, 
                top_k=top_k,
                threshold=threshold
            )
            
            latency = time.time() - start_time
        
        # Store in history
        st.session_state.query_history.append({
            'query': query,
            'matches': len(matches),
            'latency': latency,
            'avg_score': matcher.get_match_statistics(matches)['avg_score'] if matches else 0
        })
        
        # Display results
        if matches:
            st.markdown("---")
            st.markdown(f"### 🎉 Found {len(matches)} Perfect Matches!")
            st.caption(f"⚡ Search completed in {latency:.3f}s")
            
            # Display matches
            for rank, (idx, score) in enumerate(matches, 1):
                product = data_loader.df.iloc[idx]
                quality_class = get_quality_class(score)
                quality_label = matcher.compute_match_quality(score)
                
                with st.container():
                    st.markdown(f"""
                    <div class="product-card">
                        <h3>#{rank} {product['name']}</h3>
                        <p><strong>Category:</strong> {product['category']} | <strong>Price:</strong> ₹{product['price']:.2f}</p>
                        <p>{product['description']}</p>
                        <div>
                            {''.join([f'<span class="vibe-tag">{vibe}</span>' for vibe in product['vibes']])}
                        </div>
                        <span class="score-badge {quality_class}">
                            {quality_label} • {score:.2%} Match
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Match statistics
            stats = matcher.get_match_statistics(matches)
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Matches Found", stats['count'])
            col2.metric("Avg Score", f"{stats['avg_score']:.2%}")
            col3.metric("Best Match", f"{stats['max_score']:.2%}")
            col4.metric("Search Time", f"{latency:.3f}s")
            
        else:
            st.warning("😔 No matches found above the threshold. Try lowering the minimum score or using different keywords!")
    
    # Query history visualization
    if st.session_state.query_history:
        st.markdown("---")
        st.markdown("### 📈 Search Performance Analytics")
        
        df_history = pd.DataFrame(st.session_state.query_history)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Latency chart
            fig_latency = go.Figure()
            fig_latency.add_trace(go.Scatter(
                y=df_history['latency'],
                mode='lines+markers',
                name='Latency',
                line=dict(color='#667eea', width=3),
                marker=dict(size=8)
            ))
            fig_latency.update_layout(
                title="Query Latency Over Time",
                yaxis_title="Time (seconds)",
                xaxis_title="Query Number",
                template="plotly_white",
                height=300
            )
            st.plotly_chart(fig_latency, use_container_width=True)
        
        with col2:
            # Match quality chart
            fig_quality = go.Figure()
            fig_quality.add_trace(go.Bar(
                x=df_history['query'].str[:20] + '...',
                y=df_history['avg_score'],
                marker=dict(
                    color=df_history['avg_score'],
                    colorscale='Viridis',
                    showscale=True
                )
            ))
            fig_quality.update_layout(
                title="Average Match Scores",
                yaxis_title="Score",
                xaxis_title="Query",
                template="plotly_white",
                height=300
            )
            st.plotly_chart(fig_quality, use_container_width=True)
        
        # Summary metrics
        st.markdown("#### 📊 Overall Statistics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Queries", len(df_history))
        col2.metric("Avg Latency", f"{df_history['latency'].mean():.3f}s")
        col3.metric("Avg Match Score", f"{df_history['avg_score'].mean():.2%}")

if __name__ == "__main__":
    main()