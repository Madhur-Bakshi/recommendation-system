# 🏗️ System Architecture - GNN Music Recommendation System

## Overview

This document explains the architecture and data flow of the GNN-based music recommendation system.

---

## 📊 System Components

```
┌─────────────────────────────────────────────────────────────┐
│                     USER INTERFACE (HTML/JS)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Song List   │  │ Interactions │  │Recommendations│     │
│  │  (Play/Like) │  │   (Stats)    │  │   (GNN-based) │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬────────┘     │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────┐
│                    FLASK API SERVER (app.py)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ GET /songs   │  │POST /interact│  │POST /recommend│     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬────────┘     │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────┐
│              GNN RECOMMENDATION ENGINE                       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │           GNNRecommendationEngine                     │  │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐     │  │
│  │  │Graph Builder│→│ GNN Model  │→│Recommender │     │  │
│  │  └────────────┘  └────────────┘  └────────────┘     │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ Interactions │  │ Graph Data   │  │ Model Weights│     │
│  │  DataFrame   │  │ (PyG Data)   │  │  (.pth file) │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔄 Data Flow

### 1. Initial Load

```
User Opens Browser
       ↓
GET /
       ↓
Load index.html
       ↓
GET /api/songs
       ↓
Display All Songs
```

### 2. User Interaction (Play/Like)

```
User Clicks Play/Like
       ↓
JavaScript Event Handler
       ↓
Update UI (Highlight/Animation)
       ↓
POST /api/interact
  {user_id, song, action}
       ↓
GNN Engine: update_with_new_interaction()
       ↓
Add to DataFrame
       ↓
Rebuild Graph
       ↓
Return Success
       ↓
Auto-trigger Recommendation Refresh
```

### 3. Get Recommendations

```
User Clicks Refresh (or Auto-trigger)
       ↓
POST /api/recommendations
  {user_id, watched[], liked[]}
       ↓
GNN Engine: get_recommendations()
       ↓
┌─────────────────────────┐
│ 1. Get User Embedding   │
│ 2. Get Video Embeddings │
│ 3. Calculate Scores     │
│ 4. Filter Watched       │
│ 5. Sort by Score        │
└─────────────────────────┘
       ↓
Return Top-K Recommendations
       ↓
Display in UI with Scores
```

---

## 🧠 GNN Model Architecture

### Layer Structure

```
Input: Node Indices [0, 1, 2, ..., N-1]
       ↓
┌─────────────────────────────────────┐
│  Embedding Layer                    │
│  Input: Node IDs                    │
│  Output: [N × 64] embeddings        │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  SAGEConv Layer 1                   │
│  Input: 64-dim                      │
│  Output: 128-dim                    │
│  Aggregation: Mean of neighbors     │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  Batch Normalization                │
│  ReLU Activation                    │
│  Dropout (p=0.3)                    │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  SAGEConv Layer 2                   │
│  Input: 128-dim                     │
│  Output: 128-dim                    │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  Batch Normalization                │
│  ReLU Activation                    │
│  Dropout (p=0.3)                    │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  SAGEConv Layer 3                   │
│  Input: 128-dim                     │
│  Output: 64-dim (final embeddings)  │
└─────────────────────────────────────┘
       ↓
Output: Node Embeddings [N × 64]
```

### Message Passing

```
For each node v:
  1. Collect embeddings from neighbors N(v)
  2. Aggregate: h_N = MEAN({h_u : u ∈ N(v)})
  3. Combine: h_v' = σ(W · CONCAT(h_v, h_N))
  4. Apply activation and normalization
```

---

## 📦 File Structure

```
graph-theory/
│
├── gnn_recommendation_system.py    # Core GNN model
│   ├── VideoRecommendationGNN      # PyTorch model
│   └── GNNRecommendationEngine     # Recommendation logic
│
├── app.py                          # Flask web server
│   ├── Routes: /, /api/songs, etc.
│   └── API endpoints
│
├── templates/
│   └── index.html                  # Frontend UI
│       ├── HTML structure
│       ├── CSS styling
│       └── JavaScript logic
│
├── requirements_gnn.txt            # Python dependencies
├── README_GNN.md                   # Full documentation
├── QUICKSTART.md                   # Quick start guide
├── ARCHITECTURE.md                 # This file
├── test_gnn_system.py              # Test suite
└── run_gnn_app.bat                 # Windows launcher
```

---

## 🔢 Data Structures

### 1. Interaction DataFrame

```python
┌──────────────┬──────────────┬─────────────┬───────┐
│   user_id    │   video_id   │ interaction │ count │
├──────────────┼──────────────┼─────────────┼───────┤
│ 'Dhananjay'  │ 'Dope Shop'  │  'liked'    │   3   │
│ 'Krishankant'│ 'Shape Of You'│ 'watched'  │   5   │
│     ...      │     ...      │    ...      │  ...  │
└──────────────┴──────────────┴─────────────┴───────┘
```

### 2. Graph Structure (PyTorch Geometric)

```python
Data(
    x=[N],              # Node indices
    edge_index=[2, E],  # Edge connectivity
    edge_weight=[E]     # Interaction counts
)

Example:
  Users: [0, 1, 2, 3, 4, 5]
  Videos: [6, 7, 8, 9, ..., 30]
  
  edge_index:
    [[0, 6],   # User 0 → Video 6
     [6, 0],   # Video 6 → User 0 (bidirectional)
     [0, 7],
     ...]
     
  edge_weight:
    [3, 3, 5, 5, ...]  # Interaction counts
```

### 3. Node Mappings

```python
user_to_idx = {
    'Dhananjay': 0,
    'Krishankant': 1,
    ...
}

video_to_idx = {
    'Dope Shop': 6,
    'Shape Of You': 7,
    ...
}
```

---

## ⚡ Performance Optimizations

### 1. Batch Processing
- All node embeddings computed in single forward pass
- Vectorized score calculations

### 2. Caching
- Pre-computed embeddings stored in memory
- Model weights saved to disk

### 3. Efficient Graph Updates
- Incremental edge additions
- No full retraining needed

### 4. Frontend Optimizations
- Debounced API calls
- Local state management
- Smooth CSS animations

---

## 🔐 Security Considerations

### Current Implementation
- Basic Flask server (development mode)
- No authentication
- CORS enabled for all origins

### Production Recommendations
1. Add user authentication (JWT tokens)
2. Rate limiting on API endpoints
3. Input validation and sanitization
4. HTTPS encryption
5. Restrict CORS to specific domains
6. Add CSRF protection

---

## 📈 Scalability

### Current Limitations
- In-memory graph storage
- Single-threaded Flask server
- No database persistence

### Scaling Strategies

#### For More Users:
1. Use Redis for session management
2. Implement user authentication
3. Add database (PostgreSQL/MongoDB)
4. Deploy with Gunicorn + Nginx

#### For More Songs:
1. Implement mini-batch training
2. Use graph sampling techniques
3. Add caching layer (Redis)
4. Consider distributed training

#### For More Traffic:
1. Load balancing (multiple Flask instances)
2. CDN for static assets
3. API rate limiting
4. Asynchronous task queue (Celery)

---

## 🧪 Testing Strategy

### Unit Tests
- GNN model forward pass
- Recommendation logic
- Graph building

### Integration Tests
- API endpoints
- End-to-end recommendation flow
- Database operations (if added)

### Performance Tests
- Inference latency
- Throughput under load
- Memory usage

---

## 🔮 Future Architecture

```
┌─────────────────────────────────────────────────┐
│              Load Balancer (Nginx)              │
└────────────────────┬────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   ┌────────┐  ┌────────┐  ┌────────┐
   │Flask #1│  │Flask #2│  │Flask #3│
   └────┬───┘  └────┬───┘  └────┬───┘
        │           │           │
        └───────────┼───────────┘
                    ▼
        ┌───────────────────────┐
        │   Redis Cache         │
        │   (Sessions/Embeddings)│
        └───────────┬───────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   ┌────────┐  ┌────────┐  ┌────────┐
   │Database│  │GNN Model│  │Task Queue│
   │(Postgres)│ │(GPU)   │  │(Celery) │
   └────────┘  └────────┘  └────────┘
```

---

## 📚 Key Algorithms

### 1. BPR Loss (Training)
```
L = -log(σ(score_pos - score_neg))

Where:
  score_pos = user_emb · positive_video_emb
  score_neg = user_emb · negative_video_emb
  σ = sigmoid function
```

### 2. Recommendation Score
```
score(u, v) = embedding_u · embedding_v

For all videos v not in watched(u):
  scores[v] = score(u, v)

Return top_k(scores)
```

### 3. Graph Aggregation (SAGEConv)
```
h_v^(l+1) = σ(W · CONCAT(h_v^(l), AGG({h_u^(l) : u ∈ N(v)})))

Where:
  AGG = mean aggregation
  W = learnable weight matrix
  σ = activation function
```

---

## 🎯 Design Decisions

### Why SAGEConv?
- Efficient for large graphs
- Inductive learning capability
- Good balance of performance and complexity

### Why Bipartite Graph?
- Natural representation of user-item interactions
- Enables collaborative filtering
- Captures network effects

### Why Flask?
- Lightweight and easy to deploy
- Good for prototyping
- Easy integration with Python ML libraries

### Why Real-Time Updates?
- Better user experience
- Captures fresh preferences
- Enables A/B testing

---

**This architecture provides a solid foundation for a production-ready recommendation system with room for growth and optimization.**
