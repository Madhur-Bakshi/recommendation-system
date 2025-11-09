# GNN-Based Real-Time Video Recommendation System

A sophisticated recommendation system powered by Graph Neural Networks (GNN) that provides real-time, personalized song recommendations based on user interactions.

## 🌟 Features

### Backend (GNN Model)
- **Graph Neural Network Architecture**: Uses PyTorch Geometric with SAGEConv layers
- **Weighted Edges**: Incorporates interaction counts for better recommendations
- **Real-Time Learning**: Updates model with new user interactions
- **Contrastive Learning**: Uses BPR (Bayesian Personalized Ranking) loss
- **Embedding-Based Recommendations**: Learns latent representations of users and songs

### Frontend (Interactive UI)
- **Play Simulation**: Click "Play" to highlight songs (simulates playing)
- **Like System**: Click heart button to like/unlike songs
- **Real-Time Stats**: Track played, liked, and unique songs
- **Dynamic Recommendations**: Get personalized suggestions based on your activity
- **Beautiful UI**: Modern, responsive design with smooth animations
- **Random Username Generation**: Each session gets a unique username
- **Session Tracking**: All interactions logged for future training

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## 🚀 Installation

### Step 1: Install Dependencies

```bash
pip install -r requirements_gnn.txt
```

**Note**: Installing PyTorch Geometric might require additional steps depending on your system. Visit [PyTorch Geometric Installation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for detailed instructions.

For most systems, you can use:
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install pyg-lib torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

### Step 2: Train the GNN Model (Optional)

The model will automatically train on first run, but you can pre-train it:

```bash
python gnn_recommendation_system.py
```

This will:
- Initialize the GNN with your dataset
- Train for 100 epochs
- Save the model as `gnn_model.pth`
- Display sample recommendations

## 🎮 Usage

### Start the Application

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Using the Interface

1. **Enter Your Username**: Type your name in the username field (default: "Guest")

2. **Play Songs**: 
   - Click the "▶️ Play" button on any song
   - The song will be highlighted with a purple gradient
   - It will automatically stop after 3 seconds (simulated playback)

3. **Like Songs**:
   - Click the "🤍 Like" button to like a song
   - The button changes to "❤️ Like" when liked
   - Click again to unlike

4. **Get Recommendations**:
   - Recommendations update automatically after playing or liking songs
   - Click "🔄 Refresh Recommendations" to manually update
   - Recommendations are ranked by GNN-computed scores

5. **View Statistics**:
   - Track your session activity in real-time
   - See total songs played, liked, and unique interactions

## 🧠 How the GNN Works

### Architecture

```
Input Layer (Node Embeddings)
    ↓
SAGEConv Layer 1 (64 → 128)
    ↓
Batch Normalization + ReLU + Dropout
    ↓
SAGEConv Layer 2 (128 → 128)
    ↓
Batch Normalization + ReLU + Dropout
    ↓
SAGEConv Layer 3 (128 → 64)
    ↓
Output (Node Embeddings)
```

### Recommendation Process

1. **Graph Construction**:
   - Users and songs are nodes in a bipartite graph
   - Edges represent interactions (watched/liked)
   - Edge weights = interaction counts

2. **Embedding Learning**:
   - GNN learns latent representations for users and songs
   - Similar users/songs have similar embeddings
   - Captures complex interaction patterns

3. **Score Calculation**:
   - For each user-song pair: `score = user_embedding · song_embedding`
   - Higher scores indicate better matches
   - Filters out already-interacted songs

4. **Real-Time Updates**:
   - New interactions are added to the graph
   - Model can be fine-tuned with new data
   - Recommendations adapt to user preferences

## 📊 Dataset

The system includes an extended dataset with:
- **6 Users**: Dhananjay, Krishankant, Kalpit, Varun, Madhur, Deepanshu
- **25+ Songs**: Mix of Indian and international hits
- **50+ Interactions**: Varied engagement patterns

### Sample Data Structure

```python
('Dhananjay', 'Dope Shop', 'liked', 3)
('Krishankant', 'Shape Of You', 'liked', 4)
('Kalpit', 'Blue Eyes', 'liked', 5)
```

Format: `(user_id, video_id, interaction_type, count)`

## 🔧 API Endpoints

### GET `/api/songs`
Returns all available songs.

**Response**:
```json
{
  "songs": ["Dope Shop", "Shape Of You", ...]
}
```

### POST `/api/recommendations`
Get personalized recommendations.

**Request**:
```json
{
  "user_id": "Dhananjay",
  "watched": ["Dope Shop", "Peaches"],
  "liked": ["Shape Of You"]
}
```

**Response**:
```json
{
  "recommendations": [
    {"video": "Blinding Lights", "score": 0.8542},
    {"video": "Perfect", "score": 0.7891}
  ],
  "user_id": "Dhananjay"
}
```

### POST `/api/interact`
Record a new interaction.

**Request**:
```json
{
  "user_id": "Dhananjay",
  "song": "Despacito",
  "action": "play"  // or "like"
}
```

**Response**:
```json
{
  "success": true,
  "message": "Played Despacito"
}
```

## 🎯 Key Advantages

### Over Traditional Methods

1. **Deep Learning**: Captures non-linear patterns
2. **Graph Structure**: Leverages network effects
3. **Scalability**: Efficient for large graphs
4. **Cold Start**: Handles new users via average embeddings
5. **Real-Time**: Fast inference for instant recommendations

### Technical Benefits

- **Message Passing**: Aggregates information from neighbors
- **Inductive Learning**: Generalizes to unseen nodes
- **Weighted Edges**: Considers interaction intensity
- **Multi-Layer**: Captures higher-order relationships

## 🔮 Future Enhancements

1. **Temporal Dynamics**: Add time-decay for recent interactions
2. **Content Features**: Incorporate song metadata (genre, artist, etc.)
3. **Attention Mechanisms**: Use GAT (Graph Attention Networks)
4. **Multi-Task Learning**: Predict both ratings and preferences
5. **Explainability**: Visualize why songs are recommended
6. **A/B Testing**: Compare GNN vs traditional methods
7. **Production Deployment**: Add caching, load balancing, etc.

## 🐛 Troubleshooting

### PyTorch Geometric Installation Issues

If you encounter errors installing PyTorch Geometric:

1. Install PyTorch first:
   ```bash
   pip install torch torchvision torchaudio
   ```

2. Install PyG dependencies:
   ```bash
   pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
   ```

3. Install PyTorch Geometric:
   ```bash
   pip install torch-geometric
   ```

### Model Training Slow

- Reduce `epochs` in `train_model()` (default: 100)
- Decrease `embedding_dim` and `hidden_dim` in model initialization
- Use GPU if available (modify code to use CUDA)

### Recommendations Not Updating

- Ensure you're clicking "Refresh Recommendations" after interactions
- Check browser console for errors
- Verify Flask server is running

## 📝 Interaction Logging

The system automatically logs all user interactions for future model training:

### Log Files

1. **`interaction_logs.txt`** - Dataset-compatible format
   ```python
   ('HappyPanda123', 'Dope Shop', 'liked', 1),  # Logged at 2025-11-09 20:45:32
   ('CoolTiger456', 'Shape Of You', 'watched', 1),  # Logged at 2025-11-09 20:46:15
   ```

2. **`session_logs.json`** - Session summaries with metadata
   ```json
   {
     "user_id": "HappyPanda123",
     "timestamp": "2025-11-09T20:45:30",
     "watched": ["Song1", "Song2"],
     "liked": ["Song3"],
     "total_interactions": 3,
     "duration_seconds": 180
   }
   ```

### Retraining with Logged Data

```bash
python retrain_model.py
```

This will:
- Load original dataset
- Load logged interactions
- Combine and aggregate data
- Train new model
- Save as `gnn_model_retrained_[timestamp].pth`

For detailed logging documentation, see **[LOGGING_GUIDE.md](LOGGING_GUIDE.md)**

## 📚 References

- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)
- [Graph Neural Networks for Recommender Systems](https://arxiv.org/abs/2011.02260)
- [Neural Graph Collaborative Filtering](https://arxiv.org/abs/1905.08108)

## 📝 License

This project is for educational purposes. Feel free to modify and extend!

## 👥 Contributors

- Initial implementation: Graph Theory Project
- Dataset: Extended from original user interactions

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Add more sophisticated GNN architectures (GAT, GIN, etc.)
- Implement batch training for larger datasets
- Add visualization of graph structure
- Create mobile-responsive design
- Add user authentication

---

**Enjoy discovering new music with AI! 🎵✨**
