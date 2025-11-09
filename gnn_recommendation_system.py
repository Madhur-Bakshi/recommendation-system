import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.data import Data
import numpy as np
import pandas as pd
from collections import defaultdict
import pickle
import json

class VideoRecommendationGNN(nn.Module):
    """
    Graph Neural Network for video recommendation.
    Uses Graph Convolutional layers to learn user and video embeddings.
    """
    def __init__(self, num_nodes, embedding_dim=64, hidden_dim=128):
        super(VideoRecommendationGNN, self).__init__()
        
        # Initial embedding layer
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        
        # Graph convolutional layers - using GCNConv which supports edge weights
        self.conv1 = GCNConv(embedding_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, embedding_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward pass through the GNN.
        
        Args:
            x: Node indices or features
            edge_index: Graph connectivity
            edge_weight: Edge weights (interaction counts)
        """
        # Get initial embeddings if x is indices
        if x.dtype == torch.long:
            x = self.embedding(x)
        
        # First GCN layer with edge weights
        x = self.conv1(x, edge_index, edge_weight)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Second GCN layer with edge weights
        x = self.conv2(x, edge_index, edge_weight)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Third GCN layer with edge weights
        x = self.conv3(x, edge_index, edge_weight)
        
        return x
    
    def predict_score(self, user_embedding, video_embedding):
        """
        Predict interaction score between user and video.
        """
        return torch.sigmoid(torch.sum(user_embedding * video_embedding, dim=-1))


class GNNRecommendationEngine:
    """
    Complete recommendation engine using GNN.
    """
    def __init__(self, interactions_data, embedding_dim=64, hidden_dim=128):
        self.df = pd.DataFrame(interactions_data, 
                              columns=['user_id', 'video_id', 'interaction', 'count'])
        
        # Create mappings
        self.users = sorted(self.df['user_id'].unique().tolist())
        self.videos = sorted(self.df['video_id'].unique().tolist())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(self.users)}
        self.video_to_idx = {video: idx + len(self.users) 
                            for idx, video in enumerate(self.videos)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_video = {idx: video for video, idx in self.video_to_idx.items()}
        
        # Total nodes
        self.num_nodes = len(self.users) + len(self.videos)
        
        # Build graph
        self.graph_data = self._build_graph()
        
        # Initialize model
        self.model = VideoRecommendationGNN(
            num_nodes=self.num_nodes,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        
        # Training history
        self.training_history = []
        
    def _build_graph(self):
        """
        Build PyTorch Geometric graph from interaction data.
        """
        edge_list = []
        edge_weights = []
        
        for _, row in self.df.iterrows():
            user_idx = self.user_to_idx[row['user_id']]
            video_idx = self.video_to_idx[row['video_id']]
            weight = row['count']
            
            # Add bidirectional edges
            edge_list.append([user_idx, video_idx])
            edge_list.append([video_idx, user_idx])
            edge_weights.extend([weight, weight])
        
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
        
        # Node indices
        x = torch.arange(self.num_nodes, dtype=torch.long)
        
        return Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
    
    def train_model(self, epochs=100, verbose=True):
        """
        Train the GNN model.
        """
        self.model.train()
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            # Forward pass
            embeddings = self.model(
                self.graph_data.x,
                self.graph_data.edge_index,
                self.graph_data.edge_weight
            )
            
            # Calculate loss on existing edges
            loss = self._calculate_loss(embeddings)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            self.training_history.append(loss.item())
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")
        
        print("Training completed!")
    
    def _calculate_loss(self, embeddings):
        """
        Calculate contrastive loss for link prediction.
        """
        total_loss = 0
        num_samples = 0
        
        # Positive samples (existing edges)
        for _, row in self.df.iterrows():
            user_idx = self.user_to_idx[row['user_id']]
            video_idx = self.video_to_idx[row['video_id']]
            
            user_emb = embeddings[user_idx]
            video_emb = embeddings[video_idx]
            
            # Positive score
            pos_score = torch.sum(user_emb * video_emb)
            
            # Negative sampling
            neg_video_idx = np.random.choice(
                list(self.video_to_idx.values())
            )
            neg_video_emb = embeddings[neg_video_idx]
            neg_score = torch.sum(user_emb * neg_video_emb)
            
            # BPR loss
            loss = -F.logsigmoid(pos_score - neg_score)
            total_loss += loss
            num_samples += 1
        
        return total_loss / num_samples
    
    def get_recommendations(self, user_id, watched_videos=None, top_k=5):
        """
        Get real-time recommendations for a user.
        
        Args:
            user_id: User identifier
            watched_videos: List of videos already watched in current session
            top_k: Number of recommendations to return
        """
        self.model.eval()
        
        with torch.no_grad():
            # Get embeddings
            embeddings = self.model(
                self.graph_data.x,
                self.graph_data.edge_index,
                self.graph_data.edge_weight
            )
            
            # Get user embedding
            if user_id not in self.user_to_idx:
                # New user - use average embedding
                user_indices = [self.user_to_idx[u] for u in self.users]
                user_emb = embeddings[user_indices].mean(dim=0)
            else:
                user_idx = self.user_to_idx[user_id]
                user_emb = embeddings[user_idx]
            
            # Get all video embeddings
            video_indices = list(self.video_to_idx.values())
            video_embs = embeddings[video_indices]
            
            # Calculate scores
            scores = torch.matmul(video_embs, user_emb)
            
            # Get videos already watched
            if watched_videos is None:
                watched_videos = set()
                if user_id in self.user_to_idx:
                    user_data = self.df[self.df['user_id'] == user_id]
                    watched_videos = set(user_data['video_id'].tolist())
            else:
                watched_videos = set(watched_videos)
            
            # Filter and rank
            recommendations = []
            for idx, score in zip(video_indices, scores):
                # Handle both tensor and int indices
                idx_val = idx.item() if torch.is_tensor(idx) else idx
                video = self.idx_to_video[idx_val]
                if video not in watched_videos:
                    recommendations.append({
                        'video': video,
                        'score': score.item()
                    })
            
            # Sort by score
            recommendations.sort(key=lambda x: x['score'], reverse=True)
            
            return recommendations[:top_k]
    
    def update_with_new_interaction(self, user_id, video_id, interaction_type, count=1):
        """
        Update model with new interaction (for real-time learning).
        """
        # Add to dataframe
        new_row = pd.DataFrame([{
            'user_id': user_id,
            'video_id': video_id,
            'interaction': interaction_type,
            'count': count
        }])
        
        self.df = pd.concat([self.df, new_row], ignore_index=True)
        
        # Rebuild graph
        self.graph_data = self._build_graph()
    
    def save_model(self, filepath='gnn_model.pth'):
        """
        Save trained model.
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'user_to_idx': self.user_to_idx,
            'video_to_idx': self.video_to_idx,
            'idx_to_user': self.idx_to_user,
            'idx_to_video': self.idx_to_video,
            'training_history': self.training_history
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='gnn_model.pth'):
        """
        Load trained model.
        """
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.user_to_idx = checkpoint['user_to_idx']
        self.video_to_idx = checkpoint['video_to_idx']
        self.idx_to_user = checkpoint['idx_to_user']
        self.idx_to_video = checkpoint['idx_to_video']
        self.training_history = checkpoint['training_history']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Extended dataset with more interactions
    interactions = [
        # Original interactions
        ('Dhananjay', 'Dope Shop', 'liked', 3),
        ('Dhananjay', 'Angrezi Beat', 'watched', 5),
        ('Dhananjay', 'Breakup Party', 'liked', 2),
        ('Dhananjay', 'Mere Mehboob Qayamat Hogi', 'watched', 4),
        ('Dhananjay', 'Sun Rha Hai Na', 'liked', 3),
        ('Dhananjay', 'Chahu Mai Ya Na', 'watched', 3),
        ('Dhananjay', 'Gata Only', 'liked', 1),
        ('Dhananjay', 'Shape Of You', 'watched', 6),
        ('Dhananjay', 'Peaches', 'liked', 4),
        ('Dhananjay', 'Sapphire', 'watched', 2),
        
        ('Krishankant', 'Shape Of You', 'liked', 4),
        ('Krishankant', 'Despacito', 'watched', 5),
        ('Krishankant', 'Perfect', 'liked', 3),
        ('Krishankant', 'Senorita', 'watched', 2),
        ('Krishankant', 'Peaches', 'liked', 2),
        ('Krishankant', 'Blinding Lights', 'watched', 3),
        
        ('Kalpit', 'Dope Shop', 'watched', 3),
        ('Kalpit', 'Angrezi Beat', 'liked', 2),
        ('Kalpit', 'Breakup Party', 'watched', 4),
        ('Kalpit', 'Blue Eyes', 'liked', 5),
        ('Kalpit', 'Brown Rang', 'watched', 3),
        ('Kalpit', 'Love Dose', 'liked', 4),
        
        ('Varun', 'Mere Mehboob Qayamat Hogi', 'watched', 2),
        ('Varun', 'Sun Rha Hai Na', 'liked', 3),
        ('Varun', 'Tera Ban Jaunga', 'watched', 5),
        ('Varun', 'Chahu Mai Ya Na', 'liked', 4),
        ('Varun', 'Tum Hi Ho', 'watched', 6),
        ('Varun', 'Shayad', 'liked', 2),
        
        ('Madhur', 'Shape Of You', 'watched', 4),
        ('Madhur', 'Angrezi Beat', 'liked', 3),
        ('Madhur', 'Peaches', 'watched', 2),
        ('Madhur', 'Despacito', 'liked', 3),
        ('Madhur', 'Blue Eyes', 'watched', 3),
        ('Madhur', 'Gata Only', 'liked', 2),
        
        ('Deepanshu', 'Dope Shop', 'liked', 3),
        ('Deepanshu', 'Peaches', 'watched', 4),
        ('Deepanshu', 'Perfect', 'liked', 2),
        ('Deepanshu', 'Tum Hi Ho', 'watched', 3),
        ('Deepanshu', 'Blue Eyes', 'liked', 4),
        ('Deepanshu', 'Breakup Party', 'watched', 2),
        
        # Additional demo data
        ('Dhananjay', 'Blinding Lights', 'watched', 2),
        ('Krishankant', 'Gata Only', 'watched', 3),
        ('Kalpit', 'Shape Of You', 'liked', 4),
        ('Varun', 'Peaches', 'watched', 3),
        ('Madhur', 'Breakup Party', 'liked', 2),
        ('Deepanshu', 'Angrezi Beat', 'watched', 3),
        
        ('Dhananjay', 'Perfect', 'liked', 2),
        ('Krishankant', 'Breakup Party', 'watched', 4),
        ('Kalpit', 'Peaches', 'liked', 3),
        ('Varun', 'Blue Eyes', 'watched', 2),
        ('Madhur', 'Tum Hi Ho', 'liked', 4),
        ('Deepanshu', 'Shape Of You', 'watched', 5),
    ]
    
    # Initialize and train model
    print("Initializing GNN Recommendation Engine...")
    engine = GNNRecommendationEngine(interactions, embedding_dim=64, hidden_dim=128)
    
    print("\nTraining GNN model...")
    engine.train_model(epochs=100, verbose=True)
    
    # Save model
    engine.save_model('gnn_model.pth')
    
    # Test recommendations
    print("\n" + "="*70)
    print("Testing Recommendations")
    print("="*70)
    
    for user in ['Dhananjay', 'Krishankant', 'Kalpit']:
        print(f"\nRecommendations for {user}:")
        recs = engine.get_recommendations(user, top_k=5)
        for i, rec in enumerate(recs, 1):
            print(f"  {i}. {rec['video']} (score: {rec['score']:.4f})")
