#!/usr/bin/env python3
"""
Retrain GNN model with logged interactions

This script loads interactions from the log file and retrains the model.
Usage: python retrain_model.py
"""

import os
import sys
from gnn_recommendation_system import GNNRecommendationEngine
from datetime import datetime

def load_logged_interactions(log_file='interaction_logs.txt'):
    """
    Load interactions from log file.
    
    Args:
        log_file: Path to interaction log file
        
    Returns:
        List of interaction tuples
    """
    interactions = []
    
    if not os.path.exists(log_file):
        print(f"❌ Log file not found: {log_file}")
        return interactions
    
    print(f"📖 Reading from: {log_file}")
    
    with open(log_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line and line.startswith('('):
                # Remove comment if present
                line = line.split('#')[0].strip().rstrip(',')
                try:
                    # Safely evaluate the tuple
                    interaction = eval(line)
                    if len(interaction) == 4:
                        interactions.append(interaction)
                    else:
                        print(f"⚠️  Line {line_num}: Invalid format (expected 4 elements)")
                except Exception as e:
                    print(f"⚠️  Line {line_num}: Error parsing - {e}")
    
    return interactions

def load_original_interactions():
    """Load original dataset interactions"""
    interactions = [
        # Original interactions from app.py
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
        
        ('Dhananjay', 'Levitating', 'watched', 3),
        ('Krishankant', 'Watermelon Sugar', 'liked', 4),
        ('Kalpit', 'Levitating', 'liked', 3),
        ('Varun', 'Drivers License', 'watched', 4),
        ('Madhur', 'Good 4 U', 'liked', 3),
        ('Deepanshu', 'Stay', 'watched', 5),
    ]
    return interactions

def aggregate_interactions(interactions):
    """
    Aggregate duplicate interactions by summing counts.
    
    Args:
        interactions: List of (user, song, type, count) tuples
        
    Returns:
        Aggregated list of interactions
    """
    from collections import defaultdict
    
    agg = defaultdict(int)
    
    for user, song, interaction_type, count in interactions:
        key = (user, song, interaction_type)
        agg[key] += count
    
    return [(user, song, itype, count) 
            for (user, song, itype), count in agg.items()]

def print_statistics(interactions):
    """Print statistics about the dataset"""
    from collections import Counter
    
    users = set(i[0] for i in interactions)
    songs = set(i[1] for i in interactions)
    
    interaction_types = Counter(i[2] for i in interactions)
    total_count = sum(i[3] for i in interactions)
    
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    print(f"📊 Total interactions: {len(interactions)}")
    print(f"👥 Unique users: {len(users)}")
    print(f"🎵 Unique songs: {len(songs)}")
    print(f"📈 Total interaction count: {total_count}")
    print(f"\n📋 Interaction types:")
    for itype, count in interaction_types.items():
        print(f"   {itype}: {count}")
    print("="*70 + "\n")

def main():
    """Main retraining function"""
    print("\n" + "="*70)
    print("GNN MODEL RETRAINING SCRIPT")
    print("="*70 + "\n")
    
    # Load original interactions
    print("1️⃣  Loading original dataset...")
    original_interactions = load_original_interactions()
    print(f"   ✓ Loaded {len(original_interactions)} original interactions")
    
    # Load logged interactions
    print("\n2️⃣  Loading logged interactions...")
    logged_interactions = load_logged_interactions('interaction_logs.txt')
    print(f"   ✓ Loaded {len(logged_interactions)} logged interactions")
    
    if len(logged_interactions) == 0:
        print("\n⚠️  No new interactions found in log file.")
        print("   The model will be trained only on original data.")
        response = input("\n   Continue? (y/n): ")
        if response.lower() != 'y':
            print("   Aborted.")
            return
    
    # Combine datasets
    print("\n3️⃣  Combining datasets...")
    all_interactions = original_interactions + logged_interactions
    print(f"   ✓ Total: {len(all_interactions)} interactions")
    
    # Aggregate duplicates
    print("\n4️⃣  Aggregating duplicate interactions...")
    all_interactions = aggregate_interactions(all_interactions)
    print(f"   ✓ After aggregation: {len(all_interactions)} unique interactions")
    
    # Print statistics
    print_statistics(all_interactions)
    
    # Initialize engine
    print("5️⃣  Initializing GNN Recommendation Engine...")
    engine = GNNRecommendationEngine(all_interactions, embedding_dim=64, hidden_dim=128)
    print("   ✓ Engine initialized")
    
    # Train model
    print("\n6️⃣  Training GNN model...")
    print("   (This may take a few minutes)\n")
    engine.train_model(epochs=100, verbose=True)
    
    # Save model
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_filename = f'gnn_model_retrained_{timestamp}.pth'
    
    print(f"\n7️⃣  Saving model to: {model_filename}")
    engine.save_model(model_filename)
    print("   ✓ Model saved")
    
    # Test recommendations
    print("\n8️⃣  Testing recommendations...")
    test_users = list(set(i[0] for i in all_interactions))[:3]
    
    for user in test_users:
        print(f"\n   Recommendations for {user}:")
        recs = engine.get_recommendations(user, top_k=3)
        for i, rec in enumerate(recs, 1):
            print(f"      {i}. {rec['video']} (score: {rec['score']:.4f})")
    
    # Summary
    print("\n" + "="*70)
    print("✅ RETRAINING COMPLETE!")
    print("="*70)
    print(f"\n📦 New model saved as: {model_filename}")
    print(f"📊 Trained on {len(all_interactions)} interactions")
    print(f"👥 Covering {len(set(i[0] for i in all_interactions))} users")
    print(f"🎵 Covering {len(set(i[1] for i in all_interactions))} songs")
    print("\nTo use the new model:")
    print(f"  1. Backup current model: mv gnn_model.pth gnn_model_backup.pth")
    print(f"  2. Use new model: mv {model_filename} gnn_model.pth")
    print(f"  3. Restart the app: python app.py")
    print("\n" + "="*70 + "\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during retraining: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
