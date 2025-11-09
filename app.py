from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
from gnn_recommendation_system import GNNRecommendationEngine
import os
import secrets
import random
import string
from datetime import datetime
import json

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
CORS(app)

# Interaction log file
INTERACTION_LOG_FILE = 'interaction_logs.txt'
SESSION_LOG_FILE = 'session_logs.json'

def generate_random_username():
    """Generate a random username for new sessions"""
    adjectives = ['Happy', 'Cool', 'Smart', 'Lucky', 'Bright', 'Swift', 'Bold', 'Calm', 'Wise', 'Kind']
    nouns = ['Panda', 'Tiger', 'Eagle', 'Dolphin', 'Phoenix', 'Dragon', 'Wolf', 'Falcon', 'Lion', 'Bear']
    number = random.randint(100, 999)
    return f"{random.choice(adjectives)}{random.choice(nouns)}{number}"

def log_interaction(user_id, song, interaction_type, count=1):
    """
    Log interaction to file in dataset format.
    Format: ('Username', 'Song Name', 'interaction_type', count)
    """
    try:
        with open(INTERACTION_LOG_FILE, 'a', encoding='utf-8') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            log_entry = f"('{user_id}', '{song}', '{interaction_type}', {count}),  # Logged at {timestamp}\n"
            f.write(log_entry)
        return True
    except Exception as e:
        print(f"Error logging interaction: {e}")
        return False

def log_session_summary(session_data):
    """Log session summary to JSON file"""
    try:
        # Load existing sessions
        sessions = []
        if os.path.exists(SESSION_LOG_FILE):
            with open(SESSION_LOG_FILE, 'r', encoding='utf-8') as f:
                sessions = json.load(f)
        
        # Add new session
        sessions.append(session_data)
        
        # Save back
        with open(SESSION_LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"Error logging session: {e}")
        return False

# Extended dataset with more songs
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
    
    # More diverse songs
    ('Dhananjay', 'Levitating', 'watched', 3),
    ('Krishankant', 'Watermelon Sugar', 'liked', 4),
    ('Kalpit', 'Levitating', 'liked', 3),
    ('Varun', 'Drivers License', 'watched', 4),
    ('Madhur', 'Good 4 U', 'liked', 3),
    ('Deepanshu', 'Stay', 'watched', 5),
]

# Initialize GNN engine
print("Initializing GNN Recommendation Engine...")
engine = GNNRecommendationEngine(interactions, embedding_dim=64, hidden_dim=128)

# Train model if not already trained
if not os.path.exists('gnn_model.pth'):
    print("Training GNN model...")
    engine.train_model(epochs=100, verbose=True)
    engine.save_model('gnn_model.pth')
else:
    print("Loading pre-trained model...")
    engine.load_model('gnn_model.pth')

print("GNN Engine ready!")

# Get all available songs
all_songs = sorted(engine.videos)

@app.route('/')
def index():
    """Render main page with random username"""
    # Generate random username for new session
    random_username = generate_random_username()
    return render_template('index.html', random_username=random_username)

@app.route('/api/generate_username', methods=['GET'])
def generate_username():
    """Generate a random username for new session"""
    return jsonify({
        'username': generate_random_username()
    })

@app.route('/api/songs', methods=['GET'])
def get_songs():
    """Get all available songs"""
    return jsonify({
        'songs': all_songs
    })

@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """
    Get personalized recommendations based on session activity.
    
    Request body:
    {
        "user_id": "username",
        "watched": ["song1", "song2"],
        "liked": ["song3"]
    }
    """
    data = request.json
    user_id = data.get('user_id', 'Guest')
    watched = data.get('watched', [])
    liked = data.get('liked', [])
    
    # Combine watched and liked for filtering
    all_interacted = set(watched + liked)
    
    # Get recommendations
    recommendations = engine.get_recommendations(
        user_id=user_id,
        watched_videos=all_interacted,
        top_k=10
    )
    
    return jsonify({
        'recommendations': recommendations,
        'user_id': user_id
    })

@app.route('/api/interact', methods=['POST'])
def record_interaction():
    """
    Record a new interaction (play or like).
    
    Request body:
    {
        "user_id": "username",
        "song": "song_name",
        "action": "play" or "like"
    }
    """
    data = request.json
    user_id = data.get('user_id', 'Guest')
    song = data.get('song')
    action = data.get('action')  # 'play' or 'like'
    
    if not song or not action:
        return jsonify({'error': 'Missing song or action'}), 400
    
    # Map action to interaction type
    interaction_type = 'watched' if action == 'play' else 'liked'
    
    # Log interaction to file
    log_interaction(user_id, song, interaction_type, count=1)
    
    # Update model with new interaction
    try:
        engine.update_with_new_interaction(
            user_id=user_id,
            video_id=song,
            interaction_type=interaction_type,
            count=1
        )
        
        return jsonify({
            'success': True,
            'message': f'{action.capitalize()}ed {song}'
        })
    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/api/user_stats', methods=['POST'])
def get_user_stats():
    """
    Get statistics for current session.
    
    Request body:
    {
        "watched": ["song1", "song2"],
        "liked": ["song3"]
    }
    """
    data = request.json
    watched = data.get('watched', [])
    liked = data.get('liked', [])
    
    return jsonify({
        'total_played': len(watched),
        'total_liked': len(liked),
        'unique_songs': len(set(watched + liked))
    })

@app.route('/api/end_session', methods=['POST'])
def end_session():
    """
    Log session summary when user ends session.
    
    Request body:
    {
        "user_id": "username",
        "watched": ["song1", "song2"],
        "liked": ["song3"],
        "duration": 300
    }
    """
    data = request.json
    user_id = data.get('user_id', 'Guest')
    watched = data.get('watched', [])
    liked = data.get('liked', [])
    duration = data.get('duration', 0)
    
    session_data = {
        'user_id': user_id,
        'timestamp': datetime.now().isoformat(),
        'watched': watched,
        'liked': liked,
        'total_interactions': len(watched) + len(liked),
        'duration_seconds': duration
    }
    
    log_session_summary(session_data)
    
    return jsonify({
        'success': True,
        'message': 'Session logged successfully'
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
