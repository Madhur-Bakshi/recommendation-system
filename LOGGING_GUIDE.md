# 📝 Interaction Logging Guide

## Overview

The GNN Music Recommendation System now automatically logs all user interactions for future training and analysis. Each session generates a random username and tracks all activity.

---

## 🎯 Features

### 1. **Random Username Generation**
- Each new session automatically gets a unique random username
- Format: `[Adjective][Animal][Number]` (e.g., `HappyPanda123`, `CoolTiger456`)
- Click "🔄 New User" button to generate a new username and start fresh session

### 2. **Real-Time Interaction Logging**
- Every play and like action is logged immediately
- Logs are saved in dataset format for easy retraining
- No data loss - all interactions are persisted

### 3. **Session Tracking**
- Tracks session duration
- Records all watched and liked songs
- Logs session summary when user leaves or clicks "New User"

---

## 📂 Log Files

### 1. `interaction_logs.txt`
**Format:** Dataset-compatible Python tuples
**Location:** Root directory
**Purpose:** Store individual interactions for model retraining

**Example Content:**
```python
('HappyPanda123', 'Dope Shop', 'liked', 1),  # Logged at 2025-11-09 20:45:32
('HappyPanda123', 'Shape Of You', 'watched', 1),  # Logged at 2025-11-09 20:45:45
('CoolTiger456', 'Peaches', 'liked', 1),  # Logged at 2025-11-09 20:46:12
('CoolTiger456', 'Blinding Lights', 'watched', 1),  # Logged at 2025-11-09 20:46:28
```

**Usage:**
- Copy entries directly into your dataset
- Use for incremental model training
- Analyze user behavior patterns

### 2. `session_logs.json`
**Format:** JSON array of session objects
**Location:** Root directory
**Purpose:** Track complete user sessions with metadata

**Example Content:**
```json
[
  {
    "user_id": "HappyPanda123",
    "timestamp": "2025-11-09T20:45:30.123456",
    "watched": ["Shape Of You", "Blinding Lights", "Peaches"],
    "liked": ["Dope Shop", "Perfect"],
    "total_interactions": 5,
    "duration_seconds": 180
  },
  {
    "user_id": "CoolTiger456",
    "timestamp": "2025-11-09T20:50:15.789012",
    "watched": ["Despacito", "Senorita"],
    "liked": ["Blue Eyes", "Gata Only", "Breakup Party"],
    "total_interactions": 5,
    "duration_seconds": 240
  }
]
```

**Usage:**
- Analyze session patterns
- Calculate engagement metrics
- Track user retention
- A/B testing analysis

---

## 🔄 Workflow

### User Journey

```
1. User Opens App
   ↓
2. Random Username Generated (e.g., "HappyPanda123")
   ↓
3. User Plays/Likes Songs
   ↓
4. Each Interaction Logged to interaction_logs.txt
   ↓
5. User Closes Tab or Clicks "New User"
   ↓
6. Session Summary Saved to session_logs.json
```

### Data Flow

```
User Action (Play/Like)
        ↓
JavaScript Frontend
        ↓
POST /api/interact
        ↓
log_interaction() → interaction_logs.txt
        ↓
GNN Model Updated
        ↓
Response to Frontend
```

---

## 📊 Using Logged Data

### 1. Retrain Model with New Data

```python
# Load logged interactions
with open('interaction_logs.txt', 'r') as f:
    new_interactions = []
    for line in f:
        if line.strip() and not line.startswith('#'):
            # Parse the tuple format
            exec(f"new_interactions.append({line.strip().rstrip(',')})")

# Combine with existing data
all_interactions = existing_interactions + new_interactions

# Retrain model
engine = GNNRecommendationEngine(all_interactions)
engine.train_model(epochs=100)
engine.save_model('gnn_model_v2.pth')
```

### 2. Analyze Session Data

```python
import json
import pandas as pd

# Load session logs
with open('session_logs.json', 'r') as f:
    sessions = json.load(f)

# Convert to DataFrame
df = pd.DataFrame(sessions)

# Analysis
print(f"Total sessions: {len(df)}")
print(f"Average duration: {df['duration_seconds'].mean():.1f} seconds")
print(f"Average interactions: {df['total_interactions'].mean():.1f}")
print(f"\nMost active users:")
print(df.groupby('user_id')['total_interactions'].sum().sort_values(ascending=False).head())
```

### 3. Extract Popular Songs

```python
from collections import Counter

# Load interactions
interactions = []
with open('interaction_logs.txt', 'r') as f:
    for line in f:
        if line.strip() and line.startswith('('):
            # Extract song name (second element in tuple)
            parts = line.split("'")
            if len(parts) >= 4:
                song = parts[3]
                interactions.append(song)

# Count popularity
song_counts = Counter(interactions)
print("Top 10 Most Popular Songs:")
for song, count in song_counts.most_common(10):
    print(f"  {song}: {count} interactions")
```

---

## 🛠️ Configuration

### Customize Username Generation

Edit `app.py`:

```python
def generate_random_username():
    """Generate a random username for new sessions"""
    # Add your own word lists
    adjectives = ['Happy', 'Cool', 'Smart', 'Lucky', 'Bright']
    nouns = ['Panda', 'Tiger', 'Eagle', 'Dolphin', 'Phoenix']
    number = random.randint(100, 999)
    return f"{random.choice(adjectives)}{random.choice(nouns)}{number}"
```

### Change Log File Locations

Edit `app.py`:

```python
# Interaction log file
INTERACTION_LOG_FILE = 'logs/interactions.txt'  # Custom path
SESSION_LOG_FILE = 'logs/sessions.json'         # Custom path
```

### Disable Logging (if needed)

Comment out logging calls in `app.py`:

```python
# In record_interaction():
# log_interaction(user_id, song, interaction_type, count=1)  # Disabled
```

---

## 📈 Analytics Examples

### 1. User Engagement Rate

```python
import json

with open('session_logs.json', 'r') as f:
    sessions = json.load(f)

total_sessions = len(sessions)
engaged_sessions = sum(1 for s in sessions if s['total_interactions'] >= 5)
engagement_rate = (engaged_sessions / total_sessions) * 100

print(f"Engagement Rate: {engagement_rate:.1f}%")
```

### 2. Song Recommendation Accuracy

```python
# Track if recommended songs were actually played/liked
recommended_and_played = 0
total_recommendations = 0

# Implement tracking logic based on your logs
```

### 3. Session Duration Analysis

```python
import json
import matplotlib.pyplot as plt

with open('session_logs.json', 'r') as f:
    sessions = json.load(f)

durations = [s['duration_seconds'] for s in sessions]

plt.hist(durations, bins=20)
plt.xlabel('Session Duration (seconds)')
plt.ylabel('Frequency')
plt.title('Session Duration Distribution')
plt.show()
```

---

## 🔐 Privacy Considerations

### Current Implementation
- Random usernames (no personal data)
- No IP addresses logged
- No authentication required
- All data stored locally

### For Production
Consider adding:
1. **User Consent**: Ask permission before logging
2. **Data Retention**: Auto-delete old logs
3. **Anonymization**: Hash user identifiers
4. **GDPR Compliance**: Right to deletion
5. **Secure Storage**: Encrypt log files

---

## 🚀 Best Practices

### 1. Regular Model Retraining
```bash
# Weekly retraining script
python retrain_model.py --input interaction_logs.txt --output gnn_model_new.pth
```

### 2. Log Rotation
```python
# Rotate logs monthly
import os
from datetime import datetime

if os.path.getsize('interaction_logs.txt') > 10_000_000:  # 10MB
    timestamp = datetime.now().strftime('%Y%m%d')
    os.rename('interaction_logs.txt', f'interaction_logs_{timestamp}.txt')
```

### 3. Backup Logs
```bash
# Daily backup
cp interaction_logs.txt backups/interaction_logs_$(date +%Y%m%d).txt
cp session_logs.json backups/session_logs_$(date +%Y%m%d).json
```

---

## 📋 API Endpoints

### Generate Username
```http
GET /api/generate_username
```

**Response:**
```json
{
  "username": "HappyPanda123"
}
```

### Log Interaction
```http
POST /api/interact
Content-Type: application/json

{
  "user_id": "HappyPanda123",
  "song": "Shape Of You",
  "action": "play"
}
```

### End Session
```http
POST /api/end_session
Content-Type: application/json

{
  "user_id": "HappyPanda123",
  "watched": ["Song1", "Song2"],
  "liked": ["Song3"],
  "duration": 180
}
```

---

## 🐛 Troubleshooting

### Logs Not Being Created
- Check file permissions
- Ensure write access to directory
- Check console for error messages

### Duplicate Entries
- Normal behavior (each interaction logged separately)
- Aggregate during analysis if needed

### Large Log Files
- Implement log rotation
- Archive old logs
- Consider database storage for production

---

## 📚 Example: Complete Retraining Pipeline

```python
#!/usr/bin/env python3
"""
Retrain GNN model with logged interactions
"""

import os
from gnn_recommendation_system import GNNRecommendationEngine

def load_logged_interactions(log_file='interaction_logs.txt'):
    """Load interactions from log file"""
    interactions = []
    
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and line.startswith('('):
                # Remove comment if present
                line = line.split('#')[0].strip().rstrip(',')
                try:
                    # Safely evaluate the tuple
                    interaction = eval(line)
                    interactions.append(interaction)
                except:
                    print(f"Skipping invalid line: {line}")
    
    return interactions

def main():
    print("Loading logged interactions...")
    new_interactions = load_logged_interactions()
    print(f"Found {len(new_interactions)} new interactions")
    
    if len(new_interactions) == 0:
        print("No new interactions to train on")
        return
    
    # Load existing interactions (optional)
    # existing_interactions = [...]
    # all_interactions = existing_interactions + new_interactions
    
    print("\nInitializing GNN engine...")
    engine = GNNRecommendationEngine(new_interactions)
    
    print("\nTraining model...")
    engine.train_model(epochs=100, verbose=True)
    
    print("\nSaving model...")
    engine.save_model('gnn_model_retrained.pth')
    
    print("\n✅ Retraining complete!")

if __name__ == '__main__':
    main()
```

**Usage:**
```bash
python retrain_model.py
```

---

## ✅ Summary

The logging system provides:
- ✅ Automatic random username generation
- ✅ Real-time interaction logging
- ✅ Session tracking and analytics
- ✅ Dataset-compatible format
- ✅ Easy model retraining
- ✅ Privacy-friendly design

All interactions are automatically saved for future model improvements without any manual intervention!

---

**Happy Logging! 📊🎵**
