# 🚀 Quick Start Guide - GNN Music Recommendation System

## Get Started in 3 Steps!

### Step 1: Install Dependencies ⚙️

Open your terminal in this directory and run:

```bash
pip install -r requirements_gnn.txt
```

**Important**: If PyTorch Geometric installation fails, try:

```bash
# Install PyTorch first
pip install torch torchvision torchaudio

# Then install PyG
pip install torch-geometric
pip install pyg-lib torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

### Step 2: Start the Application 🎵

**Option A - Windows Users:**
```bash
run_gnn_app.bat
```

**Option B - All Platforms:**
```bash
python app.py
```

### Step 3: Open Your Browser 🌐

Navigate to: **http://localhost:5000**

---

## 🎮 How to Use

### 1️⃣ Enter Your Name
Type your username in the input field at the top (or keep "Guest")

### 2️⃣ Play Songs
- Click **▶️ Play** on any song
- The song will highlight in purple (simulating playback)
- It auto-stops after 3 seconds

### 3️⃣ Like Songs
- Click **🤍 Like** to like a song
- Button changes to **❤️ Like** when liked
- Click again to unlike

### 4️⃣ Get Recommendations
- Recommendations update automatically after interactions
- Or click **🔄 Refresh Recommendations**
- Songs are ranked by AI-computed scores

---

## 📊 What You'll See

### Left Panel: All Songs
- Complete song library
- Play and like buttons for each song
- Visual indicators for played/liked songs

### Right Panel: Recommendations
- Personalized suggestions based on your activity
- GNN-computed relevance scores
- Updates in real-time as you interact

### Top Stats Bar
- **Songs Played**: Total play count
- **Songs Liked**: Total like count
- **Unique Songs**: Combined unique interactions

---

## 🧠 Behind the Scenes

The system uses a **Graph Neural Network** that:
1. Represents users and songs as nodes in a graph
2. Learns patterns from interaction data
3. Predicts which songs you'll enjoy
4. Updates in real-time as you interact

---

## ⚡ Pro Tips

1. **Try Different Users**: Change your username to see different recommendations
2. **Mix Interactions**: Both playing and liking songs improve recommendations
3. **Explore Variety**: Interact with diverse songs for better suggestions
4. **Watch the Scores**: Higher scores mean stronger recommendations

---

## 🐛 Troubleshooting

### Server Won't Start
- Check if port 5000 is already in use
- Try: `python app.py` directly
- Check for error messages in terminal

### No Recommendations Showing
- Make sure you've played or liked at least one song
- Click the refresh button
- Check browser console (F12) for errors

### Installation Errors
- Ensure Python 3.8+ is installed: `python --version`
- Try installing packages one by one
- Check README_GNN.md for detailed troubleshooting

---

## 📖 Learn More

- **Full Documentation**: See `README_GNN.md`
- **Code Explanation**: Check `gnn_recommendation_system.py`
- **API Details**: Explore `app.py`

---

## 🎉 Enjoy!

You're all set! Start exploring music and watch the AI learn your preferences in real-time.

**Questions?** Check the full README or the code comments for detailed explanations.

---

**Made with ❤️ using Graph Neural Networks**
