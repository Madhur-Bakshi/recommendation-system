# Graph-Based Video Recommendation System

A simple video recommendation system using graph theory concepts with NetworkX.

## Features
- Represents users and videos as nodes in a bipartite graph
- Recommends videos based on:
  - Similar users (users who watched the same videos)
  - Connected videos (videos watched by similar users)
- Visualization of the user-video interaction graph
- Demo dataset included for testing

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Open and run the `video_recommendation_system.ipynb` notebook to:
1. Load the demo dataset
2. Build the graph
3. Visualize user-video interactions
4. Generate recommendations for users

## Dataset

The demo dataset includes:
- 4 Users (U1, U2, U3, U4)
- 5 Videos (V1, V2, V3, V4, V5)
- User-video interactions (watched/liked)

## Algorithm

The recommendation system works by:
1. Finding users who have watched similar videos (similar users)
2. Collecting videos watched by those similar users
3. Filtering out videos the target user has already watched
4. Ranking recommendations by frequency across similar users
