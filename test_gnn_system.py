"""
Test script for GNN Recommendation System
Run this to verify the system is working correctly
"""

import sys
import os
import io

# Fix encoding for Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def test_imports():
    """Test if all required packages are installed"""
    print("="*70)
    print("Testing Package Imports...")
    print("="*70)
    
    required_packages = {
        'torch': 'PyTorch',
        'torch_geometric': 'PyTorch Geometric',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'flask': 'Flask',
        'flask_cors': 'Flask-CORS'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name} - OK")
        except ImportError:
            print(f"✗ {name} - MISSING")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements_gnn.txt")
        return False
    else:
        print("\n✅ All packages installed successfully!")
        return True

def test_gnn_model():
    """Test GNN model initialization and training"""
    print("\n" + "="*70)
    print("Testing GNN Model...")
    print("="*70)
    
    try:
        from gnn_recommendation_system import GNNRecommendationEngine
        
        # Small test dataset
        test_interactions = [
            ('User1', 'Song1', 'liked', 3),
            ('User1', 'Song2', 'watched', 2),
            ('User2', 'Song1', 'watched', 4),
            ('User2', 'Song3', 'liked', 5),
        ]
        
        print("\n1. Initializing GNN Engine...")
        engine = GNNRecommendationEngine(test_interactions, embedding_dim=32, hidden_dim=64)
        print("   ✓ Engine initialized")
        
        print("\n2. Training model (10 epochs)...")
        engine.train_model(epochs=10, verbose=False)
        print("   ✓ Model trained")
        
        print("\n3. Getting recommendations...")
        recs = engine.get_recommendations('User1', top_k=2)
        print(f"   ✓ Generated {len(recs)} recommendations")
        for i, rec in enumerate(recs, 1):
            print(f"      {i}. {rec['video']} (score: {rec['score']:.4f})")
        
        print("\n4. Testing new interaction...")
        engine.update_with_new_interaction('User1', 'Song3', 'liked', 1)
        print("   ✓ Interaction recorded")
        
        print("\n✅ GNN Model test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ GNN Model test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_flask_app():
    """Test Flask app configuration"""
    print("\n" + "="*70)
    print("Testing Flask Application...")
    print("="*70)
    
    try:
        from app import app, engine, all_songs
        
        print("\n1. Checking Flask app...")
        print(f"   ✓ App name: {app.name}")
        
        print("\n2. Checking GNN engine...")
        print(f"   ✓ Total users: {len(engine.users)}")
        print(f"   ✓ Total songs: {len(engine.videos)}")
        print(f"   ✓ Total interactions: {len(engine.df)}")
        
        print("\n3. Checking routes...")
        routes = [rule.rule for rule in app.url_map.iter_rules()]
        print(f"   ✓ Available routes: {len(routes)}")
        for route in routes:
            if not route.startswith('/static'):
                print(f"      - {route}")
        
        print("\n4. Sample songs:")
        for i, song in enumerate(all_songs[:5], 1):
            print(f"      {i}. {song}")
        if len(all_songs) > 5:
            print(f"      ... and {len(all_songs) - 5} more")
        
        print("\n✅ Flask app test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Flask app test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_html_template():
    """Test if HTML template exists"""
    print("\n" + "="*70)
    print("Testing HTML Template...")
    print("="*70)
    
    template_path = os.path.join('templates', 'index.html')
    
    if os.path.exists(template_path):
        print(f"✓ Template found: {template_path}")
        
        with open(template_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Check for key elements
        checks = {
            'GNN Music Recommendation': 'Title',
            'all-songs': 'Song list container',
            'recommendations': 'Recommendations container',
            'playSong': 'Play function',
            'likeSong': 'Like function',
            'refreshRecommendations': 'Refresh function'
        }
        
        print("\nChecking template elements:")
        all_found = True
        for check, description in checks.items():
            if check in content:
                print(f"   ✓ {description}")
            else:
                print(f"   ✗ {description} - MISSING")
                all_found = False
        
        if all_found:
            print("\n✅ HTML template test passed!")
            return True
        else:
            print("\n⚠️ Some template elements missing")
            return False
    else:
        print(f"❌ Template not found: {template_path}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("GNN RECOMMENDATION SYSTEM - TEST SUITE")
    print("="*70)
    
    results = []
    
    # Test 1: Package imports
    results.append(("Package Imports", test_imports()))
    
    if results[0][1]:  # Only continue if imports work
        # Test 2: GNN Model
        results.append(("GNN Model", test_gnn_model()))
        
        # Test 3: Flask App
        results.append(("Flask App", test_flask_app()))
        
        # Test 4: HTML Template
        results.append(("HTML Template", test_html_template()))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:.<50} {status}")
    
    total_passed = sum(1 for _, passed in results if passed)
    total_tests = len(results)
    
    print("\n" + "="*70)
    print(f"Results: {total_passed}/{total_tests} tests passed")
    print("="*70)
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! You're ready to run the application.")
        print("\nTo start the app:")
        print("  Windows: run_gnn_app.bat")
        print("  Other:   python app.py")
        print("\nThen open: http://localhost:5000")
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
        print("See README_GNN.md for troubleshooting help.")
    
    return total_passed == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
