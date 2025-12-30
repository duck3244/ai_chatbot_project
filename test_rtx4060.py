"""
Quick test script for RTX 4060 8GB setup
Tests each model individually to verify installation
"""
import sys
import torch


def test_cuda():
    """Test CUDA availability"""
    print("\n" + "="*60)
    print("1. Testing CUDA Setup")
    print("="*60)
    
    try:
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"Total VRAM: {total_mem:.2f} GB")
            
            if total_mem < 7.5:
                print(f"⚠️  Warning: Only {total_mem:.2f}GB VRAM detected")
                print("   Expected ~8GB for RTX 4060")
            else:
                print("✓ RTX 4060 8GB detected")
            return True
        else:
            print("❌ CUDA not available - check nvidia-smi")
            return False
    except Exception as e:
        print(f"❌ CUDA test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_xformers():
    """Test xformers installation"""
    print("\n" + "="*60)
    print("2. Testing xformers")
    print("="*60)
    
    try:
        import xformers
        print(f"✓ xformers version: {xformers.__version__}")
        return True
    except ImportError:
        print("❌ xformers not installed")
        print("   Install: pip install xformers --index-url https://download.pytorch.org/whl/cu121")
        return False


def test_chatbot():
    """Test chatbot model loading"""
    print("\n" + "="*60)
    print("4. Testing Chatbot Model (Llama 3.2)")
    print("="*60)
    
    try:
        from models import ChatbotModel
        
        print("Loading Llama 3.2 1B model...")
        print("(This may take a few minutes on first run)")
        
        chatbot = ChatbotModel()
        chatbot.load_model()
        
        # Test generation
        print("\nTesting response generation...")
        response = chatbot.generate_response("안녕하세요", max_length=50)
        print(f"Response: {response[:100]}...")
        
        print("\n✓ Chatbot model test passed")
        
        # Cleanup
        del chatbot
        torch.cuda.empty_cache()
        
        return True
    
    except Exception as e:
        print(f"❌ Chatbot model test failed: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False


def test_prediction():
    """Test prediction model"""
    print("\n" + "="*60)
    print("3. Testing Prediction Model (Prophet)")
    print("="*60)
    
    try:
        from models import StockPredictionModel
        
        print("Testing stock prediction...")
        model = StockPredictionModel()
        result = model.predict_stock_price('테스트', days_ahead=7)
        
        print(f"Predicted price: {result['predicted_value']:.2f}")
        print(f"Change: {result['change_percent']:.2f}%")
        
        print("\n✓ Prediction model test passed")
        return True
    
    except Exception as e:
        print(f"❌ Prediction model test failed: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False


def test_image_generation():
    """Test image generation model"""
    print("\n" + "="*60)
    print("5. Testing Image Generation (Stable Diffusion)")
    print("="*60)
    
    try:
        from models import DiffusionModel
        import os
        
        print("Loading Stable Diffusion 2.1 model...")
        print("(This may take a few minutes on first run)")
        
        model = DiffusionModel()
        model.load_model()
        
        # Test generation
        print("\nGenerating test image...")
        image, filepath = model.generate_and_save(
            prompt="a simple red circle",
            num_inference_steps=10  # Fast test
        )
        
        print(f"Image saved: {filepath}")
        print(f"Image size: {image.size}")
        
        print("\n✓ Image generation test passed")
        
        # Cleanup
        del model
        torch.cuda.empty_cache()
        
        # Remove test image
        if os.path.exists(filepath):
            os.remove(filepath)
            print("Test image removed")
        
        return True
    
    except Exception as e:
        print(f"❌ Image generation test failed: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False


def test_controller():
    """Test main controller"""
    print("\n" + "="*60)
    print("6. Testing Controller Integration")
    print("="*60)
    
    try:
        from main import ChatbotController
        
        print("Initializing controller with GPU...")
        controller = ChatbotController(use_gpu=True, load_models_on_init=False)
        
        # Test prediction
        print("\nTesting prediction routing...")
        response = controller.process_message("삼성전자 주가 예측해줘")
        print(f"Intent: {response['intent']}")
        assert response['intent'] == 'prediction', f"Expected 'prediction' but got '{response['intent']}'"
        
        print("\n✓ Controller test passed")
        return True
    
    except Exception as e:
        print(f"❌ Controller test failed: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "#"*60)
    print("# RTX 4060 8GB Setup Test Suite")
    print("# LIGHTWEIGHT MODE - Sequential testing to reduce VRAM load")
    print("#"*60)
    
    results = {
        'CUDA': False,
        'xformers': False,
        'Prediction': False,
        'Chatbot': False,
        'Image Generation': False,
        'Controller': False,
    }
    
    # Test CUDA and xformers first
    results['CUDA'] = test_cuda()
    results['xformers'] = test_xformers()
    
    if not results['xformers']:
        print("\n⚠️  Skipping model tests - xformers not available")
    else:
        # Sequential testing with memory cleanup between tests
        print("\n" + "="*60)
        print("Running tests sequentially to minimize VRAM usage...")
        print("="*60)
        
        # Test 1: Prediction (CPU-based, no GPU memory)
        results['Prediction'] = test_prediction()
        
        # Test 2: Chatbot (loads to GPU)
        if results['Prediction']:
            print("\nCleaning up before next test...")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            import time
            time.sleep(2)  # Wait for GPU to clear
        
        results['Chatbot'] = test_chatbot()
        
        # Test 3: Image Generation (loads to GPU, unload chatbot first)
        if results['Chatbot']:
            print("\nCleaning up before image generation test...")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            import time
            time.sleep(2)  # Wait for GPU to clear
        
        results['Image Generation'] = test_image_generation()
        
        # Test 4: Controller (lightweight, no model loading)
        if results['Image Generation']:
            print("\nCleaning up before controller test...")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            import time
            time.sleep(2)
        
        results['Controller'] = test_controller()
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED - System ready!")
        print("\nYou can now run:")
        print("  python cli.py --gpu")
    else:
        print("✗ SOME TESTS FAILED - Check errors above")
        print("\nRefer to INSTALL_RTX4060.md for troubleshooting")
    print("="*60 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
