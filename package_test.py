"""
Package Test Script for Ray Runtime Environment
Tests that pip dependencies from runtime_env are properly installed and usable.
"""

import sys
import traceback
import time

def test_package_imports():
    """Test that all required packages can be imported."""
    print("🔍 Testing package imports...")
    
    required_packages = [
        ("pytorch_lightning", "PyTorch Lightning"),
        ("torchmetrics", "TorchMetrics"), 
        ("torchvision", "TorchVision"),
        ("torch", "PyTorch")
    ]
    
    failed_imports = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {name}: Import successful")
        except ImportError as e:
            print(f"  ❌ {name}: Import failed - {e}")
            failed_imports.append((package, str(e)))
    
    if failed_imports:
        print(f"\n💥 FAILED: {len(failed_imports)} packages could not be imported!")
        for package, error in failed_imports:
            print(f"  - {package}: {error}")
        return False
    
    print(f"✅ All {len(required_packages)} packages imported successfully!")
    return True

def test_pytorch_lightning_functionality():
    """Test actual PyTorch Lightning functionality."""
    print("\n🧪 Testing PyTorch Lightning functionality...")
    
    try:
        import pytorch_lightning as pl
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        
        print(f"  📦 PyTorch Lightning version: {pl.__version__}")
        print(f"  📦 PyTorch version: {torch.__version__}")
        
        # Create a simple model
        class SimpleModel(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(10, 1)
            
            def forward(self, x):
                return self.layer(x)
            
            def training_step(self, batch, batch_idx):
                x, y = batch
                y_hat = self(x)
                loss = F.mse_loss(y_hat, y)
                return loss
            
            def configure_optimizers(self):
                return torch.optim.Adam(self.parameters(), lr=0.001)
        
        # Test model creation
        model = SimpleModel()
        print("  ✅ Model creation successful")
        
        # Test forward pass
        test_input = torch.randn(5, 10)
        output = model(test_input)
        print(f"  ✅ Forward pass successful - output shape: {output.shape}")
        
        # Test data loading
        X = torch.randn(100, 10)
        y = torch.randn(100, 1)
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=10)
        print("  ✅ DataLoader creation successful")
        
        # Test a training step
        batch = next(iter(dataloader))
        loss = model.training_step(batch, 0)
        print(f"  ✅ Training step successful - loss: {loss.item():.4f}")
        
        print("🎉 PyTorch Lightning functionality test PASSED!")
        return True
        
    except Exception as e:
        print(f"💥 PyTorch Lightning functionality test FAILED: {e}")
        traceback.print_exc()
        return False

def test_torchmetrics_functionality():
    """Test actual TorchMetrics functionality."""
    print("\n📊 Testing TorchMetrics functionality...")
    
    try:
        import torchmetrics
        import torch
        
        print(f"  📦 TorchMetrics version: {torchmetrics.__version__}")
        
        # Test accuracy metric
        accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=3)
        
        # Generate sample predictions and targets
        preds = torch.tensor([0, 2, 1, 3])
        target = torch.tensor([0, 1, 2, 1])
        
        # This should handle out-of-bounds gracefully or we'll catch the error
        try:
            acc_score = accuracy(preds, target)
            print(f"  ✅ Accuracy calculation successful: {acc_score:.4f}")
        except Exception as e:
            # Try with valid range
            preds = torch.tensor([0, 2, 1, 0])
            target = torch.tensor([0, 1, 2, 1])
            acc_score = accuracy(preds, target)
            print(f"  ✅ Accuracy calculation successful: {acc_score:.4f}")
        
        # Test F1 score
        f1 = torchmetrics.F1Score(task="multiclass", num_classes=3)
        f1_score = f1(preds, target)
        print(f"  ✅ F1 score calculation successful: {f1_score:.4f}")
        
        print("📊 TorchMetrics functionality test PASSED!")
        return True
        
    except Exception as e:
        print(f"💥 TorchMetrics functionality test FAILED: {e}")
        traceback.print_exc()
        return False

def test_torchvision_functionality():
    """Test actual TorchVision functionality."""
    print("\n🖼️  Testing TorchVision functionality...")
    
    try:
        import torchvision
        import torchvision.transforms as transforms
        import torch
        
        print(f"  📦 TorchVision version: {torchvision.__version__}")
        
        # Test transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        # Create a dummy image tensor
        dummy_image = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
        transformed = transform(dummy_image)
        print(f"  ✅ Transform successful - output shape: {transformed.shape}")
        
        # Test a simple model from torchvision
        model = torchvision.models.resnet18(weights=None)  # Don't download weights
        model.eval()
        
        # Test inference
        with torch.no_grad():
            test_input = torch.randn(1, 3, 224, 224)
            output = model(test_input)
            print(f"  ✅ ResNet18 inference successful - output shape: {output.shape}")
        
        print("🖼️  TorchVision functionality test PASSED!")
        return True
        
    except Exception as e:
        print(f"💥 TorchVision functionality test FAILED: {e}")
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("🚀 Starting Runtime Environment Package Tests")
    print("=" * 60)
    
    # Track test results
    tests_passed = 0
    total_tests = 4
    
    # Test 1: Package imports
    if test_package_imports():
        tests_passed += 1
    
    # Test 2: PyTorch Lightning functionality
    if test_pytorch_lightning_functionality():
        tests_passed += 1
    
    # Test 3: TorchMetrics functionality  
    if test_torchmetrics_functionality():
        tests_passed += 1
    
    # Test 4: TorchVision functionality
    if test_torchvision_functionality():
        tests_passed += 1
    
    # Final results
    print("\n" + "=" * 60)
    print("📋 TEST SUMMARY")
    print("=" * 60)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 ALL TESTS PASSED! Runtime environment is working correctly!")
        print("✅ Pip dependencies from runtime_env are properly installed and functional.")
        time.sleep(300)
        sys.exit(0)
    else:
        print(f"💥 {total_tests - tests_passed} TESTS FAILED!")
        print("❌ Runtime environment has issues with package installation or functionality.")
        time.sleep(300)
        sys.exit(1)

if __name__ == "__main__":
    main()
