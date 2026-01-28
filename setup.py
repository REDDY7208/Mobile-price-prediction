#!/usr/bin/env python3
"""
Setup script for Cell Phone Price Prediction ML Pipeline
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    directories = ['data', 'models', 'plots', 'src']
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_data_file():
    """Check if data file exists"""
    data_file = "cell_phone_sales_data.csv"
    
    if os.path.exists(data_file):
        print(f"✅ Data file found: {data_file}")
        return True
    else:
        print(f"⚠️  Data file not found: {data_file}")
        print("Please ensure your CSV file is in the root directory")
        return False

def main():
    """Main setup function"""
    print("🚀 Cell Phone Price Prediction - Setup")
    print("=" * 50)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("❌ Setup failed during package installation")
        return 1
    
    # Check data file
    if not check_data_file():
        print("⚠️  Setup completed but data file is missing")
        print("You can still run the pipeline once you add your CSV file")
    
    print("\n🎉 Setup completed successfully!")
    print("\nTo run the ML pipeline:")
    print("  python app.py")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())