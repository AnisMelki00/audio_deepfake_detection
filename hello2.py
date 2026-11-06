import os
print("Bonjour depuis", "Kaggle" if os.path.exists("/kaggle/input") else "Colab")
