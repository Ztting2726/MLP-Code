import sys
import os

# 允许以脚本形式运行src包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.experiments import main

if __name__ == '__main__':
	main()
