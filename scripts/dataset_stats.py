"""Generate dataset tables; run from the repository with rac installed.

Usage: python scripts/dataset_stats.py --manifest configs/dataset_stats.json
"""

from rac.eval.dataset_stats import main

if __name__ == "__main__":
    main()
