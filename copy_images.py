import shutil
from pathlib import Path

src = Path(r'c:\Users\HP\OneDrive\Desktop\AIfinancial manager\PyPortfolioOpt\media')
dst = Path(r'c:\Users\HP\OneDrive\Desktop\AIfinancial manager\PyPortfolioOpt\webapp\media')

count = 0
for f in src.glob('*.png'):
    shutil.copy(f, dst)
    count += 1
    print(f"Copied: {f.name}")

print(f"\nTotal: {count} images copied")
