import os
from pathlib import Path

base = Path(r"c:\Users\low17\Desktop\TAXI APP")
files = []

for f in base.rglob("*"):
    if f.is_file():
        size_mb = f.stat().st_size / (1024*1024)
        rel_path = str(f.relative_to(base))
        files.append((size_mb, rel_path))

files.sort(reverse=True)

print("=" * 70)
print(f"{'大小':<10} {'文件路径':<60}")
print("=" * 70)

total = 0
for size, path in files:
    if size >= 1:  # 只显示大于1MB的文件
        print(f"{size:>6.1f} MB   {path}")
        total += size

print("=" * 70)
print(f"\n总计 (>=1MB): {total:.1f} MB")
print(f"文件总数: {len(files)}")
