import os
import glob

def fix_arrows(directory):
    count = 0
    for filepath in glob.glob(directory + '/**/*.py', recursive=True):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            if '->' in content:
                content = content.replace('->', '->')
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"Fixed {filepath}")
                count += 1
        except Exception as e:
            print(f"Error on {filepath}: {e}")
    print(f"Total files fixed: {count}")

if __name__ == "__main__":
    fix_arrows('.')
