import subprocess
import sys

def main():
    print("==================================================")
    print("Starting Training for Go AI Models")
    print("==================================================")

    # 1. Train Rank Prediction Model
    print("\n>>> Starting Rank Prediction Model Training (rank.py) <<<")
    try:
        subprocess.run([sys.executable, "rank.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during rank.py execution: {e}")
        sys.exit(1)

    # 2. Train Player Identification Model
    print("\n>>> Starting Player Identification Model Training (player.py) <<<")
    try:
        subprocess.run([sys.executable, "player.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during player.py execution: {e}")
        sys.exit(1)

    print("\n==================================================")
    print("All Training Completed Successfully!")
    print("==================================================")

if __name__ == "__main__":
    main()
