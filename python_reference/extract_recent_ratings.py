import pandas as pd
import time
import argparse


# === 1. Read ratings ===
def user_seq_ratings(input_file, output_file):
    # Load only the necessary columns
    # The file is already sorted according to (userId, timestamp, rating, movieId)
    # thus one can use groupby directly
    colnames = ["userId", "movieId", "rating", "timestamp"]
    df = pd.read_csv(input_file, names=colnames, header=0)

    # Open output file
    with open(output_file, "w", encoding="utf-8") as fout:
        # Group by user
        for uid, group in df.groupby("userId"):
            # Build the list of pairs (movieId,rating)
            pairs = [f"({int(mid)},{float(r):.1f})"
                     for mid, r in zip(group["movieId"], group["rating"])]
            # Write: userId then the pairs
            fout.write(f"{uid} " + " ".join(pairs) + "\n")

# === 2. Extracts the Tmax most recent user ratings ===
def extract_user_seq_ratings(input_file, output_file, Tmax):
    with open(input_file, "r", encoding="utf-8") as fin, \
         open(output_file, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            # Split: the first element is the user_id, the rest are the pairs
            parts = line.split()
            user_id = parts[0]
            pairs = parts[1:]

            # Preserve the last Tmax pairs
            if len(pairs) > Tmax:
                pairs = pairs[-Tmax:]

            # Rewrite the line
            fout.write(user_id + " " + " ".join(pairs) + "\n")

# === 3. Main ===
def main(Tmax):
    SORTED_RATINGS_FILE = "ratings_users.csv"       
    SEQ_RATINGS_FILE = "complete_users_seq.txt"
    REDUCE_SEQ_RATINGS_FILE = "recent_users_seq.txt"

    start = time.perf_counter()
    print("Reading all the user ratings ... ", end = "")
    user_seq_ratings(SORTED_RATINGS_FILE,SEQ_RATINGS_FILE)
    end = time.perf_counter()
    print(f" : {end - start:.2f}s\n")

    start = time.perf_counter()
    print(f"Extracting the (Tmax = {Tmax}) recent ratings ...", end = "")
    extract_user_seq_ratings(SEQ_RATINGS_FILE,REDUCE_SEQ_RATINGS_FILE,Tmax)
    end = time.perf_counter()
    print(f" : {end - start:.2f}s\n")
    print("############################################################################\n")

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="===== Extracts the Tmax most recent user ratings =====")
    parser.add_argument("--Tmax", type=int, required=True, help="Maximum number Tmax of recent watched movies to extract")
    args = parser.parse_args()
    # Call to the main function with parameters
    main(args.Tmax)
    
