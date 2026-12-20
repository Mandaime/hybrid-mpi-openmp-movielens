#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare MovieLens data in the format expected by both implementations.

Two datasets are supported:
  ml-20m : for the MovieLens-20M experiments (used in the paper, CB only)
  ml-1m  : for the MovieLens-1M experiments (CB + CF sub-systems)

Outputs (for ml-20m):
  movies.data            id,year,vote_average,vote_count,{genre ids},#title#
  ratings_users.csv      userId,movieId,rating,timestamp (sorted by user, time)
  complete_users_seq.txt  uid (movie,rating) ...
  recent_users_seq.txt    the Tmax most recent ratings of each user

Outputs (for ml-1m, additionally):
  users.data             id|gender|age|occupation|zip
  ratings_movies.csv     MovieID;UserID;Rating;Timestamp (sorted by movie, time)

Download (GroupLens):
  ml-20m: https://files.grouplens.org/datasets/movielens/ml-20m.zip
  ml-1m : https://files.grouplens.org/datasets/movielens/ml-1m.zip

Usage:
  python3 prepare_data.py --dataset ml-20m --raw /path/to/ml-20m --out data/ml-20m
  python3 prepare_data.py --dataset ml-1m  --raw /path/to/ml-1m  --out data/ml-1m
  (add --Tmax 100 to change the recent-sequence length, default 100)
"""
import argparse
import os
import re
import sys

# MovieLens genres, numbered alphabetically (as in the article's files)
GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
          "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
          "(no genres listed)"]
GENRE_ID = {g: i + 1 for i, g in enumerate(GENRES)}

TITLE_RE = re.compile(r"^(.*)\s\((\d{4})\)\s*$")


def split_title(title):
    m = TITLE_RE.match(title.strip())
    if m:
        return m.group(1).strip(), int(m.group(2))
    return title.strip(), 0


def genre_ids(genres_field):
    ids = sorted({GENRE_ID.get(g.strip(), 1) for g in genres_field.split("|")
                  if g.strip()})
    return "{" + ",".join(str(i) for i in ids) + "}"


def write_movies(path, movies, stats):
    with open(path, "w", encoding="utf-8") as f:
        for mid, title, year, genres in movies:
            s, c = stats.get(mid, (0.0, 0))
            avg = s / c if c else 0.0
            f.write("%d,%d,%.2f,%d,%s,#%s#\n" % (
                mid, year, avg, c, genre_ids(genres), title))


def write_sequences(ratings_users, complete, recent, tmax):
    """Build complete_users_seq.txt and recent_users_seq.txt from a sorted
    ratings_users.csv-like file (iterable of (uid, mid, rating, ts))."""
    n = 0
    with open(complete, "w", encoding="utf-8") as fc, \
         open(recent, "w", encoding="utf-8") as fr:
        cur = None
        pairs = []

        def flush():
            nonlocal n
            if cur is None:
                return
            line = str(cur) + " " + " ".join("(%d,%.1f)" % (m, r) for m, r in pairs)
            fc.write(line + "\n")
            keep = pairs[-tmax:] if tmax and len(pairs) > tmax else pairs
            fr.write(str(cur) + " " + " ".join("(%d,%.1f)" % (m, r) for m, r in keep) + "\n")
            n += 1

        for uid, mid, rating, ts in ratings_users:
            if cur is None:
                cur = uid
            elif uid != cur:
                flush()
                cur = uid
                pairs = []
            pairs.append((mid, rating))
        flush()
    print("  sequences: %d users -> %s, %s" % (n, complete, recent))


# ----------------------------------------------------------------------
def prepare_ml20m(raw, out, tmax):
    movies_csv = os.path.join(raw, "movies.csv")
    ratings_csv = os.path.join(raw, "ratings.csv")
    if not os.path.exists(movies_csv) or not os.path.exists(ratings_csv):
        sys.exit("ml-20m: movies.csv / ratings.csv introuvables dans " + raw)

    movies = []
    with open(movies_csv, encoding="utf-8") as f:
        next(f)
        for line in f:
            mid, title, genres = line.rstrip("\n").rsplit(",", 2)
            t, y = split_title(title)
            movies.append((int(mid), t, y, genres))

    # ratings.csv of MovieLens-20M is sorted by userId then timestamp
    stats = {}
    with open(ratings_csv, encoding="utf-8") as f, \
         open(os.path.join(out, "ratings_users.csv"), "w", encoding="utf-8") as g:
        next(f)
        g.write("userId,movieId,rating,timestamp\n")
        rows = []
        for line in f:
            uid, mid, rating, ts = line.rstrip("\n").split(",")
            uid, mid, rating, ts = int(uid), int(mid), float(rating), int(ts)
            rows.append((uid, mid, rating, ts))
            s, c = stats.get(mid, (0.0, 0))
            stats[mid] = (s + rating, c + 1)
            g.write("%d,%d,%s,%d\n" % (uid, mid, ("%g" % rating), ts))

    write_movies(os.path.join(out, "movies.data"), movies, stats)
    write_sequences(rows, os.path.join(out, "complete_users_seq.txt"),
                    os.path.join(out, "recent_users_seq.txt"), tmax)
    print("  ml-20m: %d movies, %d ratings" % (len(movies), len(rows)))


# ----------------------------------------------------------------------
def prepare_ml1m(raw, out, tmax):
    ratings_dat = os.path.join(raw, "ratings.dat")
    movies_dat = os.path.join(raw, "movies.dat")
    users_dat = os.path.join(raw, "users.dat")
    for p in (ratings_dat, movies_dat, users_dat):
        if not os.path.exists(p):
            sys.exit("ml-1m: fichier introuvable " + p)

    movies = []
    with open(movies_dat, encoding="latin-1") as f:
        for line in f:
            mid, title, genres = line.rstrip("\n").split("::")
            t, y = split_title(title)
            movies.append((int(mid), t, y, genres))

    with open(users_dat, encoding="latin-1") as f, \
         open(os.path.join(out, "users.data"), "w", encoding="utf-8") as g:
        for line in f:
            p = line.rstrip("\n").split("::")
            g.write("%s|%s|%s|%s|%s\n" % (p[0], p[1], p[2], p[3], p[4]))

    stats = {}
    rows = []
    with open(ratings_dat, encoding="latin-1") as f:
        for line in f:
            p = line.rstrip("\n").split("::")
            uid, mid, rating, ts = int(p[0]), int(p[1]), float(p[2]), int(p[3])
            rows.append((uid, mid, rating, ts))
            s, c = stats.get(mid, (0.0, 0))
            stats[mid] = (s + rating, c + 1)
    rows.sort(key=lambda r: (r[0], r[3]))

    with open(os.path.join(out, "ratings_users.csv"), "w", encoding="utf-8") as g:
        g.write("UserID;MovieID;Rating;Timestamp\n")
        for uid, mid, rating, ts in rows:
            g.write("%d;%d;%s;%d\n" % (uid, mid, ("%g" % rating), ts))
    with open(os.path.join(out, "ratings_movies.csv"), "w", encoding="utf-8") as g:
        g.write("MovieID;UserID;Rating;Timestamp\n")
        for uid, mid, rating, ts in sorted(rows, key=lambda r: (r[1], r[3])):
            g.write("%d;%d;%s;%d\n" % (mid, uid, ("%g" % rating), ts))

    write_movies(os.path.join(out, "movies.data"), movies, stats)
    write_sequences(rows, os.path.join(out, "complete_users_seq.txt"),
                    os.path.join(out, "recent_users_seq.txt"), tmax)
    print("  ml-1m: %d movies, %d ratings" % (len(movies), len(rows)))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Prepare MovieLens data")
    ap.add_argument("--dataset", choices=["ml-20m", "ml-1m"], required=True)
    ap.add_argument("--raw", required=True, help="directory of the extracted dataset")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--Tmax", type=int, default=100)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    print("Preparing %s -> %s" % (a.dataset, a.out))
    if a.dataset == "ml-20m":
        prepare_ml20m(a.raw, a.out, a.Tmax)
    else:
        prepare_ml1m(a.raw, a.out, a.Tmax)
    print("Done.")


if __name__ == "__main__":
    main()
