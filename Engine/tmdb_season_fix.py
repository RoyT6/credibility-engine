"""
TMDB Season End Date Fixer
==========================
Queries TMDB API to get correct season end dates for aberrant records
where end_year < start_year in the BFD database.

Uses:
- /find/{imdb_id}?external_source=imdb_id to get TMDB ID from IMDB ID
- /tv/{tv_id}/season/{season_number} to get last episode air_date
"""

import pandas as pd
import requests
import time
import json
from pathlib import Path
from datetime import datetime

# TMDB API Configuration
TMDB_API_KEY = "8fe4d782052d6c6dce4cf23f4b01b3c5"
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# Rate limiting: TMDB allows ~40 requests per 10 seconds
RATE_LIMIT_DELAY = 0.25  # 4 requests per second to be safe

def find_tmdb_id_from_imdb(imdb_id: str) -> dict:
    """Find TMDB ID using IMDB ID."""
    url = f"{TMDB_BASE_URL}/find/{imdb_id}"
    params = {
        "api_key": TMDB_API_KEY,
        "external_source": "imdb_id"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            # Check TV results
            if data.get("tv_results"):
                tv = data["tv_results"][0]
                return {
                    "tmdb_id": tv.get("id"),
                    "name": tv.get("name"),
                    "first_air_date": tv.get("first_air_date")
                }
            # Check TV season results
            if data.get("tv_season_results"):
                season = data["tv_season_results"][0]
                return {
                    "tmdb_id": season.get("show_id"),
                    "season_number": season.get("season_number"),
                    "air_date": season.get("air_date")
                }
        return None
    except Exception as e:
        print(f"Error finding TMDB ID for {imdb_id}: {e}")
        return None

def get_season_details(tmdb_id: int, season_number: int) -> dict:
    """Get season details including last episode air date."""
    url = f"{TMDB_BASE_URL}/tv/{tmdb_id}/season/{season_number}"
    params = {"api_key": TMDB_API_KEY}

    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            episodes = data.get("episodes", [])
            if episodes:
                # Get the last episode's air date
                last_episode = episodes[-1]
                last_air_date = last_episode.get("air_date")
                if last_air_date:
                    return {
                        "season_number": data.get("season_number"),
                        "episode_count": len(episodes),
                        "air_date": data.get("air_date"),  # Season start
                        "last_episode_air_date": last_air_date,
                        "last_episode_name": last_episode.get("name"),
                        "correct_end_year": int(last_air_date.split("-")[0])
                    }
            return {
                "season_number": data.get("season_number"),
                "air_date": data.get("air_date"),
                "error": "No episodes found"
            }
        elif response.status_code == 404:
            return {"error": "Season not found"}
        else:
            return {"error": f"API error: {response.status_code}"}
    except Exception as e:
        return {"error": str(e)}

def extract_season_number(fc_uid: str) -> int:
    """Extract season number from fc_uid like 'tt10671628_s2'."""
    if "_s" in fc_uid:
        try:
            return int(fc_uid.split("_s")[-1])
        except:
            return 1
    return 1

def extract_imdb_id(fc_uid: str) -> str:
    """Extract base IMDB ID from fc_uid."""
    if "_s" in fc_uid:
        return fc_uid.split("_s")[0]
    return fc_uid

def main():
    print("=" * 70)
    print("TMDB SEASON END DATE FIXER")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)
    print()

    # Load the BFD file
    bfd_path = Path(r"C:\Users\RoyT6\Downloads\BFD_V23.00.parquet")
    print(f"Loading BFD from: {bfd_path}")
    df = pd.read_parquet(bfd_path)

    # Find aberrant records (end_year < start_year)
    mask = (df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])
    aberrant = df[mask].copy()
    print(f"Found {len(aberrant)} aberrant records to fix")

    # Get unique IMDB IDs (series level, not season)
    aberrant['base_imdb_id'] = aberrant['fc_uid'].apply(extract_imdb_id)
    aberrant['season_num'] = aberrant['fc_uid'].apply(extract_season_number)

    unique_series = aberrant['base_imdb_id'].unique()
    print(f"Unique series to query: {len(unique_series)}")
    print()

    # Results storage
    corrections = []
    tmdb_cache = {}  # Cache IMDB->TMDB ID mappings
    errors = []

    # Process each aberrant record
    total = len(aberrant)
    for idx, (_, row) in enumerate(aberrant.iterrows()):
        fc_uid = row['fc_uid']
        base_imdb = row['base_imdb_id']
        season_num = int(row['season_num'])
        current_start = row['start_year']
        current_end = row['end_year']

        print(f"[{idx+1}/{total}] Processing {fc_uid}...", end=" ")

        # Check if we have TMDB ID cached
        if base_imdb in tmdb_cache:
            tmdb_id = tmdb_cache[base_imdb]
        elif pd.notna(row.get('tmdb_id')):
            # Use existing TMDB ID if available
            tmdb_id = int(row['tmdb_id'])
            tmdb_cache[base_imdb] = tmdb_id
        else:
            # Look up TMDB ID from IMDB ID
            time.sleep(RATE_LIMIT_DELAY)
            result = find_tmdb_id_from_imdb(base_imdb)
            if result and result.get('tmdb_id'):
                tmdb_id = result['tmdb_id']
                tmdb_cache[base_imdb] = tmdb_id
            else:
                print(f"SKIP - No TMDB ID found")
                errors.append({
                    "fc_uid": fc_uid,
                    "imdb_id": base_imdb,
                    "error": "No TMDB ID found"
                })
                continue

        # Get season details
        time.sleep(RATE_LIMIT_DELAY)
        season_data = get_season_details(tmdb_id, season_num)

        if season_data.get('error'):
            print(f"ERROR - {season_data['error']}")
            errors.append({
                "fc_uid": fc_uid,
                "imdb_id": base_imdb,
                "tmdb_id": tmdb_id,
                "season": season_num,
                "error": season_data['error']
            })
            continue

        correct_end_year = season_data.get('correct_end_year')
        if correct_end_year:
            print(f"OK - end_year: {int(current_end)} -> {correct_end_year}")
            corrections.append({
                "fc_uid": fc_uid,
                "imdb_id": base_imdb,
                "tmdb_id": tmdb_id,
                "season": season_num,
                "title": row.get('title', ''),
                "old_start_year": int(current_start),
                "old_end_year": int(current_end),
                "correct_end_year": correct_end_year,
                "last_episode_date": season_data.get('last_episode_air_date'),
                "episode_count": season_data.get('episode_count')
            })
        else:
            print(f"SKIP - No air date in response")
            errors.append({
                "fc_uid": fc_uid,
                "error": "No air date in season data"
            })

    print()
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total aberrant records: {total}")
    print(f"Corrections found: {len(corrections)}")
    print(f"Errors/Skipped: {len(errors)}")

    # Save corrections to JSON
    output_dir = Path(r"C:\Users\RoyT6\Downloads\Credibility\Engine")
    corrections_file = output_dir / "tmdb_corrections.json"
    errors_file = output_dir / "tmdb_errors.json"

    with open(corrections_file, 'w') as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_corrections": len(corrections),
            "corrections": corrections
        }, f, indent=2)
    print(f"\nCorrections saved to: {corrections_file}")

    with open(errors_file, 'w') as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_errors": len(errors),
            "errors": errors
        }, f, indent=2)
    print(f"Errors saved to: {errors_file}")

    # Show sample corrections
    if corrections:
        print("\nSample corrections:")
        for c in corrections[:5]:
            print(f"  {c['fc_uid']}: end_year {c['old_end_year']} -> {c['correct_end_year']} (last ep: {c['last_episode_date']})")

    return corrections, errors

if __name__ == "__main__":
    corrections, errors = main()
