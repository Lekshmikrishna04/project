import os
import pandas as pd
import torchaudio
from pydub import AudioSegment
from tqdm import tqdm

# ================= CONFIG =================
BASE_DIR = "/Users/lekshmikrishna/dep_folder"
AUDIO_DIR = os.path.join(BASE_DIR, "DAIC_WOZ_AUDIO_ONLY")
LABEL_PATH = os.path.join(BASE_DIR, "documents", "DAIC-WOZ-Labels-FIXED.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_audio", "merged_segments")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
print("🎧 Starting Phase 3.2: Audio Segmentation + Merging...")
labels_df = pd.read_csv(LABEL_PATH)
print(f"✅ Loaded {len(labels_df)} label entries.")

# Helper: Convert seconds → milliseconds
def sec_to_ms(sec):
    return int(float(sec) * 1000)

processed = 0
errors = 0

for participant_folder in tqdm(sorted(os.listdir(AUDIO_DIR)), desc="Processing participants"):
    try:
        if not participant_folder.endswith("_P"):
            continue

        pid = int(participant_folder.replace("_P", ""))
        transcript_path = os.path.join(AUDIO_DIR, participant_folder, f"{pid}_TRANSCRIPT.csv")
        audio_path = os.path.join(AUDIO_DIR, participant_folder, f"{pid}_AUDIO.wav")

        # Check files exist
        if not (os.path.exists(transcript_path) and os.path.exists(audio_path)):
            errors += 1
            continue

        # --- Load transcript (try auto-detect separator and normalize columns) ---
        try:
            # auto-detect separator (engine='python' supports sep=None sniffing)
            df = pd.read_csv(transcript_path, sep=None, engine="python")
        except Exception as e:
            errors += 1
            print(f"⚠️ Error reading transcript for {participant_folder}: {e}")
            continue

        # Normalize column names: strip, lower, remove BOM
        df.columns = [str(c).strip().lower().replace('\ufeff', '') for c in df.columns]

        # Helper to find a column by common names/partials
        def _find_col(df_cols, candidates):
            for cand in candidates:
                for col in df_cols:
                    if cand == col or cand in col:
                        return col
            return None

        start_col = _find_col(df.columns, ["start_time", "start", "starttime"]) 
        stop_col = _find_col(df.columns, ["stop_time", "stop", "end_time", "end"]) 
        speaker_col = _find_col(df.columns, ["speaker", "who", "speaker_id"]) 
        value_col = _find_col(df.columns, ["value", "text", "transcript", "utterance"]) 

        if not all([start_col, stop_col, speaker_col, value_col]):
            errors += 1
            print(f"⚠️ Missing columns for {participant_folder}: found {list(df.columns)}")
            continue

        # Ensure start/stop are numeric and drop rows that don't parse
        df[start_col] = pd.to_numeric(df[start_col], errors='coerce')
        df[stop_col] = pd.to_numeric(df[stop_col], errors='coerce')
        df = df.dropna(subset=[start_col, stop_col, speaker_col])

        # --- Keep only participant speech (not Ellie) ---
        df_patient = df[df[speaker_col].astype(str).str.lower() != "ellie"]

        if len(df_patient) == 0:
            errors += 1
            continue

        # --- Load audio file ---
        audio = AudioSegment.from_wav(audio_path)

        # --- Extract and merge segments ---
        merged_segments = []
        temp_segment = AudioSegment.silent(duration=0)

        # Use a simple segment counter so row index values don't affect grouping
        seg_counter = 0
        for _, row in df_patient.iterrows():
            start_ms = sec_to_ms(row[start_col])
            end_ms = sec_to_ms(row[stop_col])

            # Add this patient segment
            segment = audio[start_ms:end_ms]
            temp_segment += segment
            seg_counter += 1

            # Every 5 segments → merge into one new file
            if seg_counter % 5 == 0:
                merged_segments.append(temp_segment)
                temp_segment = AudioSegment.silent(duration=0)

        # Add leftover segments (if any)
        if len(temp_segment) > 0:
            merged_segments.append(temp_segment)

        # --- Save merged clips ---
        for idx, clip in enumerate(merged_segments):
            out_path = os.path.join(OUTPUT_DIR, f"{pid}_{idx+1}.wav")
            clip = clip.set_frame_rate(16000).set_channels(1)
            clip.export(out_path, format="wav")
            processed += 1

    except Exception as e:
        errors += 1
        print(f"⚠️ Error in {participant_folder}: {e}")

print("\n✅ Phase 3.2 Completed Successfully!")
print(f"🎵 Processed {processed} merged participant clips.")
print(f"⚠️ Errors: {errors}")
print(f"📁 Output saved in: {OUTPUT_DIR}")
