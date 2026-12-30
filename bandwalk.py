#!/usr/bin/python
import os
import sys
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt

def get_bands(sr):
    nyquist = sr / 2.0
    return {
        "Infrasound_0_20Hz": (0, 20),
        "SubBass_20_50Hz": (20, 50),
        "PowerLine_50_120Hz": (50, 120),
        "CoreVocal_120_1000Hz": (120, 1000),
        "Telephony_1000_3500Hz": (1000, 3500),
        "Audiophile_3500_20000Hz": (3500, min(20000, nyquist)),
        "Ultrasonic_20000HzPlus": (20000, nyquist) if nyquist > 20000 else None
    }

UNITS = {
    "TDR": "dB",
    "CrestFactor": "Ratio",
    "HPR": "Ratio",
    "PSNR": "dB",
    "PeakWander": "Hz"
}

BAND_COLORS = {
    "Infrasound_0_20Hz": "#4E79A7",
    "SubBass_20_50Hz": "#F28E2B",
    "PowerLine_50_120Hz": "#E15759",
    "CoreVocal_120_1000Hz": "#76B7B2",
    "Telephony_1000_3500Hz": "#59A14F",
    "Audiophile_3500_20000Hz": "#EDC948",
    "Ultrasonic_20000HzPlus": "#B07AA1"
}

def compute_temporal_dynamic_range(stft_mag):
    frame_power = np.sum(stft_mag ** 2, axis=0)
    max_p = np.max(frame_power)
    min_p = np.min(frame_power[frame_power > 0]) if np.any(frame_power > 0) else 1e-10
    return float(10 * np.log10((max_p + 1e-10) / (min_p + 1e-10)))

def compute_crest_factor(band_signal):
    peak = np.max(np.abs(band_signal))
    rms = np.sqrt(np.mean(band_signal**2)) + 1e-10
    return float(peak / rms)

def compute_harmonic_power_ratio(stft_mag, freqs, f0_min=80, f0_max=300):
    avg_spectrum = np.mean(stft_mag, axis=1)
    f0_idx_search = np.where((freqs >= f0_min) & (freqs <= f0_max))[0]
    
    if len(f0_idx_search) == 0 or np.sum(avg_spectrum) == 0:
        return 0.0
    
    f0_bin = f0_idx_search[np.argmax(avg_spectrum[f0_idx_search])]
    f0 = freqs[f0_bin]
    
    if f0 <= 0:
        return 0.0
    
    p_f0 = avg_spectrum[f0_bin] ** 2
    p_harmonics = 0.0
    max_k = int(freqs[-1] // f0) if f0 > 0 else 0
    
    for k in range(2, max_k + 1):
        target_f = k * f0
        k_bin = np.argmin(np.abs(freqs - target_f))
        p_harmonics += avg_spectrum[k_bin] ** 2
        
    return float(p_harmonics / (p_f0 + 1e-10))

def compute_psnr(stft_mag):
    frame_power = np.sum(stft_mag ** 2, axis=0)
    p_max = np.max(frame_power)
    p_noise = np.percentile(frame_power, 10) + 1e-10
    return float(10 * np.log10((p_max + 1e-10) / p_noise))

def compute_peak_freq_wander(stft_mag, band_freqs):
    if stft_mag.shape[0] == 0 or stft_mag.shape[1] == 0:
        return 0.0
    peak_bins = np.argmax(stft_mag, axis=0)
    peak_freqs = band_freqs[peak_bins]
    return float(np.std(peak_freqs))

def process_audio_file(filepath, plot=False, win_sec=0.5, hop_sec=0.1, save_dir="."):
    signal, sr = librosa.load(filepath, sr=None)
    n_fft = 2048
    hop_length = 512
    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    stft_mag, _ = librosa.magphase(stft)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    
    bands = get_bands(sr)
    fname = os.path.basename(filepath)
    
    if fname.startswith("live_"):
        label = "live"
    elif fname.startswith("replayspoof_"):
        label = "replayspoof"
    else:
        label = "mixed"
        
    row = {"Filename": fname, "Group": label, "SampleRate": sr}
    
    # Precompute full-file features (preserving original summary output)
    band_signals = {}
    band_stft_mags = {}
    band_freq_arrays = {}

    for band_name, band_range in bands.items():
        if band_range is None:
            continue
            
        f_min, f_max = band_range
        band_mask = (freqs >= f_min) & (freqs < min(f_max, sr / 2))
        
        if not np.any(band_mask) or f_min >= (sr / 2):
            row[f"{band_name}_TDR"] = 0.0
            row[f"{band_name}_CrestFactor"] = 0.0
            row[f"{band_name}_HPR"] = 0.0
            row[f"{band_name}_PSNR"] = 0.0
            row[f"{band_name}_PeakWander"] = 0.0
            continue
            
        band_stft_mag = stft_mag[band_mask, :]
        band_freqs = freqs[band_mask]
        band_signal = librosa.istft(stft * band_mask[:, None], hop_length=hop_length, length=len(signal))
        
        band_stft_mags[band_name] = band_stft_mag
        band_freq_arrays[band_name] = band_freqs
        band_signals[band_name] = band_signal

        row[f"{band_name}_TDR"] = compute_temporal_dynamic_range(band_stft_mag)
        row[f"{band_name}_CrestFactor"] = compute_crest_factor(band_signal)
        row[f"{band_name}_HPR"] = compute_harmonic_power_ratio(band_stft_mag, band_freqs)
        row[f"{band_name}_PSNR"] = compute_psnr(band_stft_mag)
        row[f"{band_name}_PeakWander"] = compute_peak_freq_wander(band_stft_mag, band_freqs)

    # Generate 3 separate PNGs: waveform, spectrogram, and the 5 features
    if plot:
        duration = len(signal) / sr
        audio_t = np.linspace(0, duration, len(signal))
        stem = os.path.splitext(fname)[0]

        # ------------------------------------------------------------------
        # 1. Waveform PNG
        # ------------------------------------------------------------------
        fig_w, ax_w = plt.subplots(figsize=(14, 3.5))
        ax_w.plot(audio_t, signal, color="#2C3E50", linewidth=0.6, alpha=0.85)
        ax_w.set_title(f"Waveform: {fname} (SR={sr} Hz, {duration:.2f}s)",
                       fontsize=12, fontweight="bold")
        ax_w.set_xlabel("Time (seconds)", fontsize=10)
        ax_w.set_ylabel("Amplitude", fontsize=10)
        ax_w.set_xlim(0, duration)
        ax_w.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        wave_path = os.path.join(save_dir, f"bandwalk_{stem}_waveform.png")
        plt.savefig(wave_path, dpi=200, bbox_inches="tight")
        plt.close(fig_w)
        print(f"Saved waveform to:    {wave_path}")

        # ------------------------------------------------------------------
        # 2. Spectrogram PNG
        # ------------------------------------------------------------------
        fig_s, ax_s = plt.subplots(figsize=(14, 4.5))
        S_db = librosa.amplitude_to_db(stft_mag, ref=np.max)
        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="log",
            ax=ax_s, cmap="magma"
        )
        ax_s.set_title(f"Spectrogram (dB): {fname}", fontsize=12, fontweight="bold")
        ax_s.set_xlabel("Time (seconds)", fontsize=10)
        ax_s.set_ylabel("Freq (Hz)", fontsize=10)
        cbar = fig_s.colorbar(img, ax=ax_s, format="%+2.0f dB", pad=0.015)
        cbar.ax.tick_params(labelsize=9)
        plt.tight_layout()
        spec_path = os.path.join(save_dir, f"bandwalk_{stem}_spectrogram.png")
        plt.savefig(spec_path, dpi=200, bbox_inches="tight")
        plt.close(fig_s)
        print(f"Saved spectrogram to: {spec_path}")

        # ------------------------------------------------------------------
        # 3. Five Features PNG (exact t=0 to duration, no x-whitespace)
        # ------------------------------------------------------------------
        frame_times = librosa.frames_to_time(np.arange(stft_mag.shape[1]), sr=sr, hop_length=hop_length)
        win_frames = max(2, int(round(win_sec * sr / hop_length)))
        hop_frames = max(1, int(round(hop_sec * sr / hop_length)))
        num_stft_frames = stft_mag.shape[1]
        half_win = win_frames // 2

        t_series = []
        feature_names = ["TDR", "CrestFactor", "HPR", "PSNR", "PeakWander"]
        series = {f: {b: [] for b in band_stft_mags.keys()} for f in feature_names}

        # Step center frame across the entire file from 0 to the final frame
        center_frames = list(range(0, num_stft_frames, hop_frames))
        if center_frames[-1] != num_stft_frames - 1:
            center_frames.append(num_stft_frames - 1)

        for c_f in center_frames:
            # Clamp window edges to [0, num_stft_frames] so t=0 and t=end are covered
            s_f = max(0, c_f - half_win)
            e_f = min(num_stft_frames, c_f + half_win)

            t_series.append(frame_times[c_f])

            s_samp = s_f * hop_length
            e_samp = min(len(signal), e_f * hop_length)

            for band_name in band_stft_mags.keys():
                sub_mag = band_stft_mags[band_name][:, s_f:e_f]
                sub_sig = band_signals[band_name][s_samp:e_samp]
                b_freqs = band_freq_arrays[band_name]

                series["TDR"][band_name].append(compute_temporal_dynamic_range(sub_mag))
                series["CrestFactor"][band_name].append(compute_crest_factor(sub_sig) if len(sub_sig) > 0 else 0.0)
                series["HPR"][band_name].append(compute_harmonic_power_ratio(sub_mag, b_freqs))
                series["PSNR"][band_name].append(compute_psnr(sub_mag))
                series["PeakWander"][band_name].append(compute_peak_freq_wander(sub_mag, b_freqs))

        t_series = np.array(t_series)
        # Snap exact endpoints to 0.0 and duration
        t_series[0] = 0.0
        t_series[-1] = duration

        fig_f, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True, layout="constrained")
        fig_f.suptitle(
            f"Bandwalk Features: {fname} (win={int(win_sec*1000)}ms, hop={int(hop_sec*1000)}ms)",
            fontsize=13, fontweight="bold"
        )

        for idx, feat in enumerate(feature_names):
            ax = axes[idx]
            for band_name in band_stft_mags.keys():
                color = BAND_COLORS.get(band_name, None)
                ax.plot(t_series, series[feat][band_name], label=band_name,
                        color=color, linewidth=1.4, alpha=0.9)
            ax.set_ylabel(UNITS.get(feat, ""))
            ax.set_title(f"{feat} ({UNITS.get(feat, '')})", fontsize=11, fontweight="bold", loc="left")
            ax.set_xlim(0.0, duration)
            ax.margins(x=0)
            ax.grid(True, linestyle="--", alpha=0.4)

            # Place an enlarged legend inside the HPR subplot
            if feat == "HPR":
                leg = ax.legend(
                    loc="upper left",
                    ncol=2,
                    fontsize=12,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.9,
                    edgecolor="#CCCCCC",
                    borderpad=0.6,
                    handlelength=2.5
                )
                for line in leg.get_lines():
                    line.set_linewidth(3.0)  # Thicker color swatches for readability

        axes[-1].set_xlabel("Time (seconds)", fontsize=11)

        # (Removed fig_f.legend(...) from here)

        feat_path = os.path.join(save_dir, f"bandwalk_{stem}_features.png")
        plt.savefig(feat_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig_f)
        print(f"Saved features to:    {feat_path}")
        
    return row

def compute_absolute_cohens_d(group_live, group_spoof):
    """Calculates non-negative Cohen's d (|d|)."""
    n1, n2 = len(group_live), len(group_spoof)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group_live, ddof=1), np.var(group_spoof, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return float(abs(np.mean(group_live) - np.mean(group_spoof)) / s_pooled) if s_pooled > 0 else 0.0

def generate_comparison_summary(file_list):
    results = []
    for filepath in file_list:
        if os.path.exists(filepath):
            results.append(process_audio_file(filepath, plot=False))
            
    df = pd.DataFrame(results)
    
    live_df = df[df["Group"] == "live"]
    spoof_df = df[df["Group"] == "replayspoof"]
    
    feature_cols = [c for c in df.columns if c not in ["Filename", "Group", "SampleRate"]]
    
    summary_data = []
    for col in feature_cols:
        metric_type = col.split("_")[-1]
        unit = UNITS.get(metric_type, "N/A")
        
        live_vals = live_df[col].values
        spoof_vals = spoof_df[col].values
        
        live_mean = np.mean(live_vals)
        live_std = np.std(live_vals, ddof=1)
        
        spoof_mean = np.mean(spoof_vals)
        spoof_std = np.std(spoof_vals, ddof=1)
        
        abs_diff = abs(live_mean - spoof_mean)
        abs_d_val = compute_absolute_cohens_d(live_vals, spoof_vals)
        
        summary_data.append({
            "Feature Metric": col,
            "Unit": unit,
            "Live Avg": round(live_mean, 3),
            "Live StdDev": round(live_std, 3),
            "ReplaySpoof Avg": round(spoof_mean, 3),
            "ReplaySpoof StdDev": round(spoof_std, 3),
            "Abs Diff (|Δμ|)": round(abs_diff, 3),
            "Cohen's d (|d|)": round(abs_d_val, 3),
            "Separation Strength": "Strong" if abs_d_val >= 0.8 else ("Moderate" if abs_d_val >= 0.5 else "Weak")
        })
        
    summary_df = pd.DataFrame(summary_data)
    return df, summary_df

audio_files = [
    "live_andhika.wav", "live_whistle.wav", "live_bayinangis.wav", 
    "live_berawaldaritatap.wav", "mixed_sitianosora.wav", "live_halotest.wav", 
    "replayspoof_alhudacandisari.wav", "live_harmonika.wav", "replayspoof_atasnama.wav", 
    "live_kaumembuatku.wav", "replayspoof_ceklagi.wav", "live_micmaono.wav", 
    "replayspoof_charlie.wav", "live_senyumwawawa.wav", "replayspoof_srikandi.wav", 
    "live_suaraasli.wav", "replayspoof_tanahair.wav", "live_terbawa.wav", 
    "replayspoof_verifikasi.wav", "live_terkadangkurangu.wav"
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        if not os.path.exists(input_path):
            print(f"Error: File not found: {input_path}")
            sys.exit(1)
        row = process_audio_file(input_path, plot=True)
        print("\nFull-file feature summary:")
        for k, v in row.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    else:
        raw_df, summary_df = generate_comparison_summary(audio_files)
        ranked_summary = summary_df.sort_values(by="Cohen's d (|d|)", ascending=False)
        
        print("\n=========================================================================================================")
        print("              FEATURE COMPARISON SUMMARY WITH ABSOLUTE DIFFERENCE & NON-NEGATIVE COHEN'S d")
        print("=========================================================================================================\n")
        print(ranked_summary.to_string(index=False))