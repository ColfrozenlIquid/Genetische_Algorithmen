import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
import os
import sys
from pathlib import Path

def parse_filename_info(filename):
    """Parse generation, population, and optimal energy from filename"""
    basename = os.path.basename(filename)
    match = re.search(r"g_(\d+).*p_(\d+).*o_(\d+)", basename)
    if match:
        generations = int(match.group(1))
        population = int(match.group(2))
        optimal_energy = int(match.group(3))
        return generations, population, optimal_energy
    return None, None, None

def load_csv_data(filepath):
    """Load and clean CSV data"""
    try:
        df = pd.read_csv(filepath, sep=";")
        df.columns = df.columns.str.strip()  # remove accidental spaces
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def calculate_statistics(data_frames):
    """Calculate mean and std for all metrics across runs"""
    if not data_frames:
        return None, None, None
    
    # Find the maximum generation count to handle different run lengths
    max_generations = max(len(df) for df in data_frames)
    
    metrics = ['Average Fitness', 'Current Best Fitness', 'Historic Best Fitness']
    stats = {}
    
    for metric in metrics:
        # Initialize arrays to store values for each generation
        all_values = np.full((len(data_frames), max_generations), np.nan)
        
        # Fill arrays with actual values
        for i, df in enumerate(data_frames):
            for j in range(len(df)):
                if metric in df.columns:
                    all_values[i, j] = df.iloc[j][metric]
        
        # Calculate mean and std, ignoring NaN values
        means = np.nanmean(all_values, axis=0)
        stds = np.nanstd(all_values, axis=0)
        
        # Only keep values where we have data
        valid_indices = ~np.isnan(means)
        stats[metric] = {
            'mean': means[valid_indices],
            'std': stds[valid_indices],
            'generations': np.arange(max_generations)[valid_indices]
        }
    
    return stats, max_generations, data_frames

def main():
    if len(sys.argv) < 2:
        print("Usage: python multi_run_plotter.py <csv_file1> <csv_file2> ...")
        sys.exit(1)
    
    # Load all CSV files
    file_paths = sys.argv[1:]
    data_frames = []
    
    print(f"Loading {len(file_paths)} CSV files...")
    for i, filepath in enumerate(file_paths):
        df = load_csv_data(filepath)
        if df is not None:
            data_frames.append(df)
            print(f"  Loaded run {i+1}: {len(df)} generations")
        else:
            print(f"  Failed to load: {filepath}")
    
    if not data_frames:
        print("No valid CSV files loaded!")
        sys.exit(1)
    
    # Parse configuration from first file
    generations, population, optimal_energy = parse_filename_info(file_paths[0])
    
    if generations is not None:
        config_info = f"Config: Gen={generations}, Pop={population}, Optimal={optimal_energy}"
    else:
        config_info = "Configuration: Unknown"
    
    # Calculate statistics
    stats, max_generations, _ = calculate_statistics(data_frames)
    
    # Create the plot with subplots for different views
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # TOP PLOT: All individual runs overlaid (aligned by generation)
    alpha_individual = 0.6
    colors = {'Average Fitness': 'blue', 'Current Best Fitness': 'orange', 'Historic Best Fitness': 'green'}
    
    for i, df in enumerate(data_frames):
        ax1.plot(df["Generation"], df["Average Fitness"], 
                color=colors['Average Fitness'], alpha=alpha_individual, linewidth=1.5)
        ax1.plot(df["Generation"], df["Current Best Fitness"], 
                color=colors['Current Best Fitness'], alpha=alpha_individual, linewidth=1.5, linestyle="--")
        ax1.plot(df["Generation"], df["Historic Best Fitness"], 
                color=colors['Historic Best Fitness'], alpha=alpha_individual, linewidth=1.5, linestyle=":")
    
    # Add labels for the first run only (to avoid legend clutter)
    ax1.plot([], [], color=colors['Average Fitness'], alpha=alpha_individual, linewidth=1.5, 
             label=f"Average Fitness ({len(data_frames)} runs)")
    ax1.plot([], [], color=colors['Current Best Fitness'], alpha=alpha_individual, linewidth=1.5, linestyle="--",
             label=f"Current Best Fitness ({len(data_frames)} runs)")
    ax1.plot([], [], color=colors['Historic Best Fitness'], alpha=alpha_individual, linewidth=1.5, linestyle=":",
             label=f"Historic Best Fitness ({len(data_frames)} runs)")
    
    ax1.set_xlabel("Generation", fontsize=12)
    ax1.set_ylabel("Fitness", fontsize=12)
    ax1.set_title(f"All Individual Runs Overlaid - Distribution View\n{config_info}", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # BOTTOM PLOT: Mean lines with confidence intervals
    if stats:
        avg_fitness = stats['Average Fitness']
        curr_best = stats['Current Best Fitness'] 
        hist_best = stats['Historic Best Fitness']
        
        # Plot mean lines
        ax2.plot(avg_fitness['generations'], avg_fitness['mean'], 
                color='blue', linewidth=3, label=f"Average Fitness (Mean)")
        ax2.plot(curr_best['generations'], curr_best['mean'], 
                color='orange', linewidth=3, linestyle="--", 
                label=f"Current Best (Mean)")
        ax2.plot(hist_best['generations'], hist_best['mean'], 
                color='green', linewidth=3, linestyle=":", 
                label=f"Historic Best (Mean)")
        
        # Add confidence intervals (mean ± std)
        ax2.fill_between(avg_fitness['generations'], 
                        avg_fitness['mean'] - avg_fitness['std'],
                        avg_fitness['mean'] + avg_fitness['std'],
                        color='blue', alpha=0.3, label="±1 std dev")
        ax2.fill_between(curr_best['generations'],
                        curr_best['mean'] - curr_best['std'],
                        curr_best['mean'] + curr_best['std'],
                        color='orange', alpha=0.3)
        ax2.fill_between(hist_best['generations'],
                        hist_best['mean'] - hist_best['std'],
                        hist_best['mean'] + hist_best['std'],
                        color='green', alpha=0.3)
    
    # Add optimal energy horizontal line to both plots if available
    if optimal_energy is not None:
        ax1.axhline(y=optimal_energy, color="red", linestyle="-", linewidth=2, 
                   label=f"Optimal Energy = {optimal_energy}")
        ax2.axhline(y=optimal_energy, color="red", linestyle="-", linewidth=2, 
                   label=f"Optimal Energy = {optimal_energy}")
    
    # Formatting for bottom plot
    ax2.set_xlabel("Generation", fontsize=12)
    ax2.set_ylabel("Fitness", fontsize=12)
    ax2.set_title(f"Mean Performance with Confidence Intervals", fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Generate output filename
    if file_paths:
        base_path = Path(file_paths[0])
        # Create a name that represents the batch
        sequence_name = base_path.name.split('_')[0] if '_' in base_path.name else "unknown"
        timestamp = base_path.name.split('_')[-1].replace('.csv', '') if '_' in base_path.name else "batch"
        
        output_name = f"results/plots/{sequence_name}_batch_{len(data_frames)}runs_{timestamp}_comparison.png"
        
        # Ensure output directory exists
        os.makedirs("results/plots", exist_ok=True)
    else:
        output_name = "multi_run_comparison.png"
    
    # Save the plot
    plt.savefig(output_name, dpi=300, bbox_inches="tight")
    print(f"\nSaved comparison plot as: {output_name}")
    
    # Show the plot
    plt.show()
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("MULTI-RUN ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"Number of runs analyzed: {len(data_frames)}")
    
    if stats:
        # Final generation statistics
        final_avg_fitness = [df["Average Fitness"].iloc[-1] for df in data_frames]
        final_best_fitness = [df["Historic Best Fitness"].iloc[-1] for df in data_frames]
        
        print(f"\nFinal Average Fitness across runs:")
        print(f"  Mean: {np.mean(final_avg_fitness):.2f}")
        print(f"  Std:  {np.std(final_avg_fitness):.2f}")
        print(f"  Min:  {np.min(final_avg_fitness):.2f}")
        print(f"  Max:  {np.max(final_avg_fitness):.2f}")
        
        print(f"\nFinal Historic Best Fitness across runs:")
        print(f"  Mean: {np.mean(final_best_fitness):.2f}")
        print(f"  Std:  {np.std(final_best_fitness):.2f}")
        print(f"  Min:  {np.min(final_best_fitness):.2f}")
        print(f"  Max:  {np.max(final_best_fitness):.2f}")

if __name__ == "__main__":
    main()